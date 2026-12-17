# gui/tab_stacker.py
import os
import cv2
import numpy as np
import time
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QTabWidget, QListWidget, QListWidgetItem, QProgressBar,
    QMessageBox, QGroupBox, QRadioButton, QButtonGroup, QSlider, QDoubleSpinBox,
    QComboBox, QSplitter, QSizePolicy, QCheckBox, QSpinBox,
    QScrollArea, QProgressDialog, QFrame
)
from PySide6.QtCore import Qt, Signal, QCoreApplication
from PySide6.QtGui import QCursor, QShortcut, QKeySequence

from core.log_hub import log_hub

from core.project_manager import ProjectManager
from core.masking import refine_mask_guided, apply_direct_brush_to_mask
from core.stacking import load_image_as_float32, scan_raw_batch_metadata
from gui.canvas import MaskCanvas
from gui.widgets.viewer_toolbar import (
    ViewerToolbar, CanvasFooterBar,
    bind_collapsible_left_panel, toggle_collapsible_left_panel
)
from gui.widgets.series_table_widget import SeriesFilesTableWidget
from gui.worker import StackingWorker, SubstackingWorker, QualityCullingWorker, AIHorizonWorker, ModelDownloadWorker
from core.gpu_backend import is_gpu_enabled
from core.config_manager import load_config
from gui.theme import (
    ACCENT_COBALT, ACCENT_RED, BG_CANVAS, BG_CARD, BG_CARD_ALT, BG_INPUT, BG_PANEL, BORDER_BASE, BORDER_HOVER, ON_PRIMARY, OVERLAY_WARN, STATUS_ERROR, STATUS_SUCCESS, STYLE_RUN_ACTIVE, STYLE_RUN_CANCELLING, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, TEXT_PRIMARY, TEXT_SECONDARY
)
from gui.icons import get_icon, ICON_COLOR_DEFAULT, ICON_COLOR_ACTIVE, ICON_COLOR_MUTED
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.lens_profile_widget import LensProfileWidget
from gui.widgets.precision_slider import PrecisionSliderRow




class StackerExecutionMixin:
    """Ejecución de apilado, sub-stacking time-lapse y progreso."""

    def start_stacking(self):
        active_lights = [p for p in self.lights_list if p not in self.excluded_lights]
        if self.current_ref_path and self.current_ref_path in active_lights:
            if active_lights[0] != self.current_ref_path:
                active_lights.remove(self.current_ref_path)
                active_lights.insert(0, self.current_ref_path)
        if len(active_lights) < 2:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice(f"Añade al menos 2 tomas Lights activas para apilar ({len(active_lights)}/{len(self.lights_list)}).")
            return

        app_cfg = load_config()
        default_stacked_dir = app_cfg.get("stacked_dir", os.getcwd())
        default_file = os.path.join(default_stacked_dir, "resultado_dual_32bit.tiff")

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Resultado 32-bit", default_file, "TIFF (*.tiff *.tif)"
        )
        if not out_path: 
            return

        self._stack_start_time = time.perf_counter()
        self.last_stacked_output_path = None

        self._set_ui_busy(True)
        self.btn_run.setEnabled(True)
        self.btn_run.setText("CANCELAR APILADO")
        self.btn_run.setIcon(get_icon("stop", size=16, color=ON_PRIMARY))
        self.btn_run.setStyleSheet(STYLE_RUN_ACTIVE)

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Iniciando...")

        lp_mode_idx = self.combo_lp_algo.currentIndex()
        lp_methods = ["standard", "sequator_subtraction", "min_rejection", "local_norm"]
        selected_lp_method = lp_methods[lp_mode_idx]
        selected_lp_strength = self.slider_stack_lp.value() / 100.0

        cpu_workers = int(app_cfg.get("cpu_workers", max(1, (os.cpu_count() or 4) - 1)))

        try:
            saved_storage = self.window().tab_settings.combo_storage.currentData()
        except Exception:
            saved_storage = "auto"
            
        ground_modes = ["dual", "reference", "external", "focus_stack"]
        selected_ground_mode = ground_modes[self.combo_ground.currentIndex()]

        active_ground = [
            p for p in self.ground_list
            if p not in getattr(self.table_widget_ground, "excluded_files", set())
        ]
        external_path = None
        external_paths = []
        if selected_ground_mode == "external":
            if not active_ground:
                self._set_ui_busy(False)
                self._reset_run_button()
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice("La pestaña Suelo no tiene tomas activas; añade o marca una toma o cambia de modo.")
                return
            external_path = active_ground[0]
            external_paths = [external_path]
        elif selected_ground_mode == "focus_stack":
            if len(active_ground) < 2:
                self._set_ui_busy(False)
                self._reset_run_button()
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice(
                        f"Focus Stack de Suelo requiere al menos 2 tomas activas en la pestaña Suelo ({len(active_ground)}/{len(self.ground_list)})."
                    )
                return
            external_paths = list(active_ground)
            external_path = external_paths[0]

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_sig = getattr(self, "_mask_lens_signature", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))
        else:
            mask_already_corrected = False

        cfg = {
            "lights": active_lights,
            "reference_frame": self.current_ref_path or active_lights[0],
            "darks": self.darks_list,
            "flats": self.flats_list,
            "mask": self.computed_mask,
            "reflection_mask": (
                self.reflection_mask
                if (hasattr(self, "chk_enable_reflection") and self.chk_enable_reflection.isChecked())
                else None
            ),
            "enable_reflection": bool(
                hasattr(self, "chk_enable_reflection") and self.chk_enable_reflection.isChecked()
            ),
            "bias": self.bias_list,
            "mode": "fixed_tripod" if self.combo_mode.currentIndex() == 0 else "star_tracker",
            "ground_mode": selected_ground_mode,
            "ground_algorithm": self.combo_ground_algo.currentData() if hasattr(self, 'combo_ground_algo') else "kappa_sigma",
            "external_ground_path": external_path,
            "external_ground_paths": external_paths,
            "kappa": self.spin_kappa.value(),
            "linear_fit": self.chk_linear_fit.isChecked() if hasattr(self, 'chk_linear_fit') else True,
            "weighted_stacking": self.chk_weighted_stack.isChecked() if hasattr(self, 'chk_weighted_stack') else True,
            "culling_results": self.culling_results,
            "output_path": out_path,
            "lp_method": selected_lp_method,
            "lp_strength": selected_lp_strength,
            "anti_ghosting": self.chk_anti_ghosting.isChecked(),
            "anti_ghosting_radius": self.spin_ag_radius.value(),
            "anti_ghosting_sensitivity": self.combo_ag_sens.currentData() or 0.5,
            "use_gpu": is_gpu_enabled(),
            "storage_strategy": saved_storage,
            "cpu_workers": cpu_workers,
            "icc_profile": app_cfg.get("icc_profile", "srgb"),
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": mask_already_corrected,
        }

        self._last_stack_geometry_corrected = bool(lens_cfg)
        self._last_stack_lens_profile_name = str(lens_cfg.get("lens_name", "")) if lens_cfg else ""

        self.worker = StackingWorker(cfg)
        self.worker.progress_changed.connect(self.on_progress_changed)
        self.worker.status_changed.connect(self.log_message)
        self.worker.finished_success.connect(self.on_stack_success)
        self.worker.error_occurred.connect(self.on_stack_error)
        self.worker.cancelled.connect(self.on_stack_cancelled)
        self.worker.start()

    def on_stack_success(self, path):
        self._reset_run_button()
        self.last_stacked_output_path = path
        if hasattr(self, "btn_send_to_dev"):
            self.btn_send_to_dev.setEnabled(bool(path and os.path.exists(path)))
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(100, "Apilado completado")

        if hasattr(self, '_stack_start_time') and self._stack_start_time is not None:
            elapsed = time.perf_counter() - self._stack_start_time
            mins = int(elapsed // 60)
            secs = elapsed % 60
            time_str = f"{mins}m {secs:.1f}s" if mins > 0 else f"{secs:.2f}s"
            self.log_message(f"[COMPLETADO] Tiempo total de apilado: {time_str}")
            self._stack_start_time = None

        self.log_message(f"[COMPLETADO] Imagen guardada en: {path}")

    def _on_send_to_developer_clicked(self):
        """Transfiere manualmente el último resultado apilado y su máscara al Revelador."""
        path = self.last_stacked_output_path
        if not path or not os.path.exists(path):
            if hasattr(self, "btn_send_to_dev"):
                self.btn_send_to_dev.setEnabled(False)
            return
        self.log_message(f"[TRANSFERENCIA] Enviando apilado al Revelador: {os.path.basename(path)}")
        self.stacking_finished.emit(path, self.computed_mask)

    def on_stack_error(self, err_msg):
        self.last_stacked_output_path = None
        self._reset_run_button()
        self._stack_start_time = None
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.log_message(f"[ERROR CRÍTICO] {err_msg}")
        QMessageBox.critical(self, "Error durante el apilado", f"Ocurrió un error:\n{err_msg}")

    def on_stack_cancelled(self):
        """Maneja la finalización tras una interrupción manual."""
        self.last_stacked_output_path = None
        self._reset_run_button()
        self._stack_start_time = None
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.log_message("[INFO] Proceso detenido con éxito. Recursos y memoria liberados.")

    def _on_stack_lp_changed(self, val: int):
        self.lbl_lp_str.setText(f"{val}%")

    def on_progress_changed(self, value: int):
        if hasattr(self, "_stack_start_time") and value > 3:
            elapsed = time.perf_counter() - self._stack_start_time
            total_est = (elapsed / value) * 100.0
            remaining = max(0.0, total_est - elapsed)
            
            rem_m, rem_s = divmod(int(remaining), 60)
            if rem_m > 0:
                eta_str = f"ETA: ~{rem_m}m {rem_s:02d}s"
            else:
                eta_str = f"ETA: ~{rem_s}s"
                
            fmt_str = f"{value}%  ({eta_str})"
        else:
            fmt_str = f"{value}%"

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(value, f"Apilando... {fmt_str}")

    def on_new_session_clicked(self):
        """Pide confirmación y resetea la sesión en todo el software."""
        if self.worker is not None and self.worker.isRunning():
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No puedes reiniciar la sesión mientras el apilado está en ejecución.")
            return

        resp = QMessageBox.question(
            self, "Nueva Sesión",
            "¿Deseas reiniciar toda la sesión actual?\n\n"
            "Se vaciarán las listas de Lights/Darks, la máscara dibujada "
            "y se restablecerá el revelador a su estado inicial.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if resp != QMessageBox.Yes:
            return

        self.reset_session()
        self.new_session_requested.emit()
        self.log_message("[SESIÓN] Nueva sesión iniciada. Entorno restablecido.")

    def _set_ui_busy(self, busy: bool):
        """Bloquea o desbloquea controles secundarios durante el procesamiento."""
        self.grp_project.setEnabled(not busy)
        self.tabs_files.setEnabled(not busy)
        if hasattr(self, "grp_files"):
            self.grp_files.setEnabled(not busy)
        self.btn_add_files.setEnabled(not busy)
        self.btn_clear_files.setEnabled(not busy)
        self.grp_settings.setEnabled(not busy)        
        self.grp_stack_lp.setEnabled(not busy)
        self.grp_mask.setEnabled(not busy)
        if hasattr(self, "btn_send_to_dev"):
            has_output = bool(self.last_stacked_output_path and os.path.exists(self.last_stacked_output_path))
            self.btn_send_to_dev.setEnabled((not busy) and has_output)

    def _on_btn_run_clicked(self):
        """Alterna entre iniciar el apilado/time-lapse o cancelarlo según el estado del worker."""
        if self.worker is not None and self.worker.isRunning():
            self.cancel_stacking()
        else:
            if hasattr(self, 'rb_out_video') and self.rb_out_video.isChecked():
                self.start_substacking()
            else:
                self.start_stacking()

    def start_substacking(self):
        active_lights = [p for p in self.lights_list if p not in self.excluded_lights]
        if self.current_ref_path and self.current_ref_path in active_lights:
            if active_lights[0] != self.current_ref_path:
                active_lights.remove(self.current_ref_path)
                active_lights.insert(0, self.current_ref_path)
        if len(active_lights) < 2:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice(f"Añade al menos 2 tomas Lights activas para el vídeo ({len(active_lights)}/{len(self.lights_list)}).")
            return

        w_val = self.slider_sub_w.value()
        if w_val % 2 == 0:
            w_val += 1

        app_cfg = load_config()
        first_dir = os.path.dirname(active_lights[0]) if active_lights else os.getcwd()
        default_video_dir = app_cfg.get("timelapse_dir", first_dir)
        default_video_file = os.path.join(default_video_dir, "timelapse_substack.mp4")

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Vídeo Time-Lapse Sub-Stacking", default_video_file, "Vídeo MP4 (*.mp4)"
        )
        if not out_path:
            return

        self._stack_start_time = time.perf_counter()

        self._set_ui_busy(True)
        self.btn_run.setEnabled(True)
        self.btn_run.setText("CANCELAR TIME-LAPSE")
        self.btn_run.setIcon(get_icon("stop", size=16, color=ON_PRIMARY))
        self.btn_run.setStyleSheet(STYLE_RUN_ACTIVE)

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Iniciando Sub-Stacking...")

        stride_choice = self.combo_sub_stride.currentData()
        stride = 1 if stride_choice == 1 else w_val

        save_frames = self.chk_sub_save_frames.isChecked()
        frames_dir = os.path.splitext(out_path)[0] + "_frames" if save_frames else None

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_sig = getattr(self, "_mask_lens_signature", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))
        else:
            mask_already_corrected = False

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_already_corrected = False
        mask_sig = getattr(self, "_pending_ai_lens_sig", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))

        cfg = {
            "files": active_lights,
            "output_video_path": out_path,
            "window_size": w_val,
            "stride": stride,
            "weighting": self.combo_sub_weight.currentData() or "gaussian",
            "ground_mode": self.combo_sub_ground.currentData() or "temporal_average",
            "mask": self.computed_mask,
            "use_anti_ghosting": self.chk_anti_ghosting.isChecked(),
            "ag_radius": self.spin_ag_radius.value(),
            "ag_sensitivity": self.combo_ag_sens.currentData() or 0.5,
            "darks": self.darks_list,
            "flats": self.flats_list,
            "bias": self.bias_list,
            "video_fps": float(self.combo_sub_fps.currentText()),
            "video_resolution": self.combo_sub_res.currentData() or "1080p",
            "save_frames": save_frames,
            "frames_dir": frames_dir,
            "cpu_workers": int(app_cfg.get("cpu_workers", max(1, (os.cpu_count() or 4) - 1))),
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": mask_already_corrected,
        }

        self.worker = SubstackingWorker(cfg)
        self.worker.progress_changed.connect(self.on_progress_changed)
        self.worker.status_changed.connect(self.log_message)
        self.worker.frame_rendered.connect(self._on_sub_frame_rendered)
        self.worker.finished_success.connect(self.on_substack_success)
        self.worker.error_occurred.connect(self.on_stack_error)
        self.worker.cancelled.connect(self.on_stack_cancelled)
        self.worker.start()

    def _on_sub_frame_rendered(self, idx: int, frame_rgb: np.ndarray):
        """Actualiza la vista previa del canvas en tiempo real mientras se genera el vídeo."""
        try:
            self.canvas.set_image(frame_rgb)
        except Exception:
            pass

    def on_substack_success(self, video_path: str, stats: dict):
        self._reset_run_button()
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(100, "Vídeo completado")
            self.canvas_footer.hide_progress()

        if hasattr(self, '_stack_start_time') and self._stack_start_time is not None:
            elapsed = time.perf_counter() - self._stack_start_time
            mins = int(elapsed // 60)
            secs = elapsed % 60
            time_str = f"{mins}m {secs:.1f}s" if mins > 0 else f"{secs:.2f}s"
            self.log_message(f"[COMPLETADO] Tiempo total de generación de vídeo: {time_str}")
            self._stack_start_time = None

        total_frames = stats.get("total_frames", 0)
        res = stats.get("resolution", "")
        fps = stats.get("fps", 24)

        self.log_message(f"[COMPLETADO] Vídeo Time-Lapse exportado: {video_path}")
        self.log_message(f"             Total fotogramas: {total_frames} | Res: {res} | FPS: {fps}")

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Vídeo Time-Lapse Generado")
        msg_box.setText(
            f"¡Vídeo Time-Lapse completado con éxito!\n\n"
            f"• Archivo: {os.path.basename(video_path)}\n"
            f"• Fotogramas: {total_frames}\n"
            f"• Resolución: {res} @ {fps} fps\n\n"
            f"Guardado en:\n{video_path}"
        )
        btn_open_folder = msg_box.addButton("Abrir Carpeta", QMessageBox.ActionRole)
        msg_box.addButton(QMessageBox.Ok)
        msg_box.exec()

        if msg_box.clickedButton() == btn_open_folder:
            import subprocess
            if os.name == 'nt':
                subprocess.Popen(['explorer', '/select,', os.path.normpath(video_path)])
            else:
                folder = os.path.dirname(os.path.abspath(video_path))
                subprocess.Popen(['xdg-open', folder])

    def cancel_stacking(self):
        """Solicita la detención inmediata del proceso."""
        if self.worker is not None and self.worker.isRunning():
            self.btn_run.setEnabled(False)
            self.btn_run.setText("CANCELANDO PROCESOS...")
            self.btn_run.setIcon(get_icon("stop", size=16, color=ON_PRIMARY))
            self.btn_run.setStyleSheet(STYLE_RUN_CANCELLING)
            if hasattr(self, 'canvas_footer'):
                self.canvas_footer.set_progress(self.canvas_footer.progress_bar.value(), "Deteniendo...")
            self.log_message("[AVISO] Solicitando parada de tareas y liberación de memoria...")
            self.worker.cancel()

    def _reset_run_button(self):
        """Devuelve el botón a su apariencia y comportamiento normal según el modo activo."""
        self.btn_run.setEnabled(True)
        if hasattr(self, 'rb_out_video') and self.rb_out_video.isChecked():
            self.btn_run.setText("GENERAR VÍDEO TIME-LAPSE (SUB-STACKING)")
            self.btn_run.setIcon(get_icon("video", size=16, color=ON_PRIMARY))
        else:
            self.btn_run.setText("INICIAR APILADO")
            self.btn_run.setIcon(get_icon("play", size=16, color=ON_PRIMARY))
        self.btn_run.setStyleSheet(STYLE_RUN_IDLE)
        self._set_ui_busy(False)
