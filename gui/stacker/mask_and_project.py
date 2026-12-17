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




class StackerMaskProjectMixin:
    """Segmentación de horizonte, edición de máscara y sesiones .stackloom."""

    def _is_editing_reflection(self) -> bool:
        return (
            hasattr(self, "chk_enable_reflection")
            and self.chk_enable_reflection.isChecked()
            and getattr(self, "_mask_edit_target", "horizon") == "reflection"
        )

    def _sanitize_reflection_mask(self, mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if mask is None:
            return None
        rm = np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
        if self.computed_mask is not None:
            sm = self.computed_mask
            if sm.shape[:2] != rm.shape[:2]:
                sm = cv2.resize(sm.astype(np.float32, copy=False), (rm.shape[1], rm.shape[0]), interpolation=cv2.INTER_LINEAR)
            rm = np.minimum(rm, 1.0 - np.clip(sm, 0.0, 1.0))
        return rm

    def _refresh_mask_overlay(self) -> None:
        if self._is_editing_reflection():
            self.canvas.set_refined_mask(self.reflection_mask, mode="cyan")
        else:
            sec = (
                self.reflection_mask
                if (hasattr(self, "chk_enable_reflection") and self.chk_enable_reflection.isChecked())
                else None
            )
            self.canvas.set_refined_mask(self.computed_mask, mode="bicolor", secondary_mask=sec)

    def _on_reflection_toggled(self, checked: bool) -> None:
        if hasattr(self, "box_reflection_target"):
            self.box_reflection_target.setVisible(checked)
        if not checked and hasattr(self, "rb_target_horizon"):
            self.rb_target_horizon.setChecked(True)
        self._on_mask_edit_target_changed()

    def _apply_brush_target_styles(self, is_refl: bool) -> None:
        """Actualiza textos, tooltips y colores de los botones de pincel y máscara según la región activa."""
        from gui.theme import ACCENT_RED, BG_CARD_ALT, BG_PANEL, BORDER_BASE, ON_PRIMARY, STATUS_ERROR, STATUS_SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY

        if is_refl:
            fg_txt, bg_txt = "Agua (Cian)", "Excluir / Orilla (Magenta)"
            fg_chk = "background-color: #123642; color: #67E8F9; border: 1px solid #22D3EE;"
            bg_chk = "background-color: #3B1432; color: #F472B6; border: 1px solid #EC4899;"
            tb_fg_txt, tb_bg_txt = "● Agua", "● Orilla"
            tb_fg_qss = (
                f"QPushButton {{ background-color: #102a33; color: #67E8F9; border: 1px solid #22D3EE; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}"
                f"QPushButton:checked {{ background-color: #0891B2; color: {ON_PRIMARY}; border-color: #67E8F9; }}"
            )
            tb_bg_qss = (
                f"QPushButton {{ background-color: #33102b; color: #F472B6; border: 1px solid #EC4899; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}"
                f"QPushButton:checked {{ background-color: #DB2777; color: {ON_PRIMARY}; border-color: #F472B6; }}"
            )
            tb_fg_tip = "Pinta semillas de AGUA reflejada (trazo cian)"
            tb_bg_tip = "Pinta zonas a EXCLUIR del reflejo: orilla/rocas (trazo magenta)"
        else:
            fg_txt, bg_txt = "Cielo (Verde)", "Suelo (Rojo)"
            fg_chk = f"background-color: #1B3B28; color: {STATUS_SUCCESS}; border: 1px solid #4CAF50;"
            bg_chk = "background-color: #3D1E22; color: #ef9a9a; border: 1px solid #E57373;"
            tb_fg_txt, tb_bg_txt = "● Cielo", "● Suelo"
            tb_fg_qss = (
                f"QPushButton {{ background-color: #1a2e22; color: {STATUS_SUCCESS}; border: 1px solid #2e7d32; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}"
                f"QPushButton:checked {{ background-color: #2e7d32; color: {ON_PRIMARY}; border-color: {STATUS_SUCCESS}; }}"
            )
            tb_bg_qss = (
                f"QPushButton {{ background-color: #2e1a1a; color: #ef9a9a; border: 1px solid {ACCENT_RED}; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}"
                f"QPushButton:checked {{ background-color: {ACCENT_RED}; color: {ON_PRIMARY}; border-color: {STATUS_ERROR}; }}"
            )
            tb_fg_tip = "Pinta semillas de CIELO (trazo verde)"
            tb_bg_tip = "Pinta semillas de SUELO (trazo rojo)"

        if hasattr(self, "rb_sky"):
            self.rb_sky.setText(fg_txt)
            self.rb_sky.setStyleSheet(f"""
                QPushButton {{
                    background-color: {BG_PANEL}; color: {TEXT_SECONDARY};
                    border: 1px solid {BORDER_BASE}; border-right: none;
                    border-top-left-radius: 4px; border-bottom-left-radius: 4px;
                    font-size: 12px; font-weight: 600; padding: 2px 8px;
                }}
                QPushButton:hover {{ background-color: {BG_CARD_ALT}; color: {TEXT_PRIMARY}; }}
                QPushButton:checked {{ {fg_chk} }}
            """)
        if hasattr(self, "rb_ground"):
            self.rb_ground.setText(bg_txt)
            self.rb_ground.setStyleSheet(f"""
                QPushButton {{
                    background-color: {BG_PANEL}; color: {TEXT_SECONDARY};
                    border: 1px solid {BORDER_BASE};
                    border-top-right-radius: 4px; border-bottom-right-radius: 4px;
                    font-size: 12px; font-weight: 600; padding: 2px 8px;
                }}
                QPushButton:hover {{ background-color: {BG_CARD_ALT}; color: {TEXT_PRIMARY}; }}
                QPushButton:checked {{ {bg_chk} }}
            """)

        if hasattr(self, "btn_tb_brush_sky"):
            self.btn_tb_brush_sky.setText(tb_fg_txt)
            self.btn_tb_brush_sky.setStyleSheet(tb_fg_qss)
            self.btn_tb_brush_sky.setToolTip(tb_fg_tip)
        if hasattr(self, "btn_tb_brush_gnd"):
            self.btn_tb_brush_gnd.setText(tb_bg_txt)
            self.btn_tb_brush_gnd.setStyleSheet(tb_bg_qss)
            self.btn_tb_brush_gnd.setToolTip(tb_bg_tip)

        if hasattr(self, "btn_refine"):
            self.btn_refine.setText("Refinar Reflejo" if is_refl else "Refinar con GrabCut")
            self.btn_refine.setToolTip(
                "Refina la máscara de agua con GrabCut usando trazos cian (agua) y magenta (orilla/rocas)."
                if is_refl else
                "Refina la máscara usando GrabCut y los trazos verde (cielo) y rojo (suelo) sobre la foto base."
            )
        if hasattr(self, "btn_direct_brush"):
            self.btn_direct_brush.setText("Aplicar al Reflejo" if is_refl else "Pintar en Máscara")
            self.btn_direct_brush.setToolTip(
                "Aplica los trazos cian/magenta directamente sobre la máscara de reflejo."
                if is_refl else
                "Aplica los trazos dibujados directamente sobre la máscara actual (aditivo/sustractivo) al instante sin esperar."
            )
        if hasattr(self, "btn_clear_m"):
            self.btn_clear_m.setText("Limpiar Reflejo" if is_refl else "Limpiar")
        if hasattr(self, "btn_expand_gnd"):
            self.btn_expand_gnd.setText("Contraer Agua (-2px)" if is_refl else "Expandir Suelo (+2px)")
        if hasattr(self, "btn_shrink_gnd"):
            self.btn_shrink_gnd.setText("Expandir Agua (+2px)" if is_refl else "Contraer (-2px)")

    def _on_mask_edit_target_changed(self) -> None:
        is_refl = (
            hasattr(self, "chk_enable_reflection")
            and self.chk_enable_reflection.isChecked()
            and hasattr(self, "rb_target_reflection")
            and self.rb_target_reflection.isChecked()
        )
        prev_target = getattr(self, "_mask_edit_target", "horizon")
        new_target = "reflection" if is_refl else "horizon"
        self._mask_edit_target = new_target
        if prev_target != new_target and hasattr(self.canvas, "clear_scribbles"):
            self.canvas.clear_scribbles()
        if hasattr(self.canvas, "set_scribble_palette"):
            self.canvas.set_scribble_palette(new_target)
        if hasattr(self, "lbl_refl_hint"):
            self.lbl_refl_hint.setVisible(is_refl)
        self._apply_brush_target_styles(is_refl)
        self._refresh_mask_overlay()

    def update_brush_mode(self):
        self.canvas.brush_mode = 2 if self.rb_sky.isChecked() else 1

    def update_brush_slider(self, val):
        self.canvas.set_brush_radius(val)
        self.lbl_brush.setText(f"{val * 2} px")
        if hasattr(self, 'lbl_tb_brush_val'):
            self.lbl_tb_brush_val.setText(f"{val} px")
        if hasattr(self, 'slider_tb_brush') and self.slider_tb_brush.value() != val:
            self.slider_tb_brush.blockSignals(True)
            self.slider_tb_brush.setValue(val)
            self.slider_tb_brush.blockSignals(False)

    def on_canvas_brush_changed(self, radius):
        self.slider_brush.blockSignals(True)
        self.slider_brush.setValue(radius)
        self.slider_brush.blockSignals(False)
        self.lbl_brush.setText(f"{radius * 2} px")
        if hasattr(self, 'slider_tb_brush'):
            self.slider_tb_brush.blockSignals(True)
            self.slider_tb_brush.setValue(radius)
            self.slider_tb_brush.blockSignals(False)
            self.lbl_tb_brush_val.setText(f"{radius} px")

    def start_auto_ai_mask(self):
        """Lanza la detección automática de cielo/suelo mediante IA Ligera o fallback."""
        if self.canvas.orig_rgb is None:
            if self.lights_list:
                ref_path = self.current_ref_path or self.lights_list[0]
                self.load_frame_to_canvas(ref_path)
            else:
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice("Añade primero tomas de Lights para detectar el suelo.")
                return

        if self.canvas.orig_rgb is None:
            QMessageBox.warning(self, "Aviso", "No se pudo cargar la imagen de referencia para el análisis.")
            return

        from core.ai_horizon import is_ai_model_available
        if not is_ai_model_available():
            msg = QMessageBox(self)
            msg.setWindowTitle("Modelo de IA no encontrado")
            msg.setText(
                "El modelo de IA para detección semántica precisa de suelo (skyseg.onnx, ~167 MB) no se encuentra en la carpeta 'models/'.\n\n"
                "¿Deseas descargarlo ahora automáticamente o prefieres usar el método algorítmico rápido?"
            )
            btn_download = msg.addButton("Descargar IA (~167 MB)", QMessageBox.AcceptRole)
            btn_algo = msg.addButton("Usar Algorítmico", QMessageBox.ActionRole)
            btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_download)
            msg.exec()

            clicked = msg.clickedButton()
            if clicked == btn_download:
                self._start_model_download_stacker()
                return
            elif clicked == btn_algo:
                self._run_horizon_worker(force_algorithmic=True)
                return
            else:
                return

        self._run_horizon_worker(force_algorithmic=False)

    def _start_model_download_stacker(self):
        """Descarga asistida del modelo ONNX con diálogo de progreso."""
        progress = QProgressDialog("Conectando con el servidor de modelos...", "Cancelar", 0, 100, self)
        progress.setWindowTitle("Descarga de Modelo IA (AstroLoom)")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        self.download_worker = ModelDownloadWorker(parent=self)

        def on_prog(pct, d_mb, t_mb):
            progress.setValue(pct)
            progress.setLabelText(f"Descargando modelo de IA (skyseg.onnx)...\n{d_mb:.1f} MB de {t_mb:.1f} MB ({pct}%)")

        def on_finished(path):
            progress.close()
            self.log_message(f"✓ [IA HORIZONTE] Modelo descargado e instalado en: {os.path.basename(path)}")
            self._run_horizon_worker(force_algorithmic=False)

        def on_error(err):
            progress.close()
            self.log_message(f"[ERROR DESCARGA] {err}")
            QMessageBox.warning(self, "Error en Descarga", f"No se pudo descargar el modelo:\n{err}\n\nSe usará el método algorítmico.")
            self._run_horizon_worker(force_algorithmic=True)

        def on_cancel():
            self.download_worker.cancel()
            self.log_message("[IA HORIZONTE] Descarga cancelada por el usuario.")

        self.download_worker.progress_changed.connect(on_prog)
        self.download_worker.finished_success.connect(on_finished)
        self.download_worker.error_occurred.connect(on_error)
        progress.canceled.connect(on_cancel)

        self.download_worker.start()

    def _run_horizon_worker(self, force_algorithmic: bool = False):
        self.btn_auto_ai_mask.setEnabled(False)
        if hasattr(self, 'btn_tb_ai_mask'):
            self.btn_tb_ai_mask.setEnabled(False)
        self.btn_auto_ai_mask.setText("Detectando suelo...")
        self.btn_auto_ai_mask.setIcon(get_icon("refresh", size=15, color=ACCENT_COBALT))
        self.log_message("[IA HORIZONTE] Ejecutando segmentación de cielo y suelo...")
        self.setCursor(Qt.WaitCursor)

        feather = self.spin_feather.value()
        img_for_ai = getattr(self, "_ref_canvas_raw", None)
        if img_for_ai is None:
            img_for_ai = self.canvas.orig_rgb

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        if lens_cfg is not None and img_for_ai is not None:
            from core.lens_profiles import apply_lens_correction_to_frame, lens_config_signature

            self.log_message("[Óptica] Rectificando referencia antes de detectar horizonte por IA...")
            rectified = apply_lens_correction_to_frame(img_for_ai, lens_cfg)
            if (rectified < 0.0).any():
                rectified = np.where(rectified < 0.0, 0.0, rectified)
            img_for_ai = rectified
            self.canvas.load_image(img_for_ai)
            self._pending_ai_lens_sig = lens_config_signature(lens_cfg)
        else:
            self._pending_ai_lens_sig = None

        self.ai_worker = AIHorizonWorker(
            image_rgb=img_for_ai,
            feather_radius=feather,
            parent=self
        )
        self.ai_worker.finished_success.connect(self._on_ai_mask_finished)
        self.ai_worker.error_occurred.connect(self._on_ai_mask_error)
        self.ai_worker.start()

    def _on_ai_mask_finished(self, mask: np.ndarray, method_name: str):
        self.btn_auto_ai_mask.setEnabled(True)
        if hasattr(self, 'btn_tb_ai_mask'):
            self.btn_tb_ai_mask.setEnabled(True)
        self.btn_auto_ai_mask.setText("Auto-Detectar Suelo (IA 1-Click)")
        self.btn_auto_ai_mask.setIcon(get_icon("sparkles", size=15, color=ACCENT_COBALT))
        self.unsetCursor()

        self.computed_mask = mask
        self._mask_lens_signature = getattr(self, "_pending_ai_lens_sig", None)
        if self.reflection_mask is not None:
            self.reflection_mask = self._sanitize_reflection_mask(self.reflection_mask)
        self._refresh_mask_overlay()
        self.log_message(f"✓ [IA HORIZONTE] Suelo y cielo detectados con éxito usando {method_name}.")

    def _on_ai_mask_error(self, err_msg: str):
        self.btn_auto_ai_mask.setEnabled(True)
        if hasattr(self, 'btn_tb_ai_mask'):
            self.btn_tb_ai_mask.setEnabled(True)
        self.btn_auto_ai_mask.setText("Auto-Detectar Suelo (IA 1-Click)")
        self.btn_auto_ai_mask.setIcon(get_icon("sparkles", size=15, color=ACCENT_COBALT))
        self.unsetCursor()
        self.log_message(f"[ERROR IA HORIZONTE] {err_msg}")
        QMessageBox.warning(self, "Error en Detección IA", f"No se pudo completar la segmentación automática:\n{err_msg}")

    def refine_mask(self):
        if self.canvas.orig_rgb is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Abre primero una toma base.")
            return
        
        is_refl = self._is_editing_reflection()
        scribbles = self.canvas.get_scribbles_matrix()
        has_any_stroke = scribbles is not None and (np.any(scribbles == 1) or np.any(scribbles == 2))
        if not has_any_stroke:
            if hasattr(self, "canvas_footer"):
                msg = (
                    "Pinta primero trazos en el visor (Cian = Agua reflejada, Magenta = Orilla/Rocas)."
                    if is_refl else
                    "Pinta primero al menos un trazo en el visor (Verde = Cielo, Rojo = Suelo)."
                )
                self.canvas_footer.show_notice(msg)
            return

        current_target = self.reflection_mask if is_refl else self.computed_mask
        if current_target is None and not (np.any(scribbles == 1) and np.any(scribbles == 2)):
            if hasattr(self, "canvas_footer"):
                msg = (
                    "Pinta al menos un trazo cian (agua reflejada) y uno magenta (orilla/excluir)."
                    if is_refl else
                    "Pinta al menos un trazo verde (cielo) y uno rojo (suelo)."
                )
                self.canvas_footer.show_notice(msg)
            return

        self.log_message("[MÁSCARA] Iniciando refinamiento con GrabCut asistido...")
        self.setCursor(Qt.WaitCursor)
        QCoreApplication.processEvents()

        feather = self.spin_feather.value()
        iters = self.spin_iter.value()
        t_start = time.perf_counter()

        try:
            refined = refine_mask_guided(
                self.canvas.orig_rgb,
                scribbles,
                feather_radius=feather,
                iterations=iters,
                base_mask=current_target,
            )
            if is_refl:
                self.reflection_mask = self._sanitize_reflection_mask(refined)
            else:
                self.computed_mask = refined
                if self.reflection_mask is not None:
                    self.reflection_mask = self._sanitize_reflection_mask(self.reflection_mask)
            self._refresh_mask_overlay()
            elapsed = time.perf_counter() - t_start
            target_lbl = "reflejo en agua" if is_refl else "horizonte"
            self.log_message(
                f"✓ [MÁSCARA FINALIZADA] Refinamiento de {target_lbl} completado en {elapsed:.2f} s "
                f"(Borde: {feather}px, Pasos: {iters})."
            )
        except Exception as e:
            self.log_message(f"[ERROR MÁSCARA] Falló el refinado: {e}")
            QMessageBox.critical(self, "Error", f"Fallo al refinar la máscara:\n{e}")
        finally:
            self.unsetCursor()

    def apply_direct_brush(self):
        """Aplica los trazos dibujados directamente sobre la máscara actual (aditivo/sustractivo)."""
        is_refl = self._is_editing_reflection()
        if self.canvas.orig_rgb is None or (not is_refl and self.computed_mask is None):
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Genera o carga primero una máscara (ej. con IA 1-Click).")
            return
        scribbles = self.canvas.get_scribbles_matrix()
        if scribbles is None or not (np.any(scribbles == 1) or np.any(scribbles == 2)):
            if hasattr(self, "canvas_footer"):
                msg = (
                    "Pinta primero trazos en el visor (Cian = Agua reflejada, Magenta = Orilla/Rocas)."
                    if is_refl else
                    "Pinta primero trazos en el visor (Verde = Cielo, Rojo = Suelo)."
                )
                self.canvas_footer.show_notice(msg)
            return
        feather = self.spin_feather.value()
        base_m = self.reflection_mask if is_refl else self.computed_mask
        if is_refl and base_m is None:
            base_m = np.zeros(scribbles.shape[:2], dtype=np.float32)
        updated = apply_direct_brush_to_mask(base_m, scribbles, feather_radius=max(1, feather // 2))
        if is_refl:
            self.reflection_mask = self._sanitize_reflection_mask(updated)
        else:
            self.computed_mask = updated
            if self.reflection_mask is not None:
                self.reflection_mask = self._sanitize_reflection_mask(self.reflection_mask)
        self._refresh_mask_overlay()
        # Limpiar trazos tras aplicar para dejar el visor limpio
        if hasattr(self.canvas, 'scribble_pixmap') and self.canvas.scribble_pixmap:
            self.canvas.scribble_pixmap.fill(Qt.transparent)
            self.canvas.update()
        self.log_message("✓ Trazos de pincel integrados directamente en la máscara.")

    def expand_ground(self, pixels: int = 2):
        """Expande o contrae la silueta del suelo (o contrae/expande el área de reflejo)."""
        is_refl = self._is_editing_reflection()
        target = self.reflection_mask if is_refl else self.computed_mask
        if target is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Genera o carga primero la máscara activa.")
            return
        k_size = 2 * abs(pixels) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        if pixels > 0:
            updated = cv2.erode(target, kernel)
            self.log_message(f"✓ Contorno no-cielo/orilla expandido +{pixels}px.")
        else:
            updated = cv2.dilate(target, kernel)
            self.log_message(f"✓ Contorno no-cielo/orilla contraído {abs(pixels)}px.")
        if is_refl:
            self.reflection_mask = self._sanitize_reflection_mask(updated)
        else:
            self.computed_mask = updated
            if self.reflection_mask is not None:
                self.reflection_mask = self._sanitize_reflection_mask(self.reflection_mask)
        self._refresh_mask_overlay()

    def clear_mask(self):
        """Elimina los trazos y la máscara activa (horizonte o reflejo)."""
        if self._is_editing_reflection():
            self.reflection_mask = None
            if hasattr(self.canvas, 'clear_scribbles'):
                self.canvas.clear_scribbles()
            self._refresh_mask_overlay()
            self.log_message("Máscara de reflejo en agua eliminada.")
            return

        self.computed_mask = None
        self._mask_lens_signature = None
        if hasattr(self.canvas, 'clear_all_masking'):
            self.canvas.clear_all_masking()
        if hasattr(self.canvas, 'set_refined_mask'):
            self.canvas.set_refined_mask(None)
        elif self.canvas.scribble_pixmap:
            self.canvas.scribble_pixmap.fill(Qt.transparent)
        self.canvas.update()
        self.log_message("Máscara y trazos eliminados por completo.")

    def save_mask(self):
        is_refl = self._is_editing_reflection()
        target = self.reflection_mask if is_refl else self.computed_mask
        if target is None:
            return
        cfg = load_config()
        default_dir = cfg.get("masks_dir", os.getcwd())
        fname = "mascara_reflejo.png" if is_refl else "mascara_cielo.png"
        default_path = os.path.join(default_dir, fname)

        p, _ = QFileDialog.getSaveFileName(self, "Exportar Máscara PNG", default_path, "PNG (*.png)")
        if p:
            cv2.imwrite(p, (target * 65535.0).astype(np.uint16))
            self.log_message(f"Máscara exportada en: {os.path.basename(p)}")

    def load_mask(self):
        if self.canvas.orig_rgb is None:
            return
        is_refl = self._is_editing_reflection()
        cfg = load_config()
        default_dir = cfg.get("masks_dir", os.getcwd())

        p, _ = QFileDialog.getOpenFileName(self, "Cargar Máscara PNG", default_dir, "Imágenes (*.png *.tif *.tiff)")
        if not p:
            return
        raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if raw.ndim == 3:
            raw = raw[..., 0]
        h, w = self.canvas.orig_rgb.shape[:2]
        if raw.shape != (h, w):
            raw = cv2.resize(raw, (w, h))
        max_v = 65535.0 if raw.dtype == np.uint16 else 255.0
        loaded = np.clip(raw.astype(np.float32) / max_v, 0.0, 1.0)
        if is_refl:
            self.reflection_mask = self._sanitize_reflection_mask(loaded)
        else:
            self.computed_mask = loaded
            if self.reflection_mask is not None:
                self.reflection_mask = self._sanitize_reflection_mask(self.reflection_mask)
        self._refresh_mask_overlay()
        self.log_message(f"Máscara cargada desde: {os.path.basename(p)}")

    def save_project(self):
        if self.project_mgr.project_path:
            self._do_save(self.project_mgr.project_path)
        else:
            self.save_project_as()

    def save_project_as(self):
        cfg = load_config()
        default_dir = cfg.get("sessions_dir", os.getcwd())
        default_file = os.path.join(default_dir, "mi_sesion.stackloom")

        p, _ = QFileDialog.getSaveFileName(
            self, "Guardar Sesión de Apilado", default_file,
            "Astro Session (*.stackloom *.mwstack *.json)"
        )
        if not p:
            return
        self._do_save(p)

    def open_project(self):
        cfg = load_config()
        default_dir = cfg.get("sessions_dir", os.getcwd())

        p, _ = QFileDialog.getOpenFileName(
            self, "Cargar Sesión de Apilado", default_dir,
            "Astro Session (*.stackloom *.mwstack *.json)"
        )
        if not p:
            return

        try:
            data, loaded_mask = self.project_mgr.load(p)
            loaded_refl_mask = getattr(self.project_mgr, "loaded_reflection_mask", None)

            self.reflection_mask = None
            if hasattr(self, "chk_enable_reflection"):
                self.chk_enable_reflection.setChecked(False)
            self.clear_mask()
            self.canvas.clear_image()
            self._last_stack_geometry_corrected = False
            self._last_stack_lens_profile_name = ""
            self._pending_ai_lens_sig = None
            if hasattr(self, "lens_widget"):
                self.lens_widget.reset()

            valid_lights = [fpath for fpath in data.get("light_frames", []) if os.path.exists(fpath)]
            valid_darks = [fpath for fpath in data.get("dark_frames", []) if os.path.exists(fpath)]
            valid_flats = [fpath for fpath in data.get("flat_frames", []) if os.path.exists(fpath)]
            valid_bias = [fpath for fpath in data.get("bias_frames", []) if os.path.exists(fpath)]
            valid_ground = [fpath for fpath in data.get("ground_frames", []) if os.path.exists(fpath)]

            cached_meta = data.get("metadata_cache", {})
            if cached_meta:
                self.table_widget_lights.set_metadata_cache(cached_meta)
                self.table_widget_darks.set_metadata_cache(cached_meta)
                self.table_widget_flats.set_metadata_cache(cached_meta)
                self.table_widget_bias.set_metadata_cache(cached_meta)
                self.table_widget_ground.set_metadata_cache(cached_meta)

            self.table_widget_lights.set_files(valid_lights, meta_batch=cached_meta)
            self.table_widget_darks.set_files(valid_darks, meta_batch=cached_meta)
            self.table_widget_flats.set_files(valid_flats, meta_batch=cached_meta)
            self.table_widget_bias.set_files(valid_bias, meta_batch=cached_meta)
            self.table_widget_ground.set_files(valid_ground, meta_batch=cached_meta)

            if "excluded_lights" in data:
                self.excluded_lights = set(data["excluded_lights"])
                self.table_widget_lights.set_excluded_files(self.excluded_lights)
            if "excluded_ground" in data and hasattr(self, "table_widget_ground"):
                self.table_widget_ground.set_excluded_files(set(data["excluded_ground"]))

            raw_cull = data.get("culling_results", {})
            if raw_cull:
                from core.frame_culling import FrameQualityResult
                restored_cull = {}
                for fpath, cd in raw_cull.items():
                    if fpath in valid_lights:
                        restored_cull[fpath] = FrameQualityResult(
                            filepath=cd.get("filepath", fpath),
                            filename=cd.get("filename", os.path.basename(fpath)),
                            fwhm=float(cd.get("fwhm", 0.0)),
                            eccentricity=float(cd.get("eccentricity", 0.0)),
                            star_count=int(cd.get("star_count", 0)),
                            score=float(cd.get("score", 0.0)),
                            status=str(cd.get("status", "ACCEPTABLE")),
                            status_label=str(cd.get("status_label", "")),
                            defect_reason=str(cd.get("defect_reason", "")),
                            is_recommended=bool(cd.get("is_recommended", True)),
                            center_ecc=float(cd.get("center_ecc", 0.0)),
                            corner_ecc=float(cd.get("corner_ecc", 0.0)),
                            optical_diagnosis_msg=str(cd.get("optical_diagnosis_msg", ""))
                        )
                self.culling_results = restored_cull
                self.table_widget_lights.set_quality_results(self.culling_results)

            mode = data.get("mode", "fixed_tripod")
            self.combo_mode.setCurrentIndex(0 if mode == "fixed_tripod" else 1)
            self.combo_ground.setCurrentIndex(data.get("ground_mode_idx", 0))
            if hasattr(self, 'combo_ground_algo'):
                self.combo_ground_algo.setCurrentIndex(data.get("ground_algo_idx", 0))
            
            params = data.get("parameters", {})
            self.spin_kappa.setValue(params.get("kappa", 2.2))
            if hasattr(self, 'chk_linear_fit'):
                self.chk_linear_fit.setChecked(params.get("linear_fit", True))
            if hasattr(self, 'chk_weighted_stack'):
                self.chk_weighted_stack.setChecked(params.get("weighted_stacking", True))
            self.combo_lp_algo.setCurrentIndex(params.get("lp_method_idx", 0))
            self.slider_stack_lp.setValue(params.get("lp_strength", 50))

            saved_ref = data.get("current_ref_path")
            if saved_ref and saved_ref in self.lights_list:
                self.current_ref_path = saved_ref
                self.table_widget_lights.set_reference_file(saved_ref)
                self.load_frame_to_canvas(saved_ref)
            elif self.lights_list:
                self.current_ref_path = self.lights_list[0]
                self.table_widget_lights.set_reference_index(0)
                self.load_frame_to_canvas(self.lights_list[0])

            self._last_stack_geometry_corrected = bool(params.get("geometry_corrected", False))
            self._last_stack_lens_profile_name = str(params.get("lens_profile_name", "") or "")
            if hasattr(self, "lens_widget"):
                self.lens_widget.set_state(params.get("lens_state"))

            self._update_culling_summary_label()

            if loaded_mask is not None:
                self.computed_mask = loaded_mask
            if loaded_refl_mask is not None:
                self.reflection_mask = self._sanitize_reflection_mask(loaded_refl_mask)
            if hasattr(self, "chk_enable_reflection"):
                self.chk_enable_reflection.setChecked(
                    bool(params.get("enable_reflection", loaded_refl_mask is not None))
                )
            if loaded_mask is not None or loaded_refl_mask is not None:
                self._refresh_mask_overlay()
                self.chk_show_mask.setChecked(True)
                self.log_message("[PROYECTO] Máscara(s) restaurada(s).")

            name = os.path.basename(p)
            self.lbl_session.setText(f"Sesión: {name}")
            self.session_title_changed.emit(name)
            self.log_message(
                f"[PROYECTO] Cargada: {len(self.lights_list)} Lights, "
                f"{len(self.darks_list)} Darks, {len(self.flats_list)} Flats, "
                f"{len(self.bias_list)} Bias, {len(self.ground_list)} Suelo."
            )

        except Exception as e:
            self.log_message(f"[ERROR] Al abrir sesión: {e}")
            QMessageBox.critical(self, "Error al abrir sesión", str(e))

    def _do_save(self, filepath: str):
        self.project_mgr.data["light_frames"] = self.lights_list
        self.project_mgr.data["dark_frames"] = self.darks_list
        self.project_mgr.data["flat_frames"] = self.flats_list
        self.project_mgr.data["bias_frames"] = self.bias_list
        self.project_mgr.data["ground_frames"] = self.ground_list
        self.project_mgr.data["excluded_lights"] = list(self.excluded_lights)
        if hasattr(self, "table_widget_ground"):
            self.project_mgr.data["excluded_ground"] = list(self.table_widget_ground.excluded_files)
        self.project_mgr.data["current_ref_path"] = self.current_ref_path

        # Guardar caché de metadatos fotográficos (Hora, Exp, ISO, f/)
        meta_cache = {}
        for tw in [self.table_widget_lights, self.table_widget_darks, self.table_widget_flats, self.table_widget_bias, self.table_widget_ground]:
            meta_cache.update(tw._metadata_cache)
        self.project_mgr.data["metadata_cache"] = meta_cache

        # Guardar resultados del cribado óptico de calidad
        cull_data = {}
        for path, res in self.culling_results.items():
            cull_data[path] = {
                "filepath": getattr(res, "filepath", path),
                "filename": getattr(res, "filename", os.path.basename(path)),
                "fwhm": getattr(res, "fwhm", 0.0),
                "eccentricity": getattr(res, "eccentricity", 0.0),
                "star_count": getattr(res, "star_count", 0),
                "score": getattr(res, "score", 0.0),
                "status": getattr(res, "status", "ACCEPTABLE"),
                "status_label": getattr(res, "status_label", ""),
                "defect_reason": getattr(res, "defect_reason", ""),
                "is_recommended": getattr(res, "is_recommended", True),
                "optical_diagnosis_msg": getattr(res, "optical_diagnosis_msg", ""),
                "center_ecc": getattr(res, "center_ecc", 0.0),
                "corner_ecc": getattr(res, "corner_ecc", 0.0),
            }
        self.project_mgr.data["culling_results"] = cull_data

        self.project_mgr.data["mode"] = "fixed_tripod" if self.combo_mode.currentIndex() == 0 else "star_tracker"
        self.project_mgr.data["ground_mode_idx"] = self.combo_ground.currentIndex()
        self.project_mgr.data["ground_algo_idx"] = self.combo_ground_algo.currentIndex() if hasattr(self, 'combo_ground_algo') else 0
        self.project_mgr.data["parameters"] = {
            "kappa": self.spin_kappa.value(),
            "linear_fit": self.chk_linear_fit.isChecked() if hasattr(self, 'chk_linear_fit') else True,
            "weighted_stacking": self.chk_weighted_stack.isChecked() if hasattr(self, 'chk_weighted_stack') else True,
            "lp_method_idx": self.combo_lp_algo.currentIndex(),
            "lp_strength": self.slider_stack_lp.value(),
            "geometry_corrected": bool(getattr(self, "_last_stack_geometry_corrected", False)),
            "lens_profile_name": str(getattr(self, "_last_stack_lens_profile_name", "") or ""),
            "lens_state": self.lens_widget.get_state() if hasattr(self, "lens_widget") else None,
            "enable_reflection": bool(
                hasattr(self, "chk_enable_reflection") and self.chk_enable_reflection.isChecked()
            ),
        }

        self.project_mgr.save(
            filepath,
            mask_array=self.computed_mask,
            reflection_mask_array=self.reflection_mask,
        )
        name = os.path.basename(filepath)
        self.lbl_session.setText(f"Sesión: {name}")
        self.session_title_changed.emit(name)
        self.log_message(f"[PROYECTO] Sesión guardada en: {name}")
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(100, f"Sesión guardada: {name}")

    def reset_session(self):
        self.table_widget_lights.clear_files()
        self.table_widget_darks.clear_files()
        self.table_widget_flats.clear_files()
        self.table_widget_bias.clear_files()
        self.table_widget_ground.clear_files()
        self.culling_results.clear()
        self._update_culling_summary_label()
        self.current_ref_path = None
        self.last_stacked_output_path = None
        if hasattr(self, "btn_send_to_dev"):
            self.btn_send_to_dev.setEnabled(False)

        self.project_mgr = ProjectManager()
        self.lbl_session.setText("Sesión: Sin guardar")
        self.session_title_changed.emit("")

        self.reflection_mask = None
        if hasattr(self, "chk_enable_reflection"):
            self.chk_enable_reflection.setChecked(False)
        self.clear_mask()
        self.canvas.clear_image()
        self._last_stack_geometry_corrected = False
        self._last_stack_lens_profile_name = ""
        self._pending_ai_lens_sig = None
        if hasattr(self, "lens_widget"):
            self.lens_widget.reset()

        self.combo_mode.setCurrentIndex(0)
        self.combo_ground.setCurrentIndex(0)
        if hasattr(self, 'combo_ground_algo'):
            self.combo_ground_algo.setCurrentIndex(0)
        self.spin_kappa.setValue(2.2)
        if hasattr(self, 'chk_linear_fit'):
            self.chk_linear_fit.setChecked(True)
        if hasattr(self, 'chk_weighted_stack'):
            self.chk_weighted_stack.setChecked(True)
        self.combo_lp_algo.setCurrentIndex(0)
        self.slider_stack_lp.setValue(50)
        self.spin_feather.setValue(7)
        self.spin_iter.setValue(3)
        self.chk_anti_ghosting.setChecked(True)
        self.spin_ag_radius.setValue(12)
        self.combo_ag_sens.setCurrentIndex(0)
        if hasattr(self, 'rb_out_single'):
            self.rb_out_single.setChecked(True)

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        log_hub.log("Apilador", "--- Restablecido para nuevo proceso de apilado ---")
