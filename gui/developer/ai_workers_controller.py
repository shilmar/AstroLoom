# gui/developer/ai_workers_controller.py
from __future__ import annotations
import os
import time
import cv2
import numpy as np
from typing import Optional, Dict, Any, List

from PySide6.QtCore import Qt, QCoreApplication, QTimer
from PySide6.QtWidgets import QMessageBox, QDialog, QProgressDialog, QApplication

from core.log_hub import log_hub
from core.i18n import tr
from core.deconvolution import estimate_psf_from_stars, generate_moffat_psf, generate_gaussian_psf
from core.pcc import detect_stars_photometry, fit_theil_sen_pcc
from core.background_extraction import (
    generate_sky_sample_points,
    extract_background_rbf,
    auto_extract_background_sky
)
from core.light_pollution import estimate_light_pollution_center
from core.stretch import (
    calculate_sky_neutral_wb,
    calculate_sky_mtf_params,
    calculate_smart_ground_lift,
    apply_white_balance,
    auto_statistical_stretch,
    extract_background_polynomial
)
from core.ghs import estimate_ghs_params
from core.ai_horizon import auto_detect_sky_mask
from gui.ai_workers import StarNetWorker, AIDenoiseWorker, ModelDownloadWorker
from gui.developer.async_worker import CallableTaskWorker, run_callable_task_modal


class AIWorkersController:
    """Controlador para orquestación de hilos de inferencia IA, descarga de modelos y calibración pesada."""

    def __init__(self, tab):
        self.tab = tab

    def run_starnet(self):
        if self.tab.image_32bit is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Carga o apila una imagen primero.")
            return

        if self.tab.image_starless is not None:
            ret = QMessageBox.question(
                self.tab,
                "Volver a ejecutar StarNet",
                "Ya existen capas desacopladas de estrellas en la sesión activa.\n\n"
                "¿Deseas volver a ejecutar StarNet y sobrescribir las capas actuales con los nuevos parámetros?\n\n"
                "(Podrás deshacer este cambio en cualquier momento con Ctrl+Z).",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if ret != QMessageBox.Yes:
                return

        from core.starnet_onnx import is_starnet_onnx_available
        if not is_starnet_onnx_available():
            msg = QMessageBox(self.tab)
            msg.setWindowTitle("Modelo de IA StarNet v2 no encontrado")
            msg.setText(
                "El modelo de IA para separación de estrellas (starnet2.onnx, ~131 MB) "
                "no se encuentra instalado en 'models/'.\n\n"
                "¿Deseas descargarlo ahora automáticamente?"
            )
            btn_download = msg.addButton("Descargar IA (~131 MB)", QMessageBox.AcceptRole)
            btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_download)
            msg.exec()

            if msg.clickedButton() == btn_download:
                self._start_starnet_model_download()
            return

        self._set_ai_processing_state(True)
        self.tab.log_message("=== INICIANDO SEPARACIÓN STARNET++ AI ===")
        if hasattr(self.tab, 'sec_masks'):
            self.tab.sec_masks.expand()

        stride = self.tab.spin_stride.value()
        upsample = bool(self.tab.chk_upsample and self.tab.chk_upsample.isChecked())

        progress = QProgressDialog("Inicializando StarNet++ AI...", "Cancelar", 0, 100, self.tab)
        progress.setWindowTitle("Separación de Estrellas — StarNet++ AI")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        self.tab.sn_worker = StarNetWorker(
            self.tab.image_32bit, 
            sky_mask=self.tab.current_mask, 
            stride=stride,
            upsample=upsample,
            parent=self.tab,
        )

        def on_sn_prog(curr, total, msg):
            if total > 0:
                pct = int((curr / total) * 100)
                progress.setValue(pct)
            progress.setLabelText(msg)

        def on_finished(starless, stars):
            progress.close()
            self.on_starnet_success(starless, stars)

        def on_error(err):
            progress.close()
            self.on_starnet_error(err)

        cancel_handled = False

        def on_cancel():
            nonlocal cancel_handled
            if cancel_handled:
                return
            cancel_handled = True
            self.tab.sn_worker.cancel()
            progress.close()
            self._set_ai_processing_state(False)
            self.tab.log_message("[STARNET AI] Separación cancelada por el usuario.")

        sn_w = self.tab.sn_worker

        def _cleanup_sn_worker(_w=sn_w):
            if hasattr(_w, "img_rgb"):
                _w.img_rgb = None
            if hasattr(_w, "sky_mask"):
                _w.sky_mask = None
            if getattr(self.tab, "sn_worker", None) is _w:
                self.tab.sn_worker = None
            _w.deleteLater()

        sn_w.status_changed.connect(self.tab.log_message)
        sn_w.progress_changed.connect(on_sn_prog)
        sn_w.finished_success.connect(on_finished)
        sn_w.error_occurred.connect(on_error)
        sn_w.cancelled.connect(on_cancel)
        sn_w.finished.connect(_cleanup_sn_worker)
        progress.canceled.connect(on_cancel)

        sn_w.start()

    def on_starnet_success(self, starless_img: np.ndarray, stars_img: np.ndarray):
        self._set_ai_processing_state(False)
        if hasattr(self.tab, '_undo_debounce_timer'):
            self.tab._undo_debounce_timer.stop()

        # Snapshot de estado previo para Deshacer (Undo) de la separación StarNet
        undo_item = {
            "type": "starnet_separation",
            "image_starless": self.tab.image_starless.copy() if self.tab.image_starless is not None else None,
            "raw_linear_starless": self.tab.raw_linear_starless.copy() if getattr(self.tab, "raw_linear_starless", None) is not None else None,
            "starless_is_stretched": getattr(self.tab, "starless_is_stretched", False),
            "image_stars": self.tab.image_stars.copy() if self.tab.image_stars is not None else None,
            "mask_layers": [l.to_dict() for l in self.tab.mask_layers_widget.layers] if hasattr(self.tab, 'mask_layers_widget') else [],
        }
        self.tab.undo_stack.append(undo_item)
        self.tab.redo_stack.clear()
        self.tab._trim_history_stacks()
        self.tab._update_undo_redo_buttons()

        # CORREGIDO: Usar self.current_mask en lugar de un inexistente self.sky_mask
        sky_mask = self.tab.current_mask
        if sky_mask is not None and stars_img is not None:
            h, w = stars_img.shape[:2]
            mask = sky_mask
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

            mask_3d = mask[..., np.newaxis] if mask.ndim == 2 else mask

            # Lo que StarNet creyó que eran estrellas en el suelo vuelve al fondo
            starless_img = starless_img + (stars_img * (1.0 - mask_3d))
            # Restringir estrellas estrictamente al cielo
            stars_img = stars_img * mask_3d

        self.tab.image_starless = np.ascontiguousarray(starless_img, dtype=np.float32)
        # Copy-on-Write: no duplicar hasta activar estirado adaptativo (ahorra 275-687 MB)
        self.tab.raw_linear_starless = None
        self.tab.starless_is_stretched = False
        self.tab.image_stars = np.ascontiguousarray(stars_img, dtype=np.float32)
        self.tab._cache_starless_ai = None
        self.tab.starless_ai_denoise_enabled = False
        if hasattr(self.tab, 'slider_denoise') and self.tab.slider_denoise.value() > 0:
            self.tab.slider_denoise.setValue(0)
        else:
            self.tab.denoise_strength = 0.0
        if hasattr(self.tab, 'panel_starnet'):
            self.tab.panel_starnet.set_ai_denoise_active(False)
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_ai_denoise_active(False)

        # Integrar capas de imagen (Fondo, Estrellas y opcionalmente Suelo) en el Gestor de Capas
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.blockSignals(True)
            self.tab.mask_layers_widget.ensure_starnet_layers(has_ground=(self.tab.current_mask is not None))
            self.tab.mask_layers_widget.blockSignals(False)

        self.tab._set_starnet_tools_enabled(True)
        self.tab._generate_preview_proxy()
        self.tab.update_stretch_preview(immediate=True)
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
            self.tab.mask_layers_widget.update_active_layer_histogram()

        # Sincronizar el estado consolidado para evitar pasos espurios de debounce
        if hasattr(self.tab, '_undo_debounce_timer'):
            self.tab._undo_debounce_timer.stop()
        self.tab._last_committed_state = self.tab._capture_state()

        self.tab.log_message("[STARNET] Estrellas separadas y purgadas con máscara de cielo. Capas activadas.")

        # Desplegar automáticamente la sección de capas para acceso inmediato
        if hasattr(self.tab, 'sec_masks'):
            self.tab.sec_masks.expand()
            if hasattr(self.tab, 'left_scroll_area'):
                self.tab.left_scroll_area.ensureWidgetVisible(self.tab.sec_masks)

        # Si había un preset pendiente de aplicar tras la separación de estrellas, aplicarlo ahora
        if getattr(self.tab, '_preset_pending_after_starnet', None) is not None:
            pending = self.tab._preset_pending_after_starnet
            self.tab._preset_pending_after_starnet = None
            preset, scope, intensity_pct = pending
            self.tab.apply_preset(preset, scope=scope, intensity_pct=intensity_pct)

    def on_starnet_error(self, err_msg: str):
        self._set_ai_processing_state(False)
        self.tab.log_message(f"[ERROR STARNET] {err_msg}")
        import gc; gc.collect()
        err_lower = str(err_msg).lower()
        if any(k in err_lower for k in ("out of memory", "outofmemory", "memoryerror", "bad_alloc", "0x8007000e", "unable to allocate", "memoria insuficiente")):
            QMessageBox.critical(
                self.tab,
                "Memoria Insuficiente (StarNet v2)",
                "La tarjeta gráfica (GPU) o la memoria RAM se han quedado sin espacio para procesar la imagen completa con StarNet.\n\n"
                "Sugerencias para resolverlo:\n"
                "• Aumenta el Stride (desplazamiento) en el panel StarNet (ej. 256 o 384 px) para reducir la cantidad de bloques en memoria.\n"
                "• Si la imagen es muy grande, realiza un recorte previo del área que deseas desacoplar.\n"
                "• En Ajustes > Rendimiento, selecciona almacenamiento intermedio en Disco.\n"
                "• Cierra navegadores web u otros programas que consuman memoria de vídeo (VRAM)."
            )
        else:
            QMessageBox.warning(self.tab, "Error en StarNet++", err_msg)

    def _start_starnet_model_download(self):
        """Descarga asistida del modelo ONNX de StarNet v2 con barra modal de progreso."""
        progress = QProgressDialog("Conectando con StarNet...", "Cancelar", 0, 100, self.tab)
        progress.setWindowTitle("Descarga de Modelo IA StarNet v2")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        from core.starnet_onnx import download_starnet_model
        from gui.ai_workers import ModelDownloadWorker
        self.tab.starnet_download_worker = ModelDownloadWorker(download_fn=download_starnet_model, parent=self.tab)

        def on_prog(pct, d_mb, t_mb):
            progress.setValue(pct)
            progress.setLabelText(f"Instalando modelo StarNet v2 (starnet2.onnx)...\n{d_mb:.1f} MB de {t_mb:.1f} MB ({pct}%)")

        def on_finished(path):
            progress.close()
            self.tab.log_message(f"✓ [STARNET AI] Modelo StarNet v2 ONNX instalado en: {os.path.basename(path)}")
            self.run_starnet()

        def on_error(err):
            progress.close()
            self.tab.log_message(f"[ERROR DESCARGA STARNET] {err}")
            QMessageBox.warning(self.tab, "Error en Descarga", f"No se pudo descargar el modelo StarNet v2:\n{err}")

        def on_cancel():
            self.tab.starnet_download_worker.cancel()
            self.tab.log_message("[STARNET AI] Descarga cancelada por el usuario.")

        self.tab.starnet_download_worker.progress_changed.connect(on_prog)
        self.tab.starnet_download_worker.finished_success.connect(on_finished)
        self.tab.starnet_download_worker.error_occurred.connect(on_error)
        self.tab.starnet_download_worker.cancelled.connect(on_cancel)
        progress.canceled.connect(on_cancel)

        self.tab.starnet_download_worker.start()


    # =========================================================================
    # REDUCCIÓN DE RUIDO EN CAPA DE SUELO (CLÁSICO + IA NAFNET)
    # =========================================================================
    def on_gnd_denoise_changed(self, val: int):
        """Actualiza el valor de fuerza de reducción de ruido en suelo."""
        self.tab.gnd_denoise_val = val / 100.0
        if hasattr(self.tab, 'panel_ground_sky') and self.tab.panel_ground_sky is not None:
            if hasattr(self.tab.panel_ground_sky, 'slider_gnd_dn') and self.tab.panel_ground_sky.slider_gnd_dn.value() != val:
                self.tab.panel_ground_sky.slider_gnd_dn.setValue(val)
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_ground_denoise_value(val)
        self.tab.update_stretch_preview()

    def on_run_ground_ai_denoise_requested(self, _checked: bool = False, *, force_recalc: bool = False):
        """Inicia o conmuta la reducción de ruido por IA (NAFNet) en la capa de Suelo."""
        if self.tab.image_32bit is None:
            self.tab.log_message("[IA SUELO] No hay imagen cargada en el revelador.")
            return

        ctrl_held = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        # Si ya existe buffer en caché y no se fuerza recálculo, conmutar A/B
        if self.tab._cache_ground_ai is not None and not force_recalc and not ctrl_held:
            self.tab.gnd_ai_denoise_enabled = not self.tab.gnd_ai_denoise_enabled
            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.set_ground_ai_denoise_active(self.tab.gnd_ai_denoise_enabled)
            mode_lbl = "IA (NAFNet)" if self.tab.gnd_ai_denoise_enabled else "Clásico (Bilateral)"
            self.tab.log_message(f"✓ [DENOISE SUELO] Conmutado a modo: {mode_lbl}.")
            self.tab._invalidate_pipeline_caches()
            self.tab._generate_preview_proxy()
            self.tab.update_stretch_preview()
            return

        from core.ai_denoise import is_nafnet_available
        if not is_nafnet_available():
            msg = QMessageBox(self.tab)
            msg.setWindowTitle("Modelo de IA NAFNet no encontrado")
            msg.setText(
                "El modelo de IA para reducción profunda de ruido (nafnet_denoise.onnx, ~117 MB) "
                "no se encuentra en la carpeta 'models/'.\n\n"
                "¿Deseas descargarlo ahora automáticamente desde Hugging Face?"
            )
            btn_download = msg.addButton("Descargar IA (~117 MB)", QMessageBox.AcceptRole)
            btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_download)
            msg.exec()

            if msg.clickedButton() == btn_download:
                self._start_nafnet_model_download()
            return

        self._run_ground_nafnet_inference()

    def _get_stretched_base_for_ai(self) -> np.ndarray:
        """Retorna la imagen base estirada a resolución completa para alimentar NAFNet en rango sRGB."""
        from core.stretch import manual_stretch, apply_ghs_stretch
        st_params = self.tab.panel_stretch.get_state() if hasattr(self.tab, 'panel_stretch') else {}
        st_mode = st_params.get("stretch_mode", "mtf")
        src = np.clip(self.tab.image_32bit.copy(), 0.0, 1.0).astype(np.float32)
        if st_mode == "ghs":
            return apply_ghs_stretch(
                src,
                sp=st_params.get("ghs_sp_val", 0.02),
                d=st_params.get("ghs_d_val", 5.0),
                b=st_params.get("ghs_b_val", 2.0),
                hp=st_params.get("ghs_hp_val", 0.0),
                lp=st_params.get("ghs_lp_val", 0.0),
                bp=st_params.get("ghs_bp_val", 0.0),
                color_mode="rgb"
            )
        else:
            return manual_stretch(
                src,
                black_point=st_params.get("bp_val", 0.0),
                midtone=st_params.get("mtf_val", 0.15)
            )

    def _run_ground_nafnet_inference(self):
        """Ejecuta inferencia NAFNet sobre la base terrestre."""
        if self.tab.image_32bit is None:
            return

        progress = QProgressDialog("Inicializando NAFNet para Capa de Suelo...", "Cancelar", 0, 100, self.tab)
        progress.setWindowTitle("Reducción de Ruido IA — Suelo")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        from core.memory_coordinator import memory_coordinator
        memory_coordinator.ensure_headroom(int(self.tab.image_32bit.nbytes) * 3)

        from gui.ai_workers import AIDenoiseWorker
        # Procesar la base estirada en rango visible sRGB para evitar deriva matemática en NAFNet
        base_src = self._get_stretched_base_for_ai()

        self.tab.ground_ai_denoise_worker = AIDenoiseWorker(
            base_src,
            tile_size=512,
            overlap=64,
            clean_chroma=True,
            chroma_strength=0.5,
            parent=self.tab
        )

        def on_tile_prog(curr, total):
            pct = int((curr / total) * 100) if total > 0 else 0
            progress.setValue(pct)
            progress.setLabelText(f"Reduciendo ruido en superficie terrestre con NAFNet...\nBloque {curr} de {total} ({pct}%)")

        def on_finished(denoised_rgb):
            progress.close()
            if denoised_rgb is None or not np.isfinite(denoised_rgb).all():
                self.tab.log_message("[ERROR IA SUELO] Resultado NAFNet no finito (NaN/Inf); descartado sin guardar en caché.")
                return
            self.tab._cache_ground_ai = denoised_rgb
            self.tab.gnd_ai_denoise_enabled = True
            self.tab.log_message("✓ [IA SUELO] Reducción de ruido NAFNet en suelo calculada y almacenada en memoria caché.")

            # Activar fuerza recomendada (70%) si estaba en cero
            if getattr(self.tab, 'gnd_denoise_val', 0.0) <= 1e-4:
                self.tab.gnd_denoise_val = 0.70
                if hasattr(self.tab, 'mask_layers_widget'):
                    self.tab.mask_layers_widget.set_ground_denoise_value(70)

            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.set_ground_ai_denoise_active(True)

            self.tab._invalidate_pipeline_caches()
            self.tab._generate_preview_proxy()
            self.tab.update_stretch_preview()

        def on_error(err):
            progress.close()
            self.tab.log_message(f"[ERROR IA SUELO] {err}")
            import gc; gc.collect()
            err_lower = str(err).lower()
            if any(k in err_lower for k in ("out of memory", "outofmemory", "memoryerror", "bad_alloc", "0x8007000e", "unable to allocate", "memoria insuficiente")):
                QMessageBox.critical(
                    self.tab,
                    "Memoria Insuficiente (IA Suelo)",
                    "No hay suficiente memoria RAM o VRAM disponible para procesar el suelo con NAFNet.\n\n"
                    "Sugerencias:\n"
                    "• Asegúrate de cerrar programas pesados en segundo plano.\n"
                    "• Prueba a procesar un recorte o seleccionar una zona más acotada de la imagen."
                )
            else:
                QMessageBox.warning(self.tab, "Error en Inferencia", f"Ocurrió un error en la inferencia NAFNet de suelo:\n{err}")

        def on_cancel():
            self.tab.ground_ai_denoise_worker.cancel()
            self.tab.log_message("[IA SUELO] Inferencia cancelada por el usuario.")

        gnd_w = self.tab.ground_ai_denoise_worker

        def _cleanup_gnd_worker(_w=gnd_w):
            if hasattr(_w, "img_rgb"):
                _w.img_rgb = None
            if hasattr(_w, "sky_mask"):
                _w.sky_mask = None
            if getattr(self.tab, "ground_ai_denoise_worker", None) is _w:
                self.tab.ground_ai_denoise_worker = None
            _w.deleteLater()

        gnd_w.progress_changed.connect(on_tile_prog)
        gnd_w.finished_success.connect(on_finished)
        gnd_w.error_occurred.connect(on_error)
        gnd_w.cancelled.connect(on_cancel)
        gnd_w.finished.connect(_cleanup_gnd_worker)
        progress.canceled.connect(on_cancel)

        gnd_w.start()

    # =========================================================================
    # REDUCCIÓN DE RUIDO CON INTELIGENCIA ARTIFICIAL (NAFNET ONNX)
    # =========================================================================
    def on_run_ai_denoise_requested(self, _checked: bool = False, *, force_recalc: bool = False):
        """Inicia o conmuta la reducción de ruido neuronal profunda NAFNet sobre la capa Starless."""
        if self.tab.image_starless is None:
            self.tab.log_message("[IA DENOISE] No hay capa StarNet generada todavía. Separa las estrellas primero.")
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Desacopla primero las estrellas con StarNet.")
            return

        ctrl_held = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        # Si ya existe un buffer de IA calculado y no se fuerza recálculo, conmutar Clásico/IA
        if self.tab._cache_starless_ai is not None and not force_recalc and not ctrl_held:
            self.tab.starless_ai_denoise_enabled = not self.tab.starless_ai_denoise_enabled
            if hasattr(self.tab, 'panel_starnet'):
                self.tab.panel_starnet.set_ai_denoise_active(self.tab.starless_ai_denoise_enabled)
            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.set_ai_denoise_active(self.tab.starless_ai_denoise_enabled)
            mode_lbl = "IA (NAFNet)" if self.tab.starless_ai_denoise_enabled else "Clásico (Bilateral)"
            self.tab.log_message(f"✓ [DENOISE STARLESS] Conmutado a modo: {mode_lbl}.")
            self.tab._invalidate_pipeline_caches()
            self.tab._generate_preview_proxy()
            self.tab.update_stretch_preview()
            return

        if not getattr(self.tab, "starless_is_stretched", False):
            reply = QMessageBox.question(
                self.tab,
                "Estirado Recomendado para IA",
                "La capa de Fondo (Starless) aún se encuentra en modo lineal sin estirar.\n\n"
                "La red neuronal NAFNet está calibrada para imágenes no lineales (estiradas).\n"
                "Si se aplica directamente en lineal puede recortar información tenue en sombras profundas.\n\n"
                "¿Deseas continuar con la inferencia de todos modos?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return

        from core.ai_denoise import is_nafnet_available
        if not is_nafnet_available():
            msg = QMessageBox(self.tab)
            msg.setWindowTitle("Modelo de IA NAFNet no encontrado")
            msg.setText(
                "El modelo de IA para reducción profunda de ruido (nafnet_denoise.onnx, ~117 MB) "
                "no se encuentra en la carpeta 'models/'.\n\n"
                "¿Deseas descargarlo ahora automáticamente desde el repositorio seguro de Hugging Face?"
            )
            btn_download = msg.addButton("Descargar IA (~117 MB)", QMessageBox.AcceptRole)
            btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_download)
            msg.exec()

            if msg.clickedButton() == btn_download:
                self._start_nafnet_model_download()
            return

        self._run_nafnet_inference()

    def _start_nafnet_model_download(self):
        """Descarga asistida del modelo ONNX de NAFNet con barra modal de progreso."""
        progress = QProgressDialog("Conectando con Hugging Face...", "Cancelar", 0, 100, self.tab)
        progress.setWindowTitle("Descarga de Modelo IA Denoise (NAFNet)")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        from core.ai_denoise import download_nafnet_model
        from gui.ai_workers import ModelDownloadWorker
        self.tab.nafnet_download_worker = ModelDownloadWorker(download_fn=download_nafnet_model, parent=self.tab)

        def on_prog(pct, d_mb, t_mb):
            progress.setValue(pct)
            progress.setLabelText(f"Descargando modelo NAFNet (nafnet_denoise.onnx)...\n{d_mb:.1f} MB de {t_mb:.1f} MB ({pct}%)")

        def on_finished(path):
            progress.close()
            self.tab.log_message(f"✓ [IA DENOISE] Modelo NAFNet descargado e instalado en: {os.path.basename(path)}")
            self._run_nafnet_inference()

        def on_error(err):
            progress.close()
            self.tab.log_message(f"[ERROR DESCARGA IA] {err}")
            QMessageBox.warning(self.tab, "Error en Descarga", f"No se pudo descargar el modelo NAFNet:\n{err}")

        def on_cancel():
            self.tab.nafnet_download_worker.cancel()
            self.tab.log_message("[IA DENOISE] Descarga cancelada por el usuario.")

        self.tab.nafnet_download_worker.progress_changed.connect(on_prog)
        self.tab.nafnet_download_worker.finished_success.connect(on_finished)
        self.tab.nafnet_download_worker.error_occurred.connect(on_error)
        self.tab.nafnet_download_worker.cancelled.connect(on_cancel)
        progress.canceled.connect(on_cancel)

        self.tab.nafnet_download_worker.start()

    def _run_nafnet_inference(self):
        """Ejecuta el worker de inferencia NAFNet con tiling 512x512 y ponderación Hann 2D."""
        if self.tab.image_starless is None:
            return

        progress = QProgressDialog("Inicializando red neuronal NAFNet...", "Cancelar", 0, 100, self.tab)
        progress.setWindowTitle("Reducción de Ruido IA (NAFNet)")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        from core.memory_coordinator import memory_coordinator
        memory_coordinator.ensure_headroom(int(self.tab.image_starless.nbytes) * 3)

        from gui.ai_workers import AIDenoiseWorker
        c_strength = float(getattr(self.tab, 'denoise_color_strength', 0.5))
        chk_overlap = getattr(getattr(self.tab, 'mask_layers_widget', None), 'chk_sl_ai_high_overlap', None)
        high_overlap = bool(chk_overlap is not None and chk_overlap.isChecked())
        overlap_px = 128 if high_overlap else 64

        self.tab.ai_denoise_worker = AIDenoiseWorker(
            self.tab.image_starless.copy(),
            tile_size=512,
            overlap=overlap_px,
            clean_chroma=True,
            chroma_strength=c_strength,
            sky_mask=self.tab.current_mask,
            ground_floor_strength=0.0,
            parent=self.tab
        )

        def on_tile_prog(curr, total):
            pct = int((curr / total) * 100) if total > 0 else 0
            progress.setValue(pct)
            progress.setLabelText(f"Procesando reducción de ruido con NAFNet...\nBloque {curr} de {total} ({pct}%)")

        def on_finished(denoised_rgb):
            progress.close()
            if denoised_rgb is None or not np.isfinite(denoised_rgb).all():
                self.tab.log_message("[ERROR IA DENOISE] Resultado NAFNet no finito (NaN/Inf); descartado sin guardar en caché.")
                return
            self.tab._cache_starless_ai = denoised_rgb
            self.tab.starless_ai_denoise_enabled = True
            self.tab.log_message("✓ [IA DENOISE] Reducción de ruido NAFNet completada y almacenada en memoria caché.")

            # Ajustar fuerza sugerida (70%) si el control estaba en cero
            if hasattr(self.tab, 'slider_denoise') and self.tab.slider_denoise.value() == 0:
                self.tab.slider_denoise.setValue(70)
            if hasattr(self.tab, 'mask_layers_widget'):
                if getattr(self.tab.mask_layers_widget, 'slider_sl_denoise', None) and self.tab.mask_layers_widget.slider_sl_denoise.value() == 0:
                    self.tab.mask_layers_widget.set_starless_denoise_value(70)

            # Notificar al botón para reflejar estado activo
            if hasattr(self.tab, 'panel_starnet'):
                self.tab.panel_starnet.set_ai_denoise_active(True)
            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.set_ai_denoise_active(True)

            self.tab._invalidate_pipeline_caches()
            self.tab._generate_preview_proxy()
            self.tab.update_stretch_preview()

        def on_error(err):
            progress.close()
            self.tab.log_message(f"[ERROR IA DENOISE] {err}")
            import gc; gc.collect()
            err_lower = str(err).lower()
            if any(k in err_lower for k in ("out of memory", "outofmemory", "memoryerror", "bad_alloc", "0x8007000e", "unable to allocate", "memoria insuficiente")):
                QMessageBox.critical(
                    self.tab,
                    "Memoria Insuficiente (NAFNet Denoise)",
                    "No hay suficiente memoria RAM o VRAM disponible para completar la reducción de ruido con NAFNet.\n\n"
                    "Sugerencias:\n"
                    "• Asegúrate de cerrar programas pesados en segundo plano.\n"
                    "• Si la imagen supera los 40–50 Mpx, considera realizar un recorte del área de interés antes de aplicar IA.\n"
                    "• En Ajustes > Rendimiento, activa almacenamiento temporal en Disco."
                )
            else:
                QMessageBox.warning(self.tab, "Error en Inferencia", f"Ocurrió un error en la inferencia NAFNet:\n{err}")

        def on_cancel():
            self.tab.ai_denoise_worker.cancel()
            self.tab.log_message("[IA DENOISE] Inferencia cancelada por el usuario.")

        ai_w = self.tab.ai_denoise_worker

        def _cleanup_ai_worker(_w=ai_w):
            if hasattr(_w, "img_rgb"):
                _w.img_rgb = None
            if hasattr(_w, "sky_mask"):
                _w.sky_mask = None
            if getattr(self.tab, "ai_denoise_worker", None) is _w:
                self.tab.ai_denoise_worker = None
            _w.deleteLater()

        ai_w.progress_changed.connect(on_tile_prog)
        ai_w.finished_success.connect(on_finished)
        ai_w.error_occurred.connect(on_error)
        ai_w.cancelled.connect(on_cancel)
        ai_w.finished.connect(_cleanup_ai_worker)
        progress.canceled.connect(on_cancel)

        ai_w.start()

    def on_auto_stretch_starless_requested(self):
        """Ejecuta el estirado no lineal adaptativo sobre la capa starless (Estirado Adaptativo RGB)."""
        if self.tab.image_starless is None:
            self.tab.log_message("[AUTO-STRETCH] No hay capa StarNet generada todavía. Separa las estrellas primero.")
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Desacopla primero las estrellas con StarNet.")
            return

        has_ai_denoise = (getattr(self.tab, '_cache_starless_ai', None) is not None) or getattr(self.tab, 'starless_ai_denoise_enabled', False)
        if has_ai_denoise:
            reply = QMessageBox.question(
                self.tab,
                "Re-estirado y Reducción de Ruido IA",
                "Se ha detectado una reducción de ruido con IA (NAFNet) activa o calculada sobre el estirado actual.\n\n"
                "Al re-estirar la capa Starless, la base tonal cambia y la inferencia de IA previa "
                "debe descartarse para evitar artefactos graves de luminancia y color.\n\n"
                "• El modo IA se desactivará.\n"
                "• El control de reducción de ruido se restablecerá a 0%.\n"
                "• Podrás volver a calcular la IA ('✨ IA') cuando finalices el nuevo estirado.\n\n"
                "¿Deseas continuar y re-estirar?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return

        # Leer parámetros configurados desde el gestor de capas
        params = self.tab.mask_layers_widget.get_autostretch_params() if hasattr(self.tab, 'mask_layers_widget') else {}
        target_bg = params.get("target_bg", 0.15)
        shadow_clip_sigma = params.get("shadow_clip_sigma", 2.0)
        saturation_boost = params.get("saturation_boost", 2.5)
        unlinked = params.get("unlinked", True)
        feather_radius = params.get("feather_radius", 2)

        # Snapshot de estado previo para Deshacer
        undo_item = {
            "type": "starless",
            "_hist_label": f"Estirado Starless (Bg {target_bg*100:.0f}%, {shadow_clip_sigma:.1f}σ)",
            "image_starless": self.tab.image_starless.copy(),
            "starless_is_stretched": getattr(self.tab, "starless_is_stretched", False),
            "_cache_starless_ai": self.tab._cache_starless_ai.copy() if getattr(self.tab, "_cache_starless_ai", None) is not None else None,
            "starless_ai_denoise_enabled": getattr(self.tab, "starless_ai_denoise_enabled", False),
            "denoise_strength": getattr(self.tab, "denoise_strength", 0.0),
            "denoise_slider_val": self.tab.slider_denoise.value() if hasattr(self.tab, 'slider_denoise') else 0,
        }
        self.tab.undo_stack.append(undo_item)
        self.tab.redo_stack.clear()
        self.tab._trim_history_stacks()
        self.tab._update_undo_redo_buttons()

        # Usar la base lineal virgen para garantizar idempotencia estadística (CoW si aún no se estiró)
        prev_raw = getattr(self.tab, "raw_linear_starless", None)
        src = prev_raw if prev_raw is not None else self.tab.image_starless

        from core.stretch import auto_stretch_adaptive_starless
        mode_str = "RGB independiente" if unlinked else "vinculado"
        self.tab.log_message(
            f"[AUTO-STRETCH] Calculando estadísticas MTF ({mode_str}, Bg={target_bg*100:.0f}%, {shadow_clip_sigma:.1f}σ) "
            f"en capa Starless..."
        )
        stretched_starless = auto_stretch_adaptive_starless(
            src,
            sky_mask=self.tab.current_mask,
            target_bg=target_bg,
            shadow_clip_sigma=shadow_clip_sigma,
            saturation_boost=saturation_boost,
            unlinked=unlinked,
            feather_radius=feather_radius
        )
        if prev_raw is None:
            self.tab.raw_linear_starless = self.tab.image_starless
        self.tab.image_starless = stretched_starless
        self.tab.starless_is_stretched = True
        self.tab._cache_starless_ai = None
        self.tab.starless_ai_denoise_enabled = False
        if hasattr(self.tab, 'slider_denoise'):
            self.tab.slider_denoise.setValue(0)
        else:
            self.tab.denoise_strength = 0.0
        if hasattr(self.tab, 'panel_starnet'):
            self.tab.panel_starnet.set_ai_denoise_active(False)
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_ai_denoise_active(False)

        self.tab._invalidate_pipeline_caches()
        self.tab._generate_preview_proxy()
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
            self.tab.mask_layers_widget.update_active_layer_histogram()
        self.tab.update_stretch_preview(immediate=True)
        if hasattr(self.tab, '_undo_debounce_timer'):
            self.tab._undo_debounce_timer.stop()
        if hasattr(self.tab, '_capture_state'):
            self.tab._last_committed_state = self.tab._capture_state()
        if has_ai_denoise:
            self.tab.log_message("[AUTO-STRETCH] ℹ️ Base re-estirada: Reducción de ruido IA desactivada y control restablecido a 0%.")
        self.tab.log_message(
            f"[AUTO-STRETCH] ✨ Estirado Adaptativo RGB aplicado sobre Starless "
            f"(Bg={target_bg*100:.0f}%, {shadow_clip_sigma:.1f}σ, sat {saturation_boost:.1f}x, {mode_str})."
        )
        
    def _get_current_deconv_psf(self) -> np.ndarray:
        """Devuelve el kernel PSF actual, utilizándolo desde la caché si los parámetros no han cambiado."""
        key = (
            self.tab.deconv_model,
            round(self.tab.deconv_fwhm, 2),
            round(self.tab.deconv_beta, 2),
            round(self.tab.deconv_aspect_ratio, 2),
            round(self.tab.deconv_angle_deg, 1)
        )
        if self.tab._cached_psf is not None and self.tab._cached_psf_key == key:
            return self.tab._cached_psf

        if self.tab.deconv_model == "gaussian":
            psf = generate_gaussian_psf(
                fwhm=self.tab.deconv_fwhm,
                aspect_ratio=self.tab.deconv_aspect_ratio,
                angle_deg=self.tab.deconv_angle_deg
            )
        else:
            psf = generate_moffat_psf(
                fwhm=self.tab.deconv_fwhm,
                beta=self.tab.deconv_beta,
                aspect_ratio=self.tab.deconv_aspect_ratio,
                angle_deg=self.tab.deconv_angle_deg
            )

        self.tab._cached_psf = psf
        self.tab._cached_psf_key = key
        return psf

    def on_auto_detect_psf_clicked(self):
        """Analiza estrellas en la imagen para estimar automáticamente FWHM y relación de aspecto."""
        img_target = None
        if self.tab.image_32bit is not None:
            img_target = self.tab.image_32bit
        elif self.tab.preview_proxy is not None:
            img_target = self.tab.preview_proxy

        if img_target is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Carga primero una imagen para estimar la PSF.")
            return

        if getattr(self.tab, "_psf_worker", None) is not None and self.tab._psf_worker.isRunning():
            return

        sky_mask_2d = self.tab.current_mask if self.tab.current_mask is not None else None
        self.tab.lbl_psf_status.setText("Analizando estrellas aisladas...")
        if hasattr(self.tab, "btn_auto_psf"):
            self.tab.btn_auto_psf.setEnabled(False)

        img_ref = img_target
        worker = CallableTaskWorker(
            lambda: estimate_psf_from_stars(img_ref, sky_mask=sky_mask_2d, max_stars=60),
            parent=self.tab,
        )
        self.tab._psf_worker = worker

        def _on_done(result):
            self.tab._psf_worker = None
            if hasattr(self.tab, "btn_auto_psf"):
                self.tab.btn_auto_psf.setEnabled(True)
            _, stats = result
            est_fwhm = stats.get("fwhm", 3.0)
            est_aspect = stats.get("aspect_ratio", 1.0)
            stars_sampled = stats.get("stars_sampled", 0)
            is_fallback = stats.get("fallback", False)

            self.tab.deconv_fwhm = float(est_fwhm)
            self.tab.deconv_aspect_ratio = float(est_aspect)
            self.tab._cached_psf = None
            self.tab._cached_psf_key = ()

            if hasattr(self.tab, 'slider_deconv_fwhm'):
                self.tab.slider_deconv_fwhm.blockSignals(True)
                self.tab.slider_deconv_fwhm.setValue(int(np.clip(est_fwhm * 10.0, 10, 80)))
                self.tab.slider_deconv_fwhm.blockSignals(False)
                self.tab.lbl_deconv_fwhm.setText(f"{est_fwhm:.1f} px")

            if hasattr(self.tab, 'slider_deconv_aspect'):
                self.tab.slider_deconv_aspect.blockSignals(True)
                self.tab.slider_deconv_aspect.setValue(int(np.clip(est_aspect * 100.0, 100, 250)))
                self.tab.slider_deconv_aspect.blockSignals(False)
                self.tab.lbl_deconv_aspect.setText(f"{est_aspect:.2f}x")

            status_txt = f"PSF: Moffat 2D ({stars_sampled} estrellas | FWHM: {est_fwhm:.2f} px | Aspecto: {est_aspect:.2f}x)"
            if is_fallback:
                status_txt += " [Ajuste estándar]"
            self.tab.lbl_psf_status.setText(status_txt)

            self.tab.log_message(
                f"[DECONV] PSF estimada automáticamente: {stars_sampled} estrellas analizadas -> "
                f"FWHM = {est_fwhm:.2f} px, Aspecto = {est_aspect:.2f}x"
            )

            if self.tab.deconv_iterations > 0:
                self.tab.update_stretch_preview(immediate=True, synchronous=False)

            self.tab._commit_action()

        def _on_err(err_msg: str):
            self.tab._psf_worker = None
            if hasattr(self.tab, "btn_auto_psf"):
                self.tab.btn_auto_psf.setEnabled(True)
            self.tab.log_message(f"[ERROR] Error al estimar PSF: {err_msg}")
            self.tab.lbl_psf_status.setText("Error al estimar PSF")

        worker.finished_success.connect(_on_done)
        worker.error_occurred.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()


    def _on_deconv_parameter_changed(self):
        """Sincroniza el estado del panel modular de Deconvolución con el revelador."""
        prev_iters = int(getattr(self.tab, "deconv_iterations", 0))
        if hasattr(self.tab, 'panel_deconv'):
            self.tab.deconv_iterations = self.tab.panel_deconv.deconv_iterations
            self.tab.deconv_fwhm = self.tab.panel_deconv.deconv_fwhm
            self.tab.deconv_deringing = self.tab.panel_deconv.deconv_deringing
            self.tab.deconv_damping = self.tab.panel_deconv.deconv_damping
            self.tab.deconv_aspect_ratio = self.tab.panel_deconv.deconv_aspect_ratio
            self.tab.deconv_angle_deg = self.tab.panel_deconv.deconv_angle_deg
            self.tab.deconv_model = self.tab.panel_deconv.deconv_model
            self.tab.deconv_scope = self.tab.panel_deconv.deconv_scope
            self.tab.deconv_luma_only = self.tab.panel_deconv.deconv_luma_only
            self.tab._cached_psf = None
            self.tab._cached_psf_key = ()
        if self.tab.deconv_iterations > 0 or prev_iters > 0:
            self.tab.update_stretch_preview()

    def _on_color_wb_parameter_changed(self):
        """Sincroniza el estado del panel modular de Color/WB con el revelador y actualiza la vista."""
        if hasattr(self.tab, 'panel_color_wb'):
            self.tab.temp_val = self.tab.panel_color_wb.temp_val
            self.tab.tint_val = self.tab.panel_color_wb.tint_val
            self.tab.sat_sky_val = self.tab.panel_color_wb.sat_sky_val
            self.tab.sat_gnd_val = self.tab.panel_color_wb.sat_gnd_val
            self.tab.vibrance_val = self.tab.panel_color_wb.vibrance_val
            self.tab.pcc_kr = getattr(self.tab.panel_color_wb, 'pcc_kr', 1.0)
            self.tab.pcc_kb = getattr(self.tab.panel_color_wb, 'pcc_kb', 1.0)
            self.tab.dualband_mode = getattr(self.tab.panel_color_wb, 'dualband_mode', 'none')
            self.tab.dualband_oiii_boost = getattr(self.tab.panel_color_wb, 'dualband_oiii_boost', 100)
            self.tab.unclip_stars_val = getattr(self.tab.panel_color_wb, 'unclip_stars_val', 0)
            self.tab.unpurple_val = getattr(self.tab.panel_color_wb, 'unpurple_val', 0)
            self.tab.scnr_green_val = getattr(self.tab.panel_color_wb, 'scnr_green_val', 0)
        self.tab.update_stretch_preview()

    def apply_pcc_calibration(self):
        """Calcula y aplica la Calibración Fotométrica del Color (PCC) contra Gaia BP-RP o locus estelar."""
        target = self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit
        if target is None or getattr(self.tab, "_pcc_worker", None) is not None:
            return

        from core.pcc import calibrate_pcc

        img_ref = self.tab.image_32bit
        # Evita colisionar con claves de caché de resolución nativa si corremos sobre proxy reescalado
        fp_ref = (
            (getattr(self.tab, "active_filepath", None) or getattr(self.tab, "current_filepath", None))
            if target is self.tab.image_32bit
            else None
        )
        mask_ref = self.tab.current_mask
        panel = getattr(self.tab, "panel_color_wb", None)
        if panel is not None and hasattr(panel, "btn_pcc"):
            panel.btn_pcc.setEnabled(False)
        if panel is not None and hasattr(panel, "lbl_pcc_status"):
            panel.lbl_pcc_status.setText("PCC: Resolviendo campo estelar...")

        worker = CallableTaskWorker(
            lambda: calibrate_pcc(target, sky_mask=mask_ref, filepath=fp_ref),
            parent=self.tab,
        )
        self.tab._pcc_worker = worker

        def _restore_btn():
            self.tab._pcc_worker = None
            if panel is not None and hasattr(panel, "btn_pcc"):
                panel.btn_pcc.setEnabled(True)

        def _on_done(result: dict):
            _restore_btn()
            if self.tab.image_32bit is not img_ref:
                return

            mode = result.get("mode", "insufficient")
            n_stars = int(result.get("num_stars", 0))
            reason = result.get("reason", "")
            if mode == "insufficient":
                if panel is not None and hasattr(panel, "lbl_pcc_status"):
                    panel.lbl_pcc_status.setText("PCC: Estrellas insuficientes (< 10)")
                self.tab.log_message("PCC: Estrellas insuficientes no saturadas para calibración fotométrica (< 10).")
                return

            kr = float(result["kr"])
            kb = float(result["kb"])
            label = "Gaia" if mode == "gaia" else "Locus"
            if panel is not None:
                panel.set_pcc_gains(kr, kb, source_label=label)
                panel.action_committed.emit()
            self._on_color_wb_parameter_changed()
            self.tab.update_stretch_preview(immediate=True)
            if mode == "gaia":
                self.tab.log_message(
                    f"PCC (Gaia BP-RP) completado con {n_stars} estrellas. Ganancias: R={kr:.3f}, G=1.000, B={kb:.3f}"
                )
            else:
                self.tab.log_message(
                    f"PCC (fallback locus mediano: {reason}) con {n_stars} estrellas. "
                    f"Ganancias: R={kr:.3f}, G=1.000, B={kb:.3f}"
                )
            if hasattr(self.tab, "show_toast"):
                self.tab.show_toast(f"Calibración PCC aplicada ({label}, {n_stars} estrellas)", slot="pcc", level="success")

        def _on_err(err_msg: str):
            _restore_btn()
            if panel is not None and hasattr(panel, "lbl_pcc_status"):
                panel.lbl_pcc_status.setText("PCC: Error en calibración")
            self.tab.log_message(f"[ERROR] PCC: {err_msg}")
            if hasattr(self.tab, "show_toast"):
                self.tab.show_toast(f"PCC: {err_msg}", slot="pcc", level="warning")

        worker.finished_success.connect(_on_done)
        worker.error_occurred.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def start_astro_reveal(self) -> None:
        """
        Ejecuta el arranque inteligente '1-Click Start Astro-Reveal' en CallableTaskWorker:
        1. Detección automática de máscara de horizonte por IA (U²-Net + Guided Filter).
        2. Neutralización del fondo celestial (Balance de blancos sobre cielo libre de nebulosas).
        3. Auto-estirado asimétrico del cielo (MTF / GHS).
        4. Evaluación fotométrica del suelo y compensación controlada (Smart Ground Lift).
        """
        if self.tab.image_32bit is None:
            self.tab.log_message("[ASTRO-REVEAL] No hay imagen cargada para realizar el arranque.")
            return
        if getattr(self.tab, "_is_running_astro_reveal", False):
            return

        self.tab._is_running_astro_reveal = True
        if hasattr(self.tab, "btn_start_reveal") and self.tab.btn_start_reveal is not None:
            self.tab.btn_start_reveal.setEnabled(False)
        self.tab.setCursor(Qt.WaitCursor)
        self.tab.log_message("[ASTRO-REVEAL] ✨ Iniciando '1-Click Start Astro-Reveal'...")
        if hasattr(self.tab, "set_canvas_progress"):
            self.tab.set_canvas_progress(5, "Iniciando Astro-Reveal...")

        img_full = self.tab.image_32bit
        proxy_img = self.tab.preview_proxy
        existing_mask = self.tab.current_mask

        try:
            def _reveal_job(worker, emit_prog):
                mask_new = None
                mask_method = None
                mask_warn = None
                sky_mask = existing_mask

                # 1. Máscara de Horizonte (Cielo / Suelo)
                if sky_mask is None:
                    emit_prog(15, "[ASTRO-REVEAL] Paso 1/4: Segmentando horizonte con IA...")
                    try:
                        mask_new, mask_method = auto_detect_sky_mask(img_full, force_algorithmic=False)
                        sky_mask = mask_new
                    except Exception as e_mask:
                        mask_warn = str(e_mask)
                else:
                    emit_prog(25, "[ASTRO-REVEAL] Paso 1/4: Utilizando máscara de horizonte existente.")

                if worker.is_cancelled():
                    raise InterruptedError("Astro-Reveal cancelado.")

                target_img = proxy_img if proxy_img is not None else img_full

                # 2. Neutralización del Fondo Celestial
                emit_prog(45, "[ASTRO-REVEAL] Paso 2/4: Neutralizando fondo celestial...")
                temp_calc, tint_calc = calculate_sky_neutral_wb(target_img, sky_mask)
                if worker.is_cancelled():
                    raise InterruptedError("Astro-Reveal cancelado.")

                # Muestra con balance aplicado para cálculo exacto de estirado y suelo
                balanced_sample = apply_white_balance(target_img, temp_calc, tint_calc)

                # 3. Auto-Estirado Óptimo del Cielo (Calibración Dual MTF + GHS)
                emit_prog(70, "[ASTRO-REVEAL] Paso 3/4: Calculando auto-estirado óptimo de cielo...")
                bp_mtf, m_mtf = calculate_sky_mtf_params(balanced_sample, sky_mask, target_background=0.20)
                ghs_params = estimate_ghs_params(balanced_sample, target_background=0.18, sky_mask=sky_mask)
                if worker.is_cancelled():
                    raise InterruptedError("Astro-Reveal cancelado.")

                # 4. Evaluación y Smart Lift del Suelo
                emit_prog(90, "[ASTRO-REVEAL] Paso 4/4: Evaluando condiciones fotométricas del suelo...")
                gnd_ev, gnd_sh, gnd_dn, diag_str = calculate_smart_ground_lift(balanced_sample, sky_mask)
                if worker.is_cancelled():
                    raise InterruptedError("Astro-Reveal cancelado.")

                return {
                    "mask_new": mask_new,
                    "mask_method": mask_method,
                    "mask_warn": mask_warn,
                    "temp_calc": temp_calc,
                    "tint_calc": tint_calc,
                    "bp_mtf": bp_mtf,
                    "m_mtf": m_mtf,
                    "ghs_params": ghs_params,
                    "gnd_ev": gnd_ev,
                    "gnd_sh": gnd_sh,
                    "gnd_dn": gnd_dn,
                    "diag_str": diag_str,
                }

            def _on_prog(pct: int, msg: str):
                if hasattr(self.tab, "set_canvas_progress"):
                    self.tab.set_canvas_progress(pct, msg)
                self.tab.log_message(msg)

            res = run_callable_task_modal(
                self.tab,
                _reveal_job,
                pass_progress=True,
                pass_worker=True,
                on_progress=_on_prog,
                worker_holder=(self.tab, "_astro_reveal_worker"),
            )

            if res["mask_new"] is not None:
                self.tab._apply_loaded_mask(res["mask_new"], source_desc=f"1-Click Reveal ({res['mask_method']})")
            elif res["mask_warn"] is not None:
                self.tab.log_message(f"[ASTRO-REVEAL] Aviso al detectar horizonte: {res['mask_warn']}")

            temp_calc = res["temp_calc"]
            tint_calc = res["tint_calc"]
            temp_int = int(round(temp_calc * 1000.0))
            tint_int = int(round(tint_calc * 1000.0))
            if hasattr(self.tab, 'slider_temp'):
                self.tab.slider_temp.setValue(temp_int)
            if hasattr(self.tab, 'slider_tint'):
                self.tab.slider_tint.setValue(tint_int)
            self.tab.temp_val = temp_calc
            self.tab.tint_val = tint_calc
            self.tab.log_message(f"[ASTRO-REVEAL] ✓ Fondo neutralizado: Temp={temp_calc:+.3f}, Tinte={tint_calc:+.3f}")

            bp_mtf = res["bp_mtf"]
            m_mtf = res["m_mtf"]
            ghs_params = res["ghs_params"]
            self.sync_controls(bp_mtf, m_mtf)
            if hasattr(self.tab, 'panel_stretch') and self.tab.panel_stretch is not None:
                self.tab.panel_stretch.set_state({
                    "ghs_sp_val": ghs_params["sp"],
                    "ghs_d_val": ghs_params["d"],
                    "ghs_b_val": ghs_params["b"],
                    "ghs_hp_val": ghs_params["hp"],
                    "ghs_lp_val": ghs_params["lp"],
                    "ghs_bp_val": ghs_params["bp"],
                })

            current_mode = getattr(self.tab, 'stretch_mode', 'mtf')
            if current_mode == 'ghs':
                self.tab.log_message(f"[ASTRO-REVEAL] ✓ Estirado GHS aplicado: SP={ghs_params['sp']:.5f}, D={ghs_params['d']:.2f}, BP={ghs_params['bp']:.5f} (HP={ghs_params['hp']:.2f})")
            else:
                self.tab.log_message(f"[ASTRO-REVEAL] ✓ Estirado MTF aplicado: BP={bp_mtf:.5f}, MTF m={m_mtf:.5f} (Target=0.20)")

            gnd_ev, gnd_sh, gnd_dn, diag_str = res["gnd_ev"], res["gnd_sh"], res["gnd_dn"], res["diag_str"]
            if hasattr(self.tab, 'slider_gnd_ev'):
                self.tab.slider_gnd_ev.setValue(int(round(gnd_ev * 100.0)))
            if hasattr(self.tab, 'slider_gnd_sh'):
                self.tab.slider_gnd_sh.setValue(int(round(gnd_sh)))
            if hasattr(self.tab, 'panel_ground_sky') and hasattr(self.tab.panel_ground_sky, 'slider_gnd_dn') and self.tab.panel_ground_sky.slider_gnd_dn is not None:
                self.tab.panel_ground_sky.slider_gnd_dn.setValue(int(round(gnd_dn)))
            self.tab.log_message(f"[ASTRO-REVEAL] ✓ {diag_str}")

            if hasattr(self.tab, "set_canvas_progress"):
                self.tab.set_canvas_progress(100, "Astro-Reveal completado")
            self.tab.update_stretch_preview(immediate=True)
            self.tab._commit_action()
            self.tab.log_message("✓ [ASTRO-REVEAL] 1-Click Start Astro-Reveal completado con éxito.")
        except InterruptedError:
            self.tab.log_message("[ASTRO-REVEAL] Operación cancelada.")
        except Exception as e:
            self.tab.log_message(f"[ERROR ASTRO-REVEAL] {e}")
            QMessageBox.warning(self.tab, "Astro-Reveal", f"No se pudo completar el auto-revelado:\n{e}")
        finally:
            self.tab._is_running_astro_reveal = False
            self.tab._astro_reveal_worker = None
            if hasattr(self.tab, "btn_start_reveal") and self.tab.btn_start_reveal is not None:
                self.tab.btn_start_reveal.setEnabled(True)
            if hasattr(self.tab, "hide_canvas_progress"):
                self.tab.hide_canvas_progress()
            self.tab.unsetCursor()

    def apply_auto_mtf(self):
        target = self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit
        if target is None:
            return

        sky_m = self.tab.current_mask if self.tab.current_mask is not None else getattr(self.tab.canvas, 'last_mask_array', None)
        hp = getattr(self.tab.panel_stretch, 'mtf_hp_val', 0.50)
        from core.stretch import auto_statistical_stretch
        _, bp_suggested, m_suggested = auto_statistical_stretch(
            target,
            sky_mask=sky_m,
            target_background=0.20,
            highlight_protection=hp
        )
        self.sync_controls(bp_suggested, m_suggested)
        self.tab.update_stretch_preview(immediate=True)
        self.tab.log_message(f"Auto-MTF Estadístico aplicado (Punto Negro: {bp_suggested:.5f}, MTF m: {m_suggested:.5f}, Prot. Estrellas: {int(hp*100)}%).")

    def sync_controls(self, bp: float, m: float):
        if hasattr(self.tab, 'panel_stretch') and self.tab.panel_stretch is not None:
            self.tab.panel_stretch.sync_controls(bp, m)

    def apply_auto_ghs(self):
        """Calcula y aplica parámetros óptimos de GHS delegando en el panel de estirado."""
        target = self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit
        if target is None:
            return

        params = estimate_ghs_params(target, target_background=0.18)

        if hasattr(self.tab, 'panel_stretch') and self.tab.panel_stretch is not None:
            self.tab.panel_stretch.set_state({
                "ghs_sp_val": params["sp"],
                "ghs_d_val": params["d"],
                "ghs_b_val": params["b"],
                "ghs_hp_val": params["hp"],
                "ghs_lp_val": params["lp"],
                "ghs_bp_val": params["bp"],
            })

        self.tab.log_message(
            f"[GHS] Auto-GHS aplicado: SP={params['sp']:.5f}, D={params['d']:.2f}, b={params['b']:.2f}, "
            f"BP={params['bp']:.5f}, HP={params['hp']:.2f}"
        )
        self.tab.update_stretch_preview()
        self.tab._commit_action()

    def _on_toggle_bg_sample_tool(self, active: bool):
        if active and self.tab.image_32bit is None:
            self.tab.panel_lp.set_sample_tool_active(False)
            self.tab.log_message("[AVISO] Carga una toma antes de activar la herramienta de muestreo de fondo.")
            return
        self.tab.canvas.set_bg_sample_mode(active)
        if active:
            self.tab.log_message("[FONDO] Herramienta de Muestreo (DBE) activa: Clic izquierdo = Añadir/Arrastrar muestra. Clic derecho = Eliminar muestra.")
            if not self.tab.canvas.get_bg_samples():
                self.auto_generate_bg_samples()

    def auto_generate_bg_samples(self):
        if self.tab.image_32bit is None:
            self.tab.log_message("[AVISO] Carga una toma antes de generar puntos de muestreo.")
            return
        h, w = self.tab.image_32bit.shape[:2]
        box_size = getattr(self.tab.panel_lp, 'rbf_box_size', 25)
        sample_img = self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit
        pts = generate_sky_sample_points(h, w, sky_mask=self.tab.current_mask, img_rgb=sample_img, box_size=box_size)
        self.tab.canvas.set_bg_samples(pts)
        self.tab.panel_lp.set_points_count(len(pts))
        self.tab.log_message(f"[FONDO] Generados automáticamente {len(pts)} puntos de muestreo en el cielo.")

    def clear_bg_samples(self):
        self.tab.canvas.clear_bg_samples()
        self.tab.panel_lp.set_points_count(0)
        self.tab.log_message("[FONDO] Puntos de muestreo eliminados.")

    def _on_canvas_bg_samples_changed(self):
        pts = self.tab.canvas.get_bg_samples()
        self.tab.panel_lp.set_points_count(len(pts))

    def _capture_bg_undo_item(self) -> Dict[str, Any]:
        return {
            "type": "bg_extract",
            "image_32bit": self.tab.image_32bit.copy(),
            "image_starless": self.tab.image_starless.copy() if self.tab.image_starless is not None else None,
            "raw_linear_starless": self.tab.raw_linear_starless.copy() if getattr(self.tab, "raw_linear_starless", None) is not None else None,
            "starless_is_stretched": getattr(self.tab, "starless_is_stretched", False),
            "image_stars": self.tab.image_stars.copy() if self.tab.image_stars is not None else None,
            "current_mask": self.tab.current_mask.copy() if self.tab.current_mask is not None else None,
        }

    def _run_bg_extraction_async(
        self,
        fn,
        undo_item: Dict[str, Any],
        progress_msg: str,
        success_log: str,
        error_prefix: str,
        clear_samples: bool = False,
    ) -> None:
        if getattr(self.tab, "_bg_worker", None) is not None and self.tab._bg_worker.isRunning():
            return

        self._set_ai_processing_state(True)
        if hasattr(self.tab, "set_canvas_progress"):
            self.tab.set_canvas_progress(20, progress_msg)

        worker = CallableTaskWorker(fn, parent=self.tab)
        self.tab._bg_worker = worker

        def _on_ok(corrected):
            self.tab._bg_worker = None
            self.tab.undo_stack.append(undo_item)
            self.tab.redo_stack.clear()
            self.tab._trim_history_stacks()
            self.tab._update_undo_redo_buttons()

            self.on_bg_extraction_success(corrected)
            if hasattr(self.tab, '_undo_debounce_timer'):
                self.tab._undo_debounce_timer.stop()
            if hasattr(self.tab, '_capture_state'):
                self.tab._last_committed_state = self.tab._capture_state()
            if clear_samples and hasattr(self.tab, "canvas"):
                self.tab.canvas.set_bg_sample_mode(False)
            if hasattr(self.tab, "set_canvas_progress"):
                self.tab.set_canvas_progress(100, "Gradiente neutralizado")
            msg = success_log() if callable(success_log) else success_log
            self.tab.log_message(msg)

        def _on_err(err_msg: str):
            self.tab._bg_worker = None
            if hasattr(self.tab, "hide_canvas_progress"):
                self.tab.hide_canvas_progress()
            self.tab.log_message(f"{error_prefix}: {err_msg}")
            self.on_bg_extraction_error(err_msg)

        worker.finished_success.connect(_on_ok)
        worker.error_occurred.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def on_extract_background_clicked(self):
        if self.tab.image_32bit is None:
            return
        if getattr(self.tab, "_bg_worker", None) is not None and self.tab._bg_worker.isRunning():
            return

        model_text = self.tab.panel_lp.combo_poly_degree.currentText()
        if "Muestreo" in model_text or "RBF" in model_text:
            pts = self.tab.canvas.get_bg_samples()
            if len(pts) < 4:
                self.auto_generate_bg_samples()
                pts = self.tab.canvas.get_bg_samples()
            if len(pts) < 4:
                if hasattr(self.tab, "show_canvas_notice"):
                    self.tab.show_canvas_notice("No se detectó suficiente cielo para muestrear fondo.")
                return

            mode = getattr(self.tab.panel_lp, 'rbf_mode', 'subtraction')
            box_size = getattr(self.tab.panel_lp, 'rbf_box_size', 25)
            self.tab.log_message(f"[FONDO] Extrayendo gradiente con modelo RBF ({len(pts)} puntos, modo {mode})...")

            undo_item = self._capture_bg_undo_item()
            img_ref = self.tab.image_32bit
            sky_m = self.tab.current_mask if self.tab.current_mask is not None else getattr(self.tab.canvas, 'last_mask_array', None) if self.tab.current_mask is not None else getattr(self.tab.canvas, 'last_mask_array', None)
            pts_copy = list(pts)

            def _task():
                corrected, _ = extract_background_rbf(
                    img_ref,
                    sample_points=pts_copy,
                    sky_mask=sky_m,
                    box_size=box_size,
                    mode=mode,
                    kernel="thin_plate_spline",
                    smoothing=0.015,
                    neutralize_background=(mode == "subtraction"),
                )
                return corrected

            self._run_bg_extraction_async(
                _task,
                undo_item,
                progress_msg=f"Extrayendo gradiente RBF ({len(pts_copy)} puntos)...",
                success_log=f"[FONDO] Gradiente RBF ({len(pts_copy)} puntos) neutralizado con éxito. Usa Ctrl+Z para revertir.",
                error_prefix="[ERROR FONDO] Fallo en interpolación RBF",
                clear_samples=True,
            )
        else:
            degree = 1 if ("Lineal" in model_text or "Linear" in model_text) else 2
            deg_label = "Lineal (Grado 1)" if degree == 1 else "Cuadrático (Grado 2)"
            self.tab.log_message(f"[FONDO] Extrayendo gradiente con modelo Polinómico {deg_label}...")

            undo_item = self._capture_bg_undo_item()
            img_ref = self.tab.image_32bit
            sky_m = self.tab.current_mask if self.tab.current_mask is not None else getattr(self.tab.canvas, 'last_mask_array', None)

            self._run_bg_extraction_async(
                lambda: extract_background_polynomial(img_ref, sky_mask=sky_m, degree=degree),
                undo_item,
                progress_msg=f"Extrayendo gradiente {deg_label}...",
                success_log=f"[FONDO] Gradiente polinómico ({deg_label}) neutralizado con éxito. Usa Ctrl+Z para revertir.",
                error_prefix="[ERROR FONDO] Fallo en cálculo polinómico",
                clear_samples=False,
            )

    def on_bg_extraction_success(self, corrected_img: np.ndarray):
        self._set_ai_processing_state(False)
        self.tab.image_32bit = np.ascontiguousarray(corrected_img, dtype=np.float32)
        self.tab.canvas.set_native_image_size((self.tab.image_32bit.shape[1], self.tab.image_32bit.shape[0]))
        
        self.tab.image_starless = None
        self.tab.image_stars = None
        self.tab.combo_layer.setEnabled(False)
        self.tab.slider_stars.setEnabled(False)
        
        self.tab._set_starnet_tools_enabled(False)
        self.tab._generate_preview_proxy()
        self.tab.update_stretch_preview()
        
    def on_auto_abe_clicked(self):
        """Ejecuta la extracción automática de gradientes de fondo en 1-clic (ABE)."""
        if self.tab.image_32bit is None:
            return
        if getattr(self.tab, "_bg_worker", None) is not None and self.tab._bg_worker.isRunning():
            return

        mode = getattr(self.tab.panel_lp, 'rbf_mode', 'subtraction')
        box_size = getattr(self.tab.panel_lp, 'rbf_box_size', 25)
        self.tab.log_message(f"[ABE 1-CLIC] Extrayendo gradiente de fondo de forma automática ({mode})...")

        undo_item = self._capture_bg_undo_item()
        img_ref = self.tab.image_32bit
        sky_m = self.tab.current_mask if self.tab.current_mask is not None else getattr(self.tab.canvas, 'last_mask_array', None)

        abe_stats: Dict[str, int] = {}

        def _task():
            corrected, _ = auto_extract_background_sky(
                img_ref,
                sky_mask=sky_m,
                box_size=box_size,
                mode=mode,
                stats_out=abe_stats,
            )
            return corrected

        def _format_abe_log() -> str:
            if abe_stats.get("candidates"):
                return (
                    f"[ABE 1-CLIC] ✓ Gradiente neutralizado ({abe_stats['kept']}/{abe_stats['candidates']} "
                    f"muestras limpias; -{abe_stats['rejected_structure']} estructura, "
                    f"-{abe_stats['rejected_spatial']} residuo). Usa Ctrl+Z para revertir."
                )
            return "[ABE 1-CLIC] ✓ Gradiente neutralizado con éxito. Usa Ctrl+Z para revertir."

        self._run_bg_extraction_async(
            _task,
            undo_item,
            progress_msg="Extrayendo fondo automático (ABE)...",
            success_log=_format_abe_log,
            error_prefix="[ERROR ABE]",
            clear_samples=True,
        )

    def on_bg_extraction_error(self, err_msg: str):
        self._set_ai_processing_state(False)
        self.tab.log_message(f"[ERROR FONDO] {err_msg}")
        QMessageBox.warning(self.tab, "Error en Extracción de Gradiente", err_msg)


    def _on_toggle_lp_expand(self, checked: bool):
        if hasattr(self.tab, 'w_lp_params'):
            self.tab.w_lp_params.setVisible(checked)

    def auto_detect_lp_center(self):
        """Detecta automáticamente la ubicación más probable de la cúpula de polución urbana en el horizonte."""
        img = self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit
        if img is None:
            return

        mask_2d = None
        if self.tab.current_mask is not None:
            m = np.squeeze(self.tab.current_mask)
            if m.ndim == 2:
                mask_2d = m
            elif m.ndim == 3:
                mask_2d = m[..., 0]

        cx, cy = estimate_light_pollution_center(img, sky_mask=mask_2d)
        self.tab.lp_center_x = cx
        self.tab.lp_center_y = cy

        if hasattr(self.tab, 'panel_lp') and self.tab.panel_lp is not None:
            self.tab.panel_lp.set_center(cx, cy)
        else:
            if hasattr(self.tab, 'spin_lp_cx'):
                self.tab.spin_lp_cx.blockSignals(True)
                self.tab.spin_lp_cx.setValue(cx)
                self.tab.spin_lp_cx.blockSignals(False)
            if hasattr(self.tab, 'slider_lp_cx'):
                self.tab.slider_lp_cx.blockSignals(True)
                self.tab.slider_lp_cx.setValue(int(round(cx * 100.0)))
                self.tab.slider_lp_cx.blockSignals(False)
            if hasattr(self.tab, 'spin_lp_cy'):
                self.tab.spin_lp_cy.blockSignals(True)
                self.tab.spin_lp_cy.setValue(cy)
                self.tab.spin_lp_cy.blockSignals(False)
            if hasattr(self.tab, 'slider_lp_cy'):
                self.tab.slider_lp_cy.blockSignals(True)
                self.tab.slider_lp_cy.setValue(int(round(cy * 100.0)))
                self.tab.slider_lp_cy.blockSignals(False)

        if hasattr(self.tab, 'btn_lp_expand') and not self.tab.btn_lp_expand.isChecked():
            self.tab.btn_lp_expand.setChecked(True)

        self.tab.log_message(f"[Cúpula 2D] Centro detectado automáticamente: X={cx:.2f}, Y={cy:.2f}")
        self.tab.update_stretch_preview()
        self.tab._commit_action()

    def _on_lp_parameter_changed(self):
        """Sincroniza el estado del panel modular de Contaminación Lumínica con el revelador."""
        if hasattr(self.tab, 'panel_lp'):
            self.tab.lp_reduction = self.tab.panel_lp.lp_reduction
            self.tab.lp_center_x = self.tab.panel_lp.lp_center_x
            self.tab.lp_center_y = self.tab.panel_lp.lp_center_y
            self.tab.lp_width = self.tab.panel_lp.lp_width
            self.tab.lp_height = self.tab.panel_lp.lp_height
            self.tab.lp_tint_type = self.tab.panel_lp.lp_tint_type
            self.tab.lp_custom_tint = self.tab.panel_lp.lp_custom_tint
            self.tab.lp_tint_strength = self.tab.panel_lp.lp_tint_strength
            self.tab.lp_mode = self.tab.panel_lp.lp_mode
            self.tab.lp_legacy_1d = self.tab.panel_lp.lp_legacy_1d
        self.tab.update_stretch_preview()


    def _set_ai_processing_state(self, busy: bool):
        """Bloquea o desbloquea controles mientras se ejecutan tareas pesadas de AI."""
        self.tab.btn_starnet.setEnabled(not busy)
        self.tab.btn_extract_bg.setEnabled(not busy)
        self.tab.btn_open_img.setEnabled(not busy)
        self.tab.btn_export.setEnabled(not busy)
        if busy:
            self.tab.setCursor(Qt.WaitCursor)
        else:
            self.tab.unsetCursor()

