# gui/developer/canvas_tools.py
from __future__ import annotations
import os
import time
import cv2
import numpy as np
from typing import Optional, Dict, Any, List, Tuple

from PySide6.QtCore import Qt, QCoreApplication, QTimer, QPoint, QEvent, QRectF, QSignalBlocker
from PySide6.QtGui import QPixmap, QImage, QColor, QCursor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QLabel,
    QFileDialog, QMessageBox, QGroupBox, QSlider, QSplitter,
    QDoubleSpinBox, QLineEdit, QComboBox, QSpinBox, QFrame,
    QButtonGroup, QProgressDialog, QCheckBox, QSizePolicy, QMenu,
    QPlainTextEdit, QTextEdit
)

from gui.icons import get_icon, get_svg_pixmap
from gui.theme import (
    ACCENT_COBALT, ACCENT_COBALT_PRESSED, ACCENT_CYAN, ACCENT_RED, BG_CARD_ALT, BG_HOVER, BG_INPUT, BG_PANEL, BORDER_BASE, BORDER_HOVER, DOMAIN_AI, DOMAIN_GROUND, ON_PRIMARY, OVERLAY_GUIDE, OVERLAY_WARN, STATUS_ERROR, STATUS_INFO, STATUS_SUCCESS, STATUS_WARNING, STYLE_RUN_IDLE, STYLE_TRANSFER_BTN, TEXT_CYAN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY
)
from gui.widgets.viewer_toolbar import CanvasFooterBar
from gui.widgets.precision_slider import PrecisionSliderRow
from gui.developer.panels.panel_crop import CropToolbar
from gui.developer.async_worker import CallableTaskWorker, run_callable_task_modal
from core.log_hub import log_hub
from core.i18n import tr, translate_text
from core.config_manager import load_config
from core.stacking import load_image_as_float32
from core.masking import refine_mask_guided, estimate_horizon_angle
from core.stretch import apply_ghs_stretch, manual_stretch
from core.mask_layers import (
    MaskLayer,
    MASK_TYPE_IMAGE_BASE, MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_IMAGE_GROUND, MASK_TYPE_BRUSH, MASK_TYPE_LUMA, MASK_TYPE_COLOR,
    MASK_TYPE_GROUND, MASK_TYPE_SKY, MASK_TYPE_IMAGE_RASTER,
    apply_pre_curve_adjustments, apply_local_adjustments_to_image,
    compute_effective_layer_mask, get_canvas_below_layer
)




class CropToolMixin:
    """Sub-mixin crop para herramientas del lienzo del revelador."""

    def _create_crop_toolbar(self) -> QWidget:
        """Crea la barra de herramientas interactiva de recorte y nivelación de horizonte."""
        toolbar = CropToolbar(self, resettable_label_factory=self._make_resettable_label)
        toolbar.setObjectName("crop_toolbar")
        toolbar.setFixedHeight(40)

        self.combo_crop_ratio = toolbar.combo_crop_ratio
        self.btn_crop_flip_ratio = toolbar.btn_crop_flip_ratio
        self.slider_crop_angle = toolbar.slider_crop_angle
        self.lbl_crop_angle_val = toolbar.lbl_crop_angle_val
        self.btn_crop_reset_angle = toolbar.btn_crop_reset_angle
        self.btn_crop_auto_level = toolbar.btn_crop_auto_level
        self.btn_crop_level_line = toolbar.btn_crop_level_line
        self.combo_crop_guides = toolbar.combo_crop_guides
        self.lbl_crop_dimensions = toolbar.lbl_crop_dimensions
        self.btn_crop_reset = toolbar.btn_crop_reset
        self.btn_crop_cancel = toolbar.btn_crop_cancel
        self.btn_crop_apply = toolbar.btn_crop_apply

        toolbar.ratio_changed.connect(self._on_crop_ratio_changed)
        toolbar.flip_ratio_clicked.connect(self._on_crop_flip_ratio)
        toolbar.angle_changed.connect(self._on_crop_angle_changed)
        toolbar.auto_level_clicked.connect(self._on_auto_level_horizon)
        toolbar.level_line_toggled.connect(self.canvas.set_crop_level_line_active)
        toolbar.guides_changed.connect(self._on_crop_guides_changed)
        toolbar.reset_clicked.connect(self._reset_crop)
        toolbar.cancel_clicked.connect(self._cancel_crop)
        toolbar.apply_clicked.connect(self._apply_crop)

        self.canvas.crop_level_line_toggled.connect(self._on_canvas_level_line_toggled)
        self.canvas.crop_level_angle_picked.connect(self._on_level_line_angle_picked)

        return toolbar

    def _on_toggle_crop_shortcut(self) -> None:
        """Alterna el modo de recorte con la tecla 'C' ignorando entradas de texto activas."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_crop'):
            self.btn_crop.toggle()

    def _on_toggle_crop(self, enabled: bool) -> None:
        """Activa o desactiva la barra y modo de recorte interactivo en el lienzo."""
        if enabled and self.image_32bit is None:
            self.btn_crop.setChecked(False)
            self.log_message("[AVISO] Debe cargar una imagen antes de utilizar el recorte.")
            return

        if enabled:
            if self.is_zoomed_100:
                self.btn_toggle_zoom.setChecked(False)
            if self.canvas.eyedropper_active:
                self.btn_pipette.setChecked(False)
            if self.canvas.magnifier_active:
                self.btn_magnifier.setChecked(False)

        self.canvas.set_crop_mode(enabled)
        self.crop_toolbar.setVisible(enabled)

        if enabled:
            h, w = self.image_32bit.shape[:2]
            self.canvas.set_native_image_size((w, h))
            self.canvas._emit_crop_size()
            self.log_message("[RECORTE] Modo Recorte activado. Ajusta el marco, nivela el horizonte o presiona Intro para aplicar.")
        else:
            self.canvas.reset_crop_rect()
            if hasattr(self, 'slider_crop_angle'):
                self.slider_crop_angle.setValue(0)
        self._update_canvas_info_label()

    def _on_crop_ratio_changed(self, idx: int) -> None:
        """Ajusta la relación de aspecto forzada en el lienzo según la selección del combo."""
        ratio_map = {
            0: None,
            1: (self.image_32bit.shape[1] / float(self.image_32bit.shape[0])) if self.image_32bit is not None else None,
            2: 1.0,
            3: 16.0 / 9.0,
            4: 3.0 / 2.0,
            5: 4.0 / 3.0,
            6: 5.0 / 4.0,
            7: 2.0,
            8: 9.0 / 16.0,
            9: 2.0 / 3.0,
            10: 4.0 / 5.0,
        }
        ratio = ratio_map.get(idx, None)
        self.canvas.set_crop_aspect_ratio(ratio)

    def _on_crop_flip_ratio(self) -> None:
        """Invierte la orientación de la proporción actual (Horizontal ⇄ Vertical)."""
        idx = self.combo_crop_ratio.currentIndex()
        flip_pairs = {3: 8, 8: 3, 4: 9, 9: 4, 5: 10, 10: 5}
        if idx in flip_pairs:
            self.combo_crop_ratio.setCurrentIndex(flip_pairs[idx])
            return

        cur_ratio = self.canvas.crop_aspect_ratio
        if cur_ratio is not None and cur_ratio > 0:
            self.canvas.set_crop_aspect_ratio(1.0 / cur_ratio)
        else:
            r = self.canvas.crop_rect_norm
            cx, cy = r.center().x(), r.center().y()
            ih = float(self.image_32bit.shape[0]) if self.image_32bit is not None else 1.0
            iw = float(self.image_32bit.shape[1]) if self.image_32bit is not None else 1.0
            new_w = min(1.0, r.height() * (ih / iw))
            new_h = min(1.0, r.width() * (iw / ih))
            new_x = max(0.0, min(1.0 - new_w, cx - new_w / 2.0))
            new_y = max(0.0, min(1.0 - new_h, cy - new_h / 2.0))
            from PySide6.QtCore import QRectF
            self.canvas.crop_rect_norm = QRectF(new_x, new_y, new_w, new_h)
            self.canvas._emit_crop_size()
            self.canvas.update()

    def _on_crop_angle_changed(self, val: int) -> None:
        """Actualiza el ángulo de nivelación en tiempo real."""
        angle = val / 10.0
        self.lbl_crop_angle_val.setText(f"{angle:+.1f}°" if abs(angle) > 1e-2 else "0.0°")
        self.canvas.set_crop_angle(angle)

    def _on_auto_level_horizon(self) -> None:
        """Estima la inclinación del horizonte y ajusta el deslizador de rotación."""
        if self.image_32bit is None:
            return
        mask_src = getattr(self, "proxy_mask", None)
        if mask_src is None:
            mask_src = getattr(self, "current_mask", None)
        img_src = getattr(self, "preview_proxy", None)
        if img_src is None:
            img_src = self.image_32bit

        angle = estimate_horizon_angle(sky_mask=mask_src, image_rgb=img_src)
        if angle is None:
            self.log_message("[RECORTE] No se detectó una línea de horizonte clara para auto-nivelar.")
            if hasattr(self, "show_canvas_notice"):
                self.show_canvas_notice("No se detectó horizonte para auto-nivelar.")
            return

        slider_val = int(round(np.clip(angle, -45.0, 45.0) * 10.0))
        self.slider_crop_angle.setValue(slider_val)
        applied = slider_val / 10.0
        self.log_message(f"[RECORTE] Horizonte auto-nivelado a {applied:+.1f}°.")

    def _on_canvas_level_line_toggled(self, active: bool) -> None:
        """Sincroniza el botón Regla de la barra con el estado del lienzo."""
        if hasattr(self, "btn_crop_level_line"):
            with QSignalBlocker(self.btn_crop_level_line):
                self.btn_crop_level_line.setChecked(bool(active))

    def _on_level_line_angle_picked(self, angle: float) -> None:
        """Aplica al deslizador de rotación el ángulo medido por la línea guía."""
        slider_val = int(round(np.clip(angle, -45.0, 45.0) * 10.0))
        self.slider_crop_angle.setValue(slider_val)
        applied = slider_val / 10.0
        self.log_message(f"[RECORTE] Horizonte nivelado con regla a {applied:+.1f}°.")

    def _on_crop_guides_changed(self, idx: int) -> None:
        """Alterna las guías de composición."""
        guides = ["thirds", "grid", "none"][idx] if idx < 3 else "thirds"
        self.canvas.set_crop_guides(guides)

    def _on_crop_rect_changed(self, px_w: int, px_h: int) -> None:
        """Muestra la resolución resultante en la barra de herramientas."""
        mp = (px_w * px_h) / 1e6
        self.lbl_crop_dimensions.setText(f"{px_w} × {px_h} px ({mp:.1f} MP)")

    def _reset_crop(self) -> None:
        """Restablece el marco de recorte al 100% y el ángulo a 0°."""
        if hasattr(self, 'slider_crop_angle'):
            self.slider_crop_angle.setValue(0)
        if hasattr(self, 'combo_crop_ratio'):
            self.combo_crop_ratio.setCurrentIndex(0)
        self.canvas.reset_crop_rect()

    def _cancel_crop(self) -> None:
        """Cancela el modo de recorte sin aplicar ningún cambio."""
        self.btn_crop.setChecked(False)
        self.log_message("Recorte cancelado.")

    def _apply_crop(self) -> None:
        """Aplica permanentemente el recorte y la nivelación en hilo secundario con progreso y Undo/Redo."""
        if self.image_32bit is None:
            self.btn_crop.setChecked(False)
            return
        if getattr(self, "_is_cropping", False):
            return

        orig_h, orig_w = self.image_32bit.shape[:2]
        angle = self.canvas.crop_angle
        norm = self.canvas.crop_rect_norm

        no_angle = abs(angle) < 1e-3
        full_frame = (norm.x() <= 0.002 and norm.y() <= 0.002 and
                      norm.width() >= 0.996 and norm.height() >= 0.996)
        if no_angle and full_frame:
            self.log_message("El marco abarca el 100% de la toma sin rotación. Sin cambios.")
            self.btn_crop.setChecked(False)
            return

        self._is_cropping = True
        self.setCursor(Qt.WaitCursor)
        if hasattr(self, "set_canvas_progress"):
            self.set_canvas_progress(5, "Preparando recorte...")

        norm_x, norm_y, norm_w, norm_h = float(norm.x()), float(norm.y()), float(norm.width()), float(norm.height())
        src_32 = self.image_32bit
        src_sl = self.image_starless
        src_raw_sl = getattr(self, "raw_linear_starless", None)
        sl_stretched_flag = getattr(self, "starless_is_stretched", False)
        src_st = self.image_stars
        src_mask = self.current_mask
        src_sl_ai = getattr(self, "_cache_starless_ai", None)
        src_gnd_ai = getattr(self, "_cache_ground_ai", None)

        layers_ref = list(self.mask_layers_widget.layers) if hasattr(self, 'mask_layers_widget') else []
        mask_layers_snap = [l.shallow_snapshot() for l in layers_ref]
        dust_spots_snap = [dict(s) for s in self.canvas.get_dust_spots()] if hasattr(self, 'canvas') else []

        layer_jobs = []
        for idx, l in enumerate(layers_ref):
            img_d = getattr(l, 'image_data', None)
            bm = getattr(l, 'brush_mask', None)
            cm = getattr(l, 'custom_mask', None)
            if img_d is None and bm is None and cm is None:
                continue
            layer_jobs.append({
                "idx": idx,
                "image_data": img_d,
                "is_identity": bool(getattr(l, 'is_transform_identity', lambda: True)()),
                "scale_x": float(getattr(l, 'scale_x', getattr(l, 'scale', 1.0))),
                "scale_y": float(getattr(l, 'scale_y', getattr(l, 'scale', 1.0))),
                "angle": float(getattr(l, 'angle', 0.0)),
                "offset_x": float(getattr(l, 'offset_x', 0.0)),
                "offset_y": float(getattr(l, 'offset_y', 0.0)),
                "brush_mask": bm,
                "custom_mask": cm,
            })

        def _crop_job(worker, emit_prog):
            def rotate_and_crop(arr: np.ndarray, is_mask: bool = False) -> np.ndarray:
                if hasattr(arr, "to_dense"):
                    arr = arr.to_dense()
                h, w = arr.shape[:2]
                if not no_angle:
                    center = (w / 2.0, h / 2.0)
                    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
                    interp = cv2.INTER_LINEAR if is_mask else cv2.INTER_LANCZOS4
                    arr = cv2.warpAffine(arr, rot_mat, (w, h), flags=interp, borderMode=cv2.BORDER_REFLECT)

                px_x = int(round(norm_x * w))
                px_y = int(round(norm_y * h))
                px_w = int(round(norm_w * w))
                px_h = int(round(norm_h * h))
                px_x = max(0, min(w - 1, px_x))
                px_y = max(0, min(h - 1, px_y))
                px_w = max(10, min(w - px_x, px_w))
                px_h = max(10, min(h - px_y, px_h))
                return np.ascontiguousarray(arr[px_y:px_y + px_h, px_x:px_x + px_w], dtype=np.float32)

            emit_prog(15, "Guardando punto de historial...")
            undo_item = {
                "type": "crop",
                "image_32bit": src_32.copy(),
                "image_starless": src_sl.copy() if src_sl is not None else None,
                "raw_linear_starless": src_raw_sl.copy() if src_raw_sl is not None else None,
                "starless_is_stretched": sl_stretched_flag,
                "image_stars": src_st.copy() if src_st is not None else None,
                "current_mask": src_mask.copy() if src_mask is not None else None,
                "_cache_starless_ai": src_sl_ai.copy() if src_sl_ai is not None else None,
                "_cache_ground_ai": src_gnd_ai.copy() if src_gnd_ai is not None else None,
                "mask_layers": mask_layers_snap,
                "dust_spots": dust_spots_snap,
            }
            if worker.is_cancelled():
                raise InterruptedError("Recorte cancelado.")

            emit_prog(35, "Recortando imagen base...")
            new_32 = rotate_and_crop(src_32)
            new_h, new_w = new_32.shape[:2]

            new_sl = rotate_and_crop(src_sl) if src_sl is not None else None
            if worker.is_cancelled():
                raise InterruptedError("Recorte cancelado.")
            new_raw_sl = rotate_and_crop(src_raw_sl) if src_raw_sl is not None else None
            new_st = rotate_and_crop(src_st) if src_st is not None else None
            new_mask = rotate_and_crop(src_mask, is_mask=True) if src_mask is not None else None
            if worker.is_cancelled():
                raise InterruptedError("Recorte cancelado.")

            emit_prog(65, "Recortando cachés IA y capas...")
            new_sl_ai = None
            if src_sl_ai is not None and src_sl_ai.shape[:2] == (orig_h, orig_w):
                new_sl_ai = rotate_and_crop(src_sl_ai)
            new_gnd_ai = None
            if src_gnd_ai is not None and src_gnd_ai.shape[:2] == (orig_h, orig_w):
                new_gnd_ai = rotate_and_crop(src_gnd_ai)

            layer_results = {}
            for lj in layer_jobs:
                if worker.is_cancelled():
                    raise InterruptedError("Recorte cancelado.")
                res_l: Dict[str, Any] = {}
                img_d = lj["image_data"]
                if img_d is not None:
                    if lj["is_identity"]:
                        if img_d.shape[:2] == (orig_h, orig_w):
                            res_l["image_data"] = rotate_and_crop(img_d)
                        else:
                            resized = cv2.resize(img_d, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                            res_l["image_data"] = rotate_and_crop(resized)
                    else:
                        scale_x = max(0.01, lj["scale_x"])
                        scale_y = max(0.01, lj["scale_y"])
                        theta = np.deg2rad(lj["angle"])
                        cos_t, sin_t = np.cos(theta), np.sin(theta)
                        a = scale_x * cos_t
                        b = -scale_y * sin_t
                        c = scale_x * sin_t
                        d = scale_y * cos_t
                        h_r, w_r = img_d.shape[:2]
                        cx = orig_w / 2.0
                        cy = orig_h / 2.0
                        tx = lj["offset_x"] * orig_w
                        ty = lj["offset_y"] * orig_h
                        M = np.array([
                            [a * (orig_w / float(w_r)), b * (orig_h / float(h_r)), cx - a * cx - b * cy + tx],
                            [c * (orig_w / float(w_r)), d * (orig_h / float(h_r)), cy - c * cx - d * cy + ty]
                        ], dtype=np.float32)
                        baked = cv2.warpAffine(
                            img_d, M, (orig_w, orig_h),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0.0, 0.0, 0.0)
                        )
                        res_l["image_data"] = rotate_and_crop(baked)
                        res_l["reset_transform"] = True

                bm = lj["brush_mask"]
                if bm is not None:
                    if bm.shape[:2] == (orig_h, orig_w):
                        res_l["brush_mask"] = rotate_and_crop(bm, is_mask=True)
                    else:
                        res_l["clear_brush_mask"] = True

                cm = lj["custom_mask"]
                if cm is not None:
                    if cm.shape[:2] == (orig_h, orig_w):
                        res_l["custom_mask"] = rotate_and_crop(cm, is_mask=True)
                    else:
                        res_l["clear_custom_mask"] = True

                layer_results[lj["idx"]] = res_l

            emit_prog(92, "Finalizando recorte...")
            return {
                "undo_item": undo_item,
                "new_32": new_32,
                "new_h": new_h,
                "new_w": new_w,
                "new_sl": new_sl,
                "new_raw_sl": new_raw_sl,
                "new_st": new_st,
                "new_mask": new_mask,
                "new_sl_ai": new_sl_ai,
                "new_gnd_ai": new_gnd_ai,
                "layer_results": layer_results,
            }

        try:
            def _on_prog(pct: int, msg: str):
                if hasattr(self, "set_canvas_progress"):
                    self.set_canvas_progress(pct, msg)

            crop_res = run_callable_task_modal(
                self,
                _crop_job,
                pass_progress=True,
                pass_worker=True,
                on_progress=_on_prog,
                worker_holder=(self, "_crop_worker"),
            )
        except InterruptedError:
            self.log_message("[RECORTE] Operación cancelada.")
            return
        except Exception as e:
            self.log_message(f"[ERROR RECORTE] {e}")
            QMessageBox.warning(self, "Recorte", f"No se pudo aplicar el recorte:\n{e}")
            return
        finally:
            self._is_cropping = False
            self._crop_worker = None
            if hasattr(self, "hide_canvas_progress"):
                self.hide_canvas_progress()
            self.unsetCursor()

        self.undo_stack.append(crop_res["undo_item"])
        if len(self.undo_stack) > self.MAX_UNDO_STEPS:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

        self.image_32bit = crop_res["new_32"]
        new_h, new_w = crop_res["new_h"], crop_res["new_w"]
        crop_res["undo_item"]["_hist_label"] = f"Recorte ({new_w}×{new_h} px)"
        if src_sl is not None:
            self.image_starless = crop_res["new_sl"]
        if src_raw_sl is not None:
            self.raw_linear_starless = crop_res["new_raw_sl"]
        if src_st is not None:
            self.image_stars = crop_res["new_st"]
        if src_mask is not None:
            self.current_mask = crop_res["new_mask"]
            self.canvas.set_refined_mask(self.current_mask, mode="bicolor")
        if src_sl_ai is not None:
            self._cache_starless_ai = crop_res["new_sl_ai"]
        if src_gnd_ai is not None:
            self._cache_ground_ai = crop_res["new_gnd_ai"]

        def transform_norm_pt(px: float, py: float) -> Tuple[float, float]:
            if no_angle:
                return (px - norm_x) / max(1e-6, norm_w), (py - norm_y) / max(1e-6, norm_h)
            x_px = px * orig_w
            y_px = py * orig_h
            center_pt = (orig_w / 2.0, orig_h / 2.0)
            rot_mat = cv2.getRotationMatrix2D(center_pt, -angle, 1.0)
            pt_rot = rot_mat @ np.array([x_px, y_px, 1.0])
            crop_x = norm_x * orig_w
            crop_y = norm_y * orig_h
            return float((pt_rot[0] - crop_x) / float(new_w)), float((pt_rot[1] - crop_y) / float(new_h))

        if hasattr(self, 'mask_layers_widget') and self.mask_layers_widget.layers:
            layer_results = crop_res["layer_results"]
            for idx, l in enumerate(self.mask_layers_widget.layers):
                res_l = layer_results.get(idx)
                if res_l is not None:
                    if "image_data" in res_l:
                        if res_l.get("reset_transform"):
                            l.offset_x = 0.0
                            l.offset_y = 0.0
                            l.scale_x = 1.0
                            l.scale_y = 1.0
                            l.scale = 1.0
                            l.angle = 0.0
                        l.set_image_data(res_l["image_data"])
                        l._cached_resized = None
                    if "brush_mask" in res_l:
                        l.brush_mask = res_l["brush_mask"]
                        l.invalidate_brush_proxies()
                    elif res_l.get("clear_brush_mask"):
                        l.set_brush_mask(None)
                    if "custom_mask" in res_l:
                        l.custom_mask = res_l["custom_mask"]
                    elif res_l.get("clear_custom_mask"):
                        l.custom_mask = None

                # 4. Gradientes vectoriales (remapear coordenadas al marco recortado)
                if getattr(l, 'mask_type', None) == "gradient_radial":
                    rcx, rcy = getattr(l, 'radial_center', (0.5, 0.5))
                    l.radial_center = transform_norm_pt(rcx, rcy)
                    l.radial_radius_x = float(l.radial_radius_x) * (orig_w / float(new_w))
                    l.radial_radius_y = float(l.radial_radius_y) * (orig_h / float(new_h))
                    if not no_angle:
                        l.radial_angle = float(l.radial_angle) + angle
                    l._cached_grad_mask = None
                    l._cached_grad_key = None
                elif getattr(l, 'mask_type', None) == "gradient_linear":
                    p0 = getattr(l, 'linear_p0', (0.5, 0.75))
                    p1 = getattr(l, 'linear_p1', (0.5, 0.35))
                    l.linear_p0 = transform_norm_pt(p0[0], p0[1])
                    l.linear_p1 = transform_norm_pt(p1[0], p1[1])
                    l._cached_grad_mask = None
                    l._cached_grad_key = None

            self.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)
            self.mask_layers_widget.update_active_layer_histogram()
            if hasattr(self.mask_layers_widget, '_update_list_and_props_state'):
                self.mask_layers_widget._update_list_and_props_state()

        if hasattr(self, 'canvas') and getattr(self.canvas, 'dust_spots', None):
            new_spots = []
            for s in self.canvas.dust_spots:
                nx, ny = transform_norm_pt(s["x"], s["y"])
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    s_copy = dict(s)
                    s_copy["x"] = nx
                    s_copy["y"] = ny
                    new_spots.append(s_copy)
            self.canvas.set_dust_spots(new_spots)
            if hasattr(self, 'developer_state') and self.developer_state is not None:
                self.developer_state.dust_spots = new_spots
            if hasattr(self, 'panel_dust') and self.panel_dust is not None:
                self.panel_dust.update_spot_count(len(new_spots))

        self.btn_crop.setChecked(False)
        if hasattr(self, 'slider_crop_angle'):
            self.slider_crop_angle.setValue(0)
        self.canvas.reset_crop_rect()

        self.canvas.set_native_image_size((new_w, new_h))
        self._generate_preview_proxy()
        self.snapshot_before_pixmap = None
        self.has_custom_snapshot = False
        self._generate_before_reference()
        self.update_stretch_preview()
        self._update_canvas_info_label()
        self._last_committed_state = self._capture_state()
        self._update_undo_redo_buttons()

        ang_info = f" con rotación {angle:+.1f}°" if not no_angle else ""
        self.log_message(f"[RECORTE] Recorte aplicado{ang_info}: {orig_w}x{orig_h} → {new_w}x{new_h} px. (Deshacer con Ctrl+Z)")
