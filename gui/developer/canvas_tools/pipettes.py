# gui/developer/canvas_tools.py
from __future__ import annotations
import os
import time
import cv2
import numpy as np
from typing import Optional, Dict, Any, List, Tuple

from PySide6.QtCore import Qt, QCoreApplication, QTimer, QPoint, QEvent, QRectF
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
from core.masking import refine_mask_guided
from core.stretch import apply_ghs_stretch, manual_stretch
from core.mask_layers import (
    MaskLayer,
    MASK_TYPE_IMAGE_BASE, MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_IMAGE_GROUND, MASK_TYPE_BRUSH, MASK_TYPE_LUMA, MASK_TYPE_COLOR,
    MASK_TYPE_GROUND, MASK_TYPE_SKY, MASK_TYPE_IMAGE_RASTER,
    apply_pre_curve_adjustments, apply_local_adjustments_to_image,
    compute_effective_layer_mask, get_canvas_below_layer
)




class PipetteShortcutsMixin:
    """Sub-mixin pipettes para herramientas del lienzo del revelador."""

    def _on_toggle_clipping_shortcut(self) -> None:
        """Alterna los indicadores de recorte con la tecla 'J' ignorando entradas de texto activas."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'curve_widget'):
            self.curve_widget.toggle_both_clipping()

    def _on_toggle_split_shortcut(self) -> None:
        """Alterna el modo comparador Antes / Después con la tecla 'Y'."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_split_view'):
            self.btn_split_view.toggle()

    def _on_toggle_split_orientation_shortcut(self) -> None:
        """Alterna la orientación de la cortina con Shift+Y."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_split_orientation') and self.canvas.split_view_enabled:
            self.on_toggle_split_orientation()

    def _on_zoom_fit_shortcut(self) -> None:
        """Ajusta la imagen completa a la ventana con Ctrl+0."""
        if getattr(self, 'image_32bit', None) is None:
            return
        if hasattr(self, 'btn_toggle_zoom'):
            self.btn_toggle_zoom.setChecked(False)
        else:
            self.canvas.fit_view()

    def _on_zoom_100_shortcut(self) -> None:
        """Activa el zoom 1:1 nativo píxel a píxel con Ctrl+1."""
        if getattr(self, 'image_32bit', None) is None:
            return
        if hasattr(self, 'btn_toggle_zoom'):
            self.btn_toggle_zoom.setChecked(True)
        else:
            self.canvas.set_zoom_100(True)

    def _on_toggle_pipette_shortcut(self) -> None:
        """Alterna la pipeta de balance de blancos con la tecla 'W'."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_pipette'):
            self.btn_pipette.toggle()

    def _on_toggle_magnifier_shortcut(self) -> None:
        """Alterna la lupa de inspección flotante con la tecla 'Z'."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_magnifier'):
            self.btn_magnifier.toggle()

    def _on_canvas_eyedropper_toggled(self, active: bool) -> None:
        """Sincroniza el estado del cuentagotas con los botones de la interfaz."""
        if hasattr(self, 'btn_pipette') and self.btn_pipette.isChecked() != active and getattr(self, '_eyedropper_target', 'wb') == 'wb':
            self.btn_pipette.blockSignals(True)
            self.btn_pipette.setChecked(active)
            self.btn_pipette.blockSignals(False)

        if hasattr(self, 'btn_ghs_pipette') and self.btn_ghs_pipette.isChecked() != active and getattr(self, '_eyedropper_target', 'wb') == 'ghs_sp':
            self.btn_ghs_pipette.blockSignals(True)
            self.btn_ghs_pipette.setChecked(active)
            self.btn_ghs_pipette.blockSignals(False)

        if hasattr(self, 'btn_lp_center_pipette') and self.btn_lp_center_pipette.isChecked() != active and getattr(self, '_eyedropper_target', 'wb') == 'lp_center':
            self.btn_lp_center_pipette.blockSignals(True)
            self.btn_lp_center_pipette.setChecked(active)
            self.btn_lp_center_pipette.blockSignals(False)

        if hasattr(self, 'btn_lp_color_pipette') and self.btn_lp_color_pipette.isChecked() != active and getattr(self, '_eyedropper_target', 'wb') == 'lp_color':
            self.btn_lp_color_pipette.blockSignals(True)
            self.btn_lp_color_pipette.setChecked(active)
            self.btn_lp_color_pipette.blockSignals(False)

        if hasattr(self, 'mask_layers_widget') and getattr(self, '_eyedropper_target', 'wb') == 'mask_color':
            self.mask_layers_widget.set_color_picker_active(active)

        if not active:
            self._eyedropper_target = 'wb'

    def _on_toggle_wb_pipette(self, active: bool) -> None:
        """Alterna el cuentagotas para Balance de Blancos asegurando exclusión mutua."""
        if active:
            self._eyedropper_target = 'wb'
            if hasattr(self, 'btn_ghs_pipette') and self.btn_ghs_pipette.isChecked():
                self.btn_ghs_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_center_pipette') and self.btn_lp_center_pipette.isChecked():
                self.btn_lp_center_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_color_pipette') and self.btn_lp_color_pipette.isChecked():
                self.btn_lp_color_pipette.setChecked(False)
            if hasattr(self, 'mask_layers_widget'):
                self.mask_layers_widget.set_color_picker_active(False)
            self.canvas.set_eyedropper_active(True, "Clic: balancear WB")
        else:
            if getattr(self, '_eyedropper_target', 'wb') == 'wb':
                self.canvas.set_eyedropper_active(False)

    def _on_toggle_ghs_pipette(self, active: bool) -> None:
        """Alterna el cuentagotas interactivo para capturar el Punto de Simetría (SP) de GHS en el lienzo."""
        if active:
            self._eyedropper_target = 'ghs_sp'
            if hasattr(self, 'btn_pipette') and self.btn_pipette.isChecked():
                self.btn_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_center_pipette') and self.btn_lp_center_pipette.isChecked():
                self.btn_lp_center_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_color_pipette') and self.btn_lp_color_pipette.isChecked():
                self.btn_lp_color_pipette.setChecked(False)
            if hasattr(self, 'mask_layers_widget'):
                self.mask_layers_widget.set_color_picker_active(False)
            self.canvas.set_eyedropper_active(True, "Clic: punto simetría SP")
        else:
            if getattr(self, '_eyedropper_target', 'wb') == 'ghs_sp':
                self.canvas.set_eyedropper_active(False)
                self._eyedropper_target = 'wb'

    def _on_toggle_lp_center_pipette(self, active: bool) -> None:
        """Alterna el cuentagotas interactivo para capturar el Centro de la Cúpula 2D en el lienzo."""
        if active:
            self._eyedropper_target = 'lp_center'
            if hasattr(self, 'btn_pipette') and self.btn_pipette.isChecked():
                self.btn_pipette.setChecked(False)
            if hasattr(self, 'btn_ghs_pipette') and self.btn_ghs_pipette.isChecked():
                self.btn_ghs_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_color_pipette') and self.btn_lp_color_pipette.isChecked():
                self.btn_lp_color_pipette.setChecked(False)
            if hasattr(self, 'mask_layers_widget'):
                self.mask_layers_widget.set_color_picker_active(False)
            self.canvas.set_eyedropper_active(True, "Clic: centro cúpula LP")
        else:
            if getattr(self, '_eyedropper_target', 'wb') == 'lp_center':
                self.canvas.set_eyedropper_active(False)
                self._eyedropper_target = 'wb'

    def _on_toggle_lp_color_pipette(self, active: bool) -> None:
        """Alterna el cuentagotas interactivo para capturar el Tinte Cromático de la Cúpula 2D en el lienzo."""
        if active:
            self._eyedropper_target = 'lp_color'
            if hasattr(self, 'btn_pipette') and self.btn_pipette.isChecked():
                self.btn_pipette.setChecked(False)
            if hasattr(self, 'btn_ghs_pipette') and self.btn_ghs_pipette.isChecked():
                self.btn_ghs_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_center_pipette') and self.btn_lp_center_pipette.isChecked():
                self.btn_lp_center_pipette.setChecked(False)
            if hasattr(self, 'mask_layers_widget'):
                self.mask_layers_widget.set_color_picker_active(False)
            self.canvas.set_eyedropper_active(True, "Clic: muestrear tinte LP")
        else:
            if getattr(self, '_eyedropper_target', 'wb') == 'lp_color':
                self.canvas.set_eyedropper_active(False)
                self._eyedropper_target = 'wb'

    def _on_layer_color_sample_requested(self, active: bool) -> None:
        """Alterna el cuentagotas interactivo para capturar el color de una capa de ajuste en el lienzo."""
        if active:
            self._eyedropper_target = 'mask_color'
            if hasattr(self, 'btn_pipette') and self.btn_pipette.isChecked():
                self.btn_pipette.setChecked(False)
            if hasattr(self, 'btn_ghs_pipette') and self.btn_ghs_pipette.isChecked():
                self.btn_ghs_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_center_pipette') and self.btn_lp_center_pipette.isChecked():
                self.btn_lp_center_pipette.setChecked(False)
            if hasattr(self, 'btn_lp_color_pipette') and self.btn_lp_color_pipette.isChecked():
                self.btn_lp_color_pipette.setChecked(False)
            self.canvas.set_eyedropper_active(True, "Clic: seleccionar color")
            self.log_message("[MÁSCARA COLOR] Pipeta activa: haz clic sobre cualquier zona del visor para capturar su color.")
        else:
            if getattr(self, '_eyedropper_target', 'wb') == 'mask_color':
                self.canvas.set_eyedropper_active(False)
                self._eyedropper_target = 'wb'

    def _on_eyedropper_color_sampled(self, r: float, g: float, b: float) -> None:
        """Procesa la muestra del cuentagotas para Balance de Blancos, GHS SP, Cúpula 2D o Máscara de Color."""
        if getattr(self, '_eyedropper_target', 'wb') == 'mask_color':
            disp_rgb = getattr(self.canvas, 'last_sampled_display_rgb', None)
            if disp_rgb is not None:
                dr, dg, db = disp_rgb[0] / 255.0, disp_rgb[1] / 255.0, disp_rgb[2] / 255.0
            else:
                dr, dg, db = r, g, b

            import colorsys
            h, s, v = colorsys.rgb_to_hsv(dr, dg, db)
            hue_deg = int(round(h * 360.0)) % 360
            sat_val = float(np.clip(s, 0.01, 0.90))

            if hasattr(self, 'mask_layers_widget'):
                self.mask_layers_widget.apply_sampled_color(hue_deg, sat_val)
                self.mask_layers_widget.set_color_picker_active(False)

            self._eyedropper_target = 'wb'
            self.log_message(
                f"[MÁSCARA COLOR] Color muestreado en visor: Hue={hue_deg}°, Sat={sat_val:.2f}."
            )
            return

        if getattr(self, '_eyedropper_target', 'wb') == 'ghs_sp':
            # Muestra para Punto de Simetría (SP) en GHS
            sample_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sp_val = float(np.clip(sample_lum, 0.00001, 0.99999))
            if hasattr(self, 'spin_ghs_sp'):
                self.spin_ghs_sp.blockSignals(True)
                self.spin_ghs_sp.setValue(sp_val)
                self.spin_ghs_sp.blockSignals(False)
            if hasattr(self, 'slider_ghs_sp'):
                slider_val = int(np.clip(sp_val * 10000.0, 0, 10000))
                self.slider_ghs_sp.blockSignals(True)
                self.slider_ghs_sp.setValue(slider_val)
                self.slider_ghs_sp.blockSignals(False)
            if hasattr(self, 'btn_ghs_pipette'):
                self.btn_ghs_pipette.setChecked(False)
            self._eyedropper_target = 'wb'
            self.log_message(
                f"[GHS] Cuentagotas SP: muestra RGB=({r:.3f}, {g:.3f}, {b:.3f}) ➜ SP fijado en {sp_val:.5f}"
            )
            self.update_stretch_preview()
            self._commit_action()
            return

        if getattr(self, '_eyedropper_target', 'wb') == 'lp_center':
            coords = getattr(self.canvas, 'last_sampled_coords', None)
            if coords is not None:
                cx, cy = coords
            else:
                cx, cy = 0.50, 0.90
            cx = float(np.clip(cx, 0.0, 1.0))
            cy = float(np.clip(cy, 0.0, 1.0))
            self.lp_center_x = cx
            self.lp_center_y = cy
            if hasattr(self, 'spin_lp_cx'):
                self.spin_lp_cx.blockSignals(True)
                self.spin_lp_cx.setValue(cx)
                self.spin_lp_cx.blockSignals(False)
            if hasattr(self, 'slider_lp_cx'):
                self.slider_lp_cx.blockSignals(True)
                self.slider_lp_cx.setValue(int(round(cx * 100.0)))
                self.slider_lp_cx.blockSignals(False)
            if hasattr(self, 'spin_lp_cy'):
                self.spin_lp_cy.blockSignals(True)
                self.spin_lp_cy.setValue(cy)
                self.spin_lp_cy.blockSignals(False)
            if hasattr(self, 'slider_lp_cy'):
                self.slider_lp_cy.blockSignals(True)
                self.slider_lp_cy.setValue(int(round(cy * 100.0)))
                self.slider_lp_cy.blockSignals(False)
            if hasattr(self, 'btn_lp_center_pipette'):
                self.btn_lp_center_pipette.setChecked(False)
            self._eyedropper_target = 'wb'
            self.log_message(
                f"[Cúpula 2D] Centro seleccionado en el lienzo: X={cx:.2f}, Y={cy:.2f}"
            )
            self.update_stretch_preview()
            self._commit_action()
            return

        if getattr(self, '_eyedropper_target', 'wb') == 'lp_color':
            coords = getattr(self.canvas, 'last_sampled_coords', None)
            if coords is not None and getattr(self, '_cache_ms_pre_lp_img', None) is not None:
                h_lp, w_lp = self._cache_ms_pre_lp_img.shape[:2]
                ix = int(np.clip(coords[0] * w_lp, 0, w_lp - 1))
                iy = int(np.clip(coords[1] * h_lp, 0, h_lp - 1))
                patch = self._cache_ms_pre_lp_img[max(0, iy - 2):min(h_lp, iy + 3), max(0, ix - 2):min(w_lp, ix + 3)]
                r, g, b = np.mean(patch, axis=(0, 1))[:3]

            max_c = max(1e-4, max(r, g, b))
            tint = (float(r / max_c), float(g / max_c), float(b / max_c))
            self.lp_custom_tint = tint
            self.lp_tint_type = "custom"
            if hasattr(self, 'panel_lp') and self.panel_lp is not None:
                self.panel_lp.set_custom_tint(tint[0], tint[1], tint[2])
            elif hasattr(self, 'combo_lp_tint'):
                idx = self.combo_lp_tint.findData("custom")
                if idx >= 0:
                    self.combo_lp_tint.blockSignals(True)
                    self.combo_lp_tint.setCurrentIndex(idx)
                    self.combo_lp_tint.blockSignals(False)
            if hasattr(self, 'btn_lp_color_pipette'):
                self.btn_lp_color_pipette.setChecked(False)
            self._eyedropper_target = 'wb'
            self.log_message(
                f"[Cúpula 2D] Tinte muestreado: RGB=({r:.3f}, {g:.3f}, {b:.3f}) ➜ Normalizado=({tint[0]:.2f}, {tint[1]:.2f}, {tint[2]:.2f})"
            )
            self.update_stretch_preview()
            self._commit_action()
            return

        r = max(1e-5, float(r))
        g = max(1e-5, float(g))
        b = max(1e-5, float(b))

        w_r = 1.0 / r
        w_g = 1.0 / g
        w_b = 1.0 / b
        w_mean = (w_r + w_g + w_b) / 3.0

        gain_r = w_r / w_mean
        gain_g = w_g / w_mean
        gain_b = w_b / w_mean

        # Solución de apply_white_balance:
        # gain_r - gain_b = temp
        # tint = 2.0 * (1.0 - gain_g)
        calc_temp = gain_r - gain_b
        calc_tint = 2.0 * (1.0 - gain_g)

        # Rango del slider (-1000 a +1000 con paso 0.001)
        clamped_temp = float(np.clip(calc_temp, -1.000, 1.000))
        clamped_tint = float(np.clip(calc_tint, -1.000, 1.000))

        temp_int = int(round(clamped_temp * 1000.0))
        tint_int = int(round(clamped_tint * 1000.0))

        self.slider_temp.setValue(temp_int)
        self.slider_tint.setValue(tint_int)

        if hasattr(self, 'btn_pipette'):
            self.btn_pipette.setChecked(False)

        self.log_message(
            f"[WB] Pipeta aplicada: Muestra RGB=({r:.3f}, {g:.3f}, {b:.3f}) ➜ "
            f"Temp={self.temp_val:+.3f}, Tinte={self.tint_val:+.3f}"
        )
