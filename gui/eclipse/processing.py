# gui/tab_eclipse.py
"""
gui/tab_eclipse.py - Pestaña dedicada al procesado avanzado de eclipses solares y lunares.

Permite:
1. Selección de modalidad: Solar (corona y protuberancias) vs. Lunar (umbra y penumbra).
2. Carga y gestión de series de bracketing de exposición (RAW, TIFF, FIT).
3. Detección automática del limbo solar/lunar POR CADA IMAGEN individual con escáner radial
   subpíxel inmune a protuberancias y perlas de Baily.
4. Botón de refinado subpíxel y control fino de centro/radio (paso de 0.5 px).
5. Cálculo de derivas (ΔX, ΔY) respecto a la toma de referencia.
6. Alineación afín Lanczos4 y Fusión HDR con estirado Asinh para levantar la corona externa.
7. Filtro NRGF con compuerta radial (Radial Gate) y alcance configurable para suprimir al 100%
   el ruido de fondo en el cielo exterior.
8. Realce de filamentos finos mediante filtro tangencial / bilateral enmascarado.
9. Transferencia directa de la imagen 32-bit al Revelador / Editor.
"""
import os
import tempfile
from typing import Tuple, List, Optional
import numpy as np
import cv2
import tifffile

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView,
    QProgressBar, QMessageBox, QGroupBox, QRadioButton, QSlider,
    QDoubleSpinBox, QSpinBox, QSplitter, QScrollArea, QCheckBox,
    QSizePolicy, QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog,
    QLineEdit, QTextEdit, QPlainTextEdit
)
from PySide6.QtCore import Qt, Signal, QThread, QPoint, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QPixmap, QImage, QCursor, QFont, QBrush, QKeySequence, QShortcut

from core.log_hub import log_hub
from core.i18n import translate_text

from gui.dialog_coronal_stack import CoronalStackDialog
from gui.widgets.viewer_toolbar import ViewerToolbar, CanvasFooterBar
from gui.widgets.split_view_helper import SplitViewHelper

from core.eclipse import (
    extract_exposure_info,
    detect_eclipse_disk,
    refine_disk_subpixel,
    register_frame_to_center,
    crop_frame_roi,
    align_eclipse_bracketing,
    fuse_hdr_bracketing,
    apply_asinh_stretch,
    apply_nrgf,
    apply_mgn,
    apply_coronal_highpass,
    display_detail_rings,
    apply_steerable_g2,
    apply_larson_sekanina,
    apply_swap_filter,
    compute_red_excess_mask,
    apply_nafe,
    apply_wow_edge_aware,
    apply_fnrgf,
    apply_dark_structure_enhancement,
    export_coronal_layers_psd
)
from core.stacking import load_image_as_float32
from core.icc_manager import save_tiff_with_icc
from core.config_manager import get_config_val
from concurrent.futures import ThreadPoolExecutor, as_completed
from gui.widgets.drop_widgets import DropTableWidget, collect_image_files_from_mime
from gui.theme import (
    ACCENT_COBALT, BG_CARD, BG_HOVER, BG_INPUT, BG_PANEL, BORDER_BASE, BORDER_HOVER, ON_PRIMARY, OVERLAY_WARN, STATUS_INFO, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, STYLE_TRANSFER_BTN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, apply_compact_table_style
)
from gui.icons import get_icon, get_svg_pixmap, ICON_COLOR_DEFAULT, ICON_COLOR_ACTIVE, ICON_COLOR_ACCENT
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.precision_slider import PrecisionSliderRow
from gui.widgets.export_button import ExportSplitButton



from gui.eclipse_worker import EclipseWorker, _dispatch_coronal_filter


class EclipseProcessingMixin:
    """Fusión HDR, filtros coronales, worker y exportación."""

    def _toggle_bypass_shortcut(self) -> None:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_bypass_tb') and self.btn_bypass_tb.isEnabled():
            self.btn_bypass_tb.setChecked(not self.btn_bypass_tb.isChecked())

    def _toggle_split_shortcut(self) -> None:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_split_view') and self.btn_split_view.isEnabled():
            self.btn_split_view.setChecked(not self.btn_split_view.isChecked())

    def _toggle_split_orientation_shortcut(self) -> None:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self, 'btn_split_orientation') and self.btn_split_orientation.isEnabled():
            self._on_toggle_split_orientation()

    def _on_bypass_tb_toggled(self, checked: bool) -> None:
        """Conmuta instantáneamente entre el HDR Base (A) y la imagen con filtros aplicados (B)."""
        if self.fused_hdr_img is None or self.final_filtered_img is None:
            return

        # Si la cortina interactiva está activa, desactivarla para evitar interferencia visual
        if checked and hasattr(self, 'btn_split_view') and self.btn_split_view.isChecked():
            self.btn_split_view.blockSignals(True)
            self.btn_split_view.setChecked(False)
            self.canvas.set_split_view_enabled(False)
            if hasattr(self, 'btn_split_orientation'):
                self.btn_split_orientation.setEnabled(False)
            self.btn_split_view.blockSignals(False)

        is_proxy = getattr(self, "_current_is_proxy", False)
        base_to_show = self.proxy_hdr_img if (is_proxy and getattr(self, "proxy_hdr_img", None) is not None) else self.fused_hdr_img

        if checked:
            self.canvas.set_image(base_to_show)
            self.btn_bypass_tb.setText("A: Base HDR" + (" [Proxy]" if is_proxy else ""))
            self.lbl_canvas_status.setText(f"Mostrando: Base HDR ({'Proxy 50%' if is_proxy else 'Nativo 1:1'}, Bypass activo)")
        else:
            self.canvas.set_image(self.final_filtered_img)
            self.btn_bypass_tb.setText("B: Filtrada" + (" [Proxy]" if is_proxy else " [1:1]"))
            self.lbl_canvas_status.setText(f"Mostrando: Filtros Coronales ({'Proxy 50%' if is_proxy else 'Nativo 1:1'})")

        self._update_canvas_guide()

    def _on_split_view_toggled(self, checked: bool) -> None:
        """Activa o desactiva la cortina divisoria interactiva Antes / Después."""
        if checked:
            # Desactivar bypass A/B si estaba activo
            if hasattr(self, 'btn_bypass_tb') and self.btn_bypass_tb.isChecked():
                self.btn_bypass_tb.blockSignals(True)
                self.btn_bypass_tb.setChecked(False)
                self.btn_bypass_tb.blockSignals(False)

            if self.final_filtered_img is not None:
                self.canvas.set_image(self.final_filtered_img)

            self._update_before_reference()
            self.canvas.set_split_view_enabled(True)
            self.btn_split_orientation.setEnabled(True)
            ori_txt = "Vertical" if self.canvas.split_helper.orientation == "vertical" else "Horizontal"
            self.lbl_canvas_status.setText(f"Cortina interactiva ({ori_txt}): Base HDR vs Filtros")
            self.log(f"Cortina comparadora activada ({ori_txt}). Arrastra la línea central o doble clic para centrar.")
        else:
            self.canvas.set_split_view_enabled(False)
            self.btn_split_orientation.setEnabled(False)
            self.lbl_canvas_status.setText("Listo.")
            self.canvas.update()
        self._update_canvas_guide()

    def _on_toggle_split_orientation(self) -> None:
        """Alterna entre orientación vertical y horizontal de la cortina."""
        new_ori = self.canvas.toggle_split_orientation()
        is_vert = (new_ori == "vertical")
        self.btn_split_orientation.setText("Vertical" if is_vert else "Horizontal")
        ori_txt = "Vertical (Izq/Der)" if is_vert else "Horizontal (Arr/Abj)"
        self.lbl_canvas_status.setText(f"Cortina interactiva: {ori_txt}")
        self.log(f"Orientación de cortina cambiada a: {ori_txt}")

    def _update_before_reference(self) -> None:
        """Sincroniza la imagen 'Antes' (Base HDR) en la escala correspondiente (Proxy 50% o Nativo 1:1)."""
        if self.fused_hdr_img is None:
            return
        is_proxy = getattr(self, "_current_is_proxy", False)
        base_ref = self.proxy_hdr_img if (is_proxy and getattr(self, "proxy_hdr_img", None) is not None) else self.fused_hdr_img
        self.canvas.set_before_image(base_ref)

    def _on_pick_center_tb_toggled(self, checked: bool) -> None:
        if hasattr(self, 'btn_pick_center') and self.btn_pick_center.isChecked() != checked:
            self.btn_pick_center.setChecked(checked)

    def _sync_pick_center_to_tb(self, checked: bool) -> None:
        if hasattr(self, 'btn_pick_center_tb') and self.btn_pick_center_tb.isChecked() != checked:
            self.btn_pick_center_tb.blockSignals(True)
            self.btn_pick_center_tb.setChecked(checked)
            self.btn_pick_center_tb.blockSignals(False)

    def _on_toggle_guide_tb(self, checked: bool) -> None:
        if hasattr(self, 'chk_show_guide') and self.chk_show_guide.isChecked() != checked:
            self.chk_show_guide.setChecked(checked)

    def _sync_guide_to_tb(self, checked: bool) -> None:
        if hasattr(self, 'btn_toggle_guide_tb') and self.btn_toggle_guide_tb.isChecked() != checked:
            self.btn_toggle_guide_tb.blockSignals(True)
            self.btn_toggle_guide_tb.setChecked(checked)
            self.btn_toggle_guide_tb.blockSignals(False)

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral izquierdo de controles de eclipses (Atajo: F7 o [)."""
        if not hasattr(self, 'left_panel'):
            return
        from gui.widgets.viewer_toolbar import toggle_collapsible_left_panel
        toggle_collapsible_left_panel(
            self, self.left_panel, getattr(self, 'splitter', None), getattr(self, 'toolbar', None), visible, 520
        )

    def keyPressEvent(self, event):
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key_Space, Qt.Key_Backslash):
            if hasattr(self, 'btn_bypass_tb') and self.btn_bypass_tb.isEnabled():
                self.btn_bypass_tb.setChecked(not self.btn_bypass_tb.isChecked())
                event.accept()
                return
        if event.key() in (Qt.Key_F7, Qt.Key_BracketLeft):
            self.toggle_left_panel()
            event.accept()
            return
        super().keyPressEvent(event)
        self.log("Módulo de Eclipses inicializado con escáner subpíxel y compuerta radial anti-ruido.")

    def _apply_styles(self) -> None:
        """Los estilos base provienen de gui.theme (Cosmic Dark Pro)."""
        pass

    def _get_prom_protect(self) -> float:
        if hasattr(self, "slider_highlight_shoulder"):
            return float(self.slider_highlight_shoulder.value()) / 100.0
        return 0.45

    def _on_asinh_slider_changed(self, _val: int = 0):
        factor = float(self.slider_asinh.value())
        self.lbl_asinh_val.setText(f"{int(factor)}x" if factor > 0 else "Lineal (1x)")

        if self.raw_fused_hdr is not None:
            self._viewing_fused = True
            prom_protect = self._get_prom_protect()
            white_pt = 1.0 + prom_protect * 5.0
            color_pres = 0.90 if prom_protect > 0.001 else 0.0
            self.fused_hdr_img = apply_asinh_stretch(
                self.raw_fused_hdr,
                stretch_factor=factor,
                shoulder_threshold=0.78,
                white_point=white_pt,
                color_preserve=color_pres
            )
            if self.fused_hdr_img.shape[0] >= 500 and self.fused_hdr_img.shape[1] >= 500:
                self.proxy_hdr_img = cv2.resize(self.fused_hdr_img, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            else:
                self.proxy_hdr_img = None
            self._current_is_proxy = False
            self.canvas.set_image(self.fused_hdr_img)
            if getattr(self, "fused_hdr_geom", None) is not None:
                self._set_geom_spin_values(*self.fused_hdr_geom)
            else:
                self._update_canvas_guide()

    def _on_fuse_hdr_clicked(self):
        if self.worker is not None and self.worker.isRunning():
            return
        active_files = []
        active_exposures = []
        active_centers = []
        active_ref_idx = 0

        for row in range(self.table_brack.rowCount()):
            chk = self.table_brack.item(row, 6)
            if chk and chk.checkState() == Qt.Checked:
                f_data = self.bracketing_files[row]
                if f_data.get("is_ref", False):
                    active_ref_idx = len(active_files)
                active_files.append(f_data["filepath"])
                active_exposures.append(f_data["exposure_s"])
                if f_data.get("cx") is not None:
                    active_centers.append((f_data["cx"], f_data["cy"], f_data["radius"]))
                else:
                    active_centers.append(None)

        if len(active_files) < 2:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Selecciona al menos 2 tomas activas para la fusión HDR.")
            return

        sat_thresh = self.slider_sat.value() / 100.0
        asinh_factor = float(self.slider_asinh.value())
        auto_align = self.chk_auto_align.isChecked()
        sub_sky = self.chk_sub_sky.isChecked()
        crop_roi = self.chk_crop_roi.isChecked()
        crop_size = int(self.combo_crop_size.currentData() or 3000)
        mode = "solar" if self.rb_solar.isChecked() else "lunar"

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.btn_fuse_hdr.setEnabled(False)
        self.btn_apply_filters.setEnabled(False)
        self.btn_detect_all.setEnabled(False)

        cache_centers_key = tuple(
            (round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2))
            if c is not None and len(c) >= 3 else None
            for c in active_centers
        )
        current_cache_key = (
            tuple(active_files),
            cache_centers_key,
            active_ref_idx,
            auto_align,
            crop_roi,
            crop_size
        )
        self._current_hdr_cache_key = current_cache_key

        params = {
            "files": active_files,
            "exposures": active_exposures,
            "centers": active_centers,
            "ref_idx": active_ref_idx,
            "auto_align": auto_align,
            "crop_roi": crop_roi,
            "crop_size": crop_size,
            "subtract_sky": sub_sky,
            "equalize_sky_gradient": self.chk_twilight_gradient.isChecked() if hasattr(self, 'chk_twilight_gradient') else False,
            "auto_wb_corona": self.chk_auto_wb.isChecked(),
            "gradual_handover": self.chk_gradual_handover.isChecked(),
            "match_frames": self.chk_match_frames.isChecked() if hasattr(self, 'chk_match_frames') else True,
            "reject_hot_pixels": self.chk_reject_hot_pixels.isChecked() if hasattr(self, 'chk_reject_hot_pixels') else True,
            "corona_warmth": float(self.slider_corona_warmth.value() / 100.0) if hasattr(self, 'slider_corona_warmth') else 0.0,
            "sky_temp": float(self.slider_sky_temp.value() / 100.0) if hasattr(self, 'slider_sky_temp') else 0.0,
            "sat_thresh": sat_thresh,
            "asinh_factor": asinh_factor,
            "prom_protect": self._get_prom_protect(),
            "mode": mode
        }

        if (self.cached_aligned_data is not None and 
            self.cached_aligned_data.get("key") == current_cache_key):
            params["cached_aligned_images"] = self.cached_aligned_data["aligned_images"]
            params["cached_final_centers"] = self.cached_aligned_data["final_centers"]
            params["cached_raw_centers"] = self.cached_aligned_data.get("raw_centers", self.cached_aligned_data["final_centers"])
            params["cached_shifts"] = self.cached_aligned_data["shifts"]
            params["cached_common_mask"] = self.cached_aligned_data.get("common_mask")
        elif self.cached_aligned_data is not None:
            self.cached_aligned_data = None
            import gc
            gc.collect()

        self.worker = EclipseWorker("hdr_fusion", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_filter_algo_changed(self):
        idx = self.combo_filter_algo.currentIndex()
        self.container_steerable.setVisible(idx == 0)
        self.container_mgn.setVisible(idx == 1)
        self.container_ls.setVisible(idx == 2)
        self.container_swap.setVisible(idx == 3)
        self.container_nrgf.setVisible(idx == 4)
        self.container_nafe.setVisible(idx == 5)
        self.container_wow.setVisible(idx == 6)
        self.container_fnrgf.setVisible(idx == 7)
        self.chk_detail_rings.setVisible(idx in (0, 2, 4, 6, 7))

    def _on_proxy_preview_toggled(self, checked: bool):
        if checked:
            self.btn_apply_filters.setText("APLICAR FILTROS (VISTA PREVIA 50%)")
        else:
            self.btn_apply_filters.setText("APLICAR FILTROS DE CORONA (1:1)")

    def _on_apply_filters_btn_clicked(self):
        use_proxy = self.chk_proxy_preview.isChecked() if hasattr(self, 'chk_proxy_preview') else False
        self._on_apply_filters_clicked(use_proxy=use_proxy)

    def _on_render_full_clicked(self):
        self._on_apply_filters_clicked(use_proxy=False)

    def _on_apply_filters_clicked(self, use_proxy: bool = True):
        if self.worker is not None and self.worker.isRunning():
            return
        base_img = self.fused_hdr_img if self.fused_hdr_img is not None else self.current_preview_img
        if base_img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen cargada o fusionada sobre la cual aplicar filtros.")
            return

        cx, cy, r = self._get_active_geometry_for_image(base_img)

        if r <= 5:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Define o auto-detecta el radio del limbo antes de aplicar los filtros.")
            return

        h_orig, w_orig = base_img.shape[:2]
        is_proxy = use_proxy and (h_orig >= 500 and w_orig >= 500)
        scale = 0.5 if is_proxy else 1.0

        if is_proxy:
            expected_shape = (int(round(h_orig * 0.5)), int(round(w_orig * 0.5)))
            if (self.proxy_hdr_img is None or self.proxy_hdr_img.shape[:2] != expected_shape):
                self.proxy_hdr_img = cv2.resize(base_img, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            proc_img = self.proxy_hdr_img
            proc_cx = cx * scale
            proc_cy = cy * scale
            proc_r = r * scale
        else:
            proc_img = base_img
            proc_cx = cx
            proc_cy = cy
            proc_r = r

        idx = self.combo_filter_algo.currentIndex()
        reach = 3.5
        if idx == 0:
            filter_type = "steerable_g2"
            blend = self.slider_blend_g2.value() / 100.0
            reach = self.slider_reach_g2.value() / 10.0
        elif idx == 1:
            filter_type = "mgn"
            blend = self.slider_blend.value() / 100.0
            reach = 3.5
        elif idx == 2:
            filter_type = "larson_sekanina"
            blend = self.slider_blend_ls.value() / 100.0
            reach = self.slider_reach_ls.value() / 10.0
        elif idx == 3:
            filter_type = "swap"
            blend = self.slider_blend_swap.value() / 100.0
            reach = 3.5
        elif idx == 4:
            filter_type = "nrgf"
            blend = self.slider_blend_nrgf.value() / 100.0
            reach = self.slider_reach.value() / 10.0
        elif idx == 5:
            filter_type = "nafe"
            blend = self.slider_blend_nafe.value() / 100.0
            reach = 3.5
        elif idx == 6:
            filter_type = "wow"
            blend = self.slider_blend_wow.value() / 100.0
            reach = 3.5
        elif idx == 7:
            filter_type = "fnrgf"
            blend = self.slider_blend_fnrgf.value() / 100.0
            reach = self.slider_reach_fnrgf.value() / 10.0
        else:
            filter_type = "wow"
            blend = self.slider_blend_wow.value() / 100.0
            reach = 3.5

        bin_px = self.spin_bin_px.value()
        robust = self.rb_robust.isChecked()
        mgn_k = self.slider_mgn_k.value() / 100.0
        mgn_gamma = self.slider_mgn_gamma.value() / 10.0
        mgn_noise_floor = self.slider_mgn_noise_floor.value() / 1000.0
        use_hp = self.chk_highpass.isChecked()
        hp_strength = (self.slider_hp.value() / 100.0) if use_hp else 0.0

        use_dark = self.chk_dark_structure.isChecked() if hasattr(self, 'chk_dark_structure') else False
        dark_amount = (self.slider_dark_amount.value() / 100.0) if use_dark else 0.0
        dark_protect_prom = self.chk_dark_protect_prom.isChecked() if hasattr(self, 'chk_dark_protect_prom') else True

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.btn_apply_filters.setEnabled(False)
        if hasattr(self, 'btn_render_full'):
            self.btn_render_full.setEnabled(False)
        self.btn_fuse_hdr.setEnabled(False)
        self.btn_detect_all.setEnabled(False)
        if hasattr(self, 'btn_bypass_tb'):
            self.btn_bypass_tb.setEnabled(False)
        if hasattr(self, 'btn_split_view'):
            self.btn_split_view.setEnabled(False)
            self.btn_split_view.blockSignals(True)
            self.btn_split_view.setChecked(False)
            self.btn_split_view.blockSignals(False)
            self.canvas.set_split_view_enabled(False)
        if hasattr(self, 'btn_split_orientation'):
            self.btn_split_orientation.setEnabled(False)

        offset = (self.spin_mask_offset.value() if hasattr(self, 'spin_mask_offset') else -2.5) * scale
        mask_radius = max(1.0, proc_r + offset)

        params = {
            "image": proc_img,
            "cx": proc_cx,
            "cy": proc_cy,
            "radius": proc_r,
            "mask_radius": mask_radius,
            "mask_offset": offset,
            "scale": scale,
            "is_proxy": is_proxy,
            "filter_type": filter_type,
            "mgn_k": mgn_k,
            "mgn_gamma": mgn_gamma,
            "mgn_noise_floor": mgn_noise_floor,
            "mgn_chroma_denoise": float(self.slider_mgn_chroma_denoise.value()),
            "bin_px": bin_px,
            "robust": robust,
            "blend": blend,
            "reach": reach,
            "use_highpass": use_hp,
            "hp_strength": hp_strength,
            "use_dark_structure": use_dark,
            "dark_amount": dark_amount,
            "dark_protect_prominences": dark_protect_prom,
            "use_detail_rings": self.chk_detail_rings.isChecked(),
            "use_inner_limit": self.chk_inner_limit.isChecked() if hasattr(self, 'chk_inner_limit') else True,
            "mgn_edges": "unbiased" if (not hasattr(self, 'chk_mgn_unbiased') or self.chk_mgn_unbiased.isChecked()) else "classic",
            "ls_delta_theta": self.spin_ls_dtheta.value(),
            "ls_protect_prominences": self.chk_ls_prominences.isChecked(),
            "swap_window_deg": self.spin_swap_window.value(),
            "swap_c0": self.spin_swap_c0.value(),
            "nrgf_partial_annuli": "chain" if self.chk_nrgf_chain.isChecked() else "observed",
            "nafe_sigma": self.spin_nafe_sigma.value(),
            "nafe_use_overlay": self.chk_nafe_overlay.isChecked(),
            "wow_scales": self.spin_wow_scales.value(),
            "wow_guided": self.chk_wow_guided.isChecked(),
            "fnrgf_order": self.spin_fnrgf_order.value() if hasattr(self, 'spin_fnrgf_order') else 4,
        }

        self.worker = EclipseWorker("apply_filters", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_export_psd_clicked(self, out_path: Optional[str] = None):
        base_img = self.fused_hdr_img if self.fused_hdr_img is not None else self.current_preview_img
        if base_img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen cargada o fusionada para exportar como PSD.")
            return

        cx, cy, r = self._get_active_geometry_for_image(base_img)

        if r <= 5:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Define o auto-detecta el radio del limbo antes de exportar PSD.")
            return

        if not out_path:
            default_dir = get_config_val("export_dir", os.getcwd())
            os.makedirs(default_dir, exist_ok=True)
            default_path = os.path.join(default_dir, "eclipse_coronal_layers.psd")
            out_path, _ = QFileDialog.getSaveFileName(
                self,
                "Exportar PSD Multicapa de Corona Solar",
                default_path,
                "Archivos PSD (*.psd)"
            )
            if not out_path:
                return

        out_path = os.path.abspath(os.path.normpath(str(out_path).strip()))
        if not out_path.lower().endswith(".psd"):
            out_path += ".psd"

        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError as err:
                QMessageBox.critical(
                    self, "Error de Exportación",
                    f"No se puede sobreescribir el archivo destino porque está abierto en otro programa:\n{out_path}\n\nDetalle: {err}"
                )
                return

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(10)
        self.log(f"Iniciando exportación de PSD multicapa coronal a {os.path.basename(out_path)}...")

        params = {
            "filepath": out_path,
            "base_image": base_img,
            "cx": cx,
            "cy": cy,
            "radius": r,
            "depth": 16
        }

        self.worker = EclipseWorker("export_coronal_psd", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_worker_progress(self, val: int, msg: str):
        self.progress_bar.setValue(val)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(val, msg)
        self.log(msg)

    def _on_worker_finished(self, result: object, task_type: str):
        self.progress_bar.setVisible(False)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.btn_detect_all.setEnabled(True)
        self.btn_fuse_hdr.setEnabled(True)
        self.btn_apply_filters.setEnabled(True)
        if hasattr(self, 'btn_render_full'):
            self.btn_render_full.setEnabled(True)

        if task_type == "batch_detect":
            self.cached_aligned_data = None
            self._current_hdr_cache_key = None
            ref_det = result[self.ref_file_idx] if (0 <= self.ref_file_idx < len(result)) else None
            ref_cx = ref_det[0] if ref_det is not None else None
            ref_cy = ref_det[1] if ref_det is not None else None
            ref_r = ref_det[2] if (ref_det is not None and ref_det[2] > 10) else None
            outliers = []

            for i, (cx, cy, r) in enumerate(result):
                if i < len(self.bracketing_files):
                    self.bracketing_files[i]["cx"] = cx
                    self.bracketing_files[i]["cy"] = cy
                    self.bracketing_files[i]["radius"] = r
                    if i != self.ref_file_idx and ref_r is not None:
                        r_err = abs(r - ref_r) / ref_r
                        shift_d = np.hypot(cx - ref_cx, cy - ref_cy)
                        if r_err > 0.025 or shift_d > max(0.35 * ref_r, 80.0):
                            self.bracketing_files[i]["is_included"] = False
                            outliers.append(self.bracketing_files[i]["filename"])
            self._recalculate_shifts()

            rows = self.table_brack.selectionModel().selectedRows()
            sel_idx = rows[0].row() if rows else self.ref_file_idx
            if sel_idx < 0 or sel_idx >= len(self.bracketing_files):
                sel_idx = 0

            self._refresh_table()
            self.table_brack.selectRow(sel_idx)

            f_data = self.bracketing_files[sel_idx]
            if f_data.get("cx") is not None:
                self._set_geom_spin_values(f_data["cx"], f_data["cy"], f_data["radius"])
                try:
                    img = load_image_as_float32(f_data["filepath"])
                    self.current_preview_img = img
                    self._display_single_preview(img)
                except Exception:
                    pass
                self._update_canvas_guide()

            if outliers:
                self.log(f"Aviso: {len(outliers)} toma(s) desmarcadas (USAR=False) por desviación respecto a REF: {', '.join(outliers)}")
            self.log("Detección de limbo en lote completada. Desplazamientos calculados.")

        elif task_type == "hdr_fusion":
            self._viewing_fused = True
            self.raw_fused_hdr = result["hdr_raw"]
            self.fused_hdr_img = result["hdr_image"]
            if self.fused_hdr_img.shape[0] >= 500 and self.fused_hdr_img.shape[1] >= 500:
                self.proxy_hdr_img = cv2.resize(self.fused_hdr_img, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            else:
                self.proxy_hdr_img = None
            self._current_is_proxy = False
            self.canvas.set_image(self.fused_hdr_img)

            raw_centers = result.get("raw_centers", result["centers"])
            final_centers = result["centers"]
            shifts = result["shifts"]
            ref_idx = result.get("ref_idx", self.ref_file_idx)

            for i, rc in enumerate(raw_centers):
                if i < len(self.bracketing_files) and rc is not None and len(rc) >= 3:
                    self.bracketing_files[i]["cx"] = rc[0]
                    self.bracketing_files[i]["cy"] = rc[1]
                    self.bracketing_files[i]["radius"] = rc[2]
                    self.bracketing_files[i]["shift_x"] = shifts[i][0]
                    self.bracketing_files[i]["shift_y"] = shifts[i][1]

            self._refresh_table()

            fused_geom = result.get("fused_geom")
            if fused_geom is None and ref_idx < len(final_centers):
                fused_geom = final_centers[ref_idx]

            if fused_geom is not None and len(fused_geom) >= 3:
                self.fused_hdr_geom = (float(fused_geom[0]), float(fused_geom[1]), float(fused_geom[2]))
                self._set_geom_spin_values(fused_geom[0], fused_geom[1], fused_geom[2])
            else:
                ref_f = self.bracketing_files[self.ref_file_idx] if (self.bracketing_files and 0 <= self.ref_file_idx < len(self.bracketing_files)) else None
                if ref_f and ref_f.get("cx") is not None:
                    self.fused_hdr_geom = (float(ref_f["cx"]), float(ref_f["cy"]), float(ref_f["radius"]))
                    self._set_geom_spin_values(ref_f["cx"], ref_f["cy"], ref_f["radius"])

            if "aligned_images" in result:
                aligned_list = result["aligned_images"]
                total_bytes = sum(getattr(im, "nbytes", 0) for im in aligned_list if im is not None)
                if total_bytes <= 3 * 1024 ** 3:
                    cache_raw_key = tuple(
                        (round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2))
                        if c is not None and len(c) >= 3 else None
                        for c in raw_centers
                    )
                    worker_params = getattr(self.worker, "params", {}) if self.worker else {}
                    saved_cache_key = (
                        tuple(worker_params.get("files", [])),
                        cache_raw_key,
                        worker_params.get("ref_idx", 0),
                        worker_params.get("auto_align", True),
                        worker_params.get("crop_roi", False),
                        int(worker_params.get("crop_size", 3000))
                    )
                    self.cached_aligned_data = {
                        "key": saved_cache_key,
                        "aligned_images": aligned_list,
                        "final_centers": final_centers,
                        "raw_centers": raw_centers,
                        "fused_geom": self.fused_hdr_geom,
                        "shifts": shifts,
                        "common_mask": result.get("common_mask"),
                    }
                    self._current_hdr_cache_key = saved_cache_key
                else:
                    self.cached_aligned_data = None
                    self._current_hdr_cache_key = None
                    self.log(f"Caché de alineación omitida ({total_bytes / (1024**3):.1f} GB > 3.0 GB) para liberar RAM. Activa 'Recorte ROI' si deseas cachear tomas alineadas.")

            if result.get("was_cached", False):
                self.log("Fusión HDR finalizada instantáneamente (utilizando tomas alineadas en memoria caché).")
            else:
                self.log("Fusión HDR finalizada con alineación subpíxel y estirado Asinh.")

            if hasattr(self, 'btn_bypass_tb'):
                self.btn_bypass_tb.setEnabled(False)
                self.btn_bypass_tb.blockSignals(True)
                self.btn_bypass_tb.setChecked(False)
                self.btn_bypass_tb.setText("Comparar A/B")
                self.btn_bypass_tb.blockSignals(False)
            if hasattr(self, 'btn_split_view'):
                self.btn_split_view.setEnabled(False)
                self.btn_split_view.blockSignals(True)
                self.btn_split_view.setChecked(False)
                self.btn_split_view.blockSignals(False)
                self.canvas.set_split_view_enabled(False)
            if hasattr(self, 'btn_split_orientation'):
                self.btn_split_orientation.setEnabled(False)

        elif task_type == "apply_filters":
            self._viewing_fused = True
            self.final_filtered_img = result
            is_proxy = self.worker.params.get("is_proxy", False) if self.worker else False
            self._current_is_proxy = is_proxy
            self.canvas.set_image(result)
            self._update_canvas_guide()
            if hasattr(self, 'btn_bypass_tb'):
                self.btn_bypass_tb.setEnabled(True)
                self.btn_bypass_tb.blockSignals(True)
                self.btn_bypass_tb.setChecked(False)
                self.btn_bypass_tb.setText("B: Filtrada" + (" [Proxy]" if is_proxy else " [1:1]"))
                self.btn_bypass_tb.blockSignals(False)
            if hasattr(self, 'btn_split_view'):
                self.btn_split_view.setEnabled(True)
                self.btn_split_view.blockSignals(True)
                self.btn_split_view.setChecked(False)
                self.btn_split_view.blockSignals(False)
            if hasattr(self, 'btn_split_orientation'):
                self.btn_split_orientation.setEnabled(False)
            self._update_before_reference()
            status_tag = "[Proxy 50%]" if is_proxy else "[Nativo 1:1]"
            self.lbl_canvas_status.setText(f"Mostrando: Filtros Coronales {status_tag}")
            self.log(f"Filtros de corona aplicados {status_tag} con compuerta radial.")

        elif task_type == "export_coronal_psd":
            filepath, desc = result
            self.log(f"✓ {desc}")
            if hasattr(self, 'canvas_footer'):
                self.canvas_footer.set_progress(100, f"PSD guardado: {os.path.basename(filepath)}")

        elif task_type == "compute_coronal_stack":
            base_path, computed_layers = result
            self.log(f"✓ Multicapa coronal procesada: transfiriendo {len(computed_layers)} capas al Revelador...")
            self.export_coronal_stack_to_developer.emit(base_path, computed_layers)

        if hasattr(self, 'btn_send_coronal_stack_to_dev'):
            self.btn_send_coronal_stack_to_dev.setEnabled(True)

    def _on_worker_error(self, err_msg: str):
        self.progress_bar.setVisible(False)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.btn_detect_all.setEnabled(True)
        self.btn_fuse_hdr.setEnabled(True)
        self.btn_apply_filters.setEnabled(True)
        if hasattr(self, 'btn_render_full'):
            self.btn_render_full.setEnabled(True)
        if hasattr(self, 'btn_send_coronal_stack_to_dev'):
            self.btn_send_coronal_stack_to_dev.setEnabled(True)
        QMessageBox.critical(self, "Error de Procesado", err_msg)
        self.log(f"ERROR: {err_msg}")

    def _get_best_current_image(self) -> np.ndarray:
        if self.final_filtered_img is not None:
            return self.final_filtered_img
        if self.fused_hdr_img is not None:
            return self.fused_hdr_img
        return self.current_preview_img

    def _on_save_image_clicked(self, force_format: Optional[str] = None):
        """Abre el diálogo unificado de guardado permitiendo elegir formato por filtro o extensión."""
        img = self._get_best_current_image()
        if img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen disponible para guardar.")
            return

        from gui.export_utils import ask_export_path, save_flat_image
        default_dir = get_config_val("export_dir", os.getcwd())
        default_base = "eclipse_coronal" if force_format == "psd" else "eclipse_procesado"
        chosen = ask_export_path(
            self,
            "Guardar Imagen de Eclipse",
            default_base=default_base,
            force_format=force_format,
            psd_label="PSD Multicapa Coronal (*.psd)",
            default_dir=default_dir,
            default_format="tiff16",
        )
        if not chosen:
            return
        path, fmt = chosen

        # PSD Multicapa coronal
        if fmt == "psd":
            self._on_export_psd_clicked(out_path=path)
            return

        # Si la imagen a guardar proviene de un proxy 50%, advertir al usuario para máxima calidad
        if getattr(self, "_current_is_proxy", False):
            resp = QMessageBox.question(
                self,
                "Aviso de Previsualización Proxy (50%)",
                "La imagen actual en el visor es un borrador Proxy al 50%.\n\n"
                "Para obtener la máxima resolución nativa (1:1), se recomienda generar primero el 'RENDER FINAL 1:1'.\n\n"
                "¿Deseas cancelar el guardado para pulsar 'RENDER FINAL 1:1' primero?\n"
                "(Pulsa 'Sí' para volver y hacer Render 1:1, o 'No' para continuar guardando el proxy al 50%).",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes
            )
            if resp == QMessageBox.Yes:
                return

        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError as err:
                QMessageBox.critical(
                    self, "Error de Exportación",
                    f"No se puede sobreescribir el archivo destino porque está abierto en otro programa:\n{path}\n\nDetalle: {err}"
                )
                return

        try:
            desc = save_flat_image(path, img, fmt)
            self.log(f"Imagen guardada exitosamente ({desc}): {path}")
            if hasattr(self, 'canvas_footer'):
                self.canvas_footer.set_progress(100, f"Imagen guardada: {os.path.basename(path)}")
        except Exception as e:
            self.log(f"ERROR al guardar imagen: {e}")
            QMessageBox.critical(self, "Error de Exportación", f"No se pudo guardar la imagen:\n{e}")

    def _on_export_web_clicked(self):
        """Abre el diálogo modal de exportación optimizada para Web y Redes Sociales."""
        img = self._get_best_current_image()
        if img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen disponible para exportar.")
            return

        from gui.dialog_web_export import WebExportDialog, extract_exif_bytes
        ref_path = None
        if hasattr(self, 'bracketing_files') and self.bracketing_files:
            idx = getattr(self, 'ref_file_idx', 0)
            if 0 <= idx < len(self.bracketing_files):
                ref_path = self.bracketing_files[idx].get("filepath")
            elif self.bracketing_files:
                ref_path = self.bracketing_files[0].get("filepath")

        exif_bytes = extract_exif_bytes(ref_path) if ref_path else None
        base_name = os.path.splitext(os.path.basename(ref_path))[0] if ref_path else "eclipse_procesado"

        dlg = WebExportDialog(
            image_buffer=img,
            default_filename=base_name,
            exif_bytes=exif_bytes,
            source_colorspace="srgb",
            parent=self,
        )
        dlg.exec()

    def _on_send_to_developer_clicked(self):
        img = self._get_best_current_image()
        if img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen disponible para transferir.")
            return

        out_dir = os.path.join(os.getcwd(), "exportaciones")
        os.makedirs(out_dir, exist_ok=True)
        temp_path = os.path.join(out_dir, "eclipse_processed_32bit.tif")

        try:
            photometric = 'minisblack' if img.ndim == 2 else 'rgb'
            out_img = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
            save_tiff_with_icc(temp_path, out_img, compression='zlib', photometric=photometric)
            self.log("Transfiriendo imagen 32-bit al Revelador...")
            self.export_to_developer.emit(temp_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error transfiriendo al Revelador: {e}")

    def _on_send_coronal_stack_clicked(self):
        base_img = self.fused_hdr_img if self.fused_hdr_img is not None else self.current_preview_img
        if base_img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen cargada o fusionada para transferir.")
            return

        cx, cy, r = self._get_active_geometry_for_image(base_img)

        if r <= 5:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Define o auto-detecta el centro y radio del limbo antes de transferir.")
            return

        dlg = CoronalStackDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return

        selected_configs = dlg.get_selected_layers()
        if not selected_configs:
            # Si no seleccionó ninguna capa ráster adicional, transferir sólo la base
            self._on_send_to_developer_clicked()
            return

        out_dir = os.path.join(os.getcwd(), "exportaciones")
        os.makedirs(out_dir, exist_ok=True)
        out_base_path = os.path.join(out_dir, "eclipse_hdr_base_32bit.tif")

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(5)
        self.btn_detect_all.setEnabled(False)
        self.btn_fuse_hdr.setEnabled(False)
        self.btn_apply_filters.setEnabled(False)
        if hasattr(self, 'btn_send_coronal_stack_to_dev'):
            self.btn_send_coronal_stack_to_dev.setEnabled(False)

        self.log(f"Iniciando cálculo de {len(selected_configs)} capas coronales para el Revelador...")

        offset = self.spin_mask_offset.value() if hasattr(self, 'spin_mask_offset') else -2.5
        mask_radius = max(1.0, r + offset)

        filter_params = {
            "use_detail_rings": self.chk_detail_rings.isChecked(),
            "use_inner_limit": self.chk_inner_limit.isChecked() if hasattr(self, 'chk_inner_limit') else True,
            "mgn_edges": "unbiased" if (not hasattr(self, 'chk_mgn_unbiased') or self.chk_mgn_unbiased.isChecked()) else "classic",
            "bin_px": self.spin_bin_px.value(),
            "robust": self.rb_robust.isChecked(),
            "mgn_k": self.slider_mgn_k.value() / 100.0,
            "mgn_gamma": self.slider_mgn_gamma.value() / 10.0,
            "mgn_noise_floor": self.slider_mgn_noise_floor.value() / 1000.0,
            "mgn_chroma_denoise": float(self.slider_mgn_chroma_denoise.value()),
            "mgn_blend": self.slider_blend.value() / 100.0,
            "g2_blend": self.slider_blend_g2.value() / 100.0,
            "g2_reach": self.slider_reach_g2.value() / 10.0,
            "ls_blend": self.slider_blend_ls.value() / 100.0,
            "ls_reach": self.slider_reach_ls.value() / 10.0,
            "ls_delta_theta": self.spin_ls_dtheta.value(),
            "ls_protect_prominences": self.chk_ls_prominences.isChecked(),
            "swap_blend": self.slider_blend_swap.value() / 100.0,
            "swap_window_deg": self.spin_swap_window.value(),
            "swap_c0": self.spin_swap_c0.value(),
            "nrgf_blend": self.slider_blend_nrgf.value() / 100.0,
            "nrgf_reach": self.slider_reach.value() / 10.0,
            "nrgf_partial_annuli": "chain" if self.chk_nrgf_chain.isChecked() else "observed",
            "fnrgf_blend": self.slider_blend_fnrgf.value() / 100.0,
            "fnrgf_reach": self.slider_reach_fnrgf.value() / 10.0,
            "fnrgf_order": self.spin_fnrgf_order.value() if hasattr(self, 'spin_fnrgf_order') else 4,
            "nafe_blend": self.slider_blend_nafe.value() / 100.0,
            "nafe_sigma": self.spin_nafe_sigma.value(),
            "nafe_use_overlay": self.chk_nafe_overlay.isChecked(),
            "wow_blend": self.slider_blend_wow.value() / 100.0,
            "wow_scales": self.spin_wow_scales.value(),
            "wow_guided": self.chk_wow_guided.isChecked(),
            "dark_amount": self.slider_dark_amount.value() / 100.0 if hasattr(self, 'slider_dark_amount') else 0.40,
            "dark_protect_prominences": self.chk_dark_protect_prom.isChecked() if hasattr(self, 'chk_dark_protect_prom') else True,
        }

        params = {
            "base_image": base_img,
            "cx": cx,
            "cy": cy,
            "radius": r,
            "mask_radius": mask_radius,
            "mask_offset": offset,
            "selected_configs": selected_configs,
            "out_base_path": out_base_path,
            "filter_params": filter_params,
        }

        self.worker = EclipseWorker("compute_coronal_stack", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    @property
    def mode(self) -> str:
        if hasattr(self, 'rb_solar') and self.rb_solar is not None:
            return "solar" if self.rb_solar.isChecked() else "lunar"
        return "solar"
