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


class EclipseBracketingMixin:
    """Gestión de bracketing, tabla, detección de limbo y geometría."""

    def log(self, message: str):
        log_hub.log("Eclipses", message)
        self.lbl_canvas_status.setText(message)

    def _set_geom_spin_values(self, cx: float, cy: float, r: float):
        """Asigna valores a los spinboxes bloqueando señales para no disparar eventos en bucle."""
        self.spin_cx.blockSignals(True)
        self.spin_cy.blockSignals(True)
        self.spin_radius.blockSignals(True)

        self.spin_cx.setValue(cx)
        self.spin_cy.setValue(cy)
        self.spin_radius.setValue(r)

        self.spin_cx.blockSignals(False)
        self.spin_cy.blockSignals(False)
        self.spin_radius.blockSignals(False)

        self._update_canvas_guide()

    def _update_canvas_guide(self):
        cx = self.spin_cx.value()
        cy = self.spin_cy.value()
        r = self.spin_radius.value()
        offset = self.spin_mask_offset.value() if hasattr(self, 'spin_mask_offset') else -2.5
        show = self.chk_show_guide.isChecked()

        # Si el lienzo tiene asignada una imagen proxy al 50%, escalamos la guía visual
        if getattr(self.canvas, "orig_f32", None) is not None and self.fused_hdr_img is not None:
            cw = self.canvas.orig_f32.shape[1]
            fw = self.fused_hdr_img.shape[1]
            if cw > 0 and fw > 0 and abs(cw - fw) > 5:
                scale = cw / fw
                cx *= scale
                cy *= scale
                r *= scale
                offset *= scale

        self.canvas.set_guide_params(cx, cy, r, show=show, mask_offset=offset)
        if hasattr(self, 'lbl_mask_r_disp'):
            self.lbl_mask_r_disp.setText(f"R_mask: {max(0.0, self.spin_radius.value() + (self.spin_mask_offset.value() if hasattr(self, 'spin_mask_offset') else -2.5)):.1f} px")

    def _on_mask_offset_changed(self):
        self._update_canvas_guide()

    def _get_active_geometry_for_image(self, base_img: np.ndarray) -> Tuple[float, float, float]:
        """Devuelve (cx, cy, r) de la imagen objetivo (fusión HDR recortada o toma individual)."""
        is_fused = (self.fused_hdr_img is not None and 
                    (base_img is self.fused_hdr_img or 
                     base_img is getattr(self, "proxy_hdr_img", None) or
                     (self.final_filtered_img is not None and base_img is self.final_filtered_img)))
        if is_fused:
            if getattr(self, "fused_hdr_geom", None) is not None:
                return float(self.fused_hdr_geom[0]), float(self.fused_hdr_geom[1]), float(self.fused_hdr_geom[2])
            return float(self.spin_cx.value()), float(self.spin_cy.value()), float(self.spin_radius.value())

        ref_f = self.bracketing_files[self.ref_file_idx] if (self.bracketing_files and 0 <= self.ref_file_idx < len(self.bracketing_files)) else None
        if ref_f and ref_f.get("cx") is not None:
            return float(ref_f["cx"]), float(ref_f["cy"]), float(ref_f["radius"])
        return float(self.spin_cx.value()), float(self.spin_cy.value()), float(self.spin_radius.value())

    def _on_mode_changed(self, mode_str: str = None):
        is_solar = self.mode_toggle.is_solar()
        self.grp_nrgf.setVisible(is_solar)
        mode_label = "Solar" if is_solar else "Lunar"
        self.log(f"Modo cambiado a: Eclipse {mode_label}")

        if is_solar:
            self.grp_hdr.set_title("3. Fusión HDR (Lineal 32-bit)")
            self.slider_asinh.setValue(35)
            if hasattr(self, "lbl_mode_badge"):
                self.lbl_mode_badge.setText("● Modo: Solar (HDR)")
                self.lbl_mode_badge.setStyleSheet(
                    f"background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 4px; padding: 2px 8px; color: {ACCENT_COBALT}; font-weight: bold; font-size: 12px;"
                )
        else:
            self.grp_hdr.set_title("3. Fusión HDR (Mertens Multiescala)")
            self.slider_asinh.setValue(0)
            if hasattr(self, "lbl_mode_badge"):
                self.lbl_mode_badge.setText("● Modo: Lunar (Mertens)")
                self.lbl_mode_badge.setStyleSheet(
                    f"background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 4px; padding: 2px 8px; color: {ACCENT_COBALT}; font-weight: bold; font-size: 12px;"
                )

    def add_bracketing_paths(self, paths: list):
        """Añade tomas a la serie de bracketing (Drag & Drop o diálogo) y detecta limbo de referencia."""
        if not paths:
            return

        existing_paths = {f["filepath"] for f in self.bracketing_files}
        new_paths = [p for p in paths if p not in existing_paths]
        if not new_paths:
            return

        total_new = len(new_paths)
        self.cached_aligned_data = None
        self._current_hdr_cache_key = None
        self.log(f"Cargando {total_new} ficheros de eclipse...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, total_new)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"Cargando ficheros... (%v/{total_new})")
        QApplication.processEvents()

        for idx, p in enumerate(new_paths):
            info = extract_exposure_info(p)
            info["cx"] = None
            info["cy"] = None
            info["radius"] = None
            info["shift_x"] = 0.0
            info["shift_y"] = 0.0
            info["is_ref"] = False
            self.bracketing_files.append(info)
            if (idx + 1) % 15 == 0 or idx == total_new - 1:
                self.progress_bar.setValue(idx + 1)
                if hasattr(self, 'canvas_footer'):
                    self.canvas_footer.set_progress(int((idx + 1) / total_new * 100), f"Cargando {idx + 1}/{total_new}")
                QApplication.processEvents()

        self.progress_bar.setFormat("Detectando limbo en toma de referencia...")
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(95, "Detectando limbo en referencia...")
        QApplication.processEvents()

        self.bracketing_files.sort(key=lambda x: x["exposure_s"])

        if self.bracketing_files:
            self.ref_file_idx = len(self.bracketing_files) // 2
            for i, f in enumerate(self.bracketing_files):
                f["is_ref"] = (i == self.ref_file_idx)

        # Auto-detectar en toma de referencia (exposición media) como ancla física segura y luego
        # refinar el radio único con la toma más corta que tenga señal de corona válida y no saturada.
        ref_f = self.bracketing_files[self.ref_file_idx]
        try:
            from core.eclipse import limb_signal_status
            mode = "solar" if self.rb_solar.isChecked() else "lunar"
            ref_img = load_image_as_float32(ref_f["filepath"])
            cx, cy, r = detect_eclipse_disk(ref_img, mode=mode, expected_radius=None)

            if mode == "solar" and len(self.bracketing_files) > 1 and r > 10.0:
                for cand in self.bracketing_files:
                    if cand is ref_f:
                        break
                    cand_img = load_image_as_float32(cand["filepath"])
                    too_dark, is_sat = limb_signal_status(cand_img)
                    if too_dark or is_sat:
                        continue
                    _, _, sr = detect_eclipse_disk(cand_img, mode=mode, expected_radius=None)
                    if 0.85 * r <= sr <= 1.15 * r:
                        if abs(sr - r) > 0.05:
                            cx, cy, r = detect_eclipse_disk(
                                ref_img, mode=mode, expected_radius=sr, expected_center=(cx, cy)
                            )
                        break

            ref_f["cx"] = cx
            ref_f["cy"] = cy
            ref_f["radius"] = r
            self.current_preview_img = ref_img
            self.canvas.set_image(ref_img)
            self._set_geom_spin_values(cx, cy, r)
            self.log(f"Limbo inicial detectado en referencia: ({cx:.1f}, {cy:.1f}), R={r:.1f}px")
        except Exception as e:
            self.log(f"Aviso en detección inicial: {e}")

        self._refresh_table()
        self.table_brack.selectRow(self.ref_file_idx)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.progress_bar.setVisible(False)
        self.log(f"Carga finalizada: se cargaron {total_new} tomas de bracketing (Total: {len(self.bracketing_files)}).")

    def _on_load_bracketing_clicked(self):
        filters = "Imágenes Astrofotográficas (*.arw *.cr2 *.cr3 *.nef *.dng *.raw *.tif *.tiff *.fits *.fit *.jpg *.jpeg);;Todos (*.*)"
        paths, _ = QFileDialog.getOpenFileNames(self, "Cargar Serie de Bracketing de Eclipse", "", filters)
        if not paths:
            return
        self.add_bracketing_paths(paths)

    def _on_clear_bracketing_clicked(self):
        self.bracketing_files.clear()
        if hasattr(self, "_blink_metadata_cache"):
            self._blink_metadata_cache.clear()
        self.ref_file_idx = 0
        self.cached_aligned_data = None
        self._current_hdr_cache_key = None
        self._refresh_table()
        self.current_preview_img = None
        self.raw_fused_hdr = None
        self.fused_hdr_img = None
        self.proxy_hdr_img = None
        self._current_is_proxy = False
        self.fused_hdr_geom = None
        self._viewing_fused = False
        self.final_filtered_img = None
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
        self.canvas.set_before_image(None)
        self.canvas.set_image(np.zeros((100, 100, 3), dtype=np.float32))
        self.log("Serie de bracketing vaciada.")

    def _refresh_table(self):
        sel_rows = self.table_brack.selectionModel().selectedRows()
        prev_idx = sel_rows[0].row() if sel_rows else self.ref_file_idx

        self.table_brack.blockSignals(True)
        self.table_brack.setRowCount(len(self.bracketing_files))

        for row, item in enumerate(self.bracketing_files):
            ref_txt = "● REF" if item.get("is_ref", False) else ""
            item_ref = QTableWidgetItem(ref_txt)
            item_ref.setTextAlignment(Qt.AlignCenter)
            if item.get("is_ref", False):
                item_ref.setForeground(QColor(ACCENT_COBALT))
                font = self.table_brack.font()
                font.setBold(True)
                item_ref.setFont(font)
            self.table_brack.setItem(row, 0, item_ref)

            self.table_brack.setItem(row, 1, QTableWidgetItem(item["filename"]))
            self.table_brack.setItem(row, 2, QTableWidgetItem(item["shutter_str"]))
            self.table_brack.setItem(row, 3, QTableWidgetItem(str(item["iso"])))

            if item.get("cx") is not None:
                center_str = f"{item['cx']:.1f}, {item['cy']:.1f}"
            else:
                center_str = "—"
            self.table_brack.setItem(row, 4, QTableWidgetItem(center_str))

            if item.get("cx") is not None and not item.get("is_ref", False):
                shift_str = f"{item['shift_x']:+.1f}, {item['shift_y']:+.1f}"
            elif item.get("is_ref", False):
                shift_str = "0.0, 0.0"
            else:
                shift_str = "—"
            item_shift = QTableWidgetItem(shift_str)
            item_shift.setTextAlignment(Qt.AlignCenter)
            self.table_brack.setItem(row, 5, item_shift)

            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk_item.setCheckState(Qt.Checked if item.get("is_included", True) else Qt.Unchecked)
            self.table_brack.setItem(row, 6, chk_item)

        self.table_brack.blockSignals(False)

        if 0 <= prev_idx < len(self.bracketing_files):
            self.table_brack.blockSignals(True)
            self.table_brack.selectRow(prev_idx)
            self.table_brack.blockSignals(False)

    def _on_table_brack_item_changed(self, item: QTableWidgetItem):
        if item.column() == 6:
            row = item.row()
            if 0 <= row < len(self.bracketing_files):
                self.bracketing_files[row]["is_included"] = (item.checkState() == Qt.Checked)

    def open_blink_viewer(self):
        """Abre el visor interactivo Blink para revisar tomas del bracketing de eclipse."""
        if not self.bracketing_files:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay tomas cargadas para inspeccionar en Visor Blink.")
            return

        from gui.dialog_blink import BlinkDialog

        file_list = [f["filepath"] for f in self.bracketing_files]
        excluded = {f["filepath"] for f in self.bracketing_files if not f.get("is_included", True)}

        curr_idx = 0
        rows = self.table_brack.selectionModel().selectedRows()
        if rows:
            curr_idx = rows[0].row()
        elif 0 <= self.ref_file_idx < len(self.bracketing_files):
            curr_idx = self.ref_file_idx

        limb_guides = {}
        if self.current_preview_img is not None:
            full_h, full_w = self.current_preview_img.shape[:2]
            if full_w > 0 and full_h > 0:
                for f in self.bracketing_files:
                    if f.get("cx") is not None and f.get("radius", 0) > 5:
                        limb_guides[f["filepath"]] = (
                            float(f["cx"]) / full_w,
                            float(f["cy"]) / full_h,
                            float(f["radius"]) / full_w,
                            float(f["radius"]) / full_h,
                        )

        if not hasattr(self, "_blink_metadata_cache"):
            self._blink_metadata_cache = {}
        for f in self.bracketing_files:
            fp = f["filepath"]
            if fp not in self._blink_metadata_cache:
                iso_v = f.get("iso")
                self._blink_metadata_cache[fp] = {
                    "exp": f.get("exposure_s"),
                    "exp_str": f.get("shutter_str", "—"),
                    "iso": iso_v,
                    "iso_str": str(iso_v) if iso_v else "—",
                    "timestamp": f.get("timestamp"),
                    "time_str": f.get("time_str", "—"),
                }

        dlg = BlinkDialog(
            file_list=file_list,
            excluded_files=excluded,
            current_index=curr_idx,
            limb_guides=limb_guides or None,
            metadata_cache=self._blink_metadata_cache,
            parent=self
        )
        dlg.exclusion_changed.connect(self._on_blink_exclusion_changed)
        dlg.selection_applied.connect(self._on_blink_selection_applied)
        dlg.exec()

    def _on_blink_exclusion_changed(self, filepath: str, is_included: bool):
        for row, f in enumerate(self.bracketing_files):
            if f["filepath"] == filepath:
                f["is_included"] = is_included
                item = self.table_brack.item(row, 6)
                if item:
                    self.table_brack.blockSignals(True)
                    item.setCheckState(Qt.Checked if is_included else Qt.Unchecked)
                    self.table_brack.blockSignals(False)
                break

    def _on_blink_selection_applied(self, excluded_set: set):
        self.table_brack.blockSignals(True)
        for row, f in enumerate(self.bracketing_files):
            f["is_included"] = (f["filepath"] not in excluded_set)
            item = self.table_brack.item(row, 6)
            if item:
                item.setCheckState(Qt.Checked if f["is_included"] else Qt.Unchecked)
        self.table_brack.blockSignals(False)

    def _recalculate_shifts(self):
        """Calcula los desplazamientos de cada toma respecto al centro de la referencia."""
        if not self.bracketing_files or self.ref_file_idx >= len(self.bracketing_files):
            return

        ref_item = self.bracketing_files[self.ref_file_idx]
        ref_cx = ref_item.get("cx")
        ref_cy = ref_item.get("cy")

        for i, f in enumerate(self.bracketing_files):
            if f.get("cx") is not None and ref_cx is not None:
                f["shift_x"] = float(ref_cx - f["cx"])
                f["shift_y"] = float(ref_cy - f["cy"])
            else:
                f["shift_x"] = 0.0
                f["shift_y"] = 0.0

    def _on_table_cell_double_clicked(self, row: int, col: int):
        self._set_reference_index(row)

    def _on_set_ref_clicked(self):
        rows = self.table_brack.selectionModel().selectedRows()
        if rows:
            self._set_reference_index(rows[0].row())

    def _set_reference_index(self, idx: int):
        if 0 <= idx < len(self.bracketing_files):
            self.ref_file_idx = idx
            for i, f in enumerate(self.bracketing_files):
                f["is_ref"] = (i == idx)
            self.cached_aligned_data = None
            self._current_hdr_cache_key = None
            self._recalculate_shifts()
            self._refresh_table()
            self.table_brack.selectRow(idx)
            self.log(f"Toma de referencia establecida: {self.bracketing_files[idx]['filename']}")

    def _display_single_preview(self, img: Optional[np.ndarray]):
        if img is None:
            return
        if hasattr(self, "chk_limb_autostretch") and self.chk_limb_autostretch.isChecked():
            p_lo, p_hi = np.percentile(img, [75.0, 99.8])
            norm = np.clip((img - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)
            vis = apply_asinh_stretch(norm, stretch_factor=60.0, shoulder_threshold=0.80)
            self.canvas.set_image(vis)
        else:
            self.canvas.set_image(img)

    def _on_limb_autostretch_toggled(self, _checked: bool):
        if not getattr(self, "_viewing_fused", False) and self.current_preview_img is not None:
            self._display_single_preview(self.current_preview_img)

    def _on_table_selection_changed(self):
        rows = self.table_brack.selectionModel().selectedRows()
        if not rows:
            return
        self._viewing_fused = False
        idx = rows[0].row()
        if 0 <= idx < len(self.bracketing_files):
            item = self.bracketing_files[idx]
            filepath = item["filepath"]
            try:
                img = load_image_as_float32(filepath)
                self.current_preview_img = img
                self._display_single_preview(img)

                if item.get("cx") is not None:
                    cx, cy, r = item["cx"], item["cy"], item["radius"]
                    self._set_geom_spin_values(cx, cy, r)
                else:
                    ref_f = self.bracketing_files[self.ref_file_idx]
                    if ref_f.get("cx") is not None:
                        cx, cy, r = ref_f["cx"], ref_f["cy"], ref_f["radius"]
                        self._set_geom_spin_values(cx, cy, r)

                self.log(f"Previsualizando ({idx+1}/{len(self.bracketing_files)}): {item['filename']} [{item['shutter_str']}]")

            except Exception as e:
                self.log(f"Error cargando previsualización: {e}")

    def _on_auto_detect_clicked(self):
        """Auto-detecta el limbo únicamente en la toma activa seleccionada."""
        rows = self.table_brack.selectionModel().selectedRows()
        if not rows or self.current_preview_img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Selecciona primero una toma para detectar su limbo.")
            return

        idx = rows[0].row()
        mode = "solar" if self.rb_solar.isChecked() else "lunar"
        self.log(f"Detectando limbo en toma activa ({mode})...")

        # Si la toma activa es la más corta o no hay otra referencia, calculamos el radio;
        # si existe un radio válido de una toma más corta/referencia, lo reutilizamos (one_moon_radius).
        ref_r = self.bracketing_files[self.ref_file_idx].get("radius")
        if idx == self.ref_file_idx and (ref_r is None or ref_r <= 10):
            expected_r = None
        else:
            short_rs = [
                f.get("radius")
                for f in sorted(self.bracketing_files, key=lambda x: x["exposure_s"])
                if f.get("radius") is not None and f.get("radius") > 10
            ]
            expected_r = short_rs[0] if short_rs else (ref_r if (ref_r is not None and ref_r > 10) else None)

        cx, cy, r = detect_eclipse_disk(self.current_preview_img, mode=mode, expected_radius=expected_r)

        self.bracketing_files[idx]["cx"] = cx
        self.bracketing_files[idx]["cy"] = cy
        self.bracketing_files[idx]["radius"] = r
        self.cached_aligned_data = None
        self._current_hdr_cache_key = None

        self._set_geom_spin_values(cx, cy, r)
        self._recalculate_shifts()
        self._refresh_table()
        self.log(f"Limbo detectado para {self.bracketing_files[idx]['filename']}: ({cx:.1f}, {cy:.1f}), R={r:.1f}px")

    def _on_refine_subpixel_clicked(self):
        """Ajuste fino de precisión milimétrica usando escaneo radial en el centro actual."""
        rows = self.table_brack.selectionModel().selectedRows()
        if not rows or self.current_preview_img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Selecciona primero una toma para refinar su limbo.")
            return

        idx = rows[0].row()
        mode = "solar" if self.rb_solar.isChecked() else "lunar"
        cx = self.spin_cx.value()
        cy = self.spin_cy.value()
        r = self.spin_radius.value()

        self.log("Refinando centro y radio del limbo con escáner radial subpíxel...")
        fcx, fcy, fr = refine_disk_subpixel(self.current_preview_img, cx, cy, r, mode=mode)

        self.bracketing_files[idx]["cx"] = fcx
        self.bracketing_files[idx]["cy"] = fcy
        self.bracketing_files[idx]["radius"] = fr
        self.cached_aligned_data = None
        self._current_hdr_cache_key = None

        self._set_geom_spin_values(fcx, fcy, fr)
        self._recalculate_shifts()
        self._refresh_table()
        self.log(f"Limbo refinado a subpíxel: ({fcx:.1f}, {fcy:.1f}), R={fr:.1f}px")

    def _on_detect_all_clicked(self):
        """Lanza la detección automática del limbo en todas las tomas del bracketing."""
        if self.worker is not None and self.worker.isRunning():
            return
        if not self.bracketing_files:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Carga tomas de bracketing antes de detectar el limbo.")
            return

        mode = "solar" if self.rb_solar.isChecked() else "lunar"
        files = [f["filepath"] for f in self.bracketing_files]

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.btn_detect_all.setEnabled(False)
        self.btn_fuse_hdr.setEnabled(False)
        self.btn_apply_filters.setEnabled(False)

        ref_r = self.bracketing_files[self.ref_file_idx].get("radius") if self.bracketing_files else None
        params = {
            "files": files,
            "exposures": [f["exposure_s"] for f in self.bracketing_files],
            "mode": mode,
            "ref_idx": self.ref_file_idx,
            "ref_r": ref_r
        }
        self.worker = EclipseWorker("batch_detect", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_pick_center_toggled(self, checked: bool):
        self.canvas.pick_center_mode = checked
        if checked:
            self.canvas.setCursor(Qt.CrossCursor)
            self.log("Haz clic en el canvas para posicionar el centro del eclipse en esta toma.")
        else:
            self.canvas.setCursor(Qt.ArrowCursor)

    def _on_center_picked(self, cx: float, cy: float):
        if getattr(self, "_viewing_fused", False):
            r = self.spin_radius.value()
            self.fused_hdr_geom = (float(cx), float(cy), float(r))
            self._set_geom_spin_values(cx, cy, r)
            self.btn_pick_center.setChecked(False)
            self.log(f"Centro de imagen fusionada HDR establecido por clic en: ({cx:.1f}, {cy:.1f})")
            return

        rows = self.table_brack.selectionModel().selectedRows()
        if rows:
            idx = rows[0].row()
            r = self.spin_radius.value()
            self.bracketing_files[idx]["cx"] = cx
            self.bracketing_files[idx]["cy"] = cy
            self.cached_aligned_data = None
            self._current_hdr_cache_key = None
            self._set_geom_spin_values(cx, cy, r)
            self._recalculate_shifts()
            self._refresh_table()

        self.btn_pick_center.setChecked(False)
        self.log(f"Centro establecido por clic en: ({cx:.1f}, {cy:.1f})")

    def _on_geom_spin_changed(self):
        self.cached_aligned_data = None
        self._current_hdr_cache_key = None

        if getattr(self, "_viewing_fused", False):
            self.fused_hdr_geom = (float(self.spin_cx.value()), float(self.spin_cy.value()), float(self.spin_radius.value()))
        else:
            rows = self.table_brack.selectionModel().selectedRows()
            if rows:
                idx = rows[0].row()
                self.bracketing_files[idx]["cx"] = self.spin_cx.value()
                self.bracketing_files[idx]["cy"] = self.spin_cy.value()
                self.bracketing_files[idx]["radius"] = self.spin_radius.value()
                self._recalculate_shifts()

                cx_str = f"{self.spin_cx.value():.1f}, {self.spin_cy.value():.1f}"
                if self.table_brack.item(idx, 4):
                    self.table_brack.item(idx, 4).setText(cx_str)

                for r in range(self.table_brack.rowCount()):
                    f = self.bracketing_files[r]
                    shift_str = "0.0, 0.0" if f.get("is_ref") else f"{f['shift_x']:+.1f}, {f['shift_y']:+.1f}"
                    if self.table_brack.item(r, 5):
                        self.table_brack.item(r, 5).setText(shift_str)

        self._update_canvas_guide()
