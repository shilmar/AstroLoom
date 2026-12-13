# tests/test_blink_dialog_phase1.py
"""Pruebas unitarias para las mejoras de BlinkCanvas y BlinkDialog (Fase 1)."""
import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QMouseEvent

from gui.dialog_blink import BlinkCanvas, BlinkDialog
from tests.conftest import close_widget


def test_blink_canvas_initial_state(qapp):
    canvas = BlinkCanvas()
    try:
        assert canvas._fit_mode is True
        assert canvas._zoom_scale == 1.0
        assert canvas._pan_offset == QPointF(0.0, 0.0)
    finally:
        close_widget(canvas, qapp)


def test_blink_canvas_set_image(qapp):
    canvas = BlinkCanvas()
    try:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        canvas.set_image(img)
        assert canvas._pixmap is not None
        assert canvas._pixmap.width() == 100
        assert canvas._pixmap.height() == 100
    finally:
        close_widget(canvas, qapp)


def test_blink_canvas_double_click_toggle_1to1(qapp):
    canvas = BlinkCanvas()
    try:
        canvas.resize(500, 500)
        img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        canvas.set_image(img)

        evt = QMouseEvent(
            QMouseEvent.MouseButtonDblClick,
            QPointF(250.0, 250.0),
            QPointF(250.0, 250.0),
            Qt.LeftButton,
            Qt.LeftButton,
            Qt.NoModifier
        )
        canvas.mouseDoubleClickEvent(evt)
        assert canvas._fit_mode is False
        assert canvas._zoom_scale == 1.0

        canvas.mouseDoubleClickEvent(evt)
        assert canvas._fit_mode is True
        assert canvas._zoom_scale == 1.0
        assert canvas._pan_offset == QPointF(0.0, 0.0)
    finally:
        close_widget(canvas, qapp)


def test_blink_dialog_phase1_components(qapp, tmp_path):
    f1 = tmp_path / "frame_001.fits"
    f2 = tmp_path / "frame_002.fits"
    f3 = tmp_path / "frame_003.fits"
    f1.write_text("dummy")
    f2.write_text("dummy")
    f3.write_text("dummy")

    file_list = [str(f1), str(f2), str(f3)]
    meta_cache = {
        str(f1): {"exp_str": "1/500s", "iso_str": "400"},
        str(f2): {"exp_str": "1/250s", "iso_str": "400"},
        str(f3): {"exp_str": "1/1000s", "iso_str": "400"},
    }

    dlg = BlinkDialog(
        file_list=file_list,
        metadata_cache=meta_cache,
        mode="eclipse"
    )
    try:
        assert "EN COLLAGE" in dlg.btn_status_badge.text()

        dlg._toggle_current_frame_status()
        assert str(f1) in dlg.excluded_files
        assert "DISPONIBLE" in dlg.btn_status_badge.text()
        assert dlg.current_idx == 0

        dlg._toggle_current_frame_status()
        assert str(f1) not in dlg.excluded_files
        assert "EN COLLAGE" in dlg.btn_status_badge.text()

        assert not dlg.lbl_exif_badge.isHidden()
        assert "1/500s" in dlg.lbl_exif_badge.text()
        assert "ISO 400" in dlg.lbl_exif_badge.text()

        dlg.chk_play_filtered.setChecked(True)
        dlg.excluded_files.add(str(f2))
        dlg.set_current_index(0)

        dlg.next_frame()
        assert dlg.current_idx == 2

        dlg.prev_frame()
        assert dlg.current_idx == 0

        dlg.accept()
    finally:
        close_widget(dlg, qapp)
        dlg._executor.shutdown(wait=True)
