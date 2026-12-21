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


def test_blink_perf_caches_and_async_play(qapp, tmp_path):
    import tifffile
    from core.viewer_io import load_raster_float01
    from gui.dialog_blink import _fast_load_and_stretch
    from gui.widgets.session_timeline_widget import SessionTimelineWidget

    # 1. Downsample previo + LUT auto-stretch
    p0 = tmp_path / "big_0.tif"
    p1 = tmp_path / "big_1.tif"
    arr = np.linspace(0, 40000, 400 * 600, dtype=np.uint16).reshape(400, 600)
    tifffile.imwrite(str(p0), arr)
    tifffile.imwrite(str(p1), arr)

    f32, full_shape, _ = load_raster_float01(str(p0), fast_proxy=True, max_dim=200)
    assert full_shape == (400, 600)
    assert max(f32.shape[:2]) == 200
    assert f32.shape[2] == 3

    stretched = _fast_load_and_stretch(str(p0), auto_stretch=True, max_dim=200)
    assert stretched is not None and stretched.dtype == np.uint8 and max(stretched.shape[:2]) == 200

    # 2. Caché de QPixmap escalado en BlinkCanvas (modo Fit)
    canvas = BlinkCanvas()
    try:
        canvas.resize(400, 300)
        canvas.set_image(stretched)
        canvas.grab()
        pm1 = canvas._scaled_pixmap
        assert pm1 is not None
        canvas.grab()
        assert canvas._scaled_pixmap is pm1
        canvas.resize(500, 350)
        canvas.grab()
        assert canvas._scaled_pixmap is not pm1
    finally:
        close_widget(canvas, qapp)

    # 3. Play no avanza ni bloquea si el siguiente frame no está en caché
    dlg = BlinkDialog(file_list=[str(p0), str(p1)])
    try:
        with dlg._cache_lock:
            dlg._cache.clear()
        dlg._on_play_step()
        assert dlg.current_idx == 0
    finally:
        close_widget(dlg, qapp)
        dlg._executor.shutdown(wait=True)

    # 4. Timeline reutiliza fondo cacheado al mover playhead y busca en O(log N)
    tl = SessionTimelineWidget()
    try:
        cache = {
            str(p0): {"timestamp": 100.0, "time_str": "00:01:40"},
            str(p1): {"timestamp": 200.0, "time_str": "00:03:20"},
        }
        tl.set_data([str(p0), str(p1)], metadata_cache=cache)
        tl.resize(500, 108)
        tl.grab()
        bg1 = tl._bg_pixmap
        assert bg1 is not None
        tl.set_current_index(1)
        tl.grab()
        assert tl._bg_pixmap is bg1
        assert tl._find_closest_frame(190.0) == 1
        assert tl._find_closest_frame(110.0) == 0
    finally:
        close_widget(tl, qapp)
