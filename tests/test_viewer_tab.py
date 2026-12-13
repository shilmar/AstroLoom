# tests/test_viewer_tab.py
"""Pruebas unitarias para core/viewer_io.py, zoom continuo en MaskCanvas y gui/tab_viewer.py."""
import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent

from core.viewer_io import extract_file_metadata, load_viewer_image
from gui.canvas import MaskCanvas
from gui.tab_viewer import ViewerTab
from tests.conftest import close_widget


def _make_synthetic_fits(path):
    cards = [
        "SIMPLE  =                    T / standard FITS",
        "BITPIX  =                   16 / 16-bit",
        "NAXIS   =                    2 / 2D",
        "NAXIS1  =                    8 / width",
        "NAXIS2  =                    8 / height",
        "OBJECT  = 'M42_ORION'          / target",
        "EXPTIME =                120.0 / exposure",
        "FILTER  = 'Ha'                 / filter",
        "END",
    ]
    header = bytearray(b" " * 2880)
    for i, c in enumerate(cards):
        b = c.encode("ascii")[:80]
        header[i * 80:i * 80 + len(b)] = b
    data = np.zeros((8, 8), dtype=">i2").tobytes()
    pad = b"\x00" * ((2880 - (len(data) % 2880)) % 2880)
    path.write_bytes(bytes(header) + data + pad)


def test_extract_fits_metadata_and_load(tmp_path):
    fits_path = tmp_path / "test_m42.fits"
    _make_synthetic_fits(fits_path)

    meta = extract_file_metadata(str(fits_path))
    kv = {k: v for _, k, v in meta}
    assert kv.get("OBJECT") == "M42_ORION"
    assert kv.get("EXPTIME") == "120.0"
    assert kv.get("FILTER") == "Ha"

    loaded = load_viewer_image(str(fits_path), max_dim=1024)
    assert loaded["is_linear"] is True
    assert loaded["full_shape"] == (8, 8)
    assert loaded["image_u16"].dtype == np.uint16


def test_load_png_and_metadata(tmp_path):
    png_path = tmp_path / "sample.png"
    arr = np.full((32, 48, 3), 128, dtype=np.uint8)
    Image.fromarray(arr).save(png_path)

    meta = extract_file_metadata(str(png_path))
    kv = {k: v for _, k, v in meta}
    assert kv.get("Formato") == "PNG"
    assert kv.get("Dimensiones") == "48 x 32"

    loaded = load_viewer_image(str(png_path), max_dim=1024)
    assert loaded["is_linear"] is False
    assert loaded["image_u16"].shape == (32, 48, 3)


def test_mask_canvas_wheel_respects_brush_and_ctrl_zoom(qapp):
    canvas = MaskCanvas(enable_masking=True)
    try:
        canvas.resize(400, 300)
        img = np.full((100, 100, 3), 120, dtype=np.uint8)
        canvas.update_display_u8(img)

        r_before = canvas.screen_brush_radius
        ev_brush = QWheelEvent(
            QPointF(200, 150),
            QPointF(200, 150),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.ScrollUpdate,
            False,
        )
        canvas.wheelEvent(ev_brush)
        assert canvas.screen_brush_radius > r_before
        assert canvas._zoom_factor is None

        ev_ctrl = QWheelEvent(
            QPointF(200, 150),
            QPointF(200, 150),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.NoButton,
            Qt.ControlModifier,
            Qt.ScrollUpdate,
            False,
        )
        canvas.wheelEvent(ev_ctrl)
        assert canvas._zoom_factor is not None and canvas._zoom_factor > 1.0
        t_rect, s_rect, eff_s = canvas.get_render_geometry()
        assert eff_s > 0.0 and not t_rect.isEmpty() and not s_rect.isEmpty()
    finally:
        close_widget(canvas, qapp)


def test_viewer_tab_comparison_stf_and_maximize(qapp, tmp_path):
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    arr_a = np.full((40, 60, 3), 15, dtype=np.uint8)
    arr_a[:, 30:] = 65  # Región señal sobre el fondo oscuro (15)
    Image.fromarray(arr_a).save(p1)
    Image.fromarray(np.full((40, 60, 3), 200, dtype=np.uint8)).save(p2)

    tab = ViewerTab()
    try:
        d1 = load_viewer_image(str(p1))
        m1 = extract_file_metadata(str(p1))
        tab._on_load_finished("A", d1, m1)
        assert tab.table_meta.rowCount() > 0

        # Probar STF en vivo: habilitar STF + ajustar midtone debe aclarar píxeles sobre fondo (> 100 vs ~65 lineal)
        tab.chk_stf.setChecked(True)
        tab.slider_stf_midtone.setValue(100)
        tab.canvas._ensure_base_pixmap()
        qimg_stf = tab.canvas.base_pixmap.toImage()
        assert qimg_stf.pixelColor(45, 20).red() > 100
        tab.btn_stf_reset.click()
        tab.chk_stf.setChecked(False)

        d2 = load_viewer_image(str(p2))
        m2 = extract_file_metadata(str(p2))
        tab._on_load_finished("B", d2, m2)
        assert tab.canvas.split_view_enabled is True
        assert tab.btn_swap_ab.isEnabled() is True

        tab._swap_ab()
        assert "b.png" in tab.lbl_file_a.text()
        assert "a.png" in tab.lbl_file_b.text()

        tab.edit_meta_filter.setText("Dimensiones")
        assert tab.table_meta.rowCount() >= 1
        tab.edit_meta_filter.setText("")

        tab.set_maximized_view(True)
        assert tab.left_container.isHidden()
        assert tab.toolbar.isHidden()
        assert tab.canvas_footer.isHidden()

        tab.set_maximized_view(False)
        assert not tab.toolbar.isHidden()
        assert not tab.canvas_footer.isHidden()

        assert tab.btn_tb_clear_b.isHidden() is False
        tab.btn_tb_clear_b.click()
        assert tab.canvas.split_view_enabled is False
        assert tab.btn_tb_clear_b.isHidden() is True
    finally:
        close_widget(tab, qapp)
