import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from PySide6.QtWidgets import QApplication
from gui.canvas_viewport import GpuViewportSurface


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_gpu_viewport_marks_dirty_on_inplace_u8_update(qapp):
    if GpuViewportSurface is None:
        pytest.skip("GpuViewportSurface unavailable")

    vp = GpuViewportSurface(paint_callback=lambda p: None)
    mosaic = np.zeros((32, 32, 3), dtype=np.uint8)

    # First upload (e.g. fallback preview on 1:1 entry)
    vp.set_after_image(mosaic)
    assert vp._after_dirty is True
    vp._after_dirty = False  # Simulate paintGL having uploaded the texture

    # In-place tile completion on the same ndarray buffer must still mark dirty
    mosaic[8:24, 8:24] = 200
    vp.set_after_image(mosaic)
    assert vp._after_dirty is True

    # Same for before_image
    vp.set_before_image(mosaic)
    assert vp._before_dirty is True
    vp._before_dirty = False
    mosaic[0:8, 0:8] = 128
    vp.set_before_image(mosaic)
    assert vp._before_dirty is True


def test_gpu_viewport_reuses_u16_texture_during_lut_scrub(qapp):
    if GpuViewportSurface is None:
        pytest.skip("GpuViewportSurface unavailable")

    vp = GpuViewportSurface(paint_callback=lambda p: None)
    img_u16 = np.zeros((32, 32, 3), dtype=np.uint16)
    lut1 = np.zeros((256, 256), dtype=np.uint8)
    lut2 = np.full((256, 256), 255, dtype=np.uint8)

    vp.set_after_image(img_u16, lut_u8=lut1)
    assert vp._after_dirty is True
    vp._after_dirty = False

    # Same immutable u16 array with a new LUT should not re-upload the 16-bit texture
    vp.set_after_image(img_u16, lut_u8=lut2)
    assert vp._after_dirty is False
    assert vp._lut_after_dirty is True


def test_canvas_zoom_100_materializes_base_pixmap_after_update_display_u8(qapp):
    from PySide6.QtGui import QImage, QPainter, QPixmap
    from gui.canvas import MaskCanvas

    canvas = MaskCanvas(use_gpu_viewport=True)
    if canvas.get_viewport_backend() != "gpu":
        pytest.skip("GPU viewport backend unavailable")

    canvas.resize(64, 64)
    canvas.external_zoom_handler = True
    canvas.is_zoomed = True
    canvas._zoom_background_pixmap = QPixmap(64, 64)
    canvas.set_external_crop((0, 0, 64, 64), (128, 128), sensor_center=(32.0, 32.0))

    raw = np.zeros((64, 64, 3), dtype=np.float32)
    mosaic = np.full((64, 64, 3), (10, 20, 30), dtype=np.uint8)
    canvas.load_image(raw, display_stretched=mosaic)

    # Simulate in-place tile completion updating the mosaic
    mosaic[:, :] = (200, 150, 100)
    canvas.update_display_u8(mosaic)

    # Paint surface (CPU fallback path active during Zoom 1:1 with _zoom_background_pixmap)
    out_img = QImage(64, 64, QImage.Format_RGB32)
    painter = QPainter(out_img)
    try:
        canvas._paint_surface(painter)
    finally:
        painter.end()

    assert canvas._base_pixmap_stale is False
    px = canvas.base_pixmap.toImage().pixelColor(10, 10)
    assert (px.red(), px.green(), px.blue()) == (200, 150, 100)
