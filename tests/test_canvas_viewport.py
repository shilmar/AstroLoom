"""
tests/test_canvas_viewport.py - Pruebas de separación del viewport CPU/GPU,
validación de initializeGL(), fallback automático y preferencia en configuración.
"""
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from gui.canvas import MaskCanvas
from gui.canvas_viewport import (
    CpuViewportSurface,
    GpuViewportSurface,
    is_software_gl_renderer,
    resolve_use_gpu_viewport,
    validate_gl_context,
)
from tests.conftest import close_widget


def _make_mock_gl_ctx(valid=True, major=4, minor=6, vendor=b"NVIDIA Corporation", renderer=b"NVIDIA GeForce RTX 4070"):
    ctx = MagicMock()
    ctx.isValid.return_value = valid
    fmt = MagicMock()
    fmt.majorVersion.return_value = major
    fmt.minorVersion.return_value = minor
    ctx.format.return_value = fmt
    funcs = MagicMock()
    funcs.glGetString.side_effect = lambda enum_id: vendor if enum_id == 0x1F00 else renderer
    ctx.functions.return_value = funcs
    return ctx, funcs


def test_resolve_use_gpu_viewport_priority(monkeypatch):
    monkeypatch.delenv("ASTROLOOM_VIEWPORT_BACKEND", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    assert resolve_use_gpu_viewport(True) is True
    assert resolve_use_gpu_viewport(False) is False

    monkeypatch.setenv("ASTROLOOM_VIEWPORT_BACKEND", "cpu")
    assert resolve_use_gpu_viewport(None) is False

    monkeypatch.setenv("ASTROLOOM_VIEWPORT_BACKEND", "gpu")
    assert resolve_use_gpu_viewport(None) is True

    monkeypatch.delenv("ASTROLOOM_VIEWPORT_BACKEND", raising=False)
    with patch("gui.canvas_viewport.QGuiApplication.instance", return_value=None):
        with patch("gui.canvas_viewport.get_config_val", return_value=False):
            assert resolve_use_gpu_viewport(None) is False
        with patch("gui.canvas_viewport.get_config_val", return_value=True):
            assert resolve_use_gpu_viewport(None) is True

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    with patch("gui.canvas_viewport.get_config_val", return_value=True):
        assert resolve_use_gpu_viewport(None) is False


@pytest.mark.parametrize(
    "renderer,expected",
    [
        ("GDI Generic", True),
        ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
        ("SwiftShader Device (Subzero)", True),
        ("Microsoft Basic Render Driver", True),
        ("NVIDIA GeForce RTX 3080/PCIe/SSE2", False),
        ("AMD Radeon RX 7800 XT", False),
    ],
)
def test_is_software_gl_renderer(renderer, expected):
    assert is_software_gl_renderer(renderer) is expected


def test_validate_gl_context_cases():
    ok, reason = validate_gl_context(None)
    assert not ok and "inválido" in reason.lower()

    invalid_ctx, _ = _make_mock_gl_ctx(valid=False)
    ok, _ = validate_gl_context(invalid_ctx)
    assert not ok

    old_ctx, old_funcs = _make_mock_gl_ctx(valid=True, major=2, minor=1)
    ok, reason = validate_gl_context(old_ctx, functions=old_funcs, min_version=(3, 3))
    assert not ok and "2.1" in reason

    sw_ctx, sw_funcs = _make_mock_gl_ctx(valid=True, major=4, minor=5, vendor=b"Microsoft", renderer=b"GDI Generic")
    ok, reason = validate_gl_context(sw_ctx, functions=sw_funcs)
    assert not ok and "software" in reason.lower()

    hw_ctx, hw_funcs = _make_mock_gl_ctx(valid=True, major=4, minor=6)
    ok, info = validate_gl_context(hw_ctx, functions=hw_funcs)
    assert ok and "4.6" in info


def test_mask_canvas_cpu_and_gpu_modes(qapp):
    canvas_cpu = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    assert canvas_cpu.get_viewport_backend() == "cpu"
    assert isinstance(canvas_cpu._viewport, CpuViewportSurface)

    img = np.zeros((32, 32, 3), dtype=np.float32)
    canvas_cpu.load_image(img)
    assert canvas_cpu.base_pixmap is not None and not canvas_cpu.base_pixmap.isNull()

    canvas_gpu = MaskCanvas(enable_masking=False, use_gpu_viewport=True)
    assert canvas_gpu.get_viewport_backend() == "gpu"
    assert isinstance(canvas_gpu._viewport, GpuViewportSurface)


def test_mask_canvas_initialize_gl_failure_triggers_cpu_fallback(qapp):
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=True)
    events = []
    canvas.viewport_backend_changed.connect(lambda backend, reason: events.append((backend, reason)))

    gpu_vp = canvas._viewport
    assert isinstance(gpu_vp, GpuViewportSurface)
    gpu_vp._force_fail_reason = "Simulated GPU init failure"
    gpu_vp.initializeGL()

    assert canvas.get_viewport_backend() == "cpu"
    assert isinstance(canvas._viewport, CpuViewportSurface)
    assert canvas._gpu_fallback_reason == "Simulated GPU init failure"
    assert events == [("cpu", "Simulated GPU init failure")]


def test_mask_canvas_runtime_toggle_backend(qapp):
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    assert canvas.get_viewport_backend() == "cpu"

    assert canvas.set_gpu_viewport_enabled(True) == "gpu"
    assert isinstance(canvas._viewport, GpuViewportSurface)

    assert canvas.set_gpu_viewport_enabled(False) == "cpu"
    assert isinstance(canvas._viewport, CpuViewportSurface)


def test_settings_tab_persists_gpu_viewport_option(qapp):
    from gui.tab_settings import SettingsTab

    fake_cfg = {"use_gpu_viewport": False}
    saved_calls = []

    with (
        patch("gui.tab_settings.load_config", return_value=fake_cfg.copy()),
        patch("gui.tab_settings.save_config", side_effect=lambda c: saved_calls.append(c.copy())),
        patch("gui.tab_settings.QMessageBox.information"),
        patch.object(SettingsTab, "_verify_all_ai_models"),
    ):
        tab = SettingsTab()
        try:
            assert tab.chk_gpu_viewport.isChecked() is False
            tab.chk_gpu_viewport.setChecked(True)
            tab.save_settings()
        finally:
            close_widget(tab, qapp)

    assert len(saved_calls) == 1
    assert saved_calls[0]["use_gpu_viewport"] is True


def test_set_refined_mask_dirty_rect_invalidates_qimage_cache_key(qapp):
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=True)
    base = np.zeros((64, 64, 3), dtype=np.float32)
    canvas.load_image(base)

    mask = np.zeros((64, 64), dtype=np.float32)
    mask[10:20, 10:20] = 1.0
    canvas.set_refined_mask(mask, mode="ruby")
    first_key = canvas._mask_overlay_qimage.cacheKey()

    mask[30:40, 30:40] = 1.0
    canvas.set_refined_mask(mask, mode="ruby", dirty_rect=(28, 28, 42, 42))
    second_key = canvas._mask_overlay_qimage.cacheKey()

    assert first_key != second_key
    assert canvas._mask_overlay_buf[35, 35, 3] > 0


@pytest.mark.gpu
def test_gpu_u16_lut_path_skips_cpu_render_and_renders_glsl(qapp):
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=True)
    canvas.resize(128, 128)
    canvas.show()
    qapp.processEvents()

    img_u16 = np.full((32, 32, 3), 32768, dtype=np.uint16)
    lut1 = np.linspace(0, 255, 65536, dtype=np.uint8)
    canvas.update_display_u16_lut(img_u16, lut1)

    assert canvas._render_buf is None
    assert canvas._base_pixmap_stale is True
    assert canvas._viewport._use_lut_after is True
    assert canvas._viewport._after_dirty is True

    import os
    if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        canvas._viewport.grabFramebuffer()
        qapp.processEvents()
        assert canvas._viewport._gl_ready is True
        assert canvas._viewport._program is not None and canvas._viewport._program.isLinked()
        assert canvas._viewport._tex_after is not None
        assert canvas._viewport._tex_lut_after is not None
        assert canvas._viewport._after_dirty is False

        # Segundo frame con mismo img_u16 pero distinto LUT: no debe marcar _after_dirty
        lut2 = np.clip(lut1.astype(np.int32) * 2, 0, 255).astype(np.uint8)
        canvas.update_display_u16_lut(img_u16, lut2)
        assert canvas._viewport._after_dirty is False
        assert canvas._viewport._lut_after_dirty is True

    canvas.close()


def test_cpu_u16_lut_fallback_builds_base_pixmap(qapp):
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    img_u16 = np.full((24, 24, 3), 16384, dtype=np.uint16)
    lut = np.linspace(0, 255, 65536, dtype=np.uint8)
    canvas.update_display_u16_lut(img_u16, lut)

    assert canvas.base_pixmap is not None and not canvas.base_pixmap.isNull()
    assert canvas._base_pixmap_stale is False


def test_cpu_split_view_renders_before_and_after_pixels(qapp):
    """Verifica renderizado Before/After en split view vertical y horizontal en modo CPU/offscreen."""
    from PySide6.QtGui import QImage, QPainter

    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    try:
        canvas.resize(200, 200)
        after = np.full((64, 64, 3), 200, dtype=np.uint8)
        before = np.full((64, 64, 3), 40, dtype=np.uint8)
        canvas.update_display_u8(after)
        canvas.set_before_image(before)
        canvas.set_split_view_enabled(True)

        out_v = QImage(200, 200, QImage.Format_RGB32)
        p = QPainter(out_v)
        try:
            canvas._paint_surface(p)
        finally:
            p.end()
        assert out_v.pixelColor(40, 100).red() == 40
        assert out_v.pixelColor(160, 100).red() == 200

        canvas.set_split_orientation("horizontal")
        out_h = QImage(200, 200, QImage.Format_RGB32)
        p2 = QPainter(out_h)
        try:
            canvas._paint_surface(p2)
        finally:
            p2.end()
        assert out_h.pixelColor(100, 40).red() == 40
        assert out_h.pixelColor(100, 160).red() == 200
    finally:
        close_widget(canvas, qapp)


@pytest.mark.gpu
def test_gpu_split_view_renders_before_and_after_pixels(qapp):
    import os
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        pytest.skip("Requires non-offscreen OpenGL context")

    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=True)
    try:
        canvas.resize(200, 200)
        canvas.show()
        qapp.processEvents()

        after = np.full((32, 32, 3), 200, dtype=np.uint8)
        before = np.full((32, 32, 3), 40, dtype=np.uint8)
        canvas.update_display_u8(after)
        canvas.set_before_image(before)
        canvas.set_split_view_enabled(True)

        img_v = canvas._viewport.grabFramebuffer()
        assert img_v.pixelColor(40, 100).red() == 40
        assert img_v.pixelColor(160, 100).red() == 200

        canvas.set_split_orientation("horizontal")
        img_h = canvas._viewport.grabFramebuffer()
        assert img_h.pixelColor(100, 40).red() == 40
        assert img_h.pixelColor(100, 160).red() == 200
    finally:
        close_widget(canvas, qapp)


def test_gpu_viewport_marks_dirty_on_inplace_u8_update(qapp):
    if GpuViewportSurface is None:
        pytest.skip("GpuViewportSurface unavailable")

    vp = GpuViewportSurface(paint_callback=lambda p: None)
    try:
        mosaic = np.zeros((32, 32, 3), dtype=np.uint8)
        vp.set_after_image(mosaic)
        assert vp._after_dirty is True
        vp._after_dirty = False

        mosaic[8:24, 8:24] = 200
        vp.set_after_image(mosaic)
        assert vp._after_dirty is True

        vp.set_before_image(mosaic)
        assert vp._before_dirty is True
        vp._before_dirty = False
        mosaic[0:8, 0:8] = 128
        vp.set_before_image(mosaic)
        assert vp._before_dirty is True
    finally:
        close_widget(vp, qapp)


def test_gpu_viewport_reuses_u16_texture_during_lut_scrub(qapp):
    if GpuViewportSurface is None:
        pytest.skip("GpuViewportSurface unavailable")

    vp = GpuViewportSurface(paint_callback=lambda p: None)
    try:
        img_u16 = np.zeros((32, 32, 3), dtype=np.uint16)
        lut1 = np.zeros((256, 256), dtype=np.uint8)
        lut2 = np.full((256, 256), 255, dtype=np.uint8)

        vp.set_after_image(img_u16, lut_u8=lut1)
        assert vp._after_dirty is True
        vp._after_dirty = False

        vp.set_after_image(img_u16, lut_u8=lut2)
        assert vp._after_dirty is False
        assert vp._lut_after_dirty is True
    finally:
        close_widget(vp, qapp)


def test_canvas_zoom_100_materializes_base_pixmap_after_update_display_u8(qapp):
    from PySide6.QtGui import QImage, QPainter, QPixmap

    canvas = MaskCanvas(use_gpu_viewport=True)
    try:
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

        mosaic[:, :] = (200, 150, 100)
        canvas.update_display_u8(mosaic)

        out_img = QImage(64, 64, QImage.Format_RGB32)
        painter = QPainter(out_img)
        try:
            canvas._paint_surface(painter)
        finally:
            painter.end()

        assert canvas._base_pixmap_stale is False
        px = canvas.base_pixmap.toImage().pixelColor(10, 10)
        assert (px.red(), px.green(), px.blue()) == (200, 150, 100)
    finally:
        close_widget(canvas, qapp)


def test_set_before_pixmap_owns_buffer_when_width_divisible_by_4(qapp):
    import gc
    from PySide6.QtGui import QColor, QPixmap

    canvas = MaskCanvas(use_gpu_viewport=True)
    try:
        if canvas.get_viewport_backend() != "gpu":
            pytest.skip("GPU viewport backend unavailable")

        pm = QPixmap(64, 48)
        pm.fill(QColor(12, 34, 56))
        canvas.set_before_pixmap(pm)
        del pm
        gc.collect()

        buf = canvas._viewport._before_arr
        assert buf is not None
        assert buf.flags.owndata is True
        assert buf.flags.c_contiguous is True
        assert tuple(int(v) for v in buf[24, 32]) == (12, 34, 56)
    finally:
        close_widget(canvas, qapp)
