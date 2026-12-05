# tests/test_developer_render_engine.py
import os
import sys
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from PySide6.QtWidgets import QApplication

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app

def test_render_engine_inheritance(qapp):
    from gui.tab_developer import DeveloperTab
    from gui.developer.render_engine import RenderMixin

    tab = DeveloperTab()
    assert isinstance(tab, RenderMixin)

def test_render_engine_proxy_generation_and_cache(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    dummy = np.full((120, 160, 3), 0.25, dtype=np.float32)
    tab.image_32bit = dummy

    tab._generate_preview_proxy()
    assert tab.preview_proxy is not None
    assert tab.draft_proxy is not None
    assert tab.pyramid_image is not None
    assert tab.preview_proxy.shape[2] == 3

    # Invalidate cache test
    tab._invalidate_pipeline_caches()
    assert tab._cached_rendered_image is None
    assert tab._last_rendered_preview is None

def test_render_engine_with_starless_and_mask(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.image_32bit = np.full((100, 100, 3), 0.3, dtype=np.float32)
    tab.image_starless = np.full((100, 100, 3), 0.2, dtype=np.float32)
    tab.image_stars = np.full((100, 100, 3), 0.8, dtype=np.float32)
    tab.current_mask = np.full((100, 100), 1.0, dtype=np.float32)

    tab._generate_preview_proxy()
    assert tab.proxy_starless is not None
    assert tab.proxy_stars is not None
    assert tab.proxy_mask is not None
    assert tab.proxy_starless.shape[:2] == tab.preview_proxy.shape[:2]
    assert tab.proxy_mask.shape[:2] == tab.preview_proxy.shape[:2]

def test_render_engine_zoom_and_pan(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.image_32bit = np.full((200, 200, 3), 0.5, dtype=np.float32)
    tab._generate_preview_proxy()

    # Toggle Zoom 1:1 on
    tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
    assert tab.is_zoomed_100 is True

    # Pan movement
    tab.on_canvas_pan_started()
    tab.on_canvas_pan_moved(10, -10)
    tab.on_canvas_pan_finished()

    # Toggle Zoom off
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    assert tab.is_zoomed_100 is False

def test_render_engine_update_stretch_preview(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.image_32bit = np.full((80, 80, 3), 0.4, dtype=np.float32)
    tab._generate_preview_proxy()

    # Call update_stretch_preview immediate
    tab.update_stretch_preview(immediate=True)
    assert tab._last_rendered_preview is not None


def test_phase1_zoom_crop_and_draft_cache(qapp):
    from gui.tab_developer import DeveloperTab
    from core.mask_layers import MaskLayer, apply_all_mask_layers, clear_subcomposite_cache, MASK_TYPE_LUMA, MASK_TYPE_IMAGE_BASE

    tab = DeveloperTab()
    tab.image_32bit = np.full((300, 300, 3), 0.4, dtype=np.float32)
    tab.image_starless = np.full((300, 300, 3), 0.35, dtype=np.float32)
    tab.image_stars = np.full((300, 300, 3), 0.1, dtype=np.float32)
    tab.current_mask = np.ones((300, 300), dtype=np.float32)
    tab.texture_clarity_starless_val = 0.2
    tab._generate_preview_proxy()

    # 1. Zoom 1:1 reuses crop buffer identity and caches _process_starless_base
    tab.mask_layers_widget.layers = [
        MaskLayer(name="Estrellas", layer_kind="image", mask_type="image_stars"),
        MaskLayer(name="Starless", layer_kind="image", mask_type="image_starless"),
    ]
    tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
    b1, m1 = tab._compose_active_base(for_export=False)
    b2, m2 = tab._compose_active_base(for_export=False)
    assert id(b1) == id(b2)
    assert id(m1) == id(m2)

    # 2. Draft scrubbing populates buffer_cache under _draft without polluting full-quality slots
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    tab._is_scrubbing_heavy_slider = True
    base_d, mask_d = tab._compose_active_base(for_export=False)
    out_d = tab._apply_pipeline_on_image(base_d, precomputed_mask=mask_d, is_preview=True, asynchronous=False)
    assert out_d is not None
    assert any(k[0] == "spatial_draft" for k in tab.buffer_cache._cache.keys())
    tab._is_scrubbing_heavy_slider = False

    # 3. Subcomposite cache works with crop_rect and invalidates on luma_min change
    clear_subcomposite_cache()
    base = np.linspace(0.0, 1.0, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    l_bot = MaskLayer(name="Base", layer_kind="image", mask_type=MASK_TYPE_IMAGE_BASE)
    l_mid = MaskLayer(name="Luma", mask_type=MASK_TYPE_LUMA, luma_min=0.2, luma_max=0.8, exposure=0.5)
    l_top = MaskLayer(name="Top", mask_type=MASK_TYPE_LUMA, luma_min=0.5, luma_max=1.0, highlights=-0.2)
    r1 = apply_all_mask_layers(base, [l_top, l_mid, l_bot], crop_rect=(0, 0, 64, 64), full_image_shape=(128, 128), fast_draft=False)
    l_mid.luma_min = 0.6
    r2 = apply_all_mask_layers(base, [l_top, l_mid, l_bot], crop_rect=(0, 0, 64, 64), full_image_shape=(128, 128), fast_draft=True)
    assert not np.allclose(r1, r2)

    # 4. Split View 'Antes' uses raw image_32bit/preview_proxy, never stretched starless
    tab.image_32bit = np.full((300, 300, 3), 0.1, dtype=np.float32)
    tab.image_starless = np.full((300, 300, 3), 0.9, dtype=np.float32)
    tab.starless_is_stretched = True
    tab._generate_preview_proxy()
    before_fit = tab._compute_before_image()
    assert before_fit is not None and float(before_fit.mean()) < 0.7


def test_phase3_refined_mask_cache_and_roi_spatial(qapp):
    from core.mask_layers import (
        MaskLayer, compute_layer_mask, apply_local_adjustments_to_image,
        clear_subcomposite_cache, _REFINED_MASK_CACHE, MASK_TYPE_BRUSH
    )
    clear_subcomposite_cache()
    img = np.random.default_rng(42).uniform(0.1, 0.9, (256, 256, 3)).astype(np.float32)
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[80:140, 80:140] = 1.0  # ~5.5% ROI

    # 1. Refined mask cache hit
    l = MaskLayer(name="Refined", mask_type=MASK_TYPE_BRUSH, refine_edges=True, refine_strength=0.6)
    l.set_brush_mask(mask)
    m1 = compute_layer_mask(l, img)
    assert len(_REFINED_MASK_CACHE) == 1
    m2 = compute_layer_mask(l, img)
    assert np.array_equal(m1, m2)

    # 2. ROI spatial filter modifies inside ROI and leaves outside untouched
    l_fx = MaskLayer(name="LocalFX", mask_type=MASK_TYPE_BRUSH, texture_clarity=0.4, sharp_amount=60.0)
    out = apply_local_adjustments_to_image(img, mask, l_fx)
    assert np.array_equal(out[:20, :20], img[:20, :20])
    assert not np.allclose(out[90:130, 90:130], img[90:130, 90:130])


def test_zoom_100_reentry_preserves_fit_fallback_display_u8(qapp):
    """Entering Zoom 1:1, exiting, and re-entering must not flash the old 1:1 crop as fallback."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.canvas.resize(400, 300)
    # Top-left bright (0.8), bottom-right dark (0.01) so any wrong-region fallback stands out clearly
    img = np.full((1200, 1600, 3), 0.01, dtype=np.float32)
    img[:600, :800] = 0.8
    tab.image_32bit = img
    tab._generate_preview_proxy()
    tab.update_stretch_preview(immediate=True)
    fit_shape = tab.canvas._cached_display_u8.shape

    # Enter Zoom 1:1 at top-left, pump until tiles complete (overwrites canvas._cached_display_u8 with 1:1 crop)
    tab.on_canvas_zoom_toggled(True, 0.2, 0.2)
    t0 = time.perf_counter()
    while tab.tile_manager._pending_visible and (time.perf_counter() - t0) < 5.0:
        qapp.processEvents()
        time.sleep(0.01)
    assert tab.canvas._cached_display_u8.shape != fit_shape or np.mean(tab.canvas._cached_display_u8) > 150

    # Exit Zoom 1:1 via instant restore: canvas._cached_display_u8 must revert to the Fit preview
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    assert tab.canvas._cached_display_u8.shape == fit_shape

    # Re-enter Zoom 1:1 at bottom-right (dark): fallback must come from Fit preview, not bright top-left crop
    tab.on_canvas_zoom_toggled(True, 0.85, 0.85)
    assert tab._fit_view_display_u8.shape == fit_shape
    assert float(np.mean(tab._last_rendered_preview)) < 60.0
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)


def test_split_view_before_after_zoom_100_and_fit_sync(qapp):
    """Split view in Zoom 1:1 and Fit must materialize non-black pixels and never confuse Fit vs 1:1 crops."""
    from gui.tab_developer import DeveloperTab
    from PySide6.QtGui import QImage

    class _DummyGpuViewport:
        def __init__(self):
            self.before = None
            self.after = None
            self._gl_ready = True
        def set_after_image(self, arr, lut_u8=None):
            self.after = arr
        def set_before_image(self, arr, lut_u8=None):
            self.before = arr
        def has_after_texture(self):
            return self.after is not None
        def update(self):
            pass

    tab = DeveloperTab()
    tab.canvas.resize(400, 300)
    # Simulate active GPU viewport backend to catch stale-before / black-pixmap bugs
    tab.canvas._viewport_backend = "gpu"
    tab.canvas._viewport = _DummyGpuViewport()

    img = np.full((1200, 1600, 3), 0.25, dtype=np.float32)
    img[:600, :800] = 0.85
    tab.image_32bit = img
    tab.initial_bp = 0.0
    tab.initial_mtf = 0.5
    tab._generate_preview_proxy()
    tab.update_stretch_preview(immediate=True)
    fit_h, fit_w = tab.preview_proxy.shape[:2]

    # Enter Zoom 1:1 at bright top-left quadrant, wait for tiles, then toggle Comparar ON inside Zoom 1:1
    tab.on_canvas_zoom_toggled(True, 0.2, 0.2)
    t0 = time.perf_counter()
    while tab.tile_manager._pending_visible and (time.perf_counter() - t0) < 5.0:
        qapp.processEvents()
        time.sleep(0.01)

    tab.on_split_view_toggled(True)
    assert tab.canvas.split_view_enabled is True
    assert not tab.canvas._is_gl_base_drawn()
    tab.canvas._ensure_before_pixmap()
    assert tab.canvas.before_pixmap is not None and not tab.canvas.before_pixmap.isNull()
    assert (tab.canvas.before_pixmap.width(), tab.canvas.before_pixmap.height()) == (
        tab.canvas.base_pixmap.width(),
        tab.canvas.base_pixmap.height(),
    )
    qimg_zoom = tab.canvas.before_pixmap.toImage().convertToFormat(QImage.Format_RGB888)
    ptr = qimg_zoom.constBits()
    arr_zoom = np.frombuffer(ptr, dtype=np.uint8, count=qimg_zoom.height() * qimg_zoom.bytesPerLine())
    arr_zoom = arr_zoom.reshape((qimg_zoom.height(), qimg_zoom.bytesPerLine()))[:, : qimg_zoom.width() * 3]
    assert float(np.mean(arr_zoom)) > 150.0, "Split-view ANTES in Zoom 1:1 must not be black"

    # Exit back to Fit (fast restore path): before image must also revert to Fit resolution
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    assert tab.canvas.before_pixmap.width() == fit_w and tab.canvas.before_pixmap.height() == fit_h
    assert tab.canvas._viewport.before is not None and tab.canvas._viewport.before.shape[:2] == (fit_h, fit_w)





