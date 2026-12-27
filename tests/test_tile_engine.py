# tests/test_tile_engine.py
"""Unit tests for the Fixed-Grid Tile Engine (512x512), LRU TileCache,
global stats seam-free consistency, and DeveloperTab async Zoom 1:1 integration."""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication
from gui.developer.developer_state import DeveloperState
from gui.developer.tile_engine import (
    TileCache,
    TileContext,
    TileGridEngine,
    compute_global_pipeline_stats,
    compute_tile_pad_margin,
    render_single_tile,
)
from gui.developer.pipeline import apply_developer_pipeline


def _get_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_tile_cache_lru_and_budget():
    # Budget allows ~4 tiles of 256x256x3 uint8 (196,608 bytes each -> 786 KB; min budget is 4 MB)
    cache = TileCache(max_bytes=4 * 1024 * 1024)
    tile = np.zeros((512, 512, 3), dtype=np.uint8)  # 786,432 bytes (~0.75 MB -> max 5 tiles in 4 MB)
    for i in range(8):
        cache.put(i, 0, "k1", tile.copy())

    st = cache.stats()
    assert st["bytes"] <= st["max_bytes"]
    assert st["entries"] <= 5
    # Oldest tile (0, 0) must be evicted, newest (7, 0) must exist
    assert cache.get(0, 0, "k1") is None
    assert cache.get(7, 0, "k1") is not None


def test_tile_grid_visible_sorting_and_prefetch_ring():
    engine = TileGridEngine(tile_size=512)
    coords, mrect = engine.visible_tiles(cx=1024, cy=1024, vw=800, vh=600, full_shape=(2048, 2048))
    assert len(coords) == 4  # (1,1), (2,1), (1,2), (2,2)
    assert mrect == (512, 512, 1536, 1536)

    ring = engine.prefetch_ring(coords, cx=1024, cy=1024, full_shape=(2048, 2048))
    assert len(ring) == 12  # 4x4 grid minus 2x2 visible = 12 ring tiles
    assert set(ring).isdisjoint(set(coords))


def test_tiled_mosaic_matches_single_frame_without_seams():
    rng = np.random.default_rng(123)
    h, w = 512, 512
    # Smooth gradient + stars so any seam across tile boundary at x=256 / y=256 would stand out
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [
            0.05 + 0.12 * (xx / w) + 0.02 * rng.random((h, w)),
            0.04 + 0.10 * (yy / h) + 0.02 * rng.random((h, w)),
            0.06 + 0.08 * ((xx + yy) / (w + h)) + 0.02 * rng.random((h, w)),
        ],
        axis=-1,
    ).astype(np.float32)

    state = DeveloperState(
        bp_val=0.01,
        mtf_val=0.25,
        contrast_starless_val=25,
        sharp_amount=40,
        sharp_masking=20,
    )
    gstats = compute_global_pipeline_stats(
        preview_img=img,
        preview_mask=None,
        preview_stretched=None,
        full_shape=(h, w),
        state=state,
    )

    # Full-frame reference with same global_stats
    ref_f32 = apply_developer_pipeline(
        img, state, is_preview=True, full_shape=(h, w), global_stats=gstats
    )
    ref_u8 = np.clip(np.round(ref_f32 * 255.0), 0, 255).astype(np.uint8)

    # 2x2 tiled mosaic with tile_size=256 and pad_margin=64
    ctx = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        state=state,
        state_key="seam_test",
        global_stats=gstats,
        pad_margin=64,
    )
    engine = TileGridEngine(tile_size=256)
    mosaic_u8, mrect, hits, rendered = engine.render_viewport_sync(ctx, cx=256, cy=256, vw=512, vh=512)
    assert mrect == (0, 0, 512, 512)
    assert hits == 0 and rendered == 4

    # Second call at same viewport must be 100% cache hit
    mosaic_u8_2, _, hits2, rendered2 = engine.render_viewport_sync(ctx, cx=256, cy=256, vw=512, vh=512)
    assert hits2 == 4 and rendered2 == 0
    assert np.array_equal(mosaic_u8, mosaic_u8_2)

    # Verify boundary columns (x=255 vs x=256) match reference within <= 2/255 (rounding/pad)
    diff = np.abs(mosaic_u8.astype(np.int16) - ref_u8.astype(np.int16))
    seam_col_diff = float(diff[:, 254:258, :].mean())
    seam_row_diff = float(diff[254:258, :, :].mean())
    assert seam_col_diff < 1.5, f"Visible vertical tile seam detected: mean diff={seam_col_diff}"
    assert seam_row_diff < 1.5, f"Visible horizontal tile seam detected: mean diff={seam_row_diff}"


def test_developer_tab_async_tiled_zoom_and_pan():
    app = _get_qapp()
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.canvas.resize(400, 300)
    tab.image_32bit = np.full((800, 1000, 3), 0.2, dtype=np.float32)
    tab._generate_preview_proxy()
    tab.update_stretch_preview(immediate=True)

    # Enter Zoom 1:1 (async) — immediate emission must set external_crop_rect right away (no half-zoom!)
    tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
    assert tab.is_zoomed_100 is True
    assert tab.canvas.external_crop_rect is not None

    # Pump Qt event loop until ALL visible tiles complete (no dropped tile_done signals!)
    t0 = time.perf_counter()
    while tab.tile_manager._pending_visible and (time.perf_counter() - t0) < 5.0:
        app.processEvents()
        time.sleep(0.01)

    assert len(tab.tile_manager._pending_visible) == 0, "Some visible tiles never finished!"
    assert len(tab.tile_manager.cache) > 0
    assert tab._zoom_crop_rect is not None

    # Exit and re-enter Zoom 1:1 on 100% cache hit: must set external_crop_rect immediately!
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    assert tab.is_zoomed_100 is False
    tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
    assert tab.canvas.external_crop_rect is not None
    assert tab.canvas.base_pixmap.width() == (tab.canvas.external_crop_rect[2] - tab.canvas.external_crop_rect[0])

    # Pan and trigger refine
    tab.on_canvas_pan_started()
    tab.on_canvas_pan_moved(120, 0)
    tab.on_canvas_pan_finished()
    tab._refine_pan_crop()
    t0 = time.perf_counter()
    while tab.tile_manager._pending_visible and (time.perf_counter() - t0) < 5.0:
        app.processEvents()
        time.sleep(0.01)
    assert len(tab.tile_manager._pending_visible) == 0

    # Exit Zoom 1:1 cleanly cancels workers
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    assert tab.is_zoomed_100 is False


def test_tile_milestone_cache_and_lut16_mosaic():
    from core.mask_layers import MaskLayer, MASK_TYPE_LUMA
    from gui.tab_developer import DeveloperTab

    rng = np.random.default_rng(77)
    h, w = 512, 512
    img = rng.uniform(0.05, 0.4, (h, w, 3)).astype(np.float32)
    state = DeveloperState(bp_val=0.01, mtf_val=0.25, contrast_starless_val=15)
    l1 = MaskLayer(name="Luma", mask_type=MASK_TYPE_LUMA, luma_min=0.2, luma_max=0.9, exposure=0.2)

    engine = TileGridEngine(tile_size=256)
    ctx1 = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        state=state,
        state_key="ms_v1",
        mask_layers=[l1.shallow_snapshot()],
        pad_margin=64,
        spatial_key="sp_v1",
        stars_key="st_v1",
        linear_key="lin_v1",
    )
    m1, mrect, _, rend1 = engine.render_viewport_sync(ctx1, cx=256, cy=256, vw=512, vh=512)
    assert rend1 == 4
    st1 = engine.cache.stats()
    assert st1["milestone_entries"] >= 4
    assert st1["milestone_bytes"] <= st1["milestone_max_bytes"]

    # Mutate only the local layer: spatial_key stays identical -> must hit spatial milestones
    l2 = l1.shallow_snapshot()
    l2.exposure = 0.8
    ctx2 = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        state=state,
        state_key="ms_v2",
        mask_layers=[l2],
        pad_margin=64,
        spatial_key="sp_v1",
        stars_key="st_v1",
        linear_key="lin_v1",
        is_scrubbing=True,
    )
    hits_before = engine.cache.stats()["milestone_hits"]
    m2, _, _, rend2 = engine.render_viewport_sync(ctx2, cx=256, cy=256, vw=512, vh=512)
    assert rend2 == 4
    assert engine.cache.stats()["milestone_hits"] >= hits_before + 4
    assert not np.array_equal(m1, m2)

    # Verify linear_u16 mosaic assembly
    coords, _ = engine.visible_tiles(256, 256, 512, 512, (h, w))
    lin_u16 = engine.assemble_linear_u16_mosaic(coords, mrect, "lin_v1")
    assert lin_u16 is not None and lin_u16.dtype == np.uint16 and lin_u16.shape == (512, 512, 3)

    # Verify 1:1 LUT fast-path in DeveloperTab
    app = _get_qapp()
    tab = DeveloperTab()
    tab.canvas.resize(400, 300)
    tab.image_32bit = np.full((600, 800, 3), 0.15, dtype=np.float32)
    tab._generate_preview_proxy()
    tab.update_stretch_preview(immediate=True)
    tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
    t0 = time.perf_counter()
    while tab.tile_manager._pending_visible and (time.perf_counter() - t0) < 5.0:
        app.processEvents()
        time.sleep(0.01)
    tab._is_scrubbing_lut_slider = True
    assert tab._is_lut_preview_applicable() is True
    tab._do_update_stretch_preview(synchronous=False)
    if hasattr(tab.canvas, "get_viewport_backend") and tab.canvas.get_viewport_backend() == "gpu":
        assert tab.canvas._viewport._lut_after_arr is not None
    else:
        assert tab._scrub_display_buf is not None
    # Verify 0.5x live draft scrubbing while slider is pressed in Zoom 1:1 (non-LUT with layer)
    from core.mask_layers import MaskLayer, MASK_TYPE_LUMA
    tab._is_scrubbing_lut_slider = False
    tab.mask_layers_widget.layers = [MaskLayer(name="Exp", mask_type=MASK_TYPE_LUMA, exposure=0.5)]
    tab._is_slider_pressed = True
    tab._is_scrubbing_layer_slider = True
    tab._do_update_stretch_preview(synchronous=False)
    t0 = time.perf_counter()
    while (
        getattr(tab, "_zoom_draft_prep_key", None) is not None
        or tab.async_pipeline._active_worker is not None
    ) and (time.perf_counter() - t0) < 5.0:
        app.processEvents()
        time.sleep(0.01)
    assert tab._zoom_draft_crop_cache is not None
    tab._is_slider_pressed = False
    tab._is_scrubbing_layer_slider = False
    tab.on_canvas_zoom_toggled(False, 0.5, 0.5)


@pytest.mark.perf
def test_concentric_background_prefetch_and_cancel():
    from gui.developer.tile_engine import AsyncTileManager

    app = _get_qapp()
    h, w = 1024, 1024
    img = np.full((h, w, 3), 0.2, dtype=np.float32)
    state = DeveloperState(bp_val=0.0, mtf_val=0.25)

    # 4x4 grid of 256x256 tiles (16 tiles total, each 196 KB -> all fit in 8 MB budget)
    mgr = AsyncTileManager(tile_size=256, cache_max_bytes=8 * 1024 * 1024, max_threads=2, bg_idle_ms=25)
    mgr._prefetch_timer.setInterval(20)

    vis, _ = mgr.engine.visible_tiles(cx=128, cy=128, vw=200, vh=200, full_shape=(h, w))
    assert vis == [(0, 0)]
    order = mgr.engine.concentric_prefetch_order(vis, cx=128, cy=128, full_shape=(h, w))
    assert len(order) == 15
    # Ring 1 tiles (max(tx, ty) == 1) must appear before ring 2 and ring 3 tiles
    ring_dists = [max(tx, ty) for tx, ty in order]
    assert ring_dists == sorted(ring_dists)

    ctx = TileContext(full_shape=(h, w), image_32bit=img, state=state, state_key="bg_test_v1", pad_margin=32)
    emitted_flags = []
    mgr.mosaic_ready.connect(lambda _g, _m, _r, _c, comp, _nr: emitted_flags.append(comp))
    mgr.request_viewport(ctx, cx=128, cy=128, vw=200, vh=200, emit_incomplete=False)

    # Pump event loop until background concentric prefetch fills beyond the immediate ring (>4 tiles)
    t0 = time.perf_counter()
    while len(mgr.cache) < 16 and (time.perf_counter() - t0) < 8.0:
        app.processEvents()
        time.sleep(0.01)

    assert emitted_flags == [True], f"Expected single atomic complete emission, got {emitted_flags}"
    assert len(mgr.cache) == 16, f"Expected all 16 tiles pre-cached in background, got {len(mgr.cache)}"
    st = mgr.cache.stats()
    assert st["bytes"] <= st["max_bytes"]

    # Verify 0 ms cancellation clears queue & stops timers immediately
    t_c0 = time.perf_counter()
    mgr.cancel_all()
    cancel_ms = (time.perf_counter() - t_c0) * 1000.0
    assert cancel_ms < 5.0
    assert len(mgr._bg_queue) == 0
    assert mgr._bg_in_flight is False
    assert not mgr._bg_idle_timer.isActive()


def test_zoom_100_sky_median_uses_pre_contrast_milestone():
    """Regression: post-contrast _cached_base_stretched must not shift sky_median and darken Zoom 1:1."""
    h, w = 512, 512
    rng = np.random.default_rng(314)
    # Stretched starless sky with bright upper gradient (>0.10) + dark horizon (<0.02)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    sky = np.clip(0.08 + 0.14 * (1.0 - yy) + 0.01 * rng.random((h, w)), 0.0, 1.0)
    img = np.repeat(sky[..., None], 3, axis=2).astype(np.float32)
    mask = (yy < 0.8).astype(np.float32)
    mask = np.repeat(mask, w, axis=1)

    state = DeveloperState(contrast_starless_val=100, starless_is_stretched=True)

    # Fit path (no global_stats -> computes sky_median on pre-contrast stretched image)
    fit_out, _, _, fit_str, _, fit_spt, _ = apply_developer_pipeline(
        img, state, precomputed_mask=mask, image_starless=img, is_preview=True, return_milestones=True
    )

    # Simulate _build_tile_context passing both _cached_base_stretched (fit_spt) and _cache_ms_stretch_img (fit_str)
    gstats = compute_global_pipeline_stats(
        preview_img=img,
        preview_mask=mask,
        preview_stretched=fit_spt,
        full_shape=(h, w),
        state=state,
        preview_pre_contrast=fit_str,
    )
    assert abs(gstats["sky_median"] - float(np.median(fit_str[::4, ::4][mask[::4, ::4] > 0.5]))) < 1e-4

    ctx = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        image_starless=img,
        current_mask=mask,
        state=state,
        state_key="zoom_dark_fix",
        global_stats=gstats,
        pad_margin=32,
    )
    mosaic_u8, _, _, _ = TileGridEngine(tile_size=256).render_viewport_sync(ctx, cx=256, cy=256, vw=512, vh=512)
    zoom_f32 = mosaic_u8.astype(np.float32) / 255.0
    assert abs(float(zoom_f32.mean()) - float(fit_out.mean())) < 0.01


def test_deconv_sigma_noise_uses_pre_deconv_not_post_spatial():
    """compute_global_pipeline_stats must measure sigma_noise on pre-deconv out_grd, not post-spatial out_spt."""
    rng = np.random.default_rng(11)
    h, w = 256, 256
    pre_grd = np.clip(0.18 + 0.03 * rng.normal(size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    post_spt = np.full((h, w, 3), 0.18, dtype=np.float32)  # Synthetic smoothed/Orton post-spatial buffer
    state = DeveloperState(deconv_iterations=10, deconv_damping=40, starless_is_stretched=True)

    gstats = compute_global_pipeline_stats(
        preview_img=pre_grd,
        preview_mask=None,
        preview_stretched=post_spt,
        full_shape=(h, w),
        state=state,
        preview_pre_contrast=pre_grd,
        preview_pre_deconv=pre_grd,
    )
    assert gstats["sigma_noise"] > 0.015


def test_ond_bg_without_starnet_uses_stretched_pedestal():
    """ond_pedestal without StarNet must come from stretched space, matching Fit brightness in Zoom 1:1."""
    rng = np.random.default_rng(42)
    h, w = 512, 512
    lin = np.clip(0.015 + 0.01 * rng.random((h, w, 3)), 0.0, 1.0).astype(np.float32)
    state = DeveloperState(mtf_val=0.12, ond_bg_val=60, starless_is_stretched=False)

    fit_out, _, _, fit_str, fit_grd, fit_spt, _ = apply_developer_pipeline(
        lin, state, is_preview=True, return_milestones=True
    )
    gstats = compute_global_pipeline_stats(
        preview_img=lin,
        preview_mask=None,
        preview_stretched=fit_spt,
        full_shape=(h, w),
        state=state,
        preview_pre_contrast=fit_str,
        preview_pre_deconv=fit_grd,
        has_starless=False,
    )
    ctx = TileContext(
        full_shape=(h, w),
        image_32bit=lin,
        current_mask=None,
        state=state,
        state_key="ond_bg_fix",
        global_stats=gstats,
        pad_margin=64,
    )
    mosaic_u8, _, _, _ = TileGridEngine(tile_size=256).render_viewport_sync(ctx, cx=256, cy=256, vw=512, vh=512)
    zoom_mean = float((mosaic_u8.astype(np.float32) / 255.0).mean())
    assert abs(zoom_mean - float(fit_out.mean())) < 0.005


def test_deconv_luma_chroma_safe_and_damping_and_psf_scaling():
    """Verify 1a blue-sky preservation, 2b local damping noise suppression, and 3a Fit PSF downscaling."""
    from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve
    from gui.developer.pipeline_stages import run_spatial_stage

    rng = np.random.default_rng(19)
    h, w = 128, 128
    # Synthetic dark-luma / blue-noisy sky where G is low and B has high noise/chroma
    sky = np.zeros((h, w, 3), dtype=np.float32)
    sky[..., 0] = np.clip(0.05 + 0.03 * rng.normal(size=(h, w)), 0.0, 1.0)
    sky[..., 1] = np.clip(0.02 + 0.03 * rng.normal(size=(h, w)), 0.0, 1.0)
    sky[..., 2] = np.clip(0.30 + 0.06 * rng.normal(size=(h, w)), 0.0, 1.0)

    psf = generate_moffat_psf(fwhm=3.0)
    out_nodamp = richardson_lucy_deconvolve(sky, psf, iterations=12, damping=0.0, luminance_only=True, use_gpu=False)
    out_damp = richardson_lucy_deconvolve(sky, psf, iterations=12, damping=0.5, luminance_only=True, use_gpu=False)
    # 1a: blue mean must not collapse by >0.03 toward green
    assert abs(float(out_nodamp[..., 2].mean()) - float(sky[..., 2].mean())) < 0.03
    # 2b: damped RL suppresses high-frequency variance relative to undamped RL
    assert float(out_damp.std()) < float(out_nodamp.std())

    # 3a: Fit preview (256px) for 1024px full image shrinks PSF proportionally (~0.25x)
    seen_ksizes = []
    from unittest.mock import patch
    def _spy_rl(img, psf_kernel, **kw):
        seen_ksizes.append(psf_kernel.shape[0])
        return img
    st = DeveloperState(deconv_iterations=4, deconv_fwhm=40, starless_is_stretched=True)
    with patch("gui.developer.pipeline_stages.richardson_lucy_deconvolve", side_effect=_spy_rl):
        run_spatial_stage(
            np.zeros((64, 256, 3), dtype=np.float32), st, None, None, None, None, psf,
            is_scrubbing=False, is_dragging_deconv=False, abort_flag=None, global_stats=None,
            get_psf_fn=lambda _: psf, crop_rect=None, full_shape=(256, 1024),
        )
    assert seen_ksizes and seen_ksizes[0] < psf.shape[0]


def test_fit_scaled_spatial_filters_match_full_res_tiles():
    """Verify 4a Fit-vs-1:1 resolution scaling of USM, wavelets, and anti-halo stays seam-free."""
    import cv2
    from gui.developer.pipeline import ResolutionPyramid

    h, w = 1024, 2048
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.clip(0.20 + 0.15 * np.sin(xx / 40.0) * np.cos(yy / 40.0) + 0.25 * (yy > 550), 0.02, 0.95).astype(np.float32)
    img = np.stack([base * 0.9, base * 0.85, np.clip(base * 1.15, 0, 1)], axis=2).astype(np.float32)
    mask = (yy < 550).astype(np.float32)
    pyr = ResolutionPyramid(img)
    proxy = pyr.levels[1].copy()
    mk_p = cv2.resize(mask, (proxy.shape[1], proxy.shape[0]), interpolation=cv2.INTER_AREA)

    state = DeveloperState(
        starless_is_stretched=True,
        sharp_amount=80, sharp_radius=12, sharp_masking=40, sharp_scope_idx=2,
        ond_est_val=50, gnd_antihalo_val=50,
    )
    fit_out, _, _, fit_str, fit_grd, fit_spt, _ = apply_developer_pipeline(
        proxy, state, precomputed_mask=mk_p, is_preview=True, return_milestones=True, full_shape=(h, w)
    )
    gstats = compute_global_pipeline_stats(
        proxy, mk_p, fit_spt, (h, w), state, {}, preview_pre_contrast=fit_str, preview_pre_deconv=fit_grd, has_starless=False
    )
    pad = compute_tile_pad_margin(state, {}, full_shape=(h, w))
    ctx = TileContext(
        full_shape=(h, w), image_32bit=img, current_mask=mask, state=state,
        state_key="fit_scale_4a", global_stats=gstats, pad_margin=pad,
    )
    mos, _, _, _ = TileGridEngine(tile_size=512).render_viewport_sync(ctx, cx=1024, cy=512, vw=1024, vh=1024)
    full_res = apply_developer_pipeline(img, state, precomputed_mask=mask, is_preview=True, full_shape=(h, w), global_stats=gstats)
    roi_ref = full_res[0:1024, 512:1536]
    assert float(np.abs((mos.astype(np.float32) / 255.0) - roi_ref).max()) < 0.01
    assert abs(float((mos.astype(np.float32) / 255.0).mean()) - float(fit_out.mean())) < 0.02


def test_zoom_100_reentry_preserves_tile_cache_with_brush_layer():
    """Verify Zoom 1:1 TileCache hits 100% on exit/re-entry even with brush masks, and invalidates on edit."""
    from PySide6.QtWidgets import QApplication
    from core.mask_layers import MaskLayer
    from gui.tab_developer import DeveloperTab

    app = QApplication.instance() or QApplication([])
    tab = DeveloperTab()
    try:
        tab.canvas.resize(1024, 768)
        tab.image_32bit = np.random.default_rng(11).uniform(0.05, 0.8, (1536, 1536, 3)).astype(np.float32)
        tab._generate_preview_proxy()
        layer = MaskLayer(name="Brush Cache Test", exposure=0.4)
        tab.mask_layers_widget.set_state([layer.to_dict()])
        tab.mask_layers_widget.layers[0].brush_mask = np.ones((1536, 1536), dtype=np.float32)

        # Enter Zoom 1:1 at center and render tiles into cache
        ctx1 = tab._build_tile_context(defer_stats=False)
        assert ctx1 is not None
        _, _, hits1, rendered1 = tab.tile_manager.engine.render_viewport_sync(ctx1, cx=768, cy=768, vw=1024, vh=768)
        assert rendered1 > 0 and hits1 == 0

        # Exit Zoom 1:1 and re-enter same region without changing sliders
        tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
        tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
        ctx2 = tab._build_tile_context(defer_stats=False)
        assert ctx2 is not None and ctx2.state_key == ctx1.state_key
        _, _, hits2, rendered2 = tab.tile_manager.engine.render_viewport_sync(ctx2, cx=768, cy=768, vw=1024, vh=768)
        assert rendered2 == 0 and hits2 == rendered1

        # Modifying brush_mask MUST invalidate state_key
        tab.mask_layers_widget.layers[0].brush_mask = np.zeros((1536, 1536), dtype=np.float32)
        ctx3 = tab._build_tile_context(defer_stats=False)
        assert ctx3 is not None and ctx3.state_key != ctx1.state_key
    finally:
        tab.close()
        tab._invalidate_pipeline_caches()
    _ = app


def test_prepared_mask_cache_and_vram_keys_isolate_tiles():
    """Tiles of identical shape with shared global versions must not collide in prepared mask or VRAM caches."""
    from core.mask_layers.composer import _try_build_layer_specs
    from core.mask_layers.constants import LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_STARS
    from core.mask_layers.model import MaskLayer
    from gui.developer.pipeline import _PREPARED_MASK_CACHE, _get_or_prepare_mask

    _PREPARED_MASK_CACHE.clear()
    h_f, w_f = 2000, 2000
    state = DeveloperState(gnd_edge_shift_val=1, gnd_feather_val=3)
    img_a = np.full((640, 640, 3), 0.1, dtype=np.float32)
    mask_a = np.ones((640, 640), dtype=np.float32)
    img_b = np.full((640, 640, 3), 0.6, dtype=np.float32)
    mask_b = np.zeros((640, 640), dtype=np.float32)

    ma, va = _get_or_prepare_mask(mask_a, img_a, state, (0, 0, 640, 640), (h_f, w_f), use_cache=True, mask_version=5, guide_version=3)
    mb, vb = _get_or_prepare_mask(mask_b, img_b, state, (512, 512, 1152, 1152), (h_f, w_f), use_cache=True, mask_version=5, guide_version=3)
    assert va != vb
    assert float(ma.mean()) > 0.99
    assert float(mb.mean()) < 0.01

    stars_layer = MaskLayer(name="Estrellas", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS, opacity=1.0)
    built_a = _try_build_layer_specs(
        img_a,
        [stars_layer],
        stars_image=img_a,
        crop_rect=(0, 0, 640, 640),
        full_image_shape=(h_f, w_f),
        base_version=7,
        stars_version=9,
    )
    built_b = _try_build_layer_specs(
        img_b,
        [stars_layer],
        stars_image=img_b,
        crop_rect=(512, 512, 1152, 1152),
        full_image_shape=(h_f, w_f),
        base_version=7,
        stars_version=9,
    )
    built_a2 = _try_build_layer_specs(
        img_a,
        [stars_layer],
        stars_image=img_a,
        crop_rect=(0, 0, 640, 640),
        full_image_shape=(h_f, w_f),
        base_version=7,
        stars_version=9,
    )
    assert built_a is not None and built_b is not None and built_a2 is not None
    _, base_key_a, specs_a = built_a
    _, base_key_b, specs_b = built_b
    _, base_key_a2, specs_a2 = built_a2
    assert base_key_a is not None and base_key_b is not None
    assert base_key_a != base_key_b
    assert base_key_a == base_key_a2
    assert specs_a[0]["top_key"] is not None and specs_b[0]["top_key"] is not None
    assert specs_a[0]["top_key"] != specs_b[0]["top_key"]
    assert specs_a[0]["top_key"] == specs_a2[0]["top_key"]


def test_progressive_wave_emits_once_on_initial_zoom_entry(qapp):
    from gui.developer.tile_engine import AsyncTileManager, TileContext

    h, w = 1024, 1024
    img = np.full((h, w, 3), 0.2, dtype=np.float32)
    ctx = TileContext(full_shape=(h, w), image_32bit=img, state=DeveloperState(), state_key="s1", spatial_key="sp1", pad_margin=0)

    # Progressive wave on emit_incomplete=True emits fallback (False), one mid-wave (False), then complete (True)
    mgr = AsyncTileManager(tile_size=512)
    flags = []
    mgr.mosaic_ready.connect(lambda _g, _m, _r, _c, comp, _nr: flags.append(comp))
    mgr.request_viewport(ctx, cx=512, cy=512, vw=1000, vh=1000, emit_incomplete=True)
    t0 = time.perf_counter()
    while mgr.has_pending_visible and (time.perf_counter() - t0) < 5.0:
        qapp.processEvents()
        time.sleep(0.005)
    assert flags == [False, False, True], f"Expected [fallback, mid-wave, complete], got {flags}"


if __name__ == "__main__":
    test_tile_cache_lru_and_budget()
    test_tile_grid_visible_sorting_and_prefetch_ring()
    test_tiled_mosaic_matches_single_frame_without_seams()
    test_developer_tab_async_tiled_zoom_and_pan()
    test_tile_milestone_cache_and_lut16_mosaic()
    test_concentric_background_prefetch_and_cancel()
    print("ALL TILE ENGINE TESTS PASSED!")
