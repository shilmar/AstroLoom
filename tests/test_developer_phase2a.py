"""Pruebas de rendimiento, claves estables e hitos 1:1 para el Bloque 2A (Eje 2)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication
from core.mask_layers import MaskLayer, MASK_TYPE_LUMA
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.developer.tile_engine import (
    TileContext,
    TileGridEngine,
    compute_global_pipeline_stats,
    compute_tile_pad_margin,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_2a_lazy_linear_u16_conversion_and_no_stars_u16(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    h, w = 96, 128
    rng = np.random.default_rng(11)
    sl = rng.uniform(0.05, 0.35, (h, w, 3)).astype(np.float32)
    st = rng.uniform(0.0, 0.2, (h, w, 3)).astype(np.float32)
    tab.image_32bit = np.clip(sl + st, 0.0, 1.0).astype(np.float32)
    tab.image_starless = sl
    tab.image_stars = st
    tab._generate_preview_proxy()

    # Render Fit normal: NO debe convertir ansiosamente uint16 de estrellas ni lineal
    tab.update_stretch_preview(immediate=True, synchronous=True)
    assert tab._cache_ms_stars_u16 is None
    assert tab._cache_ms_linear_img is not None
    assert tab._cache_ms_linear_u16 is None

    # Activar scrubbing LUT: materializa _cache_ms_linear_u16 de forma perezosa y lo reutiliza
    tab._is_scrubbing_lut_slider = True
    u16_a = tab._get_lut_source_u16()
    u16_b = tab._get_lut_source_u16()
    assert u16_a is not None and u16_a.dtype == np.uint16
    assert u16_a is u16_b
    tab._is_scrubbing_lut_slider = False

    # Un cambio en etapa lineal invalida el buffer u16 perezoso hasta nuevo scrub
    tab.panel_lp.set_state({"lp_val": 20})
    tab.lp_reduction = 0.2
    tab.update_stretch_preview(immediate=True, synchronous=True)
    assert tab._cache_ms_linear_u16 is None

    tab.close()
    tab.deleteLater()
    qapp.processEvents()


def test_2a_stable_pre_lp_keys_across_sync_and_zoom_renders(qapp):
    from gui.tab_developer import DeveloperTab
    import gui.developer.render_engine as re_mod

    tab = DeveloperTab()
    h, w = 128, 160
    rng = np.random.default_rng(23)
    sl = rng.uniform(0.05, 0.3, (h, w, 3)).astype(np.float32)
    st = rng.uniform(0.0, 0.15, (h, w, 3)).astype(np.float32)
    tab.image_32bit = np.clip(sl + st, 0.0, 1.0).astype(np.float32)
    tab.image_starless = sl
    tab.image_stars = st
    tab.current_mask = np.ones((h, w), dtype=np.float32)
    tab.texture_clarity_starless_val = 0.2
    tab._generate_preview_proxy()

    # Primer render síncrono puebla cache con clave estable
    tab.update_stretch_preview(immediate=True, synchronous=True)
    assert len(tab.buffer_cache) >= 1
    pre_lp_key_1 = tab._cache_ms_pre_lp_key
    lin_key_1 = tab._cache_ms_linear_key
    assert pre_lp_key_1 is not None and lin_key_1 is not None

    # Espiar entradas precomputed entregadas a apply_developer_pipeline
    from unittest.mock import patch
    orig_pipe = re_mod.apply_developer_pipeline
    seen_kwargs = []

    def _spy_pipe(*args, **kwargs):
        seen_kwargs.append({
            "spatial": kwargs.get("precomputed_spatial_base") is not None,
            "stretch": kwargs.get("precomputed_stretched_base") is not None,
            "linear": kwargs.get("precomputed_linear_base") is not None,
        })
        return orig_pipe(*args, **kwargs)

    with patch("gui.developer.render_engine.apply_developer_pipeline", side_effect=_spy_pipe):
        # Segundo render síncrono idéntico debe reutilizar hitos sin cambiar pre_lp_key
        tab.update_stretch_preview(immediate=True, synchronous=True)
        assert tab._cache_ms_pre_lp_key == pre_lp_key_1
        assert seen_kwargs[-1]["spatial"] is True

        # Cambiar contraste NO debe invalidar pre_lp ni linear (solo graded aguas abajo)
        tab.panel_stretch.set_state({"contrast_val": 25})
        tab.contrast_val = 0.25
        tab.update_stretch_preview(immediate=True, synchronous=True)
        assert tab._cache_ms_pre_lp_key == pre_lp_key_1
        assert tab._cache_ms_linear_key == lin_key_1
        assert seen_kwargs[-1]["stretch"] is True

    tab.close()
    tab.deleteLater()
    qapp.processEvents()


def test_2a_dynamic_pad_margin_and_tile_linear_graded_milestones():
    # 1. Margen dinámico por filtros activos
    assert compute_tile_pad_margin(DeveloperState()) == 0
    assert compute_tile_pad_margin(DeveloperState(sharp_amount=40)) == 32
    assert compute_tile_pad_margin(DeveloperState(dehaze_val=30)) == 64
    assert compute_tile_pad_margin(DeveloperState(orton_strength=35, orton_radius=40)) == 80
    assert compute_tile_pad_margin(DeveloperState(orton_strength=35, orton_radius=120)) == 192
    l_clar = MaskLayer(name="LocalClar", mask_type=MASK_TYPE_LUMA, texture_clarity=0.4)
    assert compute_tile_pad_margin(DeveloperState(), mask_layers=[l_clar]) == 32

    # 2. Hitos linear / graded / spatial en render_single_tile + ausencia de costuras
    rng = np.random.default_rng(99)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [
            0.05 + 0.12 * (xx / w) + 0.02 * rng.random((h, w)),
            0.04 + 0.10 * (yy / h) + 0.02 * rng.random((h, w)),
            0.06 + 0.08 * ((xx + yy) / (w + h)) + 0.02 * rng.random((h, w)),
        ],
        axis=-1,
    ).astype(np.float32)

    state1 = DeveloperState(bp_val=0.01, mtf_val=0.25, contrast_starless_val=15, sharp_amount=40)
    gstats = compute_global_pipeline_stats(img, None, None, (h, w), state1)
    pad1 = compute_tile_pad_margin(state1)
    assert pad1 == 32

    engine = TileGridEngine(tile_size=256)
    ctx1 = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        state=state1,
        state_key="s1",
        global_stats=gstats,
        pad_margin=pad1,
        linear_key="lin_1",
        stretch_key="str_1",
        graded_key="grd_1",
        spatial_key="spt_1",
    )
    mosaic1, _, _, rend1 = engine.render_viewport_sync(ctx1, cx=256, cy=256, vw=512, vh=512)
    assert rend1 == 4

    # Verificar exactitud en fronteras sin costuras usando pad=32 dinámico
    ref_f32 = apply_developer_pipeline(img, state1, is_preview=True, full_shape=(h, w), global_stats=gstats)
    ref_u8 = np.clip(np.round(ref_f32 * 255.0), 0, 255).astype(np.uint8)
    diff = np.abs(mosaic1.astype(np.int16) - ref_u8.astype(np.int16))
    assert float(diff[:, 254:258, :].mean()) < 1.5
    assert float(diff[254:258, :, :].mean()) < 1.5

    # Cambio de contraste: invalida graded y spatial, pero DEBE acertar el hito 'linear' (4 tiles)
    state2 = DeveloperState(bp_val=0.01, mtf_val=0.25, contrast_starless_val=45, sharp_amount=40)
    ctx2 = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        state=state2,
        state_key="s2",
        global_stats=gstats,
        pad_margin=pad1,
        linear_key="lin_1",
        stretch_key="str_1",
        graded_key="grd_2",
        spatial_key="spt_2",
    )
    hits_before = engine.cache.stats()["milestone_hits"]
    mosaic2, _, _, rend2 = engine.render_viewport_sync(ctx2, cx=256, cy=256, vw=512, vh=512)
    assert rend2 == 4
    assert engine.cache.stats()["milestone_hits"] >= hits_before + 4
    assert not np.array_equal(mosaic1, mosaic2)

    # Cambio en etapa espacial (deconv): DEBE acertar el hito 'graded' (4 tiles)
    state3 = DeveloperState(
        bp_val=0.01, mtf_val=0.25, contrast_starless_val=45, sharp_amount=40, deconv_iterations=2
    )
    ctx3 = TileContext(
        full_shape=(h, w),
        image_32bit=img,
        state=state3,
        state_key="s3",
        global_stats=gstats,
        pad_margin=pad1,
        linear_key="lin_1",
        stretch_key="str_1",
        graded_key="grd_2",
        spatial_key="spt_3",
    )
    hits_before_3 = engine.cache.stats()["milestone_hits"]
    mosaic3, _, _, rend3 = engine.render_viewport_sync(ctx3, cx=256, cy=256, vw=512, vh=512)
    assert rend3 == 4
    assert engine.cache.stats()["milestone_hits"] >= hits_before_3 + 4
    assert not np.array_equal(mosaic2, mosaic3)
