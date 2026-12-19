# tests/test_audit_part5_1b.py
"""Tests de verificación de Parte 5.1b: unificación starless, elegibilidad WGPU y estrellas/máscara en Export."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline_stages import (
    is_state_wgpu_eligible,
    prepare_wgpu_sky_mask,
    process_starless_base_array,
    render_stars_layer,
    run_composition_and_layers_stage,
)
from gui.developer.io_project_manager import _prepare_export_sky_mask
from tests.conftest import close_widget, wait_until


def test_process_starless_base_array_supports_global_stats_and_no_snapshot():
    """process_starless_base_array acepta global_stats (tiles 1:1) y return_pre_snapshot=False."""
    rng = np.random.default_rng(51)
    sl = rng.uniform(0.05, 0.45, (128, 128, 3)).astype(np.float32)
    mask = np.ones((128, 128), dtype=np.float32)
    gstats = {"ref_min_dim": 128, "airlight_p95": 0.40, "ond_pedestal": 0.08}

    out_a, snap_a, inv_a = process_starless_base_array(
        sl,
        mask,
        is_full_res=True,
        is_draft=False,
        crop_rect=(0, 0, 128, 128),
        full_shape=(256, 256),
        texture_clarity_starless_val=0.25,
        dehaze_starless_val=0.30,
        multiescala_estructura=0.20,
        multiescala_fondo=0.15,
        orton_strength=0.25,
        orton_radius=20.0,
        global_stats=gstats,
        return_pre_snapshot=False,
    )
    out_b, snap_b, inv_b = process_starless_base_array(
        sl,
        mask,
        is_full_res=True,
        is_draft=False,
        crop_rect=(0, 0, 128, 128),
        full_shape=(256, 256),
        texture_clarity_starless_val=0.25,
        dehaze_starless_val=0.30,
        multiescala_estructura=0.20,
        multiescala_fondo=0.15,
        orton_strength=0.25,
        orton_radius=20.0,
        global_stats=gstats,
        return_pre_snapshot=True,
    )
    assert out_a is not None and out_a.shape == sl.shape
    assert snap_a is None and snap_b is not None
    assert inv_a is False and inv_b is False
    assert np.allclose(out_a, out_b, atol=1e-6)


@pytest.mark.parametrize(
    "state_kwargs,ctx_kwargs,expected",
    [
        ({}, {}, True),
        ({"orton_strength": 30, "sharp_amount": 40, "clarity_log_val": 20}, {}, True),
        ({}, {"has_starless": True}, False),
        ({}, {"view_layer_mode": 2}, False),
        ({"dust_spots": [{"x": 0.5, "y": 0.5, "radius": 0.02}]}, {}, False),
        ({"dust_visualize": True}, {}, False),
        ({"dualband_mode": "hoo"}, {}, False),
        ({"unclip_stars_val": 20}, {}, False),
        ({"pcc_kr": 1.15}, {}, False),
        ({"pcc_kb": 0.85}, {}, False),
        ({"lp_val": 25}, {}, False),
        ({"gnd_dn_val": 30}, {}, False),
        ({"gnd_antihalo_val": 40}, {}, False),
        ({"denoise_val": 20}, {}, False),
        ({"banding_val": 15}, {}, False),
        ({"deconv_iterations": 5}, {}, False),
    ],
)
def test_is_state_wgpu_eligible_matrix(state_kwargs, ctx_kwargs, expected):
    st = DeveloperState(**state_kwargs)
    assert is_state_wgpu_eligible(st, **ctx_kwargs) is expected


def test_prepare_wgpu_sky_mask_normalizes_resizes_and_handles_none():
    img = np.full((64, 80, 3), 0.3, dtype=np.float32)
    st = DeveloperState()
    assert prepare_wgpu_sky_mask(None, img, st) is None

    m_u8 = np.full((32, 40), 255, dtype=np.uint8)
    m_out = prepare_wgpu_sky_mask(m_u8, img, st, scale=1.0)
    assert m_out is not None
    assert m_out.shape == (64, 80)
    assert m_out.dtype == np.float32 and m_out.flags["C_CONTIGUOUS"]
    assert np.allclose(m_out, 1.0, atol=1e-5)


def test_render_stars_layer_matches_composition_stage_and_export_mask():
    rng = np.random.default_rng(19)
    stars = rng.uniform(0.0, 0.35, (64, 64, 3)).astype(np.float32)
    base = rng.uniform(0.05, 0.25, (64, 64, 3)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[:32, :] = 1.0
    st = DeveloperState(mtf_val=0.22, stars_val=85, star_diff_strength=25, star_diff_radius=8)

    direct = render_stars_layer(stars, st, precomputed_mask=mask, apply_stretch=False, is_scrubbing=False)
    comp = run_composition_and_layers_stage(
        stretched=base.copy(),
        state=st,
        precomputed_mask=mask,
        image_stars=stars,
        image_starless=base,
        st_stretched=None,
        mask_layers=None,
        crop_rect=None,
        full_shape=(64, 64),
        is_scrubbing=False,
        is_dragging_antihalo=False,
        abort_flag=None,
        global_stats=None,
    )
    assert comp is not None
    _, st_from_pipe, _, _ = comp
    assert np.allclose(direct, st_from_pipe, atol=1e-6)

    clean_m, full_m = _prepare_export_sky_mask(mask, (96, 96))
    assert clean_m is not None and full_m is not None
    assert clean_m.shape == (96, 96) and full_m.shape == (96, 96)
    assert full_m.flags["C_CONTIGUOUS"] and full_m.dtype == np.float32


def test_ui_zoom_100_tiles_with_unified_starless_processor(qapp):
    """UI headless: Zoom 1:1 con StarNet + filtros starless usa process_starless_base_array sin errores."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        tab.canvas.resize(320, 240)
        rng = np.random.default_rng(77)
        sl = rng.uniform(0.05, 0.35, (640, 640, 3)).astype(np.float32)
        st = rng.uniform(0.0, 0.25, (640, 640, 3)).astype(np.float32)
        tab.image_32bit = np.clip(sl + st, 0.0, 1.0).astype(np.float32)
        tab.image_starless = sl
        tab.image_stars = st
        tab.current_mask = np.ones((640, 640), dtype=np.float32)
        tab.panel_starnet.set_state({"dehaze_val": 25, "ond_est_val": 20, "texture_clarity_val": 20})
        tab.dehaze_starless_val = 0.25
        tab.multiescala_estructura = 0.20
        tab.texture_clarity_starless_val = 0.20
        tab._generate_preview_proxy()
        tab.update_stretch_preview(immediate=True, synchronous=True)

        tab.on_canvas_zoom_toggled(True, 0.5, 0.5)
        wait_until(lambda: not tab.tile_manager._pending_visible, timeout_s=8.0, app=qapp)
        assert tab.canvas._cached_display_u8 is not None
        assert float(np.mean(tab.canvas._cached_display_u8)) > 5.0
        tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
    finally:
        close_widget(tab, qapp)
