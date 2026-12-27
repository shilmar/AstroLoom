"""Tests de verificación para la Auditoría Parte 5.3:
- Unificación de primitivas Rust (`common.rs`: gaussian blur + FFT 2D + ScratchPool)
- `WgpuChainConfig` en `astroloom_rs` y `build_wgpu_chain_config` compartido entre Fit/Chunked/Tiles.
"""

from __future__ import annotations

import numpy as np
import pytest

import astroloom_rs
from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve
from core.gpu_backend import get_wgpu_session, is_wgpu_available
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline_stages import build_wgpu_chain_config


def test_wgpu_chain_config_defaults_and_validation():
    cfg = astroloom_rs.WgpuChainConfig()
    assert cfg.temp_val == pytest.approx(0.0)
    assert cfg.sat_sky == pytest.approx(1.0)
    assert cfg.midtone == pytest.approx(0.2)
    assert cfg.orton_radius == pytest.approx(24.0)
    assert cfg.atrous_step_scale == 1
    assert cfg.preview_max_dim is None

    lut = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    cfg2 = astroloom_rs.WgpuChainConfig(
        temp_val=0.12,
        tint_val=-0.05,
        midtone=0.35,
        use_ghs=True,
        ghs_lut=lut,
        orton_tint=(1.0, 0.9, 0.8),
        preview_max_dim=512,
    )
    assert cfg2.temp_val == pytest.approx(0.12)
    assert cfg2.tint_val == pytest.approx(-0.05)
    assert cfg2.midtone == pytest.approx(0.35)
    assert cfg2.use_ghs is True
    assert len(cfg2.ghs_lut) == 256
    assert cfg2.preview_max_dim == 512

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        astroloom_rs.WgpuChainConfig(nonexistent_flag=1.0)


def test_build_wgpu_chain_config_maps_developer_state():
    st = DeveloperState()
    st.temp_val = 150
    st.tint_val = -40
    st.sat_sky_val = 125
    st.gnd_bp_val = 25
    st.orton_strength = 40
    st.orton_tint_idx = 1  # neutral
    st.star_diff_mode_idx = 0  # map -> 1
    st.sharp_radius = 15
    st.clarity_log_val = 30
    st.stretch_mode = "ghs"

    rgb_lut = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    cfg = build_wgpu_chain_config(
        st,
        {"rgb": rgb_lut, "hue_sat": None, "luma_sat": None},
        fit_scale=2.0,
        ref_min_dim=1200,
        preview_max_dim=800,
    )
    assert isinstance(cfg, astroloom_rs.WgpuChainConfig)
    assert cfg.temp_val == pytest.approx(0.15)
    assert cfg.tint_val == pytest.approx(-0.04)
    assert cfg.sat_sky == pytest.approx(1.25)
    assert cfg.gnd_bp == pytest.approx(-0.025)
    assert cfg.orton_strength == pytest.approx(0.40)
    assert cfg.star_diff_mode == 1
    assert cfg.sharp_radius == pytest.approx(1.5)
    assert cfg.clarity_log == pytest.approx(0.30)
    assert cfg.atrous_step_scale == 2
    assert cfg.ref_min_dim == 1200
    assert cfg.preview_max_dim == 800
    assert cfg.use_ghs is True
    assert cfg.ghs_lut is not None and len(cfg.ghs_lut) == 65536
    assert cfg.curve_rgb_lut is not None and len(cfg.curve_rgb_lut) == 4096


@pytest.mark.gpu
def test_wgpu_chain_config_parity_across_entry_points():
    if not is_wgpu_available():
        pytest.skip("WGPU adapter unavailable")
    sess = get_wgpu_session()
    if sess is None:
        pytest.skip("WGPU session unavailable")

    rng = np.random.default_rng(53)
    img = np.ascontiguousarray(rng.uniform(0.02, 0.75, (192, 256, 3)), dtype=np.float32)
    mask = np.ascontiguousarray(np.ones((192, 256), dtype=np.float32))
    mask[120:, :] = 0.0
    curve_rgb = np.ascontiguousarray(np.linspace(0.0, 1.0, 4096, dtype=np.float32) ** 0.9)

    params_dict = dict(
        temp_val=0.09,
        tint_val=-0.03,
        sat_sky=1.18,
        sat_gnd=0.95,
        black_point=0.01,
        midtone=0.25,
        curve_rgb_lut=curve_rgb,
        contrast_global=0.12,
        sharp_amount=0.4,
        sharp_radius=1.2,
        atrous_structure=0.25,
        clarity_log=0.15,
        fit_scale=1.0,
        ref_min_dim=192,
    )
    cfg = astroloom_rs.WgpuChainConfig(**params_dict)

    img_id = sess.upload_rgb(img, mask)
    try:
        out_kwargs = np.asarray(sess.run_developer_chain(img_id, **params_dict), dtype=np.float32)
        out_cfg = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)
        out_dict = np.asarray(sess.run_developer_chain(img_id, config=params_dict), dtype=np.float32)
        out_override = np.asarray(
            sess.run_developer_chain(img_id, config=cfg, preview_max_dim=128),
            dtype=np.float32,
        )

        np.testing.assert_allclose(out_cfg, out_kwargs, atol=1e-6)
        np.testing.assert_allclose(out_dict, out_kwargs, atol=1e-6)
        assert max(out_override.shape[:2]) == 128

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            sess.run_developer_chain(img_id, bogus_param=123)
        with pytest.raises(TypeError, match="WgpuChainConfig, dict, or None"):
            sess.run_developer_chain(img_id, config=42)
    finally:
        assert sess.release_image(img_id)

    chunk_kw = np.asarray(
        sess.run_chunked_developer_chain(img, mask, chunk_size=128, **params_dict),
        dtype=np.float32,
    )
    chunk_cfg = np.asarray(
        sess.run_chunked_developer_chain(img, mask, config=cfg, chunk_size=128),
        dtype=np.float32,
    )
    np.testing.assert_allclose(chunk_cfg, chunk_kw, atol=1e-6)

    tile_kw = np.asarray(
        sess.render_tile_u8(img, mask, ox1=16, oy1=16, out_h=96, out_w=96, **params_dict),
        dtype=np.uint8,
    )
    tile_cfg = np.asarray(
        sess.render_tile_u8(img, mask, ox1=16, oy1=16, out_h=96, out_w=96, config=cfg),
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(tile_cfg, tile_kw)


def test_unified_rust_fft_blur_and_scratch_pool_smoke():
    astroloom_rs.clear_scratch_pool_rs()
    before = astroloom_rs.scratch_pool_stats_rs()

    # Large enough (>64 KiB) to exercise ScratchPool in WOW, NAFE, RL-FFT, and star trail color recovery
    rng = np.random.default_rng(7)
    img2d = np.ascontiguousarray(rng.uniform(0.05, 0.8, (200, 200)), dtype=np.float32)
    img3d = np.ascontiguousarray(rng.uniform(0.05, 0.8, (200, 200, 3)), dtype=np.float32)

    wow_out = np.asarray(astroloom_rs.apply_wow_edge_aware_rs(img2d, 100.0, 100.0, 20.0, 3))
    assert wow_out.shape == img2d.shape and np.isfinite(wow_out).all()

    nafe_out = np.asarray(
        astroloom_rs.apply_nafe_rs(img2d, 100.0, 100.0, 20.0, 0.08, 17, 0.08, 0.5, True)
    )
    assert nafe_out.shape == img2d.shape and np.isfinite(nafe_out).all()

    psf = generate_moffat_psf(fwhm=2.5)
    rl_out = richardson_lucy_deconvolve(img3d, psf, iterations=3, luminance_only=True, use_gpu=False)
    assert rl_out.shape == img3d.shape and np.isfinite(rl_out).all()

    trail_out = np.asarray(
        astroloom_rs.recover_star_trail_colors_rs(img3d, 1.4, 0.4, None, True)
    )
    assert trail_out.shape == img3d.shape and np.isfinite(trail_out).all()

    after = astroloom_rs.scratch_pool_stats_rs()
    assert after["hits"] > before["hits"]
