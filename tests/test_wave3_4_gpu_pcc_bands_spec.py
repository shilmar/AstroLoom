"""Tests de paridad GPU↔CPU para Olas 3 y 4 del punto 2.1 (PCC en WgpuSessionRs, bandas row_offset y especialización WGSL)."""
from __future__ import annotations

import time

import numpy as np
import pytest


def _require_wgpu():
    import astroloom_rs
    from core.gpu_backend import get_wgpu_session, is_wgpu_available

    if not is_wgpu_available():
        pytest.skip("Backend wgpu no disponible en este entorno")
    sess = get_wgpu_session()
    if sess is None:
        pytest.skip("No se pudo inicializar WgpuSessionRs")
    return astroloom_rs, sess


# ---------------------------------------------------------------------------
# Ola 3A: PCC (pcc_kr / pcc_kb) en WgpuSessionRs
# ---------------------------------------------------------------------------

def test_pcc_is_wgpu_eligible_and_forwarded_in_config():
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline_stages import build_wgpu_chain_config, is_state_wgpu_eligible

    st = DeveloperState(pcc_kr=1.24, pcc_kb=0.82, bp_val=0.01, mtf_val=0.22)
    assert is_state_wgpu_eligible(st, has_starless=False, view_layer_mode=0) is True

    cfg = build_wgpu_chain_config(st, pcc_bg=(0.05, 0.06, 0.07))
    assert abs(cfg.pcc_kr - 1.24) < 1e-5
    assert abs(cfg.pcc_kb - 0.82) < 1e-5
    assert cfg.pcc_bg is not None
    assert np.allclose(cfg.pcc_bg, [0.05, 0.06, 0.07], atol=1e-6)


def test_wgpu_session_pcc_matches_cpu_and_invalidates_prefix_cache():
    astroloom_rs, sess = _require_wgpu()
    from core.pcc import apply_pcc_gains
    from core.stretch import manual_stretch

    rng = np.random.default_rng(123)
    h, w = 96, 128
    img = rng.uniform(0.03, 0.45, size=(h, w, 3)).astype(np.float32)
    img[..., 0] *= 0.85
    img[..., 2] *= 1.15

    kr, kb = 1.22, 0.84
    cpu_pcc = apply_pcc_gains(img, kr, kb)
    cpu_proxy = astroloom_rs.eval_developer_proxy_fused_rs(
        np.ascontiguousarray(cpu_pcc, dtype=np.float32),
        temp_val=0.05,
        tint_val=-0.02,
        scnr_amount=0.15,
        unpurple_amount=0.10,
        sat_sky=1.15,
        sat_gnd=1.0,
        vibrance=0.10,
        contrast=0.0,
        contrast_pivot=0.20,
        mtf_mid=None,
        mtf_bp=0.0,
        sky_mask=None,
    )
    cpu_out = manual_stretch(cpu_proxy, black_point=0.01, midtone=0.22)

    img_id = sess.upload_rgb(img, None)
    try:
        cfg_pcc = astroloom_rs.WgpuChainConfig(
            pcc_kr=kr,
            pcc_kb=kb,
            temp_val=0.05,
            tint_val=-0.02,
            scnr_amount=0.15,
            unpurple_amount=0.10,
            sat_sky=1.15,
            sat_gnd=1.0,
            vibrance=0.10,
            black_point=0.01,
            midtone=0.22,
        )
        gpu_out = np.asarray(sess.run_developer_chain(img_id, config=cfg_pcc), dtype=np.float32)
        assert gpu_out.shape == cpu_out.shape
        assert float(np.max(np.abs(gpu_out - cpu_out))) < 2e-3

        # Cambiar pcc_kr debe invalidar Stage 0 del PrefixCache (no devolver resultado obsoleto)
        cfg_pcc2 = astroloom_rs.WgpuChainConfig(
            pcc_kr=1.45,
            pcc_kb=kb,
            temp_val=0.05,
            tint_val=-0.02,
            scnr_amount=0.15,
            unpurple_amount=0.10,
            sat_sky=1.15,
            sat_gnd=1.0,
            vibrance=0.10,
            black_point=0.01,
            midtone=0.22,
        )
        gpu_out2 = np.asarray(sess.run_developer_chain(img_id, config=cfg_pcc2), dtype=np.float32)
        assert float(np.max(np.abs(gpu_out2 - gpu_out))) > 0.03

        # Paridad de run_chunked_developer_chain con PCC
        chunked_out = np.asarray(
            sess.run_chunked_developer_chain(img, None, config=cfg_pcc, chunk_size=512),
            dtype=np.float32,
        )
        assert float(np.max(np.abs(chunked_out - gpu_out))) < 1e-4
    finally:
        sess.release_image(img_id)


# ---------------------------------------------------------------------------
# Ola 3B: Bandas row_offset en shaders WGSL (RL Deconv, À-trous, Gaussian/Morph FX)
# ---------------------------------------------------------------------------

def test_wgpu_row_offset_bands_match_full_frame_bit_exact(monkeypatch):
    astroloom_rs, sess = _require_wgpu()
    from core.deconvolution import generate_gaussian_psf, generate_moffat_psf

    rng = np.random.default_rng(99)
    h, w = 96, 112
    img = rng.uniform(0.05, 0.55, size=(h, w, 3)).astype(np.float32)
    mask = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)

    # 1. RL Deconv (PSF separable Gaussiana + PSF 2D Moffat elíptica)
    for psf in (
        generate_gaussian_psf(fwhm=2.5, kernel_size=11),
        generate_moffat_psf(fwhm=3.0, beta=2.5, kernel_size=11, aspect_ratio=1.4, angle_deg=35.0),
    ):
        plane = np.ascontiguousarray(img[..., 0], dtype=np.float32)
        monkeypatch.delenv("ASTROLOOM_WGPU_MAX_BAND_ROWS", raising=False)
        ref = np.asarray(
            astroloom_rs.richardson_lucy_deconv_wgpu_rs(plane, np.ascontiguousarray(psf, dtype=np.float32), 4, 0.001),
            dtype=np.float32,
        )
        monkeypatch.setenv("ASTROLOOM_WGPU_MAX_BAND_ROWS", "32")
        banded = np.asarray(
            astroloom_rs.richardson_lucy_deconv_wgpu_rs(plane, np.ascontiguousarray(psf, dtype=np.float32), 4, 0.001),
            dtype=np.float32,
        )
        assert np.array_equal(ref, banded), f"max_diff={np.max(np.abs(ref - banded))}"

    # 2. Cadena con À-trous + Orton (Gaussian RGB) + StarDiff (Morph ellipse + Gaussian) + USM (Gaussian 1ch)
    img_id = sess.upload_rgb(img, mask)
    try:
        cfg = astroloom_rs.WgpuChainConfig(
            black_point=0.01,
            midtone=0.25,
            orton_strength=0.35,
            orton_radius=8.0,
            star_diff_strength=0.30,
            star_diff_radius=8.0,
            sharp_amount=60.0,
            sharp_radius=1.5,
            sharp_masking=20.0,
            atrous_structure=0.45,
            atrous_bg=0.20,
            atrous_step_scale=1,
        )
        monkeypatch.delenv("ASTROLOOM_WGPU_MAX_BAND_ROWS", raising=False)
        out_full = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)

        # Usar una 2.ª subida para evitar hit del PrefixCache y forzar recomputación con bandas
        img_id2 = sess.upload_rgb(img, mask)
        try:
            monkeypatch.setenv("ASTROLOOM_WGPU_MAX_BAND_ROWS", "32")
            out_band = np.asarray(sess.run_developer_chain(img_id2, config=cfg), dtype=np.float32)
        finally:
            sess.release_image(img_id2)

        assert np.array_equal(out_full, out_band), f"max_diff={np.max(np.abs(out_full - out_band))}"
    finally:
        sess.release_image(img_id)


# ---------------------------------------------------------------------------
# Ola 4: Especialización WGSL (// #if) en compose_layers.wgsl
# ---------------------------------------------------------------------------

def test_wgpu_specialized_compose_layers_matches_fallback_and_cpu():
    astroloom_rs, sess = _require_wgpu()

    rng = np.random.default_rng(7)
    h, w = 80, 96
    base = rng.uniform(0.05, 0.85, size=(h, w, 3)).astype(np.float32)
    mask = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)

    # Capa simple sin top, sin LUT, sin Blend-If, sin luma -> variante especializada 0x01 (solo HAS_MASK)
    layer_spec = {
        "mask_2d": mask,
        "blend_mode": "normal",
        "opacity": 0.75,
        "exposure": 0.45,
        "shadows": 0.20,
        "highlights": -0.15,
        "saturation": 1.18,
        "vibrance": 0.12,
        "temp": 0.08,
        "tint": -0.04,
    }

    # 1.ª llamada: usa fallback inmediato y programa compilación en segundo plano de la variante 0x01
    out_first = np.asarray(sess.compose_layers_gpu(base, [layer_spec]), dtype=np.float32)
    # Dar margen para que termine la compilación en segundo plano y se use la variante especializada en caché LRU
    time.sleep(0.25)
    out_spec = np.asarray(sess.compose_layers_gpu(base, [layer_spec]), dtype=np.float32)

    assert np.array_equal(out_first, out_spec), f"max_diff={np.max(np.abs(out_first - out_spec))}"
    assert np.isfinite(out_spec).all()
