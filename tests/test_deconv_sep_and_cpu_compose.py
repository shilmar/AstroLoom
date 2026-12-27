"""Parity tests for Priority 6 (separable RL deconvolution) and Priority 7 (fused CPU layer compositor)."""
from __future__ import annotations

import os
import numpy as np
import pytest

import astroloom_rs
from core.mask_layers import (
    LAYER_KIND_ADJUSTMENT,
    LAYER_KIND_IMAGE,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    MaskLayer,
    apply_all_mask_layers,
    clear_subcomposite_cache,
    compose_layers_cpu_fused_if_eligible,
    compose_layers_gpu_if_eligible,
)


def _ref_convolve2d_reflect(src: np.ndarray, psf: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.filter2D(src, cv2.CV_32F, psf, borderType=cv2.BORDER_REFLECT)


def test_rl_separable_gaussian_matches_nonseparable_reference():
    rng = np.random.default_rng(7)
    img = rng.uniform(0.05, 0.90, (128, 160)).astype(np.float32)
    psf_sep = astroloom_rs.generate_gaussian_psf_rs(3.0, 1.0, 0.0, None)
    # Tiny perturbation breaks rank-1 detection so Rust takes Fft2dConvolver
    psf_nonsep = psf_sep.copy()
    psf_nonsep[0, 0] += 1e-4
    psf_nonsep /= psf_nonsep.sum()

    out_sep = astroloom_rs.richardson_lucy_deconv_rs(img, psf_sep, iterations=7, noise_threshold_sq=1e-5)
    out_fft = astroloom_rs.richardson_lucy_deconv_rs(img, psf_nonsep, iterations=7, noise_threshold_sq=1e-5)
    assert out_sep.shape == img.shape and np.all(np.isfinite(out_sep))
    # Tiny perturbation only shifts result slightly; ensure separable matches FFT closely
    max_d = float(np.max(np.abs(out_sep - out_fft)))
    assert max_d < 5e-3, f"Separable vs FFT RL diverged: {max_d:.6f}"


def test_rl_separable_elliptical_aligned_and_rotated():
    rng = np.random.default_rng(21)
    img = rng.uniform(0.05, 0.85, (96, 96)).astype(np.float32)
    # Axis-aligned elliptical Gaussian (separable) vs slightly rotated (FFT)
    psf_aligned = astroloom_rs.generate_gaussian_psf_rs(3.0, 1.6, 0.0, None)
    psf_rot = astroloom_rs.generate_gaussian_psf_rs(3.0, 1.6, 0.5, None)
    r_a = astroloom_rs.richardson_lucy_deconv_rs(img, psf_aligned, iterations=5, noise_threshold_sq=0.0)
    r_r = astroloom_rs.richardson_lucy_deconv_rs(img, psf_rot, iterations=5, noise_threshold_sq=0.0)
    assert float(np.max(np.abs(r_a - r_r))) < 0.05
    assert np.all((r_a >= 0.0) & (r_a <= 1.0))


def _run_legacy_cpu(composite, layers, **kwargs):
    clear_subcomposite_cache()
    import core.gpu_backend as gb
    import core.mask_layers.composer as comp
    orig_gpu = gb.is_wgpu_available
    orig_rust = comp._use_rust
    gb.is_wgpu_available = lambda: False
    comp._use_rust = lambda: False
    try:
        return apply_all_mask_layers(composite, layers, use_cache=False, **kwargs)
    finally:
        gb.is_wgpu_available = orig_gpu
        comp._use_rust = orig_rust


@pytest.mark.gpu
def test_cpu_fused_compose_full_starnet_parity():
    rng = np.random.default_rng(123)
    h, w = 520, 520
    base = rng.uniform(0.05, 0.85, (h, w, 3)).astype(np.float32)
    stars = np.clip(rng.normal(0.0, 0.15, (h, w, 3)), 0.0, 1.0).astype(np.float32)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:300, :] = 1.0
    sky_mask[280:320, :] = np.linspace(1.0, 0.0, 40, dtype=np.float32)[:, None]

    brush = np.zeros((h, w), dtype=np.float32)
    brush[100:260, 150:380] = 0.75

    l_stars = MaskLayer(name="Estrellas", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS, opacity=0.85)
    l_luma = MaskLayer(
        name="Luma", layer_kind=LAYER_KIND_ADJUSTMENT, mask_type=MASK_TYPE_LUMA,
        luma_min=0.25, luma_max=0.75, feather=0.10, highlights=-0.25, exposure=0.15,
    )
    l_rad = MaskLayer(
        name="Radial", layer_kind=LAYER_KIND_ADJUSTMENT, mask_type=MASK_TYPE_GRADIENT_RADIAL,
        radial_center=(0.5, 0.35), radial_radius_x=0.3, radial_radius_y=0.25,
        exposure=0.35, shadows=0.2, saturation=1.15, limit_mask=LIMIT_MASK_SKY,
    )
    l_gnd = MaskLayer(
        name="Suelo", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_GROUND,
        opacity=0.92, contrast=0.15, highlights=-0.3, saturation=0.85,
        curve_points=[(0.0, 0.0), (0.5, 0.56), (1.0, 1.0)],
    )
    l_brush = MaskLayer(
        name="Pincel", layer_kind=LAYER_KIND_ADJUSTMENT, mask_type=MASK_TYPE_BRUSH,
        exposure=-0.2, shadows=0.4, saturation=1.2, temp=0.1, tint=-0.05,
    )
    l_brush.brush_mask = brush
    l_starless = MaskLayer(
        name="Starless", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARLESS,
        opacity=0.95, contrast=-0.1, shadows=0.25, highlights=-0.2, saturation=1.1,
    )
    layers = [l_stars, l_luma, l_rad, l_gnd, l_brush, l_starless]

    fused_out = compose_layers_cpu_fused_if_eligible(
        base, layers, master_sky_mask=sky_mask, starless_image=base, stars_image=stars
    )
    assert fused_out is not None
    gpu_out = compose_layers_gpu_if_eligible(
        base, layers, master_sky_mask=sky_mask, starless_image=base, stars_image=stars
    )
    if gpu_out is not None:
        assert float(np.max(np.abs(fused_out - gpu_out))) < 1e-4

    # Compare against sequential Python/Rust CPU path
    import core.gpu_backend as gb
    orig_gpu = gb.is_wgpu_available
    gb.is_wgpu_available = lambda: False
    try:
        # Force sequential by passing small min_pixels bypass via direct apply_all_mask_layers?
        # Here test opacity<1 zero_gain & direct specs against legacy
        leg_out = _run_legacy_cpu(base, layers, master_sky_mask=sky_mask, starless_image=base, stars_image=stars)
    finally:
        gb.is_wgpu_available = orig_gpu
    assert float(np.max(np.abs(fused_out - leg_out))) < 2e-3


@pytest.mark.gpu
def test_cpu_fused_all_blend_modes_match_gpu():
    rng = np.random.default_rng(55)
    h, w = 512, 512
    base = rng.uniform(0.05, 0.95, (h, w, 3)).astype(np.float32)
    top = rng.uniform(0.05, 0.95, (h, w, 3)).astype(np.float32)
    mask = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    specs = [
        {"blend_mode": mode, "opacity": 0.7, "top_rgb": top, "mask": mask, "exposure": 0.1, "saturation": 1.1}
        for mode in ("normal", "screen", "luminosity", "soft_light", "overlay", "multiply")
    ]
    cpu_out = np.asarray(astroloom_rs.compose_layers_fused_rs(base, specs), dtype=np.float32)
    from core.gpu_backend import get_wgpu_session, is_wgpu_available
    if is_wgpu_available():
        gpu_out = np.asarray(get_wgpu_session().compose_layers_gpu(base, specs), dtype=np.float32)
        assert float(np.max(np.abs(cpu_out - gpu_out))) < 1e-4
    else:
        assert cpu_out.shape == base.shape and np.all(np.isfinite(cpu_out))


@pytest.mark.gpu
@pytest.mark.local_data
def test_cpu_fused_fps_audit_parity_and_speed():
    proj_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "imagenes", "FPS_audit.devloom")
    if not os.path.exists(proj_path):
        pytest.skip("imagenes/FPS_audit.devloom not present")

    import cv2
    from core.project_io import load_devloom_project
    from gui.developer.pipeline import ResolutionPyramid

    p = load_devloom_project(proj_path)
    sl = np.ascontiguousarray(ResolutionPyramid(p["starnet"]["image_starless"], 1600, 4).preview, np.float32)
    st = np.ascontiguousarray(ResolutionPyramid(p["starnet"]["image_stars"], 1600, 4).preview, np.float32)
    m = np.ascontiguousarray(cv2.resize(p["master_sky_mask"], (sl.shape[1], sl.shape[0])), np.float32)
    m3 = np.ascontiguousarray(np.repeat(m[..., None], 3, axis=2), np.float32)
    layers = [MaskLayer.from_dict(ld) for ld in p["mask_layers"]]

    fused_out = compose_layers_cpu_fused_if_eligible(
        sl, layers, master_sky_mask=m3, starless_image=sl, stars_image=st
    )
    gpu_out = compose_layers_gpu_if_eligible(
        sl, layers, master_sky_mask=m3, starless_image=sl, stars_image=st
    )
    assert fused_out is not None
    if gpu_out is not None:
        assert float(np.max(np.abs(fused_out - gpu_out))) < 1e-4


@pytest.mark.gpu
def test_rl_wgpu_separable_and_nonseparable_parity():
    from core.gpu_backend import is_wgpu_available
    if not is_wgpu_available():
        pytest.skip("wgpu not available")

    rng = np.random.default_rng(99)
    img = rng.uniform(0.02, 0.90, (128, 160)).astype(np.float32)
    sm = (img > 0.65).astype(np.float32)
    df = (img * 0.992).astype(np.float32)
    for aspect, angle in ((1.0, 0.0), (1.6, 25.0)):
        psf = astroloom_rs.generate_moffat_psf_rs(2.7, 4.5, aspect, angle, 15)
        r_cpu = astroloom_rs.richardson_lucy_deconv_rs(
            img, psf, iterations=7, noise_threshold_sq=1e-4, bright_star_mask=sm, deringing_floor=df
        )
        r_gpu = astroloom_rs.richardson_lucy_deconv_wgpu_rs(
            img, psf, iterations=7, noise_threshold_sq=1e-4, bright_star_mask=sm, deringing_floor=df
        )
        assert float(np.max(np.abs(r_cpu - r_gpu))) < 1e-4
