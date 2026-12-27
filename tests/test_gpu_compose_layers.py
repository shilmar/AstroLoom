"""Tests de paridad float32 GPU (compose_layers.wgsl) vs CPU para pilas multicapa e imagen."""
from __future__ import annotations

import os
import numpy as np
import pytest

from core.gpu_backend import clear_wgpu_pool, is_wgpu_available
from core.mask_layers import (
    LAYER_KIND_ADJUSTMENT,
    LAYER_KIND_IMAGE,
    LIMIT_MASK_GROUND,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    MaskLayer,
    apply_all_mask_layers,
    clear_subcomposite_cache,
    compose_layers_gpu_if_eligible,
)


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not is_wgpu_available(), reason="wgpu GPU backend not available"),
]


def _run_cpu(composite, layers, **kwargs):
    clear_subcomposite_cache()
    import core.gpu_backend as gb
    orig = gb.is_wgpu_available
    gb.is_wgpu_available = lambda: False
    try:
        return apply_all_mask_layers(composite, layers, use_cache=False, **kwargs)
    finally:
        gb.is_wgpu_available = orig


def test_gpu_compose_full_starnet_stack_parity():
    rng = np.random.default_rng(123)
    h, w = 520, 520
    base = rng.uniform(0.05, 0.85, (h, w, 3)).astype(np.float32)
    stars = np.clip(rng.normal(0.0, 0.15, (h, w, 3)), 0.0, 1.0).astype(np.float32)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:300, :] = 1.0
    sky_mask[280:320, :] = np.linspace(1.0, 0.0, 40, dtype=np.float32)[:, None]

    brush = np.zeros((h, w), dtype=np.float32)
    brush[100:260, 150:380] = 0.75

    l_stars = MaskLayer(
        name="Estrellas", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS,
        opacity=0.85,
    )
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

    cpu_out = _run_cpu(base, layers, master_sky_mask=sky_mask, starless_image=base, stars_image=stars)
    gpu_out = compose_layers_gpu_if_eligible(
        base, layers, master_sky_mask=sky_mask, starless_image=base, stars_image=stars
    )
    assert gpu_out is not None
    assert gpu_out.shape == cpu_out.shape
    assert gpu_out.dtype == np.float32
    diff = float(np.max(np.abs(gpu_out - cpu_out)))
    mean_d = float(np.mean(np.abs(gpu_out - cpu_out)))
    assert diff < 2e-3, f"GPU/CPU max diff too large: {diff:.6f} (mean={mean_d:.6f})"
    assert mean_d < 5e-5, f"GPU/CPU mean diff too large: {mean_d:.6f}"


def test_gpu_compose_vram_cache_reflects_mutated_layer():
    rng = np.random.default_rng(7)
    h, w = 512, 512
    base = rng.uniform(0.1, 0.7, (h, w, 3)).astype(np.float32)
    sky_mask = np.ones((h, w), dtype=np.float32)

    l_top = MaskLayer(name="Top", mask_type=MASK_TYPE_LUMA, luma_min=0.1, luma_max=0.9, highlights=-0.1)
    l_bot = MaskLayer(name="Base", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_BASE, exposure=0.1)
    layers = [l_top, l_bot]

    clear_wgpu_pool()
    r1 = compose_layers_gpu_if_eligible(base, layers, master_sky_mask=sky_mask)
    assert r1 is not None

    snap = [l.shallow_snapshot() for l in layers]
    snap[0].highlights = -0.8
    r2 = compose_layers_gpu_if_eligible(base, snap, master_sky_mask=sky_mask)
    assert r2 is not None
    assert not np.allclose(r1, r2, atol=1e-3)

    cpu_r2 = _run_cpu(base, snap, master_sky_mask=sky_mask)
    assert float(np.max(np.abs(r2 - cpu_r2))) < 2e-3


def test_gpu_compose_image_base_opacity_zero_gain():
    rng = np.random.default_rng(99)
    h, w = 512, 512
    base = rng.uniform(0.2, 0.8, (h, w, 3)).astype(np.float32)
    layers = [
        MaskLayer(name="Base", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_BASE, opacity=0.45),
    ]
    gpu_out = compose_layers_gpu_if_eligible(base, layers)
    cpu_out = _run_cpu(base, layers)
    assert gpu_out is not None
    assert float(np.max(np.abs(gpu_out - cpu_out))) < 1e-5


def test_gpu_compose_luma_inverted_and_blend_if_parity():
    rng = np.random.default_rng(11)
    h, w = 512, 512
    base = rng.uniform(0.05, 0.95, (h, w, 3)).astype(np.float32)
    l_bot = MaskLayer(name="Base", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_BASE, exposure=0.25)
    l_inv = MaskLayer(
        name="LumaInv", mask_type=MASK_TYPE_LUMA,
        luma_min=0.3, luma_max=0.7, feather=0.08, inverted=True,
        exposure=-0.2, saturation=1.1,
        blend_if_under_sh=0.1, blend_if_under_sh_f=0.1,
        blend_if_under_hi=0.9, blend_if_under_hi_f=0.1,
    )
    layers = [l_inv, l_bot]
    gpu_out = compose_layers_gpu_if_eligible(base, layers)
    cpu_out = _run_cpu(base, layers)
    assert gpu_out is not None
    assert float(np.max(np.abs(gpu_out - cpu_out))) < 2e-3


def test_gpu_compose_falls_back_for_ineligible_layers():
    h, w = 512, 512
    base = np.full((h, w, 3), 0.3, dtype=np.float32)
    sky_mask = np.ones((h, w), dtype=np.float32)

    assert compose_layers_gpu_if_eligible(base, [MaskLayer(sharp_amount=20.0)]) is None
    assert compose_layers_gpu_if_eligible(base, [MaskLayer(refine_edges=True, refine_strength=0.5)]) is None
    assert compose_layers_gpu_if_eligible(
        base,
        [MaskLayer(layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_RASTER, image_data=base)],
    ) is None
    assert compose_layers_gpu_if_eligible(
        base,
        [MaskLayer(layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS, exposure=0.5)],
    ) is None
    assert compose_layers_gpu_if_eligible(
        base,
        [MaskLayer(mask_type=MASK_TYPE_LUMA, inverted=True, limit_mask=LIMIT_MASK_GROUND, exposure=0.2)],
        master_sky_mask=sky_mask,
    ) is None


@pytest.mark.local_data
def test_gpu_compose_fps_audit_project_parity():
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

    cpu_out = _run_cpu(sl, layers, master_sky_mask=m3, starless_image=sl, stars_image=st)
    gpu_out = compose_layers_gpu_if_eligible(
        sl, layers, master_sky_mask=m3, starless_image=sl, stars_image=st
    )
    assert gpu_out is not None
    diff = float(np.max(np.abs(gpu_out - cpu_out)))
    mean_d = float(np.mean(np.abs(gpu_out - cpu_out)))
    assert diff < 2e-3, f"FPS_audit GPU/CPU max diff={diff:.6f} mean={mean_d:.6f}"
    assert mean_d < 5e-5, f"FPS_audit GPU/CPU mean diff={mean_d:.6f}"
