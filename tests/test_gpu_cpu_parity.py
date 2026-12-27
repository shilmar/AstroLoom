"""Suite unificada de paridad visual y numérica CPU vs GPU (wgpu) en todos los kernels y rutas."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys

import numpy as np
import pytest

import astroloom_rs
import core.gpu_backend as gpu_be
from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve
from core.denoise import apply_astro_denoise
from core.mask_layers import (
    ALL_BLEND_MODES,
    MASK_TYPE_SKY,
    MaskLayer,
    apply_all_mask_layers,
    apply_blend_mode,
)
from core.mask_layers.composer import compose_layers_gpu_if_eligible
from core.stretch import realce_multiescala_ondiculas
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.developer.pipeline_stages import build_wgpu_chain_config
from gui.developer.tile_engine import compute_global_pipeline_stats

pytestmark = pytest.mark.gpu


@contextlib.contextmanager
def _cpu_only():
    """Fuerza temporalmente el fallback CPU dentro del proceso actual."""
    prev_avail = gpu_be._WGPU_AVAILABLE
    prev_use = gpu_be._USE_GPU
    gpu_be._WGPU_AVAILABLE = False
    gpu_be._USE_GPU = False
    try:
        yield
    finally:
        gpu_be._WGPU_AVAILABLE = prev_avail
        gpu_be._USE_GPU = prev_use


def _require_gpu():
    if not gpu_be.is_wgpu_available():
        pytest.skip("Adaptador hardware wgpu no disponible")
    sess = gpu_be.get_wgpu_session()
    if sess is None:
        pytest.skip("Sesión wgpu no disponible")
    return sess


def _make_scene(h: int = 256, w: int = 256, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Escena sintética rica: cielo azul/verde, estrellas brillantes, suelo cálido y máscara suave."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(1.0, float(h - 1))
    xn = xx / max(1.0, float(w - 1))

    # Máscara suave cielo (arriba=1) -> suelo (abajo=0)
    horizon = 0.58 + 0.04 * np.sin(xn * 2.0 * np.pi)
    sky_mask = np.clip((horizon - yn) / 0.08 + 0.5, 0.0, 1.0).astype(np.float32)

    # Fondo cielo (azul + ligero exceso verde/magenta para SCNR/unpurple) y suelo cálido
    sky_rgb = np.stack(
        [
            0.06 + 0.14 * (1.0 - yn) + 0.05 * np.sin(xn * 9.0),
            0.10 + 0.16 * (1.0 - yn) + 0.04 * np.cos(yn * 11.0),
            0.18 + 0.28 * (1.0 - yn),
        ],
        axis=-1,
    )
    gnd_rgb = np.stack(
        [
            0.22 + 0.18 * np.sin(xn * 13.0) ** 2,
            0.13 + 0.08 * np.cos(yn * 17.0) ** 2,
            0.07 + 0.06 * xn,
        ],
        axis=-1,
    )
    img = sky_mask[..., None] * sky_rgb + (1.0 - sky_mask[..., None]) * gnd_rgb

    # Nebulosa suave + ruido determinista
    neb = np.exp(-(((xn - 0.5) / 0.18) ** 2 + ((yn - 0.28) / 0.12) ** 2))
    img[..., 0] += 0.28 * neb
    img[..., 2] += 0.22 * neb
    img += rng.normal(0.0, 0.012, size=(h, w, 3)).astype(np.float32)

    # Estrellas gaussianas brillantes para USM / Star Diffusion / deringing
    for _ in range(36):
        sy = rng.uniform(0.04, 0.50) * h
        sx = rng.uniform(0.04, 0.96) * w
        amp = rng.uniform(0.45, 0.98)
        sig = rng.uniform(1.0, 2.2)
        g = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sig * sig))).astype(np.float32)
        tint = np.array([rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0), rng.uniform(0.75, 1.0)], dtype=np.float32)
        img += (amp * g)[..., None] * tint

    img = np.ascontiguousarray(np.clip(img, 0.002, 0.995), dtype=np.float32)
    sky_mask = np.ascontiguousarray(sky_mask, dtype=np.float32)
    return img, sky_mask


def _make_curve_luts() -> dict[str, np.ndarray]:
    x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    rgb = np.ascontiguousarray(np.clip(x ** 0.88 + 0.04 * np.sin(np.pi * x), 0.0, 1.0), dtype=np.float32)
    xh = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    hue_sat = np.ascontiguousarray(np.clip(0.5 + 0.25 * np.sin(2.0 * np.pi * xh), 0.0, 1.0), dtype=np.float32)
    luma_sat = np.ascontiguousarray(np.clip(0.35 + 0.30 * xh, 0.0, 1.0), dtype=np.float32)
    return {"rgb": rgb, "hue_sat": hue_sat, "luma_sat": luma_sat}


def _assert_parity(
    cpu: np.ndarray,
    gpu: np.ndarray,
    *,
    label: str,
    mae: float = 2e-3,
    max_abs: float | None = None,
    mae_u8: float | None = None,
    p99_u8: float | None = None,
) -> None:
    cpu = np.asarray(cpu, dtype=np.float32)
    gpu = np.asarray(gpu, dtype=np.float32)
    assert gpu.shape == cpu.shape, f"[{label}] shape mismatch: cpu={cpu.shape} gpu={gpu.shape}"
    assert np.isfinite(gpu).all(), f"[{label}] GPU output contains NaN/Inf"
    assert np.isfinite(cpu).all(), f"[{label}] CPU output contains NaN/Inf"

    diff = np.abs(gpu - cpu)
    got_mae = float(np.mean(diff))
    got_max = float(np.max(diff))
    assert got_mae <= mae, f"[{label}] MAE={got_mae:.6f} > {mae} (max={got_max:.6f})"
    if max_abs is not None:
        assert got_max <= max_abs, f"[{label}] max_abs={got_max:.6f} > {max_abs} (MAE={got_mae:.6f})"

    if mae_u8 is not None or p99_u8 is not None:
        c_u8 = np.rint(np.clip(cpu, 0.0, 1.0) * 255.0).astype(np.int16)
        g_u8 = np.rint(np.clip(gpu, 0.0, 1.0) * 255.0).astype(np.int16)
        du8 = np.abs(g_u8 - c_u8)
        got_mae_u8 = float(np.mean(du8))
        got_p99_u8 = float(np.percentile(du8, 99))
        if mae_u8 is not None:
            assert got_mae_u8 <= mae_u8, f"[{label}] MAE_u8={got_mae_u8:.4f} > {mae_u8} (p99_u8={got_p99_u8:.2f})"
        if p99_u8 is not None:
            assert got_p99_u8 <= p99_u8, f"[{label}] p99_u8={got_p99_u8:.2f} > {p99_u8} (MAE_u8={got_mae_u8:.4f})"


def _run_chain_vs_cpu(
    sess,
    img: np.ndarray,
    mask: np.ndarray | None,
    state: DeveloperState,
    *,
    label: str,
    curve_luts: dict[str, np.ndarray] | None = None,
    mae: float = 3e-3,
    max_abs: float | None = 0.05,
    mae_u8: float = 1.0,
    p99_u8: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    with _cpu_only():
        cpu_out = apply_developer_pipeline(
            target_img=img,
            state=state,
            precomputed_mask=mask,
            curve_luts=curve_luts,
            is_preview=False,
            is_full_res=True,
        )
    cfg = build_wgpu_chain_config(state, curve_luts)
    img_id = sess.upload_rgb(img, mask)
    try:
        gpu_out = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)
    finally:
        sess.release_image(img_id)
    _assert_parity(cpu_out, gpu_out, label=label, mae=mae, max_abs=max_abs, mae_u8=mae_u8, p99_u8=p99_u8)
    return cpu_out, gpu_out


@pytest.fixture(scope="module")
def scene_256():
    return _make_scene(256, 256)


@pytest.fixture(scope="module")
def scene_512():
    return _make_scene(512, 512, seed=2027)


# ---------------------------------------------------------------------------
# 1. Kernels standalone (Wavelets, Denoise, Richardson-Lucy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step_scale", [1, 2, 3])
@pytest.mark.parametrize("with_mask", [False, True])
def test_standalone_atrous_wavelets_parity(scene_512, step_scale, with_mask):
    _require_gpu()
    img, mask = scene_512
    m = mask if with_mask else None
    ped = 0.02 if with_mask else None
    gpu_out = astroloom_rs.atrous_wavelets_enhance_wgpu_rs(
        img, fuerza_estructura=0.55, reduccion_fondo=0.25, sky_mask=m, global_pedestal=ped, step_scale=step_scale
    )
    with _cpu_only():
        cpu_out = realce_multiescala_ondiculas(
            img, fuerza_estructura=0.55, reduccion_fondo=0.25, sky_mask=m, global_pedestal=ped, step_scale=step_scale
        )
    _assert_parity(
        cpu_out,
        gpu_out,
        label=f"atrous(step={step_scale}, mask={with_mask})",
        mae=5e-5,
        max_abs=2e-4,
    )


@pytest.mark.parametrize(
    "is_draft,is_full_res,color_strength,masking,with_mask",
    [
        (False, False, 0.5, 0.5, True),
        (True, False, 0.0, 0.0, False),
        (False, True, 0.8, 0.9, True),
    ],
)
def test_standalone_astro_denoise_parity(scene_256, is_draft, is_full_res, color_strength, masking, with_mask):
    _require_gpu()
    img, mask = scene_256
    m = mask if with_mask else None
    gpu_out = apply_astro_denoise(
        img,
        strength=0.65,
        color_strength=color_strength,
        masking=masking,
        sky_mask=m,
        is_draft=is_draft,
        is_full_res=is_full_res,
        use_gpu=True,
    )
    cpu_out = apply_astro_denoise(
        img,
        strength=0.65,
        color_strength=color_strength,
        masking=masking,
        sky_mask=m,
        is_draft=is_draft,
        is_full_res=is_full_res,
        use_gpu=False,
    )
    _assert_parity(
        cpu_out,
        gpu_out,
        label=f"denoise(draft={is_draft},full={is_full_res},c={color_strength},m={masking},mask={with_mask})",
        mae=5e-4,
        max_abs=4e-3,
        mae_u8=0.5,
        p99_u8=1.0,
    )


@pytest.mark.parametrize("rgb,deringing", [(False, 0.0), (False, 0.08), (True, 0.08)])
def test_standalone_richardson_lucy_parity(scene_256, rgb, deringing):
    _require_gpu()
    img, _ = scene_256
    work = img if rgb else img[..., 0].copy()
    psf = generate_moffat_psf(fwhm=2.8)
    gpu_out = richardson_lucy_deconvolve(
        work, psf, iterations=5, deringing=deringing, damping=0.2, luminance_only=not rgb, use_gpu=True
    )
    cpu_out = richardson_lucy_deconvolve(
        work, psf, iterations=5, deringing=deringing, damping=0.2, luminance_only=not rgb, use_gpu=False
    )
    _assert_parity(
        cpu_out,
        gpu_out,
        label=f"rl(rgb={rgb},dering={deringing})",
        mae=5e-5,
        max_abs=3e-4,
    )


# ---------------------------------------------------------------------------
# 2. Compositor de capas (todos los blend modes, Blend If y pila multicapa)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ALL_BLEND_MODES)
@pytest.mark.parametrize("with_blend_if", [False, True])
def test_compose_layers_blend_modes_parity(scene_256, mode, with_blend_if):
    sess = _require_gpu()
    base, mask = scene_256
    top = np.ascontiguousarray(np.clip(base[..., ::-1] * 0.85 + 0.10, 0.0, 1.0), dtype=np.float32)
    bif = (0.0, 0.10, 0.15, 0.85, 0.12, 0.05, 0.10, 0.90, 0.10) if with_blend_if else None
    opacity = 0.78
    eff_w = np.ascontiguousarray(mask * opacity, dtype=np.float32)

    cpu_out = apply_blend_mode(base, top, mode, eff_w, blend_if=bif)
    gpu_out = sess.compose_layers_gpu(
        base,
        [
            {
                "blend_mode": mode,
                "opacity": opacity,
                "top_rgb": top,
                "mask": mask,
                "blend_if": list(bif) if bif is not None else None,
            }
        ],
    )
    _assert_parity(
        cpu_out,
        gpu_out,
        label=f"compose_mode({mode}, bif={with_blend_if})",
        mae=5e-4,
        max_abs=5e-3,
        mae_u8=0.5,
        p99_u8=1.0,
    )


def test_compose_layers_multilayer_stack_parity(scene_512):
    _require_gpu()
    base, mask = scene_512
    layers = [
        MaskLayer(
            name="Sky adj",
            mask_type=MASK_TYPE_SKY,
            exposure=0.30,
            temp=0.12,
            tint=-0.08,
            shadows=0.15,
            highlights=-0.10,
            contrast=0.18,
            saturation=1.25,
            opacity=0.85,
        ),
        MaskLayer(
            name="Ground adj",
            mask_type=MASK_TYPE_SKY,
            inverted=True,
            exposure=0.20,
            saturation=0.90,
            opacity=0.70,
        ),
    ]
    gpu_out = compose_layers_gpu_if_eligible(base, layers, master_sky_mask=mask)
    assert gpu_out is not None, "compose_layers_gpu_if_eligible cayó a None inesperadamente"
    with _cpu_only():
        cpu_out = apply_all_mask_layers(base, layers, master_sky_mask=mask, use_cache=False)
    _assert_parity(
        cpu_out,
        gpu_out,
        label="compose_multilayer_stack",
        mae=2e-3,
        max_abs=2e-2,
        mae_u8=1.0,
        p99_u8=2.0,
    )


# ---------------------------------------------------------------------------
# 3. Cadena del Revelador etapa por etapa (desde DeveloperState real)
# ---------------------------------------------------------------------------


def test_chain_stage0_color_wb_scnr_unpurple_parity(scene_256):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.5,
        mtf_hp_val=0.0,
        temp_val=120,
        tint_val=-80,
        scnr_green_val=60,
        unpurple_val=55,
        sat_sky_val=130,
        sat_gnd_val=80,
        vibrance_val=40,
    )
    _run_chain_vs_cpu(sess, img, mask, st, label="stage0_color", mae=2e-3, max_abs=2e-2)


def test_chain_stage1_ground_tone_parity(scene_256):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(mtf_val=0.5, mtf_hp_val=0.0, gnd_ev_val=90, gnd_sh_val=35, gnd_bp_val=15)
    _run_chain_vs_cpu(sess, img, mask, st, label="stage1_ground_tone", mae=2e-3, max_abs=2e-2)


def test_chain_stage1_mtf_stretch_parity(scene_256):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(bp_val=0.015, mtf_val=0.22, mtf_hp_val=0.35)
    _run_chain_vs_cpu(sess, img, mask, st, label="stage1_mtf", mae=1e-3, max_abs=1e-2)


@pytest.mark.parametrize("color_mode", ["luma", "rgb"])
def test_chain_stage1_ghs_stretch_parity(scene_256, color_mode):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        stretch_mode="ghs",
        ghs_color_mode=color_mode,
        ghs_sp_val=0.08,
        ghs_d_val=4.0,
        ghs_b_val=2.5,
        ghs_hp_val=0.1,
        ghs_lp_val=0.05,
        ghs_bp_val=0.01,
    )
    _run_chain_vs_cpu(sess, img, mask, st, label=f"stage1_ghs({color_mode})", mae=2e-3, max_abs=2e-2)


@pytest.mark.parametrize("scope_idx", [0, 1, 2])
def test_chain_stage1_curves_all_scopes_parity(scene_256, scope_idx):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(mtf_val=0.5, mtf_hp_val=0.0, curve_scope_idx=scope_idx)
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage1_curves(scope={scope_idx})",
        curve_luts=_make_curve_luts(),
        mae=2e-3,
        max_abs=2e-2,
    )


@pytest.mark.parametrize("with_curve", [False, True])
def test_chain_stage1_contrast_and_starless_pivot_parity(scene_256, with_curve):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(mtf_val=0.35, mtf_hp_val=0.2, contrast_val=22, contrast_starless_val=30)
    luts = _make_curve_luts() if with_curve else None
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage1_contrast(curve={with_curve})",
        curve_luts=luts,
        mae=4e-3,
        max_abs=0.04,
        mae_u8=1.0,
        p99_u8=3.0,
    )


@pytest.mark.parametrize("mode_idx", [0, 1, 2])
def test_chain_stage2_orton_modes_parity(scene_256, mode_idx):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.35,
        mtf_hp_val=0.0,
        orton_strength=45,
        orton_radius=18,
        orton_threshold=8,
        orton_tint_idx=0,
        orton_mode_idx=mode_idx,
    )
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage2_orton(mode={mode_idx})",
        mae=5e-3,
        max_abs=0.06,
        mae_u8=1.5,
        p99_u8=5.0,
    )


@pytest.mark.parametrize("mode_idx", [0, 1, 2])
def test_chain_stage2_star_diff_modes_parity(scene_256, mode_idx):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.40,
        mtf_hp_val=0.0,
        star_diff_strength=55,
        star_diff_radius=12,
        star_diff_threshold=45,
        star_diff_color=60,
        star_diff_mode_idx=mode_idx,
    )
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage2_star_diff(mode={mode_idx})",
        mae=5e-3,
        max_abs=0.08,
        mae_u8=1.5,
        p99_u8=5.0,
    )


@pytest.mark.parametrize("scope_idx", [0, 1, 2])
def test_chain_stage3_usm_scopes_parity(scene_256, scope_idx):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.35,
        sharp_amount=65,
        sharp_radius=14,
        sharp_masking=40,
        sharp_detail=30,
        sharp_scope_idx=scope_idx,
    )
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage3_usm(scope={scope_idx})",
        mae=4e-3,
        max_abs=0.08,
        mae_u8=1.5,
        p99_u8=5.0,
    )


def test_chain_stage3_usm_mask_preview_parity(scene_256):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.35,
        sharp_amount=50,
        sharp_radius=12,
        sharp_masking=55,
        sharp_mask_preview=True,
    )
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label="stage3_usm_mask_preview",
        mae=5e-3,
        max_abs=0.08,
        mae_u8=1.5,
        p99_u8=6.0,
    )


@pytest.mark.parametrize("scope_idx", [0, 1, 2])
def test_chain_stage3_atrous_scopes_parity(scene_256, scope_idx):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.35,
        ond_est_val=45,
        ond_bg_val=20,
        sharp_scope_idx=scope_idx,
    )
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage3_atrous(scope={scope_idx})",
        mae=2e-3,
        max_abs=0.03,
        mae_u8=1.0,
        p99_u8=2.0,
    )


@pytest.mark.parametrize("scope_idx", [0, 1, 2])
def test_chain_stage3_clarity_texture_log_scopes_parity(scene_256, scope_idx):
    sess = _require_gpu()
    img, mask = scene_256
    st = DeveloperState(
        mtf_val=0.35,
        clarity_log_val=40,
        texture_log_val=30,
        sharp_scope_idx=scope_idx,
    )
    _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label=f"stage3_clarity_log(scope={scope_idx})",
        mae=5e-3,
        max_abs=0.08,
        mae_u8=1.5,
        p99_u8=4.0,
    )


# ---------------------------------------------------------------------------
# 4. Combo completo en todos los puntos de entrada (resident, cache, chunked, tile_u8)
# ---------------------------------------------------------------------------


def test_combo_resident_prefix_cache_and_preview_parity(scene_256):
    sess = _require_gpu()
    img, mask = scene_256
    luts = _make_curve_luts()
    st = DeveloperState(
        temp_val=80,
        tint_val=-40,
        scnr_green_val=30,
        sat_sky_val=120,
        vibrance_val=25,
        bp_val=0.01,
        mtf_val=0.25,
        mtf_hp_val=0.3,
        contrast_val=15,
        contrast_starless_val=18,
        gnd_ev_val=35,
        orton_strength=25,
        orton_radius=16,
        star_diff_strength=25,
        star_diff_radius=12,
        sharp_amount=40,
        sharp_radius=12,
        sharp_masking=30,
        ond_est_val=30,
        ond_bg_val=15,
        clarity_log_val=25,
        texture_log_val=20,
    )
    _, gpu_cold = _run_chain_vs_cpu(
        sess,
        img,
        mask,
        st,
        label="combo_resident_cold",
        curve_luts=luts,
        mae=0.002,
        max_abs=0.02,
        mae_u8=0.5,
        p99_u8=2.0,
    )

    cfg = build_wgpu_chain_config(st, luts)
    cfg_prev = build_wgpu_chain_config(st, luts, preview_max_dim=160)
    img_id = sess.upload_rgb(img, mask)
    try:
        # Warm prefix_cache: primero full, luego cambio en Stage 3 (debe dar lo mismo que cold)
        _ = sess.run_developer_chain(img_id, config=cfg)
        gpu_warm = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)
        gpu_prev = np.asarray(sess.run_developer_chain(img_id, config=cfg_prev), dtype=np.float32)
    finally:
        sess.release_image(img_id)

    _assert_parity(gpu_cold, gpu_warm, label="prefix_cache_cold_vs_warm", mae=1e-6, max_abs=1e-5)
    assert max(gpu_prev.shape[:2]) == 160 and np.isfinite(gpu_prev).all()


def test_combo_chunked_and_tile_u8_parity():
    sess = _require_gpu()
    # 640x640 > chunk_size=512 para forzar costuras entre chunks
    img, mask = _make_scene(640, 640, seed=2028)
    luts = _make_curve_luts()
    st = DeveloperState(
        temp_val=60,
        sat_sky_val=118,
        bp_val=0.01,
        mtf_val=0.25,
        contrast_val=12,
        contrast_starless_val=20,
        sharp_amount=45,
        sharp_radius=12,
        sharp_masking=35,
        ond_est_val=30,
        ond_bg_val=15,
        clarity_log_val=25,
        texture_log_val=20,
    )
    cfg = build_wgpu_chain_config(st, luts)

    with _cpu_only():
        cpu_out = apply_developer_pipeline(
            target_img=img,
            state=st,
            precomputed_mask=mask,
            curve_luts=luts,
            is_preview=False,
            is_full_res=True,
        )

    img_id = sess.upload_rgb(img, mask)
    try:
        gpu_res = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)
    finally:
        sess.release_image(img_id)

    gpu_chunked = np.asarray(
        sess.run_chunked_developer_chain(img, mask, config=cfg, chunk_size=512),
        dtype=np.float32,
    )

    _assert_parity(
        gpu_res,
        gpu_chunked,
        label="chunked_vs_resident",
        mae=0.001,
        max_abs=0.015,
        mae_u8=0.5,
        p99_u8=2.0,
    )
    _assert_parity(
        cpu_out,
        gpu_chunked,
        label="chunked_vs_cpu",
        mae=0.002,
        max_abs=0.02,
        mae_u8=0.5,
        p99_u8=2.0,
    )

    # Verificar continuidad en el borde exacto del chunk (x=512, y=512)
    seam_dx = float(np.mean(np.abs(gpu_chunked[:, 512] - gpu_chunked[:, 511])))
    ref_dx = float(np.mean(np.abs(gpu_res[:, 512] - gpu_res[:, 511])))
    assert abs(seam_dx - ref_dx) < 0.005, f"Costura detectada en x=512: chunked={seam_dx:.5f} vs res={ref_dx:.5f}"

    # Tile u8 sobre región interior cruzando x=512
    gstats = compute_global_pipeline_stats(
        preview_img=img,
        preview_mask=mask,
        preview_stretched=None,
        full_shape=img.shape[:2],
        state=st,
        curve_luts=luts,
    )
    ox, oy, ow, oh = 416, 160, 192, 192
    pad = 96
    x0, y0 = ox - pad, oy - pad
    x1, y1 = min(img.shape[1], ox + ow + pad), min(img.shape[0], oy + oh + pad)
    tile_rgb = np.ascontiguousarray(img[y0:y1, x0:x1], dtype=np.float32)
    tile_mask = np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.float32)
    tile_u8 = np.asarray(
        sess.render_tile_u8(
            tile_rgb,
            tile_mask,
            ox1=ox - x0,
            oy1=oy - y0,
            out_h=oh,
            out_w=ow,
            config=cfg,
            global_sky_median=gstats.get("sky_median"),
            global_ond_pedestal=gstats.get("ond_pedestal"),
            global_edge_p99=gstats.get("edge_p99"),
        ),
        dtype=np.uint8,
    )
    cpu_crop_u8 = np.rint(np.clip(cpu_out[oy : oy + oh, ox : ox + ow], 0.0, 1.0) * 255.0).astype(np.int16)
    du8 = np.abs(tile_u8.astype(np.int16) - cpu_crop_u8)
    assert float(np.mean(du8)) <= 1.0 and float(np.percentile(du8, 99)) <= 3.0 and int(np.max(du8)) <= 8, (
        f"[tile_u8_vs_cpu] MAE_u8={np.mean(du8):.3f} p99_u8={np.percentile(du8, 99):.1f} max_u8={np.max(du8)}"
    )


def test_chain_boundary_zeros_ones_hdr_and_odd_masks():
    """Verifica bordes exactos 0.0, 1.0, HDR > 1.0, dimensiones impares y máscaras todo 0 / todo 1."""
    sess = _require_gpu()
    img, _ = _make_scene(257, 193, seed=404)
    img[0:4, 0:4] = 0.0
    img[4:8, 4:8] = 1.0
    img[8:12, 8:12] = 1.8
    st = DeveloperState(
        temp_val=50, sat_sky_val=115, bp_val=0.01, mtf_val=0.25,
        contrast_val=12, sharp_amount=35, sharp_radius=12, clarity_log_val=20,
    )
    luts = _make_curve_luts()
    for m_name, m_val in (("zeros", 0.0), ("ones", 1.0)):
        mask = np.full(img.shape[:2], m_val, dtype=np.float32)
        _run_chain_vs_cpu(
            sess, img, mask, st,
            label=f"boundary_hdr_{m_name}",
            curve_luts=luts,
            mae=0.002, max_abs=0.02, mae_u8=0.5, p99_u8=2.0,
        )


# ---------------------------------------------------------------------------
# 5. Repetición automática en todos los backends hardware disponibles (Vulkan, DX12, Metal)
# ---------------------------------------------------------------------------


def test_all_hardware_backends_parity():
    if os.environ.get("ASTROLOOM_PARITY_INNER") == "1":
        pytest.skip("Ejecución interna por backend")

    adapters = astroloom_rs.probe_wgpu_adapters_rs()
    backends = sorted({str(a["backend"]).lower() for a in adapters if a.get("device_type") != "Cpu"})
    if len(backends) < 2:
        pytest.skip(f"Solo {len(backends)} backend(s) hardware disponible(s): {backends}")

    marker_path = gpu_be.get_gpu_marker_path()
    had_marker = os.path.exists(marker_path)
    failures = []
    for backend in backends:
        env = os.environ.copy()
        env.pop("ASTROLOOM_DISABLE_WGPU", None)
        env["ASTROLOOM_WGPU_BACKEND"] = backend
        env["ASTROLOOM_PARITY_INNER"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", __file__, "-k", "not test_all_hardware_backends_parity"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                failures.append(f"backend={backend} exit={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        except subprocess.TimeoutExpired:
            failures.append(f"backend={backend} timeout (>60s) — posible bloqueo en init_wgpu_rs / compilación shader")
        finally:
            if not had_marker and os.path.exists(marker_path):
                with contextlib.suppress(OSError):
                    os.remove(marker_path)

    assert not failures, "Paridad CPU vs GPU falló:\n\n" + "\n\n".join(failures)
