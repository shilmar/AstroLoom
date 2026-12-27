"""Tests for dynamic integer draft factor k (§934), finiteness validation (§759), and randomized CPU/GPU parity (§221, §264, §702)."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import astroloom_rs
import core.gpu_backend as gpu_be
from core.fits_io import read_fits, read_fits_with_bitpix
from core.io_utils import sanitize_finite_f32
from core.mask_layers import ALL_BLEND_MODES, MASK_TYPE_GROUND, MASK_TYPE_SKY, MaskLayer, apply_all_mask_layers
from core.mask_layers.composer import compose_layers_gpu_if_eligible
from gui.developer.developer_state import DeveloperState
from gui.developer.history_presets import HistoryPresetsMixin
from gui.developer.pipeline import (
    apply_developer_pipeline,
    compute_dynamic_downsample_k,
    downsample_by_k,
)
from gui.developer.pipeline_stages import build_wgpu_chain_config
from gui.developer.render_engine import RenderMixin


@contextlib.contextmanager
def _cpu_only():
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


def _make_random_scene(rng: np.random.Generator, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    img = rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    # Include exact 0 and 1 boundary pixels.
    img[0, 0] = 0.0
    img[-1, -1] = 1.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = np.clip(0.5 + 0.5 * np.sin(xx / max(1.0, w / 6.0)) * np.cos(yy / max(1.0, h / 6.0)), 0.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.float32)


def _assert_finite_parity(cpu: np.ndarray, gpu: np.ndarray, *, label: str, mae: float = 5e-3, max_abs: float | None = None):
    assert cpu.shape == gpu.shape, f"{label}: shape mismatch {cpu.shape} vs {gpu.shape}"
    assert np.isfinite(cpu).all(), f"{label}: CPU output contains NaN/Inf"
    assert np.isfinite(gpu).all(), f"{label}: GPU output contains NaN/Inf"
    diff = np.abs(cpu.astype(np.float64) - gpu.astype(np.float64))
    got_mae = float(np.mean(diff))
    got_max = float(np.max(diff))
    assert got_mae <= mae, f"{label}: MAE {got_mae:.6f} > {mae} (max={got_max:.6f})"
    if max_abs is not None:
        assert got_max <= max_abs, f"{label}: MAX {got_max:.6f} > {max_abs}"


# === 1. Dynamic integer factor k + smart release ===


def test_compute_dynamic_downsample_k_exact_bounds():
    assert compute_dynamic_downsample_k((4000, 6000), (800, 1200)) == 5
    assert compute_dynamic_downsample_k((4000, 6000), (1080, 1920)) == 3
    assert compute_dynamic_downsample_k((1066, 1600), (300, 400)) == 3
    assert compute_dynamic_downsample_k((1066, 1600), (900, 1200)) == 1
    assert compute_dynamic_downsample_k((1066, 1600), (0, 1200)) == 1
    assert compute_dynamic_downsample_k((8736, 11648), (2160, 3840)) == 3
    # Resulting dimensions must always stay >= viewport when src >= viewport.
    for sh, sw, vh, vw in ((4000, 6000, 720, 1280), (3024, 4032, 900, 1440), (1200, 1800, 400, 600)):
        k = compute_dynamic_downsample_k((sh, sw), (vh, vw))
        assert sh // k >= vh and sw // k >= vw

    src = np.zeros((100, 120, 3), dtype=np.float32)
    assert downsample_by_k(src, 1) is src
    ds = downsample_by_k(src, 3)
    assert ds.shape == (33, 40, 3)
    assert ds.dtype == np.float32


def test_dynamic_draft_uses_full_image_for_4k_viewport_and_caches():
    class _DummyRender(RenderMixin):
        def __init__(self):
            self.image_32bit = np.zeros((3000, 4500, 3), dtype=np.float32)
            self.preview_proxy = np.zeros((1000, 1500, 3), dtype=np.float32)
            self.current_mask = np.ones((3000, 4500), dtype=np.float32)
            self.proxy_mask = np.ones((1000, 1500), dtype=np.float32)
            self.image_starless = None
            self.canvas = SimpleNamespace(width=lambda: 1200, height=lambda: 800, devicePixelRatioF=lambda: 2.0)

    dummy = _DummyRender()
    # Physical viewport is 2400x1600 > proxy 1500x1000 -> uses full 4500x3000 with k=1.
    b, m, sl, st, reduced = dummy._get_dynamic_draft_inputs()
    assert b is dummy.image_32bit
    assert m is dummy.current_mask
    assert sl is None and st is None and reduced is True

    # Shrink viewport to 800x600 physical -> uses proxy 1500x1000 with k=1 (no copy!).
    dummy.canvas = SimpleNamespace(width=lambda: 800, height=lambda: 600, devicePixelRatioF=lambda: 1.0)
    b2, m2, _, _, reduced2 = dummy._get_dynamic_draft_inputs()
    assert b2 is dummy.preview_proxy
    assert m2 is dummy.proxy_mask
    assert reduced2 is False

    # Very small panel 300x200 -> proxy downsampled by k=5 and cached across calls.
    dummy.canvas = SimpleNamespace(width=lambda: 300, height=lambda: 200, devicePixelRatioF=lambda: 1.0)
    b3, _, _, _, reduced3 = dummy._get_dynamic_draft_inputs()
    b4, _, _, _, reduced4 = dummy._get_dynamic_draft_inputs()
    assert reduced3 is True and reduced4 is True
    assert b3.shape == (200, 300, 3)
    assert b4 is b3


def test_slider_release_skips_duplicate_full_render_but_refines_reduced():
    calls = []

    class _DummyHist(HistoryPresetsMixin):
        def __init__(self):
            self.is_zoomed_100 = False
            self._last_preview_was_reduced = False
            self._last_full_landed_seq = 5
            self._preview_state_seq = 5

        def update_stretch_preview(self, immediate=False, synchronous=None):
            calls.append((immediate, synchronous))

        def _commit_action(self):
            pass

    d = _DummyHist()
    # Full frame for current seq already landed -> no duplicate render.
    d._on_slider_interaction_finished()
    assert calls == []

    # If the frame shown during drag was reduced -> MUST enqueue full pass.
    d._last_preview_was_reduced = True
    d._on_slider_interaction_finished()
    assert calls == [(True, False)]

    # If state moved past last full frame -> MUST enqueue full pass.
    calls.clear()
    d._last_preview_was_reduced = False
    d._preview_state_seq = 6
    d._on_slider_interaction_finished()
    assert calls == [(True, False)]


# === 2. Finiteness validation (NaN/Inf) ===


def test_sanitize_finite_f32_and_fits_boundaries(tmp_path):
    clean = np.full((8, 8, 3), 0.25, dtype=np.float32)
    assert sanitize_finite_f32(clean) is clean

    dirty = np.array([0.2, np.nan, np.inf, -np.inf, 0.9], dtype=np.float32)
    dirty.setflags(write=False)
    out = sanitize_finite_f32(dirty)
    assert out is not dirty
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, [0.2, 0.0, 1.0, 0.0, 0.9])

    fake_fits = tmp_path / "bad.fits"
    fake_fits.write_bytes(b"")
    raw_bad = np.array([[np.nan, np.inf], [-np.inf, 0.5]], dtype=np.float32)
    with (
        patch("core.fits_io.astroloom_rs.read_fits_f32", return_value=raw_bad),
        patch("core.fits_io.astroloom_rs.read_fits_with_bitpix_rs", return_value=(raw_bad, -32)),
    ):
        r1 = read_fits(str(fake_fits))
        r2, bp = read_fits_with_bitpix(str(fake_fits))
    assert np.isfinite(r1).all()
    assert np.isfinite(r2).all() and bp == -32


# === 3. Randomized CPU vs GPU parity fuzz tests ===


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [11, 22, 33, 44, 55, 66])
def test_fuzz_atrous_cpu_gpu_parity(seed):
    _require_gpu()
    rng = np.random.default_rng(seed)
    h = int(rng.choice([128, 137, 193, 256]))
    w = int(rng.choice([128, 160, 199, 257]))
    img, smooth_mask = _make_random_scene(rng, h, w)
    mask_kind = rng.choice(["none", "zeros", "ones", "smooth"])
    mask = None if mask_kind == "none" else (np.zeros((h, w), np.float32) if mask_kind == "zeros" else (np.ones((h, w), np.float32) if mask_kind == "ones" else smooth_mask))
    est = float(rng.choice([-1.0, -0.35, 0.0, 0.45, 1.2]))
    bg = float(rng.choice([0.0, 0.25, 0.65, 1.0]))
    step = int(rng.choice([1, 2, 3]))
    if abs(est) <= 1e-4 and bg <= 1e-4:
        est = 0.3

    cpu = astroloom_rs.atrous_wavelets_enhance_rs(img, est, bg, mask, None, step)
    gpu = astroloom_rs.atrous_wavelets_enhance_wgpu_rs(img, est, bg, mask, None, step)
    _assert_finite_parity(cpu, gpu, label=f"atrous seed={seed} {h}x{w} mask={mask_kind} est={est} bg={bg} step={step}")


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505, 606])
def test_fuzz_denoise_cpu_gpu_parity(seed):
    _require_gpu()
    rng = np.random.default_rng(seed)
    h = int(rng.choice([96, 137, 193]))
    w = int(rng.choice([96, 151, 199]))
    img, smooth_mask = _make_random_scene(rng, h, w)
    mask_kind = rng.choice(["none", "zeros", "smooth"])
    mask = None if mask_kind == "none" else (np.zeros((h, w), np.float32) if mask_kind == "zeros" else smooth_mask)
    strength = float(rng.choice([0.0, 0.35, 0.85, 1.0]))
    color_s = float(rng.choice([0.0, 0.4, 1.0]))
    masking = float(rng.choice([0.0, 0.5, 1.0]))
    is_draft = bool(rng.integers(0, 2))
    is_full_res = bool(rng.integers(0, 2))
    if strength <= 1e-4 and color_s <= 1e-4:
        strength = 0.5

    cpu = astroloom_rs.astro_denoise_rs(img, strength, color_s, masking, mask, is_draft, is_full_res)
    gpu = astroloom_rs.astro_denoise_wgpu_rs(img, strength, color_s, masking, mask, is_draft, is_full_res)
    _assert_finite_parity(cpu, gpu, label=f"denoise seed={seed} {h}x{w} mask={mask_kind}")


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [7, 17, 27, 37])
def test_fuzz_compose_layers_cpu_gpu_parity(seed):
    _require_gpu()
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    img, smooth_mask = _make_random_scene(rng, h, w)
    layers = []
    for i in range(2):
        mode = str(rng.choice(list(ALL_BLEND_MODES)))
        mtype = str(rng.choice([MASK_TYPE_GROUND, MASK_TYPE_SKY]))
        layers.append(
            MaskLayer(
                name=f"fuzz_{i}",
                mask_type=mtype,
                blend_mode=mode,
                opacity=float(rng.choice([0.0, 0.5, 1.0])),
                exposure=float(rng.uniform(-0.8, 0.8)),
                shadows=float(rng.uniform(-0.4, 0.4)),
                highlights=float(rng.uniform(-0.4, 0.4)),
                saturation=float(rng.uniform(0.0, 1.8)),
                contrast=float(rng.uniform(-0.5, 0.6)),
                temp=float(rng.uniform(-0.4, 0.4)),
                tint=float(rng.uniform(-0.4, 0.4)),
            )
        )

    with _cpu_only():
        cpu = apply_all_mask_layers(img, layers, master_sky_mask=smooth_mask, full_image_shape=(h, w), use_cache=False)
    gpu = compose_layers_gpu_if_eligible(img, layers, master_sky_mask=smooth_mask, full_image_shape=(h, w))
    assert gpu is not None
    _assert_finite_parity(cpu, gpu, label=f"compose_layers seed={seed}", mae=2e-3, max_abs=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_fuzz_developer_chain_tone_clarity_usm_parity(seed):
    sess = _require_gpu()
    rng = np.random.default_rng(seed)
    h = int(rng.choice([128, 163, 211]))
    w = int(rng.choice([128, 179, 223]))
    img, smooth_mask = _make_random_scene(rng, h, w)
    mask_kind = rng.choice(["none", "zeros", "smooth"])
    mask = None if mask_kind == "none" else (np.zeros((h, w), np.float32) if mask_kind == "zeros" else smooth_mask)

    use_ghs = bool(rng.integers(0, 2))
    state = DeveloperState(
        stretch_mode=("ghs" if use_ghs else "mtf"),
        bp_val=float(rng.uniform(0.0, 0.05)),
        mtf_val=float(rng.uniform(0.15, 0.65)),
        ghs_sp_val=float(rng.uniform(0.01, 0.3)),
        ghs_d_val=float(rng.uniform(0.5, 4.0)),
        ghs_b_val=float(rng.uniform(-2.0, 2.0)),
        temp_val=int(rng.integers(-300, 301)),
        tint_val=int(rng.integers(-300, 301)),
        scnr_green_val=int(rng.choice([0, 40, 100])),
        unpurple_val=int(rng.choice([0, 30, 80])),
        sat_sky_val=int(rng.integers(-40, 80)),
        sat_gnd_val=int(rng.integers(-40, 80)),
        vibrance_val=int(rng.integers(-40, 80)),
        contrast_val=int(rng.integers(-40, 60)),
        curve_scope_idx=int(rng.integers(0, 3)),
        texture_clarity_val=int(rng.choice([-40, 0, 50])),
        clarity_log_val=int(rng.choice([-40, 0, 50])),
        texture_log_val=int(rng.choice([-30, 0, 40])),
        sharp_amount=int(rng.choice([0, 60, 150])),
        sharp_radius=int(rng.choice([8, 15, 25])),
        sharp_masking=int(rng.choice([0, 40, 80])),
        sharp_detail=int(rng.choice([0, 25, 70])),
        sharp_scope_idx=int(rng.integers(0, 3)),
    )

    x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    gamma = float(rng.uniform(0.7, 1.4))
    rgb_lut = np.ascontiguousarray(np.clip(x ** gamma, 0.0, 1.0), dtype=np.float32)
    xh = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    hue_lut = np.ascontiguousarray(np.clip(0.5 + 0.2 * np.sin(2.0 * np.pi * xh + seed), 0.0, 1.0), dtype=np.float32)
    lum_lut = np.ascontiguousarray(np.clip(0.4 + 0.2 * np.cos(np.pi * xh), 0.0, 1.0), dtype=np.float32)
    curve_luts = {"rgb": rgb_lut, "hue_sat": hue_lut, "luma_sat": lum_lut}

    cpu = apply_developer_pipeline(
        img, state, precomputed_mask=mask, curve_luts=curve_luts, is_preview=False, full_shape=(h, w),
    )
    img_id = sess.upload_rgb(img, mask)
    try:
        cfg = build_wgpu_chain_config(state, curve_luts, fit_scale=1.0, ref_min_dim=min(h, w))
        gpu = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)
    finally:
        sess.release_image(img_id)

    _assert_finite_parity(cpu, gpu, label=f"chain seed={seed} {h}x{w} mask={mask_kind} ghs={use_ghs}", mae=2e-3, max_abs=0.025)
