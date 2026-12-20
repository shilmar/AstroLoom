"""Tests para auditoría #14 (Bloque 4A): quantile.wgsl workgroup+sqrt, pivote contrast_starless post-curva y RL deconv error_scopes."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.gpu_backend import get_wgpu_session, is_wgpu_available
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline_stages import run_tone_and_contrast_stage


def _require_gpu():
    if not is_wgpu_available():
        pytest.skip("WGPU GPU backend no disponible en este entorno")
    sess = get_wgpu_session()
    if sess is None:
        pytest.skip("No se pudo inicializar WgpuSessionRs")
    return sess


def _make_sky_ground_img(h: int = 256, w: int = 320, seed: int = 42):
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    sky_base = 0.08 + 0.14 * np.clip(0.5 + 0.5 * np.sin(xx * 10.0) * np.cos(yy * 8.0), 0.0, 1.0)
    noise = rng.normal(0.0, 0.015, size=(h, w, 3)).astype(np.float32)
    img = np.stack([sky_base, sky_base * 0.95 + 0.01, sky_base * 1.1], axis=-1) + noise
    img = np.ascontiguousarray(np.clip(img, 0.005, 0.99), dtype=np.float32)

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[: h // 2, :] = 1.0
    sky_mask = np.ascontiguousarray(sky_mask, dtype=np.float32)
    return img, sky_mask


def test_part14_source_guards():
    root = Path(__file__).resolve().parent.parent / "astroloom_rs" / "src" / "gpu"
    q_src = (root / "shaders" / "quantile.wgsl").read_text(encoding="utf-8")
    chain_src = (root / "kernels" / "chain.rs").read_text(encoding="utf-8")
    core_src = (root / "kernels" / "stages_core.rs").read_text(encoding="utf-8")
    mod_src = (root / "mod.rs").read_text(encoding="utf-8")

    # 1. Workgroup histogram privatization + sqrt scaling
    assert "var<workgroup> wg_hist: array<atomic<u32>, 4096>;" in q_src
    assert "workgroupBarrier();" in q_src
    assert "sqrt(clamp(raw / scale, 0.0, 1.0))" in q_src
    assert "result = u * u * scale;" in q_src

    # 2. Post-curve contrast_starless pivot in both resident and chunked paths
    assert "contrast_post_curve" in chain_src
    assert "Run curves before measuring global sky median" in chain_src

    # 3. RL deconv uses per-chunk error scopes outside Python::with_gil and avoids unwrap() on shape vecs
    rl_block = core_src[core_src.index("pub fn run_rl_deconv_wgpu") : core_src.index("pub fn encode_proxy_fused")]
    assert "self.with_error_scopes" in rl_block
    assert "Array2::from_shape_vec((h, w), out_vec)\n        .unwrap()" not in mod_src
    assert "Array3::from_shape_vec((h, w, 3), out_vec)\n        .unwrap()" not in mod_src


def test_contrast_starless_post_curve_pivot_matches_cpu():
    sess = _require_gpu()
    img, sky_mask = _make_sky_ground_img(256, 320, seed=101)

    # Strong lifting RGB curve (shifts sky median well above pre-curve value)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut_rgb = np.ascontiguousarray(np.clip(np.power(x, 0.45), 0.0, 1.0), dtype=np.float32)

    state = DeveloperState(contrast_starless_val=45, curve_scope_idx=0)
    cpu_out = run_tone_and_contrast_stage(
        img.copy(),
        state,
        sky_mask,
        {"rgb": lut_rgb},
        crop_rect=None,
        full_shape=img.shape[:2],
        cached_ground_ai=None,
        global_stats=None,
        is_scrubbing=False,
        is_full_res=True,
    )

    img_id = sess.upload_rgb(img, sky_mask)
    try:
        gpu_out = sess.run_developer_chain(
            img_id,
            black_point=0.0,
            midtone=0.5,
            highlight_protection=0.0,
            curve_rgb_lut=lut_rgb,
            contrast_starless=0.45,
        )
    finally:
        sess.release_image(img_id)

    assert gpu_out.shape == cpu_out.shape
    assert np.isfinite(gpu_out).all()
    diff = np.abs(gpu_out - cpu_out)
    assert float(diff.mean()) < 0.015, f"Mean diff CPU vs GPU (post-curve pivot): {diff.mean()}"
    assert float(np.percentile(diff, 99.0)) < 0.05


def test_chunked_post_curve_pivot_matches_resident_chain():
    sess = _require_gpu()
    img, sky_mask = _make_sky_ground_img(520, 560, seed=202)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut_rgb = np.ascontiguousarray(np.clip(np.power(x, 0.5), 0.0, 1.0), dtype=np.float32)

    cfg = dict(
        black_point=0.0,
        midtone=0.5,
        highlight_protection=0.0,
        curve_rgb_lut=lut_rgb,
        contrast_starless=0.40,
        sharp_amount=20.0,
        sharp_masking=40.0,
        atrous_bg=0.25,
        fit_scale=1.0,
    )

    img_id = sess.upload_rgb(img, sky_mask)
    try:
        res_out = sess.run_developer_chain(img_id, **cfg)
    finally:
        sess.release_image(img_id)

    chunk_out = sess.run_chunked_developer_chain(img, sky_mask, config=cfg, chunk_size=512)
    assert chunk_out.shape == res_out.shape
    assert np.isfinite(chunk_out).all()
    diff = np.abs(chunk_out - res_out)
    assert float(diff.mean()) < 0.015, f"Mean diff chunked vs resident: {diff.mean()}"
    assert float(np.percentile(diff, 99.0)) < 0.08


def test_rl_deconv_wgpu_callbacks_and_error_scopes():
    import astroloom_rs

    _require_gpu()
    rng = np.random.default_rng(7)
    work = np.ascontiguousarray(np.clip(rng.uniform(0.05, 0.6, size=(96, 128)), 0.01, 1.0), dtype=np.float32)
    work[48, 64] = 0.95
    psf = np.zeros((5, 5), dtype=np.float32)
    psf[1:4, 1:4] = 0.05
    psf[2, 2] = 0.60
    psf = np.ascontiguousarray(psf / psf.sum(), dtype=np.float32)

    calls: list[tuple[int, int]] = []

    def _cb(done: int, total: int):
        calls.append((done, total))

    out = astroloom_rs.richardson_lucy_deconv_wgpu_rs(
        work,
        psf,
        iterations=6,
        step_callback=_cb,
        callback_interval=2,
    )
    assert out.shape == work.shape
    assert np.isfinite(out).all()
    assert calls == [(2, 6), (4, 6), (6, 6)]

    # RGB callback variant
    rgb = np.ascontiguousarray(np.stack([work, work * 0.9, work * 0.8], axis=-1), dtype=np.float32)
    rgb_calls: list[tuple[int, int, int]] = []

    def _cb_rgb(ch: int, done: int, total: int):
        rgb_calls.append((ch, done, total))

    out_rgb = astroloom_rs.richardson_lucy_deconv_rgb_wgpu_rs(
        rgb,
        psf,
        iterations=4,
        step_callback=_cb_rgb,
        callback_interval=2,
    )
    assert out_rgb.shape == rgb.shape
    assert np.isfinite(out_rgb).all()
    assert len(rgb_calls) == 6
    assert rgb_calls[0] == (0, 2, 4)
    assert rgb_calls[-1] == (2, 4, 4)
