"""Tests de paridad GPU/CPU, VRAM y UI para la Parte 2D de la auditoría (#25)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.gpu_backend import get_wgpu_session, is_wgpu_available
from core.sharpening import apply_guided_log_clarity_texture


def _require_gpu():
    if not is_wgpu_available():
        pytest.skip("WGPU GPU backend no disponible en este entorno")
    sess = get_wgpu_session()
    if sess is None:
        pytest.skip("No se pudo inicializar WgpuSessionRs")
    return sess


def _make_textured_rgb(h: int, w: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    base = 0.25 + 0.35 * (0.5 + 0.5 * np.sin(xx * 18.0) * np.cos(yy * 14.0))
    noise = rng.normal(0.0, 0.04, size=(h, w, 3)).astype(np.float32)
    rgb = np.stack([base, base * 0.92 + 0.03, base * 0.85 + 0.05], axis=-1) + noise
    return np.ascontiguousarray(np.clip(rgb, 0.01, 0.99), dtype=np.float32)


# ---------------------------------------------------------------------------
# Paridad CPU vs GPU: box_blur_1ch (var<workgroup> en bordes 256/16) y
# reciclaje de glc_blur_tmp + mean_i/mean_ii
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(137, 193), (257, 301), (320, 520)])
def test_gpu_clarity_log_texture_parity_odd_and_multitile_sizes(shape: tuple[int, int]):
    sess = _require_gpu()
    h, w = shape
    img = _make_textured_rgb(h, w, seed=h * 31 + w)

    # Identidad lineal en Stage 1 (sin MTF) para aislar clarity_log + texture_log
    cpu_out = apply_guided_log_clarity_texture(
        img, clarity=0.45, texture=0.35, sky_mask=None, scope="global", fit_scale=1.0
    )

    img_id = sess.upload_rgb(img)
    try:
        gpu_out = sess.run_developer_chain(
            img_id,
            black_point=0.0,
            midtone=0.5,
            highlight_protection=0.0,
            clarity_log=0.45,
            texture_log=0.35,
            clarity_log_scope=0,
            fit_scale=1.0,
        )
    finally:
        sess.release_image(img_id)

    assert gpu_out.shape == cpu_out.shape
    assert np.isfinite(gpu_out).all()
    diff = np.abs(gpu_out - cpu_out)
    assert float(diff.mean()) < 0.002, f"Mean diff demasiado alta para {shape}: {diff.mean()}"
    assert float(np.percentile(diff, 99.0)) < 0.008, (
        f"P99 diff demasiado alta para {shape}: {np.percentile(diff, 99.0)}"
    )


@pytest.mark.gpu
def test_gpu_usm_with_reused_gauss_tmp_and_fit_scale():
    sess = _require_gpu()
    img = _make_textured_rgb(200, 280, seed=99)

    img_id = sess.upload_rgb(img)
    try:
        # fit_scale=1.5 activa las 3 pasadas encode_gauss_1ch_with_tmp (luma_grad, mag_smooth, luma_blur)
        out_base = sess.run_developer_chain(
            img_id,
            black_point=0.0,
            midtone=0.5,
            highlight_protection=0.0,
            sharp_amount=0.0,
        )
        out_usm = sess.run_developer_chain(
            img_id,
            black_point=0.0,
            midtone=0.5,
            highlight_protection=0.0,
            sharp_amount=35.0,
            sharp_radius=1.5,
            sharp_masking=40.0,
            sharp_detail=30.0,
            fit_scale=1.5,
        )
    finally:
        sess.release_image(img_id)

    assert out_usm.shape == img.shape
    assert np.isfinite(out_usm).all()
    # Debe modificar realmente la imagen respecto a base
    assert float(np.abs(out_usm - out_base).max()) > 0.02


@pytest.mark.gpu
def test_gpu_chunked_chain_single_proxy_matches_resident_chain():
    sess = _require_gpu()
    h, w = 520, 610
    img = _make_textured_rgb(h, w, seed=777)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[: h // 2, :] = 1.0
    sky_mask = np.ascontiguousarray(sky_mask)

    cfg = dict(
        black_point=0.0,
        midtone=0.5,
        highlight_protection=0.0,
        contrast_starless=0.25,
        sharp_amount=25.0,
        sharp_radius=1.2,
        sharp_masking=50.0,
        sharp_detail=25.0,
        atrous_structure=0.2,
        atrous_bg=0.35,
        clarity_log=0.3,
        texture_log=0.2,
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
    assert float(diff.mean()) < 0.008, f"Mean diff chunked vs resident: {diff.mean()}"
    assert float(np.percentile(diff, 99.0)) < 0.05


@pytest.mark.gpu
def test_gpu_clarity_texture_vram_buffer_reuse_bounded():
    import astroloom_rs

    sess = _require_gpu()
    sess.clear_pool()
    img = _make_textured_rgb(320, 480, seed=55)
    img_id = sess.upload_rgb(img)
    try:
        before = astroloom_rs.wgpu_pool_stats_rs()
        out = sess.run_developer_chain(
            img_id,
            black_point=0.0,
            midtone=0.5,
            highlight_protection=0.0,
            clarity_log=0.5,
            texture_log=0.4,
            sharp_amount=20.0,
            sharp_masking=30.0,
            fit_scale=1.2,
        )
        after_run = astroloom_rs.wgpu_pool_stats_rs()
    finally:
        sess.release_image(img_id)
    after_release = astroloom_rs.wgpu_pool_stats_rs()

    assert np.isfinite(out).all()
    # Solo deben quedar cacheados los checkpoints del prefix cache (máx. 3 etapas), nunca los ~25 scratch
    assert after_run["active_buffers"] - before["active_buffers"] <= 3
    assert after_release["active_buffers"] == 0


def test_part2d_source_guards():
    root = Path(__file__).resolve().parent.parent / "astroloom_rs" / "src" / "gpu"
    chain_src = (root / "kernels" / "chain.rs").read_text(encoding="utf-8")
    stages_src = (root / "kernels" / "stages_fx.rs").read_text(encoding="utf-8")
    wgsl_src = (root / "shaders" / "sharpen_and_fx.wgsl").read_text(encoding="utf-8")

    assert "fn encode_curves_and_contrast" in chain_src
    assert "glc_blur_tmp" in stages_src
    assert "usm_gauss_tmp" in stages_src
    assert "var<workgroup> fx_h_tile: array<f32, 512>;" in wgsl_src
    assert "var<workgroup> fx_v_tile: array<f32, 2304>;" in wgsl_src


# ---------------------------------------------------------------------------
# Prueba de UI headless en Revelador con Clarity / Texture / USM / Atrous
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_developer_tab_ui_render_with_part2d_effects():
    from PySide6.QtWidgets import QApplication
    from gui.tab_developer import DeveloperTab

    _require_gpu()
    app = QApplication.instance() or QApplication([])

    dev = DeveloperTab()
    try:
        img = _make_textured_rgb(240, 320, seed=17)
        sky = np.zeros((240, 320), dtype=np.float32)
        sky[:120, :] = 1.0
        dev.image_32bit = img
        dev.current_mask = sky
        dev._generate_preview_proxy()
        dev._generate_before_reference()
        dev.use_gpu_preview = True

        # Activar Clarity, Texture, Enfoque y Ondículas y forzar render Fit
        dev.clarity_log_val = 0.4
        dev.texture_log_val = 0.3
        dev.sharp_amount = 25.0
        dev.sharp_masking = 40.0
        dev.atrous_structure = 0.2
        dev.atrous_bg = 0.2
        dev._invalidate_pipeline_caches()
        dev.update_stretch_preview(immediate=True)
        app.processEvents()

        # Esperar brevemente si corrió async_pipeline
        if hasattr(dev, "async_pipeline"):
            import time
            t_end = time.monotonic() + 3.0
            while time.monotonic() < t_end and dev._cached_rendered_image is None:
                app.processEvents()
                time.sleep(0.02)

        rendered = getattr(dev, "_last_rendered_preview", None)
        if rendered is None:
            rendered = getattr(dev, "_cached_rendered_image", None)
        assert rendered is not None
        assert np.isfinite(rendered).all()
    finally:
        dev.shutdown()
        dev.close()
        app.processEvents()
