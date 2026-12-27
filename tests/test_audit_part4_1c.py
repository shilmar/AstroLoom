"""Tests de paridad y regresión para Parte 4.1 (Sección C: ai_denoise MTF/YCrCb y stacking in-place)."""

import os
from unittest.mock import patch

import numpy as np
import pytest

from core import ai_denoise
from core.stacking import (
    apply_linear_fit_normalization,
    apply_sky_gradient_offset,
    compute_sky_background_stats,
    preprocess_subframe_lp,
)


class _DummyIO:
    def __init__(self, name: str, shape):
        self.name = name
        self.shape = shape


class _DummyNafnetSession:
    """Sesión ONNX determinista que suaviza ligeramente el tensor NCHW."""

    def get_inputs(self):
        return [_DummyIO("input", [1, 3, 512, 512])]

    def get_outputs(self):
        return [_DummyIO("output", [1, 3, 512, 512])]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _output_names, feed):
        x = next(iter(feed.values()))
        # Simular reducción de ruido suave hacia la media espacial de cada canal
        mean = x.mean(axis=(2, 3), keepdims=True)
        out = (0.75 * x + 0.25 * mean).astype(np.float32)
        return [out]


def _run_mocked_nafnet(img, **kwargs):
    sess = _DummyNafnetSession()
    with (
        patch.object(ai_denoise, "HAS_ONNX", True),
        patch.object(ai_denoise, "_create_inference_session", return_value=sess),
        patch.object(ai_denoise, "get_cached_session", return_value=sess),
        patch("os.path.isfile", return_value=True),
    ):
        return ai_denoise.run_nafnet_tiled_inference(
            img,
            model_path="dummy_nafnet.onnx",
            tile_size=64,
            overlap=16,
            **kwargs,
        )


def test_nafnet_pipeline_mtf_ycrcb_residual_and_mask():
    """Verifica el flujo completo pre-MTF -> multiscale YCrCb -> residual -> detail_recovery -> inv-MTF."""
    rng = np.random.default_rng(123)
    # Imagen lineal oscura (med < 0.15) para disparar auto_mtf=True
    img = rng.uniform(0.01, 0.08, size=(96, 128, 3)).astype(np.float32)
    img[20:40, 30:50] += 0.15
    sky_mask = np.zeros((96, 128), dtype=np.float32)
    sky_mask[:64, :] = 1.0

    out = _run_mocked_nafnet(
        img,
        chroma_strength=0.85,
        strength=0.9,
        multiscale_chroma=True,
        auto_mtf=True,
        detail_recovery=0.35,
        sky_mask=sky_mask,
        ground_floor_strength=0.0,
    )
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    # Con ground_floor_strength=0.0, la zona de suelo (sky_mask==0) debe permanecer intacta
    np.testing.assert_allclose(out[64:, :, :], img[64:, :, :], atol=1e-6)
    # En la zona de cielo, el ruido debe haber cambiado (se aplicó denoise)
    assert float(np.mean(np.abs(out[:64] - img[:64]))) > 1e-4


def test_stacking_subframe_lp_linear_fit_and_sky_gradient():
    """Verifica paridad de preprocess_subframe_lp, apply_linear_fit_normalization y apply_sky_gradient_offset."""
    rng = np.random.default_rng(77)
    h, w = 160, 200
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (0.15 * (y / h) + 0.05 * (x / w))[..., None]
    frame = np.clip(0.20 + grad + rng.normal(0.0, 0.01, size=(h, w, 3)), 0.0, 1.0).astype(np.float32)
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[120:, :] = 0.0

    # 1. sequator_subtraction
    f_seq = preprocess_subframe_lp(frame.copy(), method="sequator_subtraction", strength=0.7, sky_mask=sky_mask)
    assert f_seq.shape == frame.shape and f_seq.dtype == np.float32
    assert float(f_seq.min()) >= 0.0 and float(f_seq.max()) <= 1.0
    # El gradiente vertical en cielo debe reducirse
    orig_diff = float(np.mean(frame[100:115, :, 0]) - np.mean(frame[5:20, :, 0]))
    seq_diff = float(np.mean(f_seq[100:115, :, 0]) - np.mean(f_seq[5:20, :, 0]))
    assert seq_diff < orig_diff

    # 2. apply_linear_fit_normalization
    ref_stats = {"median": np.array([0.25, 0.24, 0.26], dtype=np.float32), "mad": np.array([0.02, 0.02, 0.02], dtype=np.float32)}
    f_fit, info = apply_linear_fit_normalization(frame.copy(), ref_stats, sky_mask=sky_mask, in_place=True)
    after_stats = compute_sky_background_stats(f_fit, sky_mask)
    np.testing.assert_allclose(after_stats["median"], ref_stats["median"], atol=1e-2)
    assert info["scale"].shape == (3,)

    # 3. apply_sky_gradient_offset ida y vuelta (-1 luego +1)
    bg_low = np.linspace(0.1, 0.3, 16 * 20 * 3, dtype=np.float32).reshape(16, 20, 3)
    anchor = np.array([0.15, 0.15, 0.15], dtype=np.float32)
    f_grad = frame.copy()
    apply_sky_gradient_offset(f_grad, bg_low, anchor, sign=-1.0, min_val=-0.45)
    apply_sky_gradient_offset(f_grad, bg_low, anchor, sign=+1.0, min_val=None)
    np.testing.assert_allclose(f_grad, frame, atol=1e-5)


@pytest.mark.local_data
@pytest.mark.skipif(
    not os.path.isdir(r"D:\fotos\2026\12_12_geminidas"),
    reason="Carpeta local de Gemínidas no disponible",
)
def test_stacking_subframe_ops_on_real_geminids_raw():
    """Valida preprocess_subframe_lp + linear_fit sobre una toma RAW real de las Gemínidas (half-size)."""
    from core.io_utils import load_raw_half_size

    folder = r"D:\fotos\2026\12_12_geminidas"
    nefs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".nef"))[:2]
    assert len(nefs) >= 2
    img0 = load_raw_half_size(os.path.join(folder, nefs[0])).astype(np.float32) / 255.0
    img1 = load_raw_half_size(os.path.join(folder, nefs[1])).astype(np.float32) / 255.0
    assert img0 is not None and img1 is not None

    ref_stats = compute_sky_background_stats(img0)
    work = preprocess_subframe_lp(img1.copy(), method="sequator_subtraction", strength=0.6)
    work, fit_info = apply_linear_fit_normalization(work, ref_stats, in_place=True)
    assert work.shape == img1.shape
    assert work.dtype == np.float32
    assert np.all(np.isfinite(work))
    assert float(work.min()) >= 0.0 and float(work.max()) <= 1.0
    assert np.all(fit_info["scale"] >= 0.2) and np.all(fit_info["scale"] <= 5.0)


def test_rust_vs_opencv_numpy_exact_parity():
    """Compara pixel a pixel los kernels Rust de Parte C frente a NumPy/OpenCV."""
    import astroloom_rs
    import cv2

    rng = np.random.default_rng(99)
    base = rng.uniform(0.0, 0.8, size=(120, 160, 3)).astype(np.float32)

    # 1. Pre-MTF
    s_bp, m_param = 0.02, 0.18
    py_norm = np.clip((base - s_bp) / (1.0 - s_bp), 0.0, 1.0).astype(np.float32)
    py_mtf = ai_denoise._apply_mtf(py_norm, m_param)
    rs_mtf = astroloom_rs.nafnet_pre_mtf_rs(base, s_bp, m_param)
    np.testing.assert_allclose(rs_mtf, py_mtf, rtol=1e-5, atol=1e-5)

    # 2. YCrCb multiscale fusion
    out_1x_py = rng.uniform(0.05, 0.9, size=(120, 160, 3)).astype(np.float32)
    out_05x_small = rng.uniform(0.05, 0.9, size=(60, 80, 3)).astype(np.float32)
    out_05x = cv2.resize(out_05x_small, (160, 120), interpolation=cv2.INTER_LINEAR)
    y1 = cv2.cvtColor(out_1x_py, cv2.COLOR_RGB2YCrCb)
    y05 = cv2.cvtColor(out_05x, cv2.COLOR_RGB2YCrCb)
    blend_c = 0.85
    yf = y1.copy()
    yf[..., 1] = y1[..., 1] * (1.0 - blend_c) + y05[..., 1] * blend_c
    yf[..., 2] = y1[..., 2] * (1.0 - blend_c) + y05[..., 2] * blend_c
    py_fused = cv2.cvtColor(yf, cv2.COLOR_YCrCb2RGB)

    rs_fused = out_1x_py.copy()
    astroloom_rs.nafnet_fuse_ycrcb_inplace_rs(rs_fused, out_05x_small, blend_c)
    np.testing.assert_allclose(rs_fused, py_fused, rtol=1e-3, atol=1e-3)

    # 3. subframe_bg_offset_inplace_rs vs cv2.resize
    bg_low = rng.uniform(0.05, 0.25, size=(16, 20, 3)).astype(np.float32)
    anchor = np.array([0.1, 0.11, 0.12], dtype=np.float32)
    py_frame = base.copy()
    for ch in range(3):
        bg_ch = cv2.resize(bg_low[..., ch], (160, 120), interpolation=cv2.INTER_LINEAR)
        py_frame[..., ch] = np.clip(py_frame[..., ch] - (bg_ch - anchor[ch]) * 0.7, 0.0, 1.0)
    rs_frame = base.copy()
    astroloom_rs.subframe_bg_offset_inplace_rs(rs_frame, bg_low, anchor.tolist(), -0.7, 0.0, 1.0)
    np.testing.assert_allclose(rs_frame, py_frame, rtol=1e-5, atol=1e-5)
