# tests/test_ai_denoise_nafnet_improvement.py
"""
Pruebas unitarias de verificación para la mejora del motor de reducción de ruido
(core/ai_denoise.py y core/denoise.py) según la especificación técnica:
1. Invarianza fotométrica con fuerza nula (< 10^-5).
2. Biyección analítica MTF (directa e inversa sin pérdidas).
3. Caché global de sesiones ONNX.
4. Continuidad y monotonicidad en el reporte de progreso multiescala.
5. Compatibilidad y robustez de tiling Hann con extensiones Rust (astroloom_rs).
6. Pre-suavizado en compute_denoise_mask frente a ruido de alta frecuencia.
7. Limpieza cromática multiescala sensible a bordes en apply_astro_denoise.
"""

import os
import sys
import numpy as np
import pytest
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ai_denoise import (
    _compute_image_stats,
    _apply_mtf,
    _apply_inv_mtf,
    _create_inference_session,
    run_nafnet_tiled_inference,
    get_nafnet_model_path,
    is_nafnet_available,
    compute_hann_2d_window,
    _get_tile_coords,
    HAS_RUST_AI,
)
from core.onnx_runtime import _SESSION_CACHE
from core.denoise import (
    compute_denoise_mask,
    apply_astro_denoise,
)


def test_mtf_invertibility():
    """Verifica que la función analítica MTF directa e inversa sea una biyección perfecta."""
    np.random.seed(42)
    x = np.random.uniform(0.0001, 0.9999, (100, 100)).astype(np.float32)

    for m in [0.05, 0.15, 0.22, 0.45, 0.50, 0.75, 0.95]:
        stretched = _apply_mtf(x, m)
        inverted = _apply_inv_mtf(stretched, m)
        max_diff = np.max(np.abs(x - inverted))
        assert max_diff < 1e-5, f"Fallo de inversión MTF con m={m}: max_diff={max_diff}"


def test_compute_image_stats():
    """Verifica que el cálculo estadístico rápido produzca valores de mediana y MAD precisos."""
    np.random.seed(123)
    data = np.random.normal(loc=0.03, scale=0.005, size=(400, 400)).astype(np.float32)
    data = np.clip(data, 0.0, 1.0)

    med, mad, sigma_hat = _compute_image_stats(data)
    assert 0.025 < med < 0.035
    assert 0.002 < mad < 0.008
    assert 0.003 < sigma_hat < 0.012


class _FakeNode:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeSession:
    def __init__(self, *args, **kwargs):
        self.calls = 0

    def get_inputs(self):
        return [_FakeNode("input", [1, 3, 64, 64])]

    def get_outputs(self):
        return [_FakeNode("output", [1, 3, 64, 64])]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, feed_dict):
        self.calls += 1
        x = next(iter(feed_dict.values()))
        return [np.clip(x * 0.9, 0.0, 1.0).astype(np.float32)]


@pytest.fixture
def mock_nafnet_onnx(tmp_path, monkeypatch):
    import core.onnx_runtime as ort_mod
    import core.ai_denoise as ad_mod

    dummy_model = tmp_path / "nafnet_dummy.onnx"
    dummy_model.write_bytes(b"dummy-onnx")
    monkeypatch.setattr(ad_mod, "get_nafnet_model_path", lambda: str(dummy_model))
    monkeypatch.setattr(ort_mod, "HAS_ONNX", True)
    monkeypatch.setattr(ad_mod, "HAS_ONNX", True)
    monkeypatch.setattr(ort_mod.ort, "InferenceSession", _FakeSession)
    ort_mod.clear_session_cache()
    yield str(dummy_model)
    ort_mod.clear_session_cache()


def test_session_cache(mock_nafnet_onnx):
    """Comprueba que _create_inference_session reutilice instancias cargadas en _SESSION_CACHE."""
    _SESSION_CACHE.clear()
    abs_path = os.path.abspath(mock_nafnet_onnx)
    assert abs_path not in _SESSION_CACHE

    sess1 = _create_inference_session(mock_nafnet_onnx, use_cache=True)
    assert abs_path in _SESSION_CACHE
    assert _SESSION_CACHE[abs_path] is sess1

    sess2 = _create_inference_session(mock_nafnet_onnx, use_cache=True)
    assert sess2 is sess1

    _SESSION_CACHE.clear()
    assert len(_SESSION_CACHE) == 0


def test_photometric_invariance_zero_strength(mock_nafnet_onnx):
    """
    Verifica que con strength=0.0 y chroma_strength=0.0 (con auto_mtf=True),
    la salida sea idéntica a la entrada dentro de tol < 10^-5.
    """
    np.random.seed(42)
    img_linear = np.random.uniform(0.005, 0.08, (128, 128, 3)).astype(np.float32)

    out = run_nafnet_tiled_inference(
        img_linear,
        tile_size=64,
        overlap=16,
        clean_chroma=False,
        chroma_strength=0.0,
        strength=0.0,
        multiscale_chroma=True,
        auto_mtf=True,
    )

    max_diff = np.max(np.abs(out - img_linear))
    assert max_diff < 1e-5, f"La invariancia fotométrica falló: max_diff={max_diff}"


def test_progress_callback_continuity(mock_nafnet_onnx):
    """
    Verifica que el callback de progreso reporte una secuencia monotónica y totalice
    la suma exacta de bloques 1.0x + 0.5x.
    """
    img = np.full((128, 128, 3), 0.2, dtype=np.float32)

    progress_calls = []

    def on_prog(curr, total):
        progress_calls.append((curr, total))

    out = run_nafnet_tiled_inference(
        img,
        tile_size=64,
        overlap=16,
        clean_chroma=True,
        chroma_strength=0.8,
        strength=1.0,
        multiscale_chroma=True,
        auto_mtf=False,
        progress_callback=on_prog,
    )

    assert len(progress_calls) > 0
    total_expected = progress_calls[0][1]
    assert all(t == total_expected for _, t in progress_calls)
    curr_steps = [c for c, _ in progress_calls]
    assert curr_steps == list(range(1, total_expected + 1))
    assert out.shape == img.shape


def test_tiling_small_image_padding(mock_nafnet_onnx):
    """
    Verifica que imágenes más pequeñas que tile_size (tanto en 1.0x como en 0.5x)
    se procesen sin desbordamiento ni fallos en Rust.
    """
    img_small = np.random.uniform(0.1, 0.4, (48, 48, 3)).astype(np.float32)

    out = run_nafnet_tiled_inference(
        img_small,
        tile_size=64,
        overlap=16,
        clean_chroma=True,
        chroma_strength=0.5,
        strength=1.0,
        multiscale_chroma=True,
        auto_mtf=True,
    )

    assert out.shape == (48, 48, 3)
    assert not np.isnan(out).any()
    assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_compute_denoise_mask_sobel_presmooth():
    """
    Verifica que el pre-suavizado en compute_denoise_mask evite que el ruido de alta frecuencia
    desactive la reducción de ruido en el cielo oscuro.
    """
    np.random.seed(999)
    # Fondo oscuro ruidoso (grano fino de píxel sin estructura)
    noise_bg = np.random.normal(0.02, 0.015, (200, 200, 3)).astype(np.float32)
    noise_bg = np.clip(noise_bg, 0.0, 1.0)

    mask = compute_denoise_mask(noise_bg, masking=0.5)

    # Con el pre-suavizado, el gradiente no se satura y la máscara de protección
    # permite que el denoise actúe en el fondo (valor medio alto de máscara > 0.4)
    mean_mask = float(np.mean(mask))
    assert mean_mask > 0.4, f"La máscara en cielo oscuro ruidoso debería ser activa, pero fue {mean_mask}"


def test_apply_astro_denoise_multiscale_chroma():
    """Verifica que apply_astro_denoise reduzca ruido cromático de fondo preservando estructura estelar."""
    rng = np.random.default_rng(42)
    h, w = 256, 256
    img = np.full((h, w, 3), 0.12, dtype=np.float32)
    chroma_noise = rng.normal(0.0, 0.06, (h, w)).astype(np.float32)
    img[..., 0] = np.clip(img[..., 0] + chroma_noise, 0.0, 1.0)
    img[..., 2] = np.clip(img[..., 2] - chroma_noise, 0.0, 1.0)

    # Estrella brillante neutra en el centro (128, 128)
    yy, xx = np.ogrid[:h, :w]
    star = 0.78 * np.exp(-((yy - 128) ** 2 + (xx - 128) ** 2) / (2.0 * 2.5 ** 2)).astype(np.float32)
    img = np.clip(img + star[..., None], 0.0, 1.0)

    orig_chroma_std = float(np.std((img[:90, :90, 0] - img[:90, :90, 2])))
    out_full = apply_astro_denoise(
        img,
        strength=0.7,
        color_strength=0.9,
        masking=0.5,
        is_draft=False,
        is_full_res=True,
    )

    assert out_full.shape == img.shape
    assert not np.isnan(out_full).any()
    assert np.all(out_full >= 0.0) and np.all(out_full <= 1.0)
    out_chroma_std = float(np.std((out_full[:90, :90, 0] - out_full[:90, :90, 2])))
    assert out_chroma_std < orig_chroma_std * 0.55
    assert float(out_full[128, 128, 1]) > float(img[128, 128, 1]) * 0.75
