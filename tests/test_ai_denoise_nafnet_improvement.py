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


def test_session_cache():
    """Comprueba que _create_inference_session reutilice instancias cargadas en _SESSION_CACHE."""
    model_path = get_nafnet_model_path()
    if not model_path or not os.path.isfile(model_path):
        pytest.skip("Modelo NAFNet ONNX no disponible localmente.")

    _SESSION_CACHE.clear()
    abs_path = os.path.abspath(model_path)
    assert abs_path not in _SESSION_CACHE

    sess1 = _create_inference_session(model_path, use_cache=True)
    assert abs_path in _SESSION_CACHE
    assert _SESSION_CACHE[abs_path] is sess1

    sess2 = _create_inference_session(model_path, use_cache=True)
    assert sess2 is sess1

    _SESSION_CACHE.clear()
    assert len(_SESSION_CACHE) == 0


def test_photometric_invariance_zero_strength():
    """
    Verifica que con strength=0.0 y chroma_strength=0.0 (con auto_mtf=True),
    la salida sea idéntica a la entrada dentro de tol < 10^-5.
    """
    if not is_nafnet_available():
        pytest.skip("Modelo NAFNet ONNX no disponible.")

    np.random.seed(42)
    # Simulación de imagen lineal astronómica tenue (mediana < 0.05)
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


def test_progress_callback_continuity():
    """
    Verifica que el callback de progreso reporte una secuencia monotónica y totalice
    la suma exacta de bloques 1.0x + 0.5x.
    """
    if not is_nafnet_available():
        pytest.skip("Modelo NAFNet ONNX no disponible.")

    # Imagen de 128x128 con bloques de 64 y solape 16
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

    # Todos los reportes deben tener el mismo total anunciado
    assert all(t == total_expected for _, t in progress_calls)

    # El progreso debe ser estrictamente creciente: 1, 2, ..., total
    curr_steps = [c for c, _ in progress_calls]
    assert curr_steps == list(range(1, total_expected + 1))
    assert out.shape == img.shape


def test_tiling_small_image_padding():
    """
    Verifica que imágenes más pequeñas que tile_size (tanto en 1.0x como en 0.5x)
    se procesen sin desbordamiento ni fallos en Rust.
    """
    if not is_nafnet_available():
        pytest.skip("Modelo NAFNet ONNX no disponible.")

    # Imagen pequeña: 48x48 con tile_size=64 (requiere relleno reflectivo en ambas escalas)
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
    """Verifica que apply_astro_denoise limpie el croma sin errores de dimensionalidad."""
    np.random.seed(42)
    img = np.random.uniform(0.05, 0.8, (256, 256, 3)).astype(np.float32)

    out_full = apply_astro_denoise(
        img,
        strength=0.7,
        color_strength=0.8,
        masking=0.5,
        is_draft=False,
        is_full_res=True
    )

    assert out_full.shape == img.shape
    assert not np.isnan(out_full).any()
    assert np.all(out_full >= 0.0) and np.all(out_full <= 1.0)
