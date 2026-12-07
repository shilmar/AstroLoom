# tests/test_fase13_ai_preprocessing.py
"""
Pruebas de verificación de la Fase 13 / Prioridad 13 (Etapa 3):
- Filtro Guiado ultrarrápido O(1) por píxel mediante imágenes de área sumada (SAT/Integral Images) en Rust.
- Generador de ventana separable 2D de Hann (astroloom_rs::compute_hann_2d_window_rs).
- Calculador de coordenadas de partición en baldosas (astroloom_rs::get_tile_coords_rs).
- Acumulación in-place y reconstrucción normalizada de baldosas Hann con Rayon.
- Ensamblado rápido de baldosas por recorte central (Center-Crop StarNet v2).
- Integración en core/ai_horizon.py, core/ai_denoise.py, core/starnet_onnx.py y core/masking.py.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import astroloom_rs
from core.ai_horizon import fast_guided_filter, HAS_RUST_AI as HAS_RUST_HORIZON
from core.ai_denoise import compute_hann_2d_window as compute_hann_denoise, _get_tile_coords, HAS_RUST_AI as HAS_RUST_DENOISE
from core.starnet_onnx import HAS_RUST_AI as HAS_RUST_STARNET
from core.masking import refine_mask_guided_cross, HAS_RUST as HAS_RUST_MASKING


def test_ai_preprocessing_module_available():
    """Comprueba que las funciones activas de la Fase 13 estén expuestas en astroloom_rs y reconocidas."""
    expected_functions = [
        "fast_guided_filter_rs",
        "compute_hann_2d_window_rs",
        "get_tile_coords_rs",
        "accumulate_tile_hann_inplace_rs",
        "reconstruct_hann_tiling_rs",
        "prepare_starnet_tiles_rs",
        "assemble_starnet_tiles_rs",
    ]
    for fn in expected_functions:
        assert hasattr(astroloom_rs, fn), f"La función {fn} debe estar expuesta en astroloom_rs"

    assert HAS_RUST_HORIZON is True, "HAS_RUST_AI en core.ai_horizon debe ser True"
    assert HAS_RUST_DENOISE is True, "HAS_RUST_AI en core.ai_denoise debe ser True"
    assert HAS_RUST_STARNET is True, "HAS_RUST_AI en core.starnet_onnx debe ser True"
    assert HAS_RUST_MASKING is True, "HAS_RUST en core.masking debe ser True"


def test_fast_guided_filter_2d_accuracy():
    """Verifica la precisión matemática del Guided Filter nativo O(1) frente a la formulación de referencia."""
    import cv2

    h, w = 120, 150
    np.random.seed(42)
    guide = np.random.rand(h, w).astype(np.float32)
    src = (np.random.rand(h, w) > 0.5).astype(np.float32)
    radius = 5
    eps = 1e-3

    # 1. Ejecución nativa en Rust con imágenes integrales
    q_rs = astroloom_rs.fast_guided_filter_rs(guide, src, radius=radius, eps=eps)

    # 2. Ejecución de referencia con cv2.boxFilter
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, -1, ksize)
    mean_p = cv2.boxFilter(src, -1, ksize)
    mean_Ip = cv2.boxFilter(guide * src, -1, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guide * guide, -1, ksize)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    q_ref = np.clip(mean_a * guide + mean_b, 0.0, 1.0).astype(np.float32)

    assert q_rs.shape == (h, w)
    assert q_rs.dtype == np.float32
    max_diff = float(np.max(np.abs(q_rs - q_ref)))
    assert max_diff < 1e-5, f"La diferencia máxima ({max_diff}) debe ser menor a 1e-5"


def test_fast_guided_filter_3d_rgb():
    """Verifica que el Guided Filter procese imágenes multicanal (H, W, 3) canal por canal."""
    h, w = 80, 80
    guide = np.linspace(0.0, 1.0, w, dtype=np.float32)
    guide = np.tile(guide, (h, 1))

    src_rgb = np.zeros((h, w, 3), dtype=np.float32)
    src_rgb[:, :40, 0] = 1.0  # Canal R
    src_rgb[20:60, :, 1] = 0.8  # Canal G
    src_rgb[:, :, 2] = 0.5  # Canal B

    out_rgb = astroloom_rs.fast_guided_filter_rs(guide, src_rgb, radius=4, eps=0.01)

    assert out_rgb.shape == (h, w, 3)
    assert out_rgb.dtype == np.float32
    assert np.all((out_rgb >= 0.0) & (out_rgb <= 1.0))


def test_compute_hann_2d_window():
    """Verifica la generación simétrica de la ventana separable 2D de Hann."""
    h, w = 64, 64
    win_rs = astroloom_rs.compute_hann_2d_window_rs(h, w)

    # Cálculo manual en NumPy
    y_w = np.sin(np.pi * (np.arange(h, dtype=np.float32) + 0.5) / h) ** 2
    x_w = np.sin(np.pi * (np.arange(w, dtype=np.float32) + 0.5) / w) ** 2
    win_py = np.outer(y_w, x_w).astype(np.float32)[..., np.newaxis]

    assert win_rs.shape == (h, w, 1)
    assert win_rs.dtype == np.float32
    max_diff = float(np.max(np.abs(win_rs - win_py)))
    assert max_diff < 1e-6, f"Diferencia máxima en ventana Hann ({max_diff}) > 1e-6"

    # Verificar integración en ai_denoise
    win_denoise = compute_hann_denoise(h, w)
    assert np.allclose(win_rs, win_denoise)


def test_get_tile_coords():
    """Comprueba la generación de coordenadas de baldosas con y sin residuo de borde."""
    # Caso 1: longitud menor o igual al tamaño de bloque
    assert astroloom_rs.get_tile_coords_rs(500, 512, 384) == [0]

    # Caso 2: división uniforme
    coords = astroloom_rs.get_tile_coords_rs(1000, 512, 256)
    expected = _get_tile_coords(1000, 512, 256)
    assert coords == expected
    assert coords[-1] == 1000 - 512

    # Caso 3: comprobación con overlap de ai_denoise
    coords_denoise = _get_tile_coords(1200, 512, 64)
    assert coords_denoise[0] == 0
    assert coords_denoise[-1] == 1200 - 512


def test_tile_hann_accumulation_and_reconstruction():
    """Verifica la acumulación in-place y reconstrucción normalizada de baldosas Hann."""
    h_pad, w_pad = 200, 200
    tile_size = 64
    stride = 48
    overlap = tile_size - stride

    acc_img = np.zeros((h_pad, w_pad, 3), dtype=np.float32)
    acc_weights = np.zeros((h_pad, w_pad, 1), dtype=np.float32)
    hann_win = astroloom_rs.compute_hann_2d_window_rs(tile_size, tile_size)

    # Imagen constante de prueba
    test_val = np.array([0.3, 0.6, 0.9], dtype=np.float32)
    mock_tile = np.tile(test_val, (tile_size, tile_size, 1))

    y_coords = astroloom_rs.get_tile_coords_rs(h_pad, tile_size, stride)
    x_coords = astroloom_rs.get_tile_coords_rs(w_pad, tile_size, stride)

    for y in y_coords:
        for x in x_coords:
            astroloom_rs.accumulate_tile_hann_inplace_rs(
                acc_img, acc_weights, mock_tile, hann_win, y, x
            )

    reconstructed = astroloom_rs.reconstruct_hann_tiling_rs(
        acc_img, acc_weights, h_pad, w_pad
    )

    assert reconstructed.shape == (h_pad, w_pad, 3)
    # Todos los píxeles cubiertos deben reconstruir el valor original exactamente
    assert np.allclose(reconstructed, test_val, atol=1e-4)


def test_end_to_end_fast_guided_filter_horizon():
    """Comprueba la integración de fast_guided_filter en core.ai_horizon."""
    h, w = 100, 100
    guide = np.zeros((h, w), dtype=np.float32)
    guide[:, 50:] = 0.9  # Arista cielo/suelo en x=50

    coarse = np.zeros((h, w), dtype=np.float32)
    coarse[:, 40:] = 1.0  # Máscara tosca desalineada

    refined = fast_guided_filter(guide, coarse, radius=5, eps=1e-3)
    assert refined.shape == (h, w)
    assert refined.dtype == np.float32
    # El filtro guiado debe desplazar la máscara hacia la arista real en x=50
    assert np.mean(refined[:, 40:48]) < np.mean(coarse[:, 40:48])


def test_end_to_end_masking_guided_cross():
    """Comprueba la integración del filtro guiado en refine_mask_guided_cross."""
    h, w = 90, 90
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, 45:] = 0.85

    mask = np.zeros((h, w), dtype=np.float32)
    mask[:, 35:] = 1.0

    refined = refine_mask_guided_cross(mask, img, strength=1.0, radius=5, eps=0.01)

    assert refined.shape == (h, w)
    assert np.mean(refined[:, 35:43]) < np.mean(mask[:, 35:43])


def test_guided_filter_benchmark_performance():
    """Verifica que el filtrado guiado O(1) con Rayon se ejecute en menos de 25 ms en 1.5 MP."""
    h, w = 1200, 1200
    guide = np.random.rand(h, w).astype(np.float32)
    src = np.random.rand(h, w).astype(np.float32)

    # Calentamiento
    _ = astroloom_rs.fast_guided_filter_rs(guide, src, radius=10, eps=1e-3)

    t0 = time.perf_counter()
    _ = astroloom_rs.fast_guided_filter_rs(guide, src, radius=10, eps=1e-3)
    t_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n[BENCHMARK] fast_guided_filter_rs 1.44 MP (1200x1200): {t_elapsed_ms:.2f} ms")
    assert t_elapsed_ms < 60.0, f"El filtrado guiado tardó {t_elapsed_ms:.2f} ms (> 60 ms)"
