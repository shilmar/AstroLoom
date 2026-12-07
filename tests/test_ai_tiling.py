# tests/test_fase16_ai_tiling.py
"""
Pruebas de verificación de la Fase 16 (Etapa 4):
- Tiling de redes neuronales y factor analítico MTF per-canal en Rust (astroloom_rs).
- Partición de baldosas con padding reflectivo y estirado MTF sin asignaciones temporales (prepare_starnet_tiles_rs).
- Recomposición de baldosas con Center-Crop y reversión MTF (assemble_starnet_tiles_rs).
- Soporte para mezcla de baldosas con ventana Hann 2D (use_hann=True).
- Compatibilidad de entrada tanto con tensores 4D como listas de arrays 3D.
- Integración en core.starnet_onnx y core.ai_denoise.
"""
import os
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import astroloom_rs
from core.starnet_onnx import HAS_RUST_AI as HAS_RUST_STARNET
from core.ai_denoise import (
    compute_hann_2d_window as compute_hann_denoise,
    _get_tile_coords as get_tile_coords_denoise,
    HAS_RUST_AI as HAS_RUST_DENOISE,
)


def _mtf_curve(x: np.ndarray, m: float) -> np.ndarray:
    """Referencia Python para la función analítica MTF."""
    num = (m - 1.0) * x
    den = (2.0 * m - 1.0) * x - m
    return np.where(np.abs(den) > 1e-7, num / den, 0.0)


def _calc_channel_mtf(
    channel: np.ndarray,
    target_bg: float = 0.25,
    shadows_factor: float = -2.80,
):
    """Referencia Python para (bp, m) de la curva MTF analítica."""
    sample = channel[::4, ::4]
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    bp = float(np.clip(med + shadows_factor * 1.4826 * mad, 0.0, 0.95))

    norm_med = max(1e-6, (med - bp) / max(1e-6, 1.0 - bp))
    denom = norm_med * (2.0 * target_bg - 1.0) - target_bg
    m = (norm_med * (target_bg - 1.0)) / denom if abs(denom) > 1e-7 else 0.5
    m = float(np.clip(m, 0.0050, 0.9999))
    return bp, m


def test_fase16_functions_available():
    """Comprueba que prepare_starnet_tiles_rs y assemble_starnet_tiles_rs estén expuestas y activas."""
    assert hasattr(astroloom_rs, "prepare_starnet_tiles_rs")
    assert hasattr(astroloom_rs, "assemble_starnet_tiles_rs")
    assert HAS_RUST_STARNET is True, "HAS_RUST_AI en core.starnet_onnx debe ser True"
    assert HAS_RUST_DENOISE is True, "HAS_RUST_AI en core.ai_denoise debe ser True"


def test_prepare_starnet_tiles_linear_mtf_parity():
    """Verifica que prepare_starnet_tiles_rs calcule los parámetros MTF y extraiga baldosas correctamente."""
    np.random.seed(123)
    h, w = 300, 400
    img = np.random.uniform(0.01, 0.95, (h, w, 3)).astype(np.float32)

    tile_size = 128
    stride = 96
    border = (tile_size - stride) // 2

    # 1. Ejecución Rust
    tiles_4d, coords, bps_rs, ms_rs = astroloom_rs.prepare_starnet_tiles_rs(
        img, tile_size=tile_size, stride=stride, is_linear=True
    )

    # 2. Referencia Python para MTF
    bps_py = []
    ms_py = []
    stretched_py = np.zeros_like(img)
    for c in range(3):
        bp, m = _calc_channel_mtf(img[..., c], target_bg=0.25, shadows_factor=-2.80)
        bps_py.append(bp)
        ms_py.append(m)
        c_norm = np.clip((img[..., c] - bp) / max(1e-6, 1.0 - bp), 0.0, 1.0)
        stretched_py[..., c] = np.clip(_mtf_curve(c_norm, m), 0.0, 1.0)

    # Comprobar parámetros MTF
    for c in range(3):
        assert abs(bps_rs[c] - bps_py[c]) < 1e-4, f"Canal {c}: bp Rust {bps_rs[c]} != bp Py {bps_py[c]}"
        assert abs(ms_rs[c] - ms_py[c]) < 1e-4, f"Canal {c}: m Rust {ms_rs[c]} != m Py {ms_py[c]}"

    # 3. Comprobar dimensiones de tiles extraídos
    y_steps = list(range(0, h, stride))
    x_steps = list(range(0, w, stride))
    total_expected_tiles = len(y_steps) * len(x_steps)

    assert len(coords) == total_expected_tiles
    assert tiles_4d.shape == (total_expected_tiles, tile_size, tile_size, 3)

    # 4. Comprobar que el contenido central de cada baldosa coincide con el estirado de referencia
    padded_ref = cv2.copyMakeBorder(stretched_py, border, border, border, border, cv2.BORDER_REFLECT)
    for idx, (cy, cx, hc, wc) in enumerate(coords):
        patch_ref = padded_ref[cy : cy + tile_size, cx : cx + tile_size]
        if patch_ref.shape[:2] != (tile_size, tile_size):
            patch_ref = cv2.copyMakeBorder(
                patch_ref, 0, tile_size - patch_ref.shape[0], 0, tile_size - patch_ref.shape[1], cv2.BORDER_REFLECT
            )
        # El núcleo central conservado por Center-Crop debe ser idéntico
        tile_center = tiles_4d[idx, border : border + hc, border : border + wc]
        ref_center = patch_ref[border : border + hc, border : border + wc]
        max_diff_center = np.max(np.abs(tile_center - ref_center))
        assert max_diff_center < 1e-4, f"Discrepancia en núcleo central de tile {idx}: {max_diff_center}"

    # Comprobar además una baldosa completamente interior en todos sus píxeles (128x128)
    # Tile 0: cy=0 (tiene margen superior), pero Tile (1, 1) en cy=96, cx=96:
    # cy=96, tile_size=128 -> y: 96-16=80 a 96-16+128=208 (completamente interior)
    for idx, (cy, cx, hc, wc) in enumerate(coords):
        if cy >= border and cx >= border and cy + tile_size <= h + border and cx + tile_size <= w + border:
            max_diff_full = np.max(np.abs(tiles_4d[idx] - padded_ref[cy : cy + tile_size, cx : cx + tile_size]))
            assert max_diff_full < 1e-4, f"Discrepancia en tile interior {idx}: {max_diff_full}"
            break


def test_prepare_starnet_tiles_non_linear():
    """Verifica que el modo no lineal preserve la imagen sin modificar su histograma."""
    np.random.seed(42)
    h, w = 200, 200
    img = np.random.uniform(0.1, 0.8, (h, w, 3)).astype(np.float32)

    tile_size = 64
    stride = 48
    border = (tile_size - stride) // 2

    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        img, tile_size=tile_size, stride=stride, is_linear=False
    )

    # En modo no lineal bps son 0.0 y ms son 0.5
    assert all(b == 0.0 for b in bps)
    assert all(m == 0.5 for m in ms)

    # El núcleo central de la baldosa (0, 0) debe ser idéntico al corte original
    tile_0 = tiles_4d[0]
    center_0 = tile_0[border : border + stride, border : border + stride]
    assert np.allclose(center_0, img[:stride, :stride], atol=1e-5)


def test_assemble_starnet_tiles_center_crop_roundtrip():
    """Verifica el ciclo completo prepare -> inferencia simulada identidad -> assemble con Center-Crop."""
    h, w = 240, 320
    np.random.seed(99)
    orig_img = np.random.uniform(0.05, 0.9, (h, w, 3)).astype(np.float32)

    tile_size = 128
    stride = 96

    # 1. Preparar tiles (is_linear=True)
    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=True
    )

    # 2. Inferencia simulada identidad: out_tiles = in_tiles
    out_tiles = tiles_4d.copy()

    # 3. Ensamblar tiles y revertir MTF
    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        out_tiles,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=True,
        bps=bps,
        ms=ms,
        orig_img=orig_img,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    # Al ser identidad, la imagen reconstruida debe coincidir numéricamente con el original
    max_err = float(np.max(np.abs(reconstructed - orig_img)))
    assert max_err < 1e-4, f"Error máximo en roundtrip ({max_err}) supera 1e-4"


def test_assemble_starnet_tiles_hann_blending():
    """Verifica que el modo Hann ponderado mezcle suavemente baldosas solapadas sin artefactos."""
    h, w = 180, 220
    test_val = np.array([0.4, 0.6, 0.8], dtype=np.float32)
    orig_img = np.tile(test_val, (h, w, 1))

    tile_size = 64
    stride = 48

    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )

    # Inferencia simulada identidad
    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_4d,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=True,
    )

    assert reconstructed.shape == (h, w, 3)
    assert np.allclose(reconstructed, test_val, atol=1e-3)


def test_assemble_starnet_tiles_accepts_list_of_3d():
    """Comprueba que assemble_starnet_tiles_rs acepte una lista de arrays 3D (H, W, 3)."""
    h, w = 150, 150
    test_val = np.array([0.2, 0.5, 0.7], dtype=np.float32)
    orig_img = np.tile(test_val, (h, w, 1))

    tile_size = 64
    stride = 48

    tiles_4d, coords, bps, ms = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )

    # Convertir 4D a lista de 3D
    tiles_list = [tiles_4d[i] for i in range(len(coords))]

    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_list,
        coords,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    assert np.allclose(reconstructed, test_val, atol=1e-4)


def test_assemble_starnet_tiles_accepts_2tuple_coords():
    """Comprueba que assemble_starnet_tiles_rs acepte coordenadas simplificadas de 2 elementos (y, x)."""
    h, w = 150, 150
    orig_img = np.full((h, w, 3), 0.35, dtype=np.float32)
    tile_size = 64
    stride = 48

    tiles_4d, coords, _, _ = astroloom_rs.prepare_starnet_tiles_rs(
        orig_img, tile_size=tile_size, stride=stride, is_linear=False
    )

    coords_2tuple = [(y, x) for (y, x, _, _) in coords]

    reconstructed = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_4d,
        coords_2tuple,
        orig_h=h,
        orig_w=w,
        stride=stride,
        tile_size=tile_size,
        is_linear=False,
        use_hann=False,
    )

    assert reconstructed.shape == (h, w, 3)
    assert np.allclose(reconstructed, 0.35, atol=1e-4)


def test_hann_helpers_integration():
    """Verifica que compute_hann_2d_window y _get_tile_coords utilicen el backend Rust."""
    h, w = 64, 64
    win_denoise = compute_hann_denoise(h, w)
    win_rs = astroloom_rs.compute_hann_2d_window_rs(h, w)

    assert np.allclose(win_denoise, win_rs)

    coords_denoise = get_tile_coords_denoise(500, 128, 32)
    coords_rs = astroloom_rs.get_tile_coords_rs(500, 128, 96)
    assert coords_denoise == coords_rs
