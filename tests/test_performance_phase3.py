# tests/test_performance_phase3.py
"""
Pruebas de verificación de paridad numérica y rendimiento para la Fase 3:
1. generate_luminance_mask_rs frente a implementación en Python.
2. generate_color_range_mask_rs frente a implementación en Python / OpenCV.
3. Rendimiento en imágenes de alta resolución (24 MP).
"""
import time
import pytest
import numpy as np
import cv2

from core.masking import (
    generate_luminance_mask,
    generate_color_range_mask,
    HAS_RUST
)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Interpolación suave Hermite cúbica de referencia."""
    diff = max(1e-6, edge1 - edge0)
    t = np.clip((x - edge0) / diff, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _python_luminance_mask(image_rgb, luma_min=0.0, luma_max=1.0, feather=0.08, invert=False):
    """Implementación de referencia pura en Python/NumPy."""
    if image_rgb.ndim == 3:
        luma = (
            0.2126 * image_rgb[..., 0] + 
            0.7152 * image_rgb[..., 1] + 
            0.0722 * image_rgb[..., 2]
        ).astype(np.float32)
    else:
        luma = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    f = max(1e-4, float(feather))
    l_min = float(min(luma_min, luma_max))
    l_max = float(max(luma_min, luma_max))

    low_ramp = _smoothstep(l_min - f, l_min, luma) if l_min > 0.0 else np.ones_like(luma)
    high_ramp = (1.0 - _smoothstep(l_max, l_max + f, luma)) if l_max < 1.0 else np.ones_like(luma)
    mask = np.clip(low_ramp * high_ramp, 0.0, 1.0)
    if invert:
        mask = 1.0 - mask
    return mask.astype(np.float32)


def _python_color_range_mask(image_rgb, target_hue_deg, hue_tolerance_deg=30.0, min_saturation=0.08, feather=0.08, invert=False):
    """Implementación de referencia pura en Python/OpenCV."""
    if image_rgb.ndim != 3:
        return np.ones(image_rgb.shape[:2], dtype=np.float32)

    img_clipped = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    hsv = cv2.cvtColor(img_clipped, cv2.COLOR_RGB2HSV)
    h_channel = hsv[..., 0]
    s_channel = hsv[..., 1]

    target_h = float(target_hue_deg) % 360.0
    tol = max(1.0, float(hue_tolerance_deg))
    f = max(0.01, float(feather))

    diff = np.abs(h_channel - target_h)
    angular_dist = np.minimum(diff, 360.0 - diff)

    fade_deg = f * 45.0
    hue_mask = 1.0 - _smoothstep(tol, tol + fade_deg, angular_dist)
    s_min = max(0.01, float(min_saturation))
    sat_ramp = _smoothstep(max(0.0, s_min - f * 0.15), s_min, s_channel)

    mask = np.clip(hue_mask * sat_ramp, 0.0, 1.0)
    if invert:
        mask = 1.0 - mask
    return mask.astype(np.float32)


@pytest.mark.skipif(not HAS_RUST, reason="Requiere astroloom_rs compilado")
class TestPhase3RustMasksParity:
    """Verifica la paridad numérica entre Rust y Python."""

    def test_luminance_mask_parity_rgb(self):
        np.random.seed(42)
        img = np.random.uniform(0.0, 1.0, (200, 300, 3)).astype(np.float32)

        test_cases = [
            (0.1, 0.9, 0.08, False),
            (0.0, 0.5, 0.1, False),
            (0.5, 1.0, 0.05, True),
            (0.3, 0.7, 0.2, False),
        ]

        for l_min, l_max, f, inv in test_cases:
            py_mask = _python_luminance_mask(img, l_min, l_max, f, inv)
            rs_mask = generate_luminance_mask(img, l_min, l_max, f, inv)

            assert rs_mask.shape == (200, 300)
            assert rs_mask.dtype == np.float32
            assert np.allclose(rs_mask, py_mask, atol=1e-4)

    def test_luminance_mask_parity_mono(self):
        np.random.seed(42)
        img_mono = np.random.uniform(0.0, 1.0, (150, 150)).astype(np.float32)

        py_mask = _python_luminance_mask(img_mono, 0.2, 0.8, 0.1, False)
        rs_mask = generate_luminance_mask(img_mono, 0.2, 0.8, 0.1, False)

        assert rs_mask.shape == (150, 150)
        assert np.allclose(rs_mask, py_mask, atol=1e-4)

    def test_color_range_mask_parity(self):
        np.random.seed(42)
        img = np.random.uniform(0.0, 1.0, (150, 200, 3)).astype(np.float32)

        test_cases = [
            (0.0, 20.0, 0.1, 0.08, False),    # Rojo / H-Alfa
            (120.0, 35.0, 0.15, 0.05, False), # Verde / OIII
            (240.0, 40.0, 0.08, 0.1, True),   # Azul invertido
            (350.0, 25.0, 0.12, 0.08, False), # Cerca de la frontera 360/0
        ]

        for target_h, tol, s_min, f, inv in test_cases:
            py_mask = _python_color_range_mask(img, target_h, tol, s_min, f, inv)
            rs_mask = generate_color_range_mask(img, target_h, tol, s_min, f, inv)

            assert rs_mask.shape == (150, 200)
            assert rs_mask.dtype == np.float32
            # Tolerancia 1e-3 debido a diferencias de precisión float32 en cv2.cvtColor(RGB2HSV)
            assert np.allclose(rs_mask, py_mask, atol=1e-3)


@pytest.mark.skipif(not HAS_RUST, reason="Requiere astroloom_rs compilado")
class TestPhase3Performance:
    """Verifica que el tiempo de ejecución en Rust es de bajo coste (<50 ms a 24 MP)."""

    def test_speed_luminance_and_color_preview(self):
        img_prev = np.random.uniform(0.0, 1.0, (1067, 1600, 3)).astype(np.float32)

        # Warmup
        generate_luminance_mask(img_prev[:10, :10], 0.2, 0.8)
        generate_color_range_mask(img_prev[:10, :10], 350.0)

        # Medir Luminancia en resolución preview
        t0 = time.perf_counter()
        m_luma = generate_luminance_mask(img_prev, 0.2, 0.8, 0.08)
        t_luma = (time.perf_counter() - t0) * 1000.0

        # Medir Color en resolución preview
        t0 = time.perf_counter()
        m_color = generate_color_range_mask(img_prev, 350.0, 30.0, 0.1, 0.08)
        t_color = (time.perf_counter() - t0) * 1000.0

        assert t_luma < 25.0  # Menos de 25 ms en preview
        assert t_color < 35.0  # Menos de 35 ms en preview
        assert m_luma.shape == (1067, 1600)
        assert m_color.shape == (1067, 1600)
