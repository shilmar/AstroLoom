# tests/test_eclipse_coronal_phase1.py
"""
Test Suite para la Fase 1 de Filtros Coronales en AstroLoom:
1. Invarianza de escala en MGN (Francisco Bitto / PR #8).
2. Normalización de detalle por anillos (display_detail_rings).
3. Fusión HDR con traspaso gradual (stack.handover: gradual) sobre bracketing sintético.
4. Integración de display_detail_rings en apply_nrgf y apply_coronal_highpass.
"""
import os
import sys
import glob
import time
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.eclipse as eclipse
try:
    import astroloom_rs
    HAS_RUST = True
except ImportError:
    HAS_RUST = False


def create_synthetic_corona(h: int = 240, w: int = 240, cx: float = 120.0, cy: float = 120.0, r_moon: float = 40.0):
    """Genera una imagen sintética de corona solar (caída r^-3 + filamentos y protuberancias)."""
    y_coords, x_coords = np.indices((h, w), dtype=np.float32)
    dx = x_coords - cx
    dy = y_coords - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Caída radial suave r^-3 fuera de la Luna
    norm_r = np.maximum(r / max(r_moon, 1.0), 1.0)
    corona_falloff = 1.0 / (norm_r ** 3.0)

    # Estructura de filamentos / streamers (rayos coronales)
    streamers = 0.35 * (np.sin(6.0 * theta) ** 2) * (np.cos(14.0 * theta + r * 0.05) ** 2)

    # Detalle fino de arcos magnéticos
    loops = 0.15 * np.sin(r * 0.8) * np.cos(3.0 * theta)

    total_flux = (corona_falloff * (1.0 + streamers + loops)).astype(np.float32)
    # Interior lunar negro
    total_flux = np.where(r < r_moon, 0.0, total_flux).astype(np.float32)

    # Normalizar a [0, 1]
    max_v = float(np.max(total_flux))
    if max_v > 0:
        total_flux /= max_v

    return total_flux, (cx, cy, r_moon)


def test_mgn_scale_invariance():
    """
    Verifica que el algoritmo MGN sea estrictamente invariante a la escala de entrada.
    Una imagen multiplicada por 10^-4 o 10^-8 debe producir el mismo detalle multiescala
    normalizado que la original.
    """
    print("\n-> Test 1: Invarianza de escala en MGN...")
    img, (cx, cy, r) = create_synthetic_corona(160, 160, 80.0, 80.0, 25.0)

    # Prueba con escala normal 1.0 vs escalas extremas
    scales_to_test = [1e-2, 1e-5, 1e-8, 50.0]

    base_out = eclipse.apply_mgn(
        img,
        sigmas=(2.0, 4.0, 8.0),
        k=0.70,
        blend_ratio=0.0,
        noise_floor=0.003,
        lunar_mask_params=(cx, cy, r)
    )

    for sc in scales_to_test:
        scaled_img = (img * sc).astype(np.float32)
        scaled_out = eclipse.apply_mgn(
            scaled_img,
            sigmas=(2.0, 4.0, 8.0),
            k=0.70,
            blend_ratio=0.0,
            noise_floor=0.003,
            lunar_mask_params=(cx, cy, r)
        )

        diff = float(np.max(np.abs(base_out - scaled_out)))
        print(f"   [Rust] Escala x{sc:.0e} -> diferencia max: {diff:.2e}")
        assert diff < 1e-4, f"[Rust] MGN varió con escala {sc}: diff={diff}"

    print("   [PASS] Invarianza de escala en MGN verificada (Rust).")


def test_display_detail_rings_bounds_and_speed():
    """Verifica límites [0, 1], finitud y velocidad del kernel nativo Rust display_detail_rings_rs."""
    print("\n-> Test 2: Propiedades y rendimiento de display_detail_rings...")
    np.random.seed(123)
    h, w = 300, 300
    cx, cy = 150.0, 150.0

    y_coords, x_coords = np.indices((h, w), dtype=np.float32)
    r = np.hypot(x_coords - cx, y_coords - cy)
    detail = (np.random.randn(h, w).astype(np.float32) / (1.0 + r * 0.05)).astype(np.float32)
    valid_mask = r >= 20.0

    t0 = time.perf_counter()
    out_rs, info_rs = eclipse.display_detail_rings(
        detail, valid_mask=valid_mask, center_x=cx, center_y=cy, width_px=2.0, min_count=30, return_info=True
    )
    t_rs = time.perf_counter() - t0
    print(f"   Tiempo Rust: {t_rs*1000:.2f} ms | info={info_rs}")

    assert out_rs.shape == detail.shape
    assert np.all(np.isfinite(out_rs))
    assert float(np.min(out_rs)) >= 0.0
    assert float(np.max(out_rs)) <= 1.0
    print("   [PASS] Límites [0, 1] de display_detail_rings verificados.")


def test_fuse_hdr_bracketing_gradual_handover():
    """Verifica que gradual_handover cambie la ponderación en frontera de saturación sin artefactos ni skips locales."""
    h, w = 120, 120
    y, x = np.indices((h, w), dtype=np.float32)
    r = np.hypot(x - 60.0, y - 60.0)
    base = np.where(r >= 20.0, 20.0 / np.maximum(r, 20.0), 0.0).astype(np.float32)
    images = [
        np.clip(base[..., None].repeat(3, axis=-1) * scale, 0.0, 1.0).astype(np.float32)
        for scale in (0.35, 1.0, 3.2)
    ]
    exposures = [0.1, 0.3, 1.0]

    fused_standard = eclipse.fuse_hdr_bracketing(
        images, exposures, mode="solar", gradual_handover=False, saturation_threshold=0.88, auto_wb_corona=False
    )
    fused_gradual = eclipse.fuse_hdr_bracketing(
        images, exposures, mode="solar", gradual_handover=True, saturation_threshold=0.88, auto_wb_corona=False
    )

    assert fused_standard.shape == images[0].shape
    assert fused_gradual.shape == images[0].shape
    assert np.all(np.isfinite(fused_gradual))
    assert 0.0 <= float(fused_gradual.min()) <= float(fused_gradual.max()) <= 1.0
    assert float(np.max(np.abs(fused_gradual - fused_standard))) > 1e-3


def test_filters_with_detail_rings_integration():
    """
    Verifica que apply_nrgf y apply_coronal_highpass admitan use_detail_rings=True
    sin errores de tipos ni desbordamientos numéricos.
    """
    print("\n-> Test 4: Integración de use_detail_rings en apply_nrgf y highpass...")
    img, (cx, cy, r) = create_synthetic_corona(180, 180, 90.0, 90.0, 30.0)

    # 1. NRGF con y sin display_detail_rings
    nrgf_std = eclipse.apply_nrgf(img, cx, cy, radius_min=r, use_detail_rings=False)
    nrgf_rings = eclipse.apply_nrgf(img, cx, cy, radius_min=r, use_detail_rings=True)

    assert nrgf_std.shape == img.shape
    assert nrgf_rings.shape == img.shape
    assert np.all(np.isfinite(nrgf_rings))
    assert 0.0 <= float(nrgf_rings.min()) <= float(nrgf_rings.max()) <= 1.0

    # 2. Highpass coronal con display_detail_rings
    hp_std = eclipse.apply_coronal_highpass(img, strength=0.5, radius_min=r, center_x=cx, center_y=cy, use_detail_rings=False)
    hp_rings = eclipse.apply_coronal_highpass(img, strength=0.5, radius_min=r, center_x=cx, center_y=cy, use_detail_rings=True)

    assert hp_std.shape == img.shape
    assert hp_rings.shape == img.shape
    assert np.all(np.isfinite(hp_rings))
    assert 0.0 <= float(hp_rings.min()) <= float(hp_rings.max()) <= 1.0
    assert float(np.max(np.abs(nrgf_rings - nrgf_std))) > 1e-3
    assert float(np.max(np.abs(hp_rings - hp_std))) > 1e-3

    print("   [PASS] apply_nrgf y apply_coronal_highpass con use_detail_rings validados.")


if __name__ == "__main__":
    test_mgn_scale_invariance()
    test_display_detail_rings_bounds_and_speed()
    test_fuse_hdr_bracketing_gradual_handover()
    test_filters_with_detail_rings_integration()
    print("\n=======================================================")
    print("TODAS LAS PRUEBAS DE LA FASE 1 DE ECLIPSES SUPERADAS")
    print("=======================================================")
