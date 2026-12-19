# tests/test_audit_part1_precision.py
"""
Verificación de la Parte 1 (ítem #7 pendiente) — Precisión matemática:
- FITS float (-32) y XISF float32 sin min-max por toma ni división errónea por 65535 ante rayos cósmicos.
- FITS BITPIX=16 con signo sin BZERO mapeado sin truncar negativos a 0.
- HDR lunar Mertens en float32 nativo (sin cuantización a uint8 en la umbra).
- Preservación de datos HDR > 1.0 en filtros coronales (Steerable G2, Larson-Sekanina, SWAP, Dark Structures).
"""
import os
import numpy as np
import pytest
from xisf import XISF


def _write_fits(filepath: str, shape: tuple, bitpix: int, data_arr: np.ndarray, bzero: float = 0.0):
    naxis = len(shape)
    cards = [
        "SIMPLE  =                    T / Standard FITS",
        f"BITPIX  = {bitpix:20d}",
        f"NAXIS   = {naxis:20d}",
    ]
    if naxis == 2:
        h, w = shape
        cards += [f"NAXIS1  = {w:20d}", f"NAXIS2  = {h:20d}"]
    else:
        c, h, w = shape
        cards += [f"NAXIS1  = {w:20d}", f"NAXIS2  = {h:20d}", f"NAXIS3  = {c:20d}"]
    cards += [
        "BSCALE  =                  1.0",
        f"BZERO   = {bzero:20.1f}",
        "END",
    ]
    header_str = "".join(f"{c:<80}"[:80] for c in cards)
    pad_h = (2880 - (len(header_str) % 2880)) % 2880
    dt = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4"}[bitpix]
    raw = data_arr.astype(dt).tobytes()
    pad_d = (2880 - (len(raw) % 2880)) % 2880
    with open(filepath, "wb") as f:
        f.write(header_str.encode("ascii") + b" " * pad_h)
        f.write(raw + b"\x00" * pad_d)


def test_fits_float_cosmic_ray_preserves_photometry(tmp_path):
    """Un rayo cósmico > 1.05 en FITS float32 no debe dividir toda la toma por 65535 ni hacer min-max."""
    from core.stacking import load_image_as_float32

    h, w = 32, 32
    clean = np.full((h, w), 0.25, dtype=np.float32)
    cosmic = clean.copy()
    cosmic[5, 5] = 15.0  # Un único rayo cósmico

    p_clean = str(tmp_path / "clean.fits")
    p_cosmic = str(tmp_path / "cosmic.fits")
    _write_fits(p_clean, (h, w), -32, clean)
    _write_fits(p_cosmic, (h, w), -32, cosmic)

    a = load_image_as_float32(p_clean)
    b = load_image_as_float32(p_cosmic)

    # El fondo permanece exactamente en 0.25 en ambas tomas (no ~3.8e-6)
    assert float(np.median(a)) == pytest.approx(0.25, abs=1e-4)
    assert float(np.median(b)) == pytest.approx(0.25, abs=1e-4)
    assert float(b[5, 5, 0]) == pytest.approx(1.0, abs=1e-5)


def test_fits_signed_bitpix16_without_bzero_preserves_negatives(tmp_path):
    """FITS BITPIX=16 con signo sin BZERO no debe recortar todos los valores negativos a 0."""
    from core.stacking import load_image_as_float32

    arr = np.array([[-32768, -16384], [0, 32767]], dtype=np.int16)
    p = str(tmp_path / "signed16.fits")
    _write_fits(p, arr.shape, 16, arr, bzero=0.0)

    loaded = load_image_as_float32(p)
    assert float(loaded[0, 0, 0]) == pytest.approx(0.0, abs=1e-4)
    assert float(loaded[0, 1, 0]) == pytest.approx(0.25, abs=1e-3)
    assert float(loaded[1, 0, 0]) == pytest.approx(0.5, abs=1e-3)
    assert float(loaded[1, 1, 0]) == pytest.approx(1.0, abs=1e-4)


def test_xisf_float_preserves_relative_photometry_with_outliers(tmp_path):
    """XISF float32 con ruido negativo o píxel > 1.05 no debe reescalarse min-max por toma."""
    from core.stacking import load_image_as_float32

    h, w = 32, 32
    f1 = np.full((h, w, 3), 0.30, dtype=np.float32)
    f2 = np.full((h, w, 3), 0.30, dtype=np.float32)
    f2[0, 0, :] = -0.02
    f2[1, 1, :] = 3.5

    p1 = str(tmp_path / "x1.xisf")
    p2 = str(tmp_path / "x2.xisf")
    XISF.write(p1, f1)
    XISF.write(p2, f2)

    l1 = load_image_as_float32(p1)
    l2 = load_image_as_float32(p2)
    assert float(np.median(l1)) == pytest.approx(0.30, abs=1e-4)
    assert float(np.median(l2)) == pytest.approx(0.30, abs=1e-4)


def test_lunar_hdr_mertens_float32_preserves_sub_8bit_umbra_detail():
    """El HDR lunar en float32 preserva gradaciones sub-8bit (< 1/255) y dimensiones impares."""
    from core.eclipse.hdr import fuse_hdr_bracketing

    # Rampa muy oscura en la umbra lunar (0.0005 .. 0.0035: todo < 1/255 ≈ 0.00392)
    h, w = 65, 53  # Dimensiones impares a propósito
    ramp = np.linspace(0.0005, 0.0035, w, dtype=np.float32)
    img1 = np.broadcast_to(ramp[None, :, None], (h, w, 3)).copy()
    img2 = (img1 * 1.1).astype(np.float32)

    fused = fuse_hdr_bracketing([img1, img2], [1.0, 2.0], mode="lunar")
    assert fused.shape == (h, w, 3)
    assert fused.dtype == np.float32
    # En uint8 todo habría colapsado a un único nivel 0 (0.0); en float32 conserva >20 niveles distintos
    unique_vals = np.unique(np.round(fused[h // 2, :, 0], 6))
    assert len(unique_vals) >= 20
    assert float(fused[h // 2, -1, 0]) > float(fused[h // 2, 0, 0])


def test_coronal_filters_preserve_hdr_structure_above_one():
    """Los filtros coronales no deben destruir estructura HDR > 1.0 al entrar."""
    from core.eclipse.coronal_filters import (
        apply_larson_sekanina,
        apply_steerable_g2,
        apply_swap_filter,
    )
    from core.eclipse.dark_structures import (
        apply_dark_structure_enhancement,
        compute_dark_structure_mask,
    )

    h, w = 96, 96
    cx, cy, r_moon = 48.0, 48.0, 14.0
    yy, xx = np.ogrid[:h, :w]
    rr = np.hypot(xx - cx, yy - cy).astype(np.float32)
    theta = np.arctan2(yy - cy, xx - cx).astype(np.float32)

    # Corona HDR con valores 1.5 .. 4.0 cerca del limbo y una cavidad oscura bien definida en theta ≈ 0
    base = np.where(rr >= r_moon, 4.0 * np.exp(-(rr - r_moon) / 18.0), 0.0).astype(np.float32)
    cavity = np.exp(-((theta / 0.25) ** 2)) * np.exp(-(((rr - 24.0) / 5.0) ** 2))
    hdr_lum = np.maximum(0.0, base * (1.0 - 0.55 * cavity)).astype(np.float32)
    hdr_rgb = np.repeat(hdr_lum[..., None], 3, axis=2)
    clipped_rgb = np.clip(hdr_rgb, 0.0, 1.0)

    # 1. Dark structure mask detecta la cavidad dentro de la zona > 1.0
    mask_hdr = compute_dark_structure_mask(hdr_rgb, cx, cy, radius_mask=r_moon, radius_max_factor=3.0)
    mask_clip = compute_dark_structure_mask(clipped_rgb, cx, cy, radius_mask=r_moon, radius_max_factor=3.0)
    # En la región de la cavidad (x=72, y=48 => r=24, theta=0, base ≈ 2.3 > 1.0)
    assert float(mask_hdr[48, 72]) > float(mask_clip[48, 72]) + 0.1

    # 2. Dark structure enhancement, Steerable G2 y Larson-Sekanina preservan rango HDR > 1.0
    dse = apply_dark_structure_enhancement(hdr_rgb, amount=0.5, center_x=cx, center_y=cy, radius_mask=r_moon)
    assert float(dse.max()) > 1.5

    g2 = apply_steerable_g2(hdr_rgb, cx, cy, radius_min=r_moon, blend_ratio=0.5)
    assert float(g2.max()) > 1.5

    ls = apply_larson_sekanina(hdr_rgb, cx, cy, radius_min=r_moon, blend_ratio=0.5)
    assert float(ls.max()) > 1.5

    # 3. SWAP sobre HDR ve la cavidad > 1.0 (salida distinta a la entrada recortada a [0, 1])
    swap_hdr = apply_swap_filter(hdr_rgb, cx, cy, radius_min=r_moon, blend_ratio=1.0)
    swap_clip = apply_swap_filter(clipped_rgb, cx, cy, radius_min=r_moon, blend_ratio=1.0)
    assert swap_hdr.shape == hdr_rgb.shape
    assert float(np.mean(np.abs(swap_hdr - swap_clip))) > 0.02
