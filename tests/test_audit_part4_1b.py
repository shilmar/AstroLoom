"""Tests de paridad y regresión para Parte 4.1 (Sección B: FNRGF, inner_limit, meteoros y polvo)."""

import numpy as np

from core.dust import detect_dust_spots
from core.eclipse.coronal_filters import apply_fnrgf, compute_inner_limit_map
from core.meteors import merge_collinear_segments


def _make_synthetic_corona(h: int = 256, w: int = 256):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    r = np.hypot(x - cx, y - cy)
    theta = np.arctan2(y - cy, x - cx)
    r_moon = 36.0
    corona = np.where(
        r >= r_moon,
        0.7 * np.exp(-(r - r_moon) / 38.0) * (1.0 + 0.25 * np.cos(2.0 * theta)),
        0.0,
    ).astype(np.float32)
    # Filamento radial fino
    corona += np.where(
        (r >= r_moon + 4.0) & (np.abs(theta - 0.5) < 0.05),
        0.12 * np.exp(-(r - r_moon) / 50.0),
        0.0,
    ).astype(np.float32)
    corona = np.clip(corona, 0.0, 1.0)
    rgb = np.stack([corona, corona * 0.96, corona * 0.92], axis=-1)
    return rgb, cx, cy, r_moon


def test_apply_fnrgf_contract_rgb_and_gray():
    """apply_fnrgf preserva dimensiones, rango [0, 1] y disco lunar en 0."""
    rgb, cx, cy, r_moon = _make_synthetic_corona()
    out_rgb = apply_fnrgf(rgb, cx, cy, fourier_order=4, blend_ratio=0.55, radius_min=r_moon)
    assert out_rgb.shape == rgb.shape
    assert out_rgb.dtype == np.float32
    assert float(out_rgb.min()) >= 0.0 and float(out_rgb.max()) <= 1.0
    assert float(out_rgb[int(cy), int(cx)].max()) == 0.0

    out_map = apply_fnrgf(rgb[..., 0], cx, cy, fourier_order=4, blend_ratio=1.0, radius_min=r_moon)
    assert out_map.shape == rgb.shape[:2]
    assert float(out_map.min()) >= 0.0 and float(out_map.max()) <= 1.0


def test_compute_inner_limit_map_detects_rim_and_prominence():
    """compute_inner_limit_map clasifica borde blanco y protuberancia sintética."""
    rgb, cx, cy, r_moon = _make_synthetic_corona(256, 256)
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    r = np.hypot(x - cx, y - cy)
    # Borde blanco estrecho en el limbo
    rim = (r >= r_moon) & (r < r_moon + 2.0)
    rgb[rim] = np.clip(rgb[rim] + 0.35, 0.0, 1.0)
    # Protuberancia H-alfa (exceso rojo)
    prom = ((x - (cx + r_moon + 5.0)) ** 2 + (y - cy) ** 2) <= 3.0 ** 2
    rgb[prom, 0] = 0.95
    rgb[prom, 1] = 0.25
    rgb[prom, 2] = 0.30

    res = compute_inner_limit_map(rgb, cx, cy, r_moon)
    assert res["core_mask"].shape == (256, 256)
    assert res["corona_support"].shape == (256, 256)
    assert res["clean_image"].shape == rgb.shape
    assert np.any(res["white_rim"])
    assert np.any(res["prominence_core"])


def test_merge_collinear_segments_merges_and_keeps_distinct():
    """merge_collinear_segments une fragmentos colineales cercanos y separa trazas distintas."""
    segs = [
        ((10.0, 10.0), (30.0, 20.0), 22.36, 2.0),
        ((35.0, 22.5), (55.0, 32.5), 22.36, 3.0),  # colineal, gap ~5.6 px
        ((10.0, 100.0), (30.0, 100.0), 20.0, 1.5),  # otra dirección/posición
    ]
    merged = merge_collinear_segments(segs, max_gap=24.0, angle_tol=10.0, min_seed_len=12.0)
    assert len(merged) == 2
    lengths = sorted(m[2] for m in merged)
    assert abs(lengths[0] - 20.0) < 1e-3
    assert abs(lengths[1] - np.hypot(45.0, 22.5)) < 1e-2


def test_detect_dust_spots_finds_known_spots():
    """detect_dust_spots localiza manchas oscuras circulares en cielo uniforme."""
    h, w = 256, 256
    img = np.full((h, w, 3), 0.6, dtype=np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    spot1 = 0.18 * np.exp(-((x - 80.0) ** 2 + (y - 90.0) ** 2) / (2.0 * 2.5 ** 2))
    spot2 = 0.16 * np.exp(-((x - 180.0) ** 2 + (y - 160.0) ** 2) / (2.0 * 2.2 ** 2))
    img -= (spot1 + spot2)[..., None].astype(np.float32)

    spots = detect_dust_spots(img, sensitivity=70.0, max_spots=10)
    assert len(spots) == 2
    coords = sorted((round(s["x"], 2), round(s["y"], 2)) for s in spots)
    assert abs(coords[0][0] - 80.0 / w) < 0.02
    assert abs(coords[0][1] - 90.0 / h) < 0.02
    assert abs(coords[1][0] - 180.0 / w) < 0.02
    assert abs(coords[1][1] - 160.0 / h) < 0.02
