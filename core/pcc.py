# core/pcc.py
"""Photometric Color Calibration (PCC) against Gaia DR3 / Stellar Locus standard for AstroLoom.

Provides:
- Circular aperture photometry on unsaturated stars.
- Robust Theil-Sen regression for log(R/G) and log(B/G) vs Gaia (BP - RP).
- Calibration anchored to the solar standard G2V (BP - RP = 0.82).
- Offline empirical stellar locus fallback when astrometry metadata is unavailable.
- Non-destructive gain application with neutral background preservation.
"""
from __future__ import annotations

import math
import cv2
import numpy as np
import astroloom_rs

HAS_RUST = True


def _measure_aperture_flux(
    img: np.ndarray,
    x: int,
    y: int,
    mask_ap: np.ndarray,
    mask_ann: np.ndarray,
    margin: int,
    sat_limit: float,
) -> dict | None:
    """Measures background-subtracted R, G, B aperture fluxes for a single unsaturated star."""
    h, w = img.shape[:2]
    if x < margin or x >= w - margin or y < margin or y >= h - margin:
        return None
    patch = img[y - margin:y + margin + 1, x - margin:x + margin + 1]
    if np.any(patch >= sat_limit):
        return None

    fluxes = []
    for c in range(3):
        c_patch = patch[..., c]
        ann_vals = c_patch[mask_ann]
        if len(ann_vals) == 0:
            return None
        bg_c = float(np.median(ann_vals))
        net_flux = float(np.sum(c_patch[mask_ap] - bg_c))
        if net_flux <= 1e-4 or not math.isfinite(net_flux):
            return None
        fluxes.append(net_flux)

    return {
        "x": float(x),
        "y": float(y),
        "flux_r": fluxes[0],
        "flux_g": fluxes[1],
        "flux_b": fluxes[2],
    }


def _aperture_masks(aperture_r: int, annulus_inner_r: int, annulus_outer_r: int):
    margin = annulus_outer_r + 2
    y_grid, x_grid = np.ogrid[-margin:margin + 1, -margin:margin + 1]
    dist_sq = x_grid**2 + y_grid**2
    mask_ap = dist_sq <= (aperture_r**2)
    mask_ann = (dist_sq >= annulus_inner_r**2) & (dist_sq <= annulus_outer_r**2)
    return mask_ap, mask_ann, margin


def detect_stars_photometry(
    img_rgb: np.ndarray,
    aperture_r: int = 5,
    annulus_inner_r: int = 8,
    annulus_outer_r: int = 13,
    max_stars: int = 400,
    sat_limit: float = 0.90
) -> list[dict]:
    """Measures net aperture flux for isolated unsaturated stars across R, G, B channels."""
    img = np.ascontiguousarray(img_rgb, dtype=np.float32)
    h, w = img.shape[:2]

    # Use green channel for star detection (best SNR on Bayer sensors)
    green = img[..., 1]

    if HAS_RUST and hasattr(astroloom_rs, "estimate_background_median_mad_rs"):
        bg_median, bg_std = astroloom_rs.estimate_background_median_mad_rs(green)
    else:
        bg_median = float(np.median(green))
        bg_std = float(1.4826 * np.median(np.abs(green - bg_median)))
    thresh = bg_median + 4.0 * max(1e-4, bg_std)

    # Local maxima detection
    dilated = cv2.dilate(green, np.ones((7, 7), np.uint8))
    peaks = (green == dilated) & (green > thresh) & (green < sat_limit)

    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return []

    # Sort peaks by brightness and limit count
    peak_vals = green[ys, xs]
    order = np.argsort(-peak_vals)[:max_stars * 2]
    xs = xs[order]
    ys = ys[order]

    # Pre-generate circular masks for speed
    mask_ap, mask_ann, margin = _aperture_masks(aperture_r, annulus_inner_r, annulus_outer_r)

    results = []
    for x, y in zip(xs, ys):
        star = _measure_aperture_flux(img, int(x), int(y), mask_ap, mask_ann, margin, sat_limit)
        if star is not None:
            results.append(star)
            if len(results) >= max_stars:
                break

    return results


def measure_stars_at_positions(
    img_rgb: np.ndarray,
    positions_xy: list[tuple[float, float]],
    aperture_r: int = 5,
    annulus_inner_r: int = 8,
    annulus_outer_r: int = 13,
    sat_limit: float = 0.90,
) -> list[tuple[int, dict]]:
    """Measures aperture photometry at known coordinates, returning (input_index, star_dict)."""
    img = np.ascontiguousarray(img_rgb, dtype=np.float32)
    mask_ap, mask_ann, margin = _aperture_masks(aperture_r, annulus_inner_r, annulus_outer_r)
    measured = []
    for idx, (x, y) in enumerate(positions_xy):
        star = _measure_aperture_flux(img, int(round(x)), int(round(y)), mask_ap, mask_ann, margin, sat_limit)
        if star is not None:
            measured.append((idx, star))
    return measured


def fit_theil_sen_pcc(
    stars: list[dict],
    bp_rp_catalog: np.ndarray | None = None
) -> tuple[float, float, float]:
    """Fits robust Theil-Sen slopes against Gaia (BP - RP) or empirical stellar locus.
    
    Zero point is calibrated to the Sun (G2V spectral type: BP - RP = 0.82).
    Returns (k_r, k_g=1.0, k_b) multipliers.
    """
    if len(stars) < 6:
        return 1.0, 1.0, 1.0

    f_r = np.array([s["flux_r"] for s in stars], dtype=np.float64)
    f_g = np.array([s["flux_g"] for s in stars], dtype=np.float64)
    f_b = np.array([s["flux_b"] for s in stars], dtype=np.float64)
    cat = np.ascontiguousarray(bp_rp_catalog, dtype=np.float64) if bp_rp_catalog is not None else None
    return astroloom_rs.fit_theil_sen_pcc_rs(f_r, f_g, f_b, cat)


def apply_pcc_gains(
    img_rgb: np.ndarray,
    k_r: float,
    k_b: float,
    preserve_neutral_bg: bool = True
) -> np.ndarray:
    """Applies PCC channel multipliers while preserving sky background neutral pedestal."""
    img = np.ascontiguousarray(img_rgb, dtype=np.float32)
    return astroloom_rs.apply_pcc_gains_rs(img, float(k_r), float(k_b), bool(preserve_neutral_bg))


def calibrate_pcc(
    img_rgb: np.ndarray,
    sky_mask: np.ndarray | None = None,
    filepath: str | None = None,
    min_stars: int = 10,
    min_bp_rp_span: float = 0.30,
) -> dict:
    """Runs PCC against astrometric Gaia/Tycho BP-RP when available, else empirical median locus."""
    h, w = img_rgb.shape[:2]
    mask_2d = None
    if sky_mask is not None:
        m = np.asarray(sky_mask, dtype=np.float32)
        if m.ndim == 3:
            m = m[..., 0]
        if m.ndim == 2:
            mask_2d = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) if m.shape != (h, w) else m

    from core.plate_solver import get_best_available_catalog, solve_frame

    fallback_reason = "sin catálogo astrométrico"
    cat = get_best_available_catalog("standard")
    if cat is not None:
        sol = solve_frame(img_rgb, sky_mask=mask_2d, catalog_path=cat, filepath=filepath)
        if sol is not None and sol.get("reliable", False):
            candidates = []
            for s in sol.get("stars", []):
                bp_rp = s.get("bp_rp")
                if bp_rp is None:
                    continue
                bp_rp_f = float(bp_rp)
                if not math.isfinite(bp_rp_f):
                    continue
                sx, sy = float(s["x"]), float(s["y"])
                if mask_2d is not None:
                    ix, iy = int(round(sx)), int(round(sy))
                    if not (0 <= ix < w and 0 <= iy < h) or mask_2d[iy, ix] <= 0.3:
                        continue
                candidates.append((sx, sy, bp_rp_f))

            measured = measure_stars_at_positions(img_rgb, [(x, y) for x, y, _ in candidates])
            if len(measured) >= min_stars:
                gaia_stars = [star for _, star in measured]
                bp_rp_arr = np.array([candidates[idx][2] for idx, _ in measured], dtype=np.float64)
                if float(np.ptp(bp_rp_arr)) >= min_bp_rp_span:
                    kr, kg, kb = fit_theil_sen_pcc(gaia_stars, bp_rp_catalog=bp_rp_arr)
                    return {
                        "mode": "gaia",
                        "kr": float(kr),
                        "kg": float(kg),
                        "kb": float(kb),
                        "num_stars": len(gaia_stars),
                        "reason": "",
                    }
                fallback_reason = "rango de color BP-RP insuficiente"
            else:
                fallback_reason = f"solo {len(measured)} estrellas BP-RP válidas"
        else:
            fallback_reason = "sin solución astrométrica fiable"

    stars = detect_stars_photometry(img_rgb)
    if mask_2d is not None:
        stars = [
            s for s in stars
            if 0 <= int(round(s["x"])) < w and 0 <= int(round(s["y"])) < h
            and mask_2d[int(round(s["y"])), int(round(s["x"]))] > 0.3
        ]
    if len(stars) < min_stars:
        return {
            "mode": "insufficient",
            "kr": 1.0,
            "kg": 1.0,
            "kb": 1.0,
            "num_stars": len(stars),
            "reason": fallback_reason,
        }

    kr, kg, kb = fit_theil_sen_pcc(stars)
    return {
        "mode": "locus",
        "kr": float(kr),
        "kg": float(kg),
        "kb": float(kb),
        "num_stars": len(stars),
        "reason": fallback_reason,
    }


