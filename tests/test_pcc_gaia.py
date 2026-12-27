"""Unit tests for Gaia/BP-RP photometric color calibration and fallback behavior."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np

from core import pcc


def _synthetic_starfield(coords: list[tuple[int, int]], h: int = 160, w: int = 200) -> np.ndarray:
    img = np.full((h, w, 3), 0.05, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for i, (cx, cy) in enumerate(coords):
        # Bright unsaturated Gaussian stars in [0.25, 0.70]
        prof = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.6 ** 2)).astype(np.float32)
        gain_r = 0.35 + 0.02 * i
        gain_g = 0.45
        gain_b = 0.55 - 0.02 * i
        img[..., 0] += gain_r * prof
        img[..., 1] += gain_g * prof
        img[..., 2] += gain_b * prof
    return np.clip(img, 0.0, 0.85)


def test_calibrate_pcc_uses_filtered_bp_rp_from_plate_solve():
    coords = [(25 + (i % 4) * 45, 25 + (i // 4) * 40) for i in range(12)]
    img = _synthetic_starfield(coords)
    solved_stars = [
        {"x": float(x), "y": float(y), "bp_rp": 0.2 + 0.12 * i}
        for i, (x, y) in enumerate(coords)
    ]
    # Inject invalid entries that must be dropped before Theil-Sen
    solved_stars.append({"x": 180.0, "y": 140.0, "bp_rp": None})
    solved_stars.append({"x": 170.0, "y": 130.0, "bp_rp": float("nan")})

    captured = {}

    def _fake_fit(stars, bp_rp_catalog=None):
        captured["count"] = len(stars)
        captured["bp_rp"] = bp_rp_catalog
        return (1.12, 1.0, 0.91)

    with (
        patch("core.plate_solver.get_best_available_catalog", return_value="fake.bin"),
        patch("core.plate_solver.solve_frame", return_value={"reliable": True, "stars": solved_stars}),
        patch.object(pcc, "fit_theil_sen_pcc", side_effect=_fake_fit),
    ):
        res = pcc.calibrate_pcc(img, min_stars=10)

    assert res["mode"] == "gaia"
    assert res["num_stars"] == 12
    assert (res["kr"], res["kb"]) == (1.12, 0.91)
    assert captured["count"] == 12
    assert captured["bp_rp"] is not None
    assert len(captured["bp_rp"]) == 12
    assert np.all(np.isfinite(captured["bp_rp"]))


def test_calibrate_pcc_falls_back_to_locus_when_bp_rp_span_too_narrow():
    coords = [(25 + (i % 4) * 45, 25 + (i // 4) * 40) for i in range(12)]
    img = _synthetic_starfield(coords)
    solved_stars = [{"x": float(x), "y": float(y), "bp_rp": 0.80} for x, y in coords]

    with (
        patch("core.plate_solver.get_best_available_catalog", return_value="fake.bin"),
        patch("core.plate_solver.solve_frame", return_value={"reliable": True, "stars": solved_stars}),
        patch.object(pcc, "fit_theil_sen_pcc", return_value=(1.05, 1.0, 0.96)) as mock_fit,
    ):
        res = pcc.calibrate_pcc(img, min_stars=10)

    assert res["mode"] == "locus"
    assert "rango" in res["reason"]
    assert mock_fit.call_count == 1
    assert mock_fit.call_args.kwargs == {}


def test_calibrate_pcc_falls_back_without_catalog_and_respects_sky_mask():
    coords = [(25 + (i % 4) * 45, 25 + (i // 4) * 40) for i in range(12)]
    img = _synthetic_starfield(coords)
    # Mask out the bottom two rows so fewer than 10 stars remain
    sky_mask = np.zeros(img.shape[:2], dtype=np.float32)
    sky_mask[:60, :] = 1.0

    with patch("core.plate_solver.get_best_available_catalog", return_value=None):
        res = pcc.calibrate_pcc(img, sky_mask=sky_mask, min_stars=10)

    assert res["mode"] == "insufficient"
    assert res["num_stars"] < 10


def test_fit_theil_sen_pcc_real_recovers_gains_and_rejects_outlier():
    """Ejercita fit_theil_sen_pcc real sin mocks: recupera ganancias, ignora outlier y cubre <6 estrellas."""
    bp_rp = np.linspace(0.1, 1.8, 12, dtype=np.float64)
    true_kr, true_kb = 1.25, 0.80
    # Flujos sintéticos neutros en G2V (BP-RP=0.82) escalados por la inversa de las ganancias a recuperar
    stars = [
        {
            "flux_r": 100.0 / true_kr,
            "flux_g": 100.0,
            "flux_b": 100.0 / true_kb,
        }
        for _ in bp_rp
    ]
    # Inyectar un outlier severo (no debe corromper Theil-Sen)
    stars[-1] = {"flux_r": 5000.0, "flux_g": 100.0, "flux_b": 1.0}

    kr, kg, kb = pcc.fit_theil_sen_pcc(stars, bp_rp_catalog=bp_rp)
    assert kg == 1.0
    assert np.isfinite(kr) and np.isfinite(kb)
    assert abs(kr - true_kr) < 0.05
    assert abs(kb - true_kb) < 0.05

    # Modo locus (sin catálogo) también debe recuperar el balance y mantener kg=1.0
    l_kr, l_kg, l_kb = pcc.fit_theil_sen_pcc(stars, bp_rp_catalog=None)
    assert l_kg == 1.0 and np.isfinite(l_kr) and np.isfinite(l_kb)
    assert abs(l_kr - true_kr) < 0.05 and abs(l_kb - true_kb) < 0.05

    # Con menos de 6 estrellas devuelve identidad
    assert pcc.fit_theil_sen_pcc(stars[:5], bp_rp_catalog=bp_rp[:5]) == (1.0, 1.0, 1.0)
