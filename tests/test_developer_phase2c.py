"""Pruebas de kernels Rust y exactitud numérica para el Bloque 2C (Eje 2)."""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import astroloom_rs
from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve
import core.light_pollution as lp_mod
import core.pcc as pcc_mod


def test_2c_deconv_single_rust_call_with_progress_and_abort():
    rng = np.random.default_rng(31)
    img = rng.uniform(0.05, 0.5, (96, 96, 3)).astype(np.float32)
    psf = generate_moffat_psf(fwhm=3.0)

    ref = richardson_lucy_deconvolve(img, psf, iterations=8, deringing=0.01, damping=0.2)

    orig_rs = astroloom_rs.richardson_lucy_deconv_rs
    rs_calls = []

    def _spy_rs(*args, **kwargs):
        rs_calls.append(kwargs.get("iterations"))
        return orig_rs(*args, **kwargs)

    prog_events = []
    with patch("core.deconvolution.astroloom_rs.richardson_lucy_deconv_rs", side_effect=_spy_rs):
        out = richardson_lucy_deconvolve(
            img,
            psf,
            iterations=8,
            deringing=0.01,
            damping=0.2,
            progress_callback=lambda pct, msg: prog_events.append((pct, msg)),
            abort_flag=lambda: False,
        )

    assert len(rs_calls) == 1 and rs_calls[0] == 8
    assert len(prog_events) == 4  # iteraciones 2, 4, 6, 8
    assert np.allclose(out, ref, atol=1e-6)

    # Cancelación en mitad del bucle dentro de Rust
    seen_calls = [0]

    def _abort_mid():
        seen_calls[0] += 1
        return seen_calls[0] >= 2

    with pytest.raises(InterruptedError):
        richardson_lucy_deconvolve(img, psf, iterations=8, abort_flag=_abort_mid)


def test_2c_light_pollution_rust_matches_python_reference():
    assert hasattr(astroloom_rs, "apply_parametric_light_pollution_rs")
    rng = np.random.default_rng(42)
    h, w = 96, 128
    img = rng.uniform(0.05, 0.7, (h, w, 3)).astype(np.float32)
    mask = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)

    assert lp_mod.HAS_RUST is True
    for mode in ("attenuate", "subtractive"):
        for crop_rect, full_shape in ((None, None), ((100, 120, 228, 216), (400, 500))):
            out_rs = lp_mod.apply_parametric_light_pollution(
                img,
                strength=0.65,
                center_x=0.45,
                center_y=0.85,
                width=0.55,
                height=0.40,
                tint_rgb=(1.0, 0.68, 0.22),
                tint_strength=0.6,
                sky_mask=mask,
                mode=mode,
                crop_rect=crop_rect,
                full_shape=full_shape,
            )
            with patch.object(lp_mod, "HAS_RUST", False):
                out_py = lp_mod.apply_parametric_light_pollution(
                    img,
                    strength=0.65,
                    center_x=0.45,
                    center_y=0.85,
                    width=0.55,
                    height=0.40,
                    tint_rgb=(1.0, 0.68, 0.22),
                    tint_strength=0.6,
                    sky_mask=mask,
                    mode=mode,
                    crop_rect=crop_rect,
                    full_shape=full_shape,
                )
            assert np.allclose(out_rs, out_py, atol=1e-5)


def test_2c_pcc_median_mad_and_star_detection_match_numpy():
    assert hasattr(astroloom_rs, "estimate_background_median_mad_rs")
    rng = np.random.default_rng(55)
    img = rng.normal(0.08, 0.01, (160, 200, 3)).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    # Añadir estrellas sintéticas suaves
    for y, x in ((40, 50), (90, 120), (130, 60)):
        yy, xx = np.ogrid[-4:5, -4:5]
        g = np.exp(-(xx * xx + yy * yy) / 4.0) * 0.5
        img[y - 4:y + 5, x - 4:x + 5, 0] += g * 0.9
        img[y - 4:y + 5, x - 4:x + 5, 1] += g * 1.0
        img[y - 4:y + 5, x - 4:x + 5, 2] += g * 0.8
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    green = img[..., 1]
    med_rs, std_rs = astroloom_rs.estimate_background_median_mad_rs(green)
    med_np = float(np.median(green))
    std_np = float(1.4826 * np.median(np.abs(green - med_np)))
    assert abs(med_rs - med_np) < 1e-5
    assert abs(std_rs - std_np) < 1e-5

    assert pcc_mod.HAS_RUST is True
    stars_rs = pcc_mod.detect_stars_photometry(img, max_stars=50)
    with patch.object(pcc_mod, "HAS_RUST", False):
        stars_py = pcc_mod.detect_stars_photometry(img, max_stars=50)
    assert len(stars_rs) == len(stars_py) and len(stars_rs) >= 3
