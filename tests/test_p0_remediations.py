"""Tests de regresión para las remediaciones P0 (#1, #2, #3, #4, #7, #11)."""
from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def test_p0_1_rbf_tikhonov_gaussian_positive_definite():
    """#1: gaussian RBF con smoothing=1.0 no debe anular la diagonal ni volverse singular."""
    import astroloom_rs

    pts = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]], dtype=np.float64)
    vals = np.full((4, 3), 0.25, dtype=np.float64)
    out = np.asarray(
        astroloom_rs.fit_and_eval_rbf_proxy(
            pts, vals, eval_h=16, eval_w=16, kernel="gaussian", smoothing=1.0, epsilon=1.0
        ),
        dtype=np.float32,
    )
    assert out.shape == (16, 16, 3)
    assert np.isfinite(out).all()
    assert np.allclose(out, 0.25, atol=1e-4)

    # Desajuste de forma debe lanzar ValueError y nunca abortar el proceso
    with pytest.raises(ValueError):
        astroloom_rs.apply_bg_model_fused(
            np.zeros((8, 8, 3), dtype=np.float32),
            np.zeros((4, 4, 3), dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            False,
            None,
        )


def test_p0_2_nafe_c2r_even_odd_nan_and_tiny_sigma():
    """#2: apply_nafe_rs debe soportar anchos pares/impares, NaN y sigma diminuto sin fallo C2R ni OOM."""
    import astroloom_rs

    for h, w in [(32, 32), (33, 31)]:
        img = np.full((h, w, 3), 0.2, dtype=np.float32)
        img[0, 0, 0] = float("nan")
        out = np.asarray(
            astroloom_rs.apply_nafe_rs(
                img, center_x=w / 2.0, center_y=h / 2.0, radius_min=4.0, sigma=1e-12, n=9, level_step=0.0
            ),
            dtype=np.float32,
        )
        assert out.shape == (h, w, 3)
        assert np.isfinite(out).all()
        assert float(out.max()) > 0.05


def test_p0_3_cfa_dark_and_bias_preserves_black_level():
    """#3: calibrate_raw_cfa_inplace_rs con dark y bias separados preserva black_level."""
    import astroloom_rs

    h, w = 16, 16
    black_level = 600.0
    # Caso A: master_dark ya con bias restado (mediana ~ 0), master_bias con pedestal 600 y patrón
    raw = np.full((h, w), 1200, dtype=np.uint16)  # 600 black + 600 señal
    raw[4, 4] = 2200  # 600 black + 600 señal + 1000 exceso térmico
    raw[5, 5] = 1250  # +50 patrón fijo de bias
    dark_sub = np.zeros((h, w), dtype=np.float32)
    dark_sub[4, 4] = 1000.0
    bias = np.full((h, w), black_level, dtype=np.float32)
    bias[5, 5] = black_level + 50.0
    flat = np.full((h, w), 0.5, dtype=np.float32)

    astroloom_rs.calibrate_raw_cfa_inplace_rs(
        raw,
        master_dark=dark_sub,
        master_flat=flat,
        master_bias=bias,
        black_level=black_level,
        dark_pedestal=0.0,
        bias_pedestal=black_level,
    )
    # Señal esperada tras dividir por flat=0.5 y sumar black_level=600: (600 / 0.5) + 600 = 1800
    assert np.all(raw == 1800), f"Calibración CFA alterada: min={raw.min()}, max={raw.max()}"


def test_p0_3_substacking_no_double_calibration():
    """#3: substacking._detect_single_frame_features no debe llamar a calibrate_light tras load_image_as_float32."""
    import core.substacking as sub

    dummy = np.full((32, 32, 3), 0.2, dtype=np.float32)
    with (
        patch("core.substacking.load_image_as_float32", return_value=dummy) as mock_load,
        patch("core.stacking.calibration.calibrate_light", side_effect=AssertionError("Doble calibración prohibida")),
        patch("core.substacking.detect_sky_stars", return_value=([], None, 0)),
    ):
        idx, kps, desc, gray = sub._detect_single_frame_features(
            0, "dummy.nef", None, dummy, dummy, dummy, None
        )
        assert idx == 0
        assert mock_load.call_count == 1
        assert gray is not None


def _write_minimal_fits_u16(path: str, arr_u16: np.ndarray) -> None:
    """Escribe un FITS mínimo BITPIX=16 BZERO=32768 BSCALE=1 válido para tests."""
    h, w = arr_u16.shape
    cards = [
        f"{'SIMPLE':<8}= {'T':>20}",
        f"{'BITPIX':<8}= {16:>20}",
        f"{'NAXIS':<8}= {2:>20}",
        f"{'NAXIS1':<8}= {w:>20}",
        f"{'NAXIS2':<8}= {h:>20}",
        f"{'BSCALE':<8}= {1.0:>20}",
        f"{'BZERO':<8}= {32768.0:>20}",
        "END",
    ]
    header_bytes = "".join(f"{c:<80}" for c in cards).encode("ascii")
    pad_hdr = (-len(header_bytes)) % 2880
    header_bytes += b" " * pad_hdr

    signed = (arr_u16.astype(np.int32) - 32768).astype(">i2").tobytes()
    pad_data = (-len(signed)) % 2880
    with open(path, "wb") as f:
        f.write(header_bytes)
        f.write(signed)
        f.write(b"\x00" * pad_data)


def test_p0_4_fits_and_tiff_linear_scaling_and_min_rejection():
    """#4: FITS BITPIX=16 y TIFF uint16 oscuro / float32 HDR conservan escala física consistente."""
    from core.stacking import load_image_as_float32

    with tempfile.TemporaryDirectory() as td:
        # Dos FITS 16-bit con distinta estrella máxima deben conservar exactamente la misma escala /65535
        f1 = os.path.join(td, "f1.fits")
        f2 = os.path.join(td, "f2.fits")
        a1 = np.full((16, 16), 1000, dtype=np.uint16)
        a1[0, 0] = 10000
        a2 = np.full((16, 16), 1000, dtype=np.uint16)
        a2[0, 0] = 50000
        _write_minimal_fits_u16(f1, a1)
        _write_minimal_fits_u16(f2, a2)

        img1 = load_image_as_float32(f1)
        img2 = load_image_as_float32(f2)
        assert np.isclose(img1[4, 4, 0], 1000.0 / 65535.0, atol=1e-5)
        assert np.isclose(img2[4, 4, 0], 1000.0 / 65535.0, atol=1e-5)

        # TIFF uint16 oscuro (max=200 <= 255) no debe dividirse por 255 sino por 65535
        t_dark = os.path.join(td, "dark_u16.tif")
        tifffile.imwrite(t_dark, np.full((16, 16, 3), 200, dtype=np.uint16), photometric="rgb")
        loaded_dark = load_image_as_float32(t_dark)
        assert np.isclose(loaded_dark[0, 0, 0], 200.0 / 65535.0, atol=1e-5)

        # TIFF float32 HDR (max=1.5 > 1.05) no debe dividirse por 255 sino recortarse a [0, 1]
        t_hdr = os.path.join(td, "hdr_f32.tif")
        hdr_arr = np.full((16, 16, 3), 0.5, dtype=np.float32)
        hdr_arr[0, 0, :] = 1.5
        tifffile.imwrite(t_hdr, hdr_arr, photometric="rgb")
        loaded_hdr = load_image_as_float32(t_hdr)
        assert np.isclose(loaded_hdr[4, 4, 0], 0.5, atol=1e-5)
        assert np.isclose(loaded_hdr[0, 0, 0], 1.0, atol=1e-5)


def test_p0_7_rust_pyo3_edge_inputs_raise_value_error_not_abort():
    """#7: Entradas inválidas (0x0, tiny ROI, no contiguas, RGBA, PSF par) lanzan ValueError sin abortar."""
    import astroloom_rs

    # Tiny ROI (< 2*pr + 1) en nonlocal inpainting debe curarse sin panic
    tiny = np.full((5, 5, 3), 0.4, dtype=np.float32)
    tiny[2, 2, :] = 0.9
    hole = np.zeros((5, 5), dtype=np.float32)
    hole[2, 2] = 1.0
    healed = np.asarray(astroloom_rs.inpaint_nonlocal_poisson_rs(tiny, hole), dtype=np.float32)
    assert healed.shape == (5, 5, 3) and np.isfinite(healed).all()

    # Ancho 0 en Fenwick rank filter no hace panic
    empty_rgb = np.zeros((4, 0, 3), dtype=np.float32)
    r_empty = np.asarray(astroloom_rs.rank_filter_fenwick_rgb_rs(empty_rgb, 3, 0.5, "disc"))
    assert r_empty.shape == (4, 0, 3)

    # Array no contiguo en spatial_filters lanza ValueError (no panic expect)
    strided = np.zeros((16, 16, 3), dtype=np.float32)[::2, ::2, :]
    with pytest.raises(ValueError):
        astroloom_rs.atrous_wavelets_enhance_rs(strided, 0.5, 0.0)

    # Canal != 3 en developer / photometry lanza ValueError
    rgba = np.zeros((8, 8, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        astroloom_rs.apply_layer_adjustments_fused(rgba)
    with pytest.raises(ValueError):
        astroloom_rs.apply_scnr_green_rs(rgba, 0.5)

    # PSF par en deconvolución lanza ValueError (no assert_eq panic)
    with pytest.raises(ValueError):
        astroloom_rs.richardson_lucy_deconv_rs(
            np.zeros((16, 16), dtype=np.float32),
            np.ones((4, 4), dtype=np.float32) / 16.0,
            iterations=2,
        )


def test_p0_11_devloom_atomic_save_preserves_existing_on_error():
    """#11: write_devloom_project_rs no destruye un .devloom previo si la codificación falla."""
    import astroloom_rs

    with tempfile.TemporaryDirectory() as td:
        proj_path = os.path.join(td, "session.devloom")
        sentinel = b"EXISTING_VALID_DEVLOOM_PROJECT"
        with open(proj_path, "wb") as f:
            f.write(sentinel)

        # Canal inválido (5 canales) falla en encode_png_16bit después de validar ndim==3
        bad_arr = np.zeros((8, 8, 5), dtype=np.float32)
        with pytest.raises(Exception):
            astroloom_rs.write_devloom_project_rs(proj_path, '{"version": 2}', [("bad.png", bad_arr)])

        with open(proj_path, "rb") as f:
            assert f.read() == sentinel
