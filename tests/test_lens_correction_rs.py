"""Tests unitarios para Etapa 2: astroloom_rs.LensRemapGrid."""

import numpy as np
import pytest

import astroloom_rs


def test_lens_remap_identity():
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w, yy / h, 0.5 * np.ones_like(xx)], axis=-1).astype(np.float32)

    grid = astroloom_rs.LensRemapGrid(w, h)
    assert grid.crop_scale == pytest.approx(1.0)

    out = grid.remap_image_f32(img)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    # El interior (evitando 1 px de borde de Lanczos-3) debe coincidir con error despreciable
    assert np.allclose(out[3:-3, 3:-3], img[3:-3, 3:-3], atol=1e-4)
    assert not np.isnan(out).any()


def test_auto_crop_avoids_sentinel_and_no_crop_uses_minus_one():
    h, w = 80, 120
    img = np.full((h, w, 3), 0.4, dtype=np.float32)

    # Distorsión positiva (k1 > 0) proyecta esquinas fuera de rango -> requiere Auto-Crop
    grid_crop = astroloom_rs.LensRemapGrid(
        w, h, focal_length_norm_x=0.62, focal_length_norm_y=0.62, k1=0.12, k2=0.04, auto_crop=True
    )
    assert grid_crop.crop_scale > 1.0
    out_crop = grid_crop.remap_image_f32(img)
    assert not np.isnan(out_crop).any()
    assert np.all(out_crop > -0.5)

    # Sin auto-crop: las esquinas fuera de rango usan -1.0 (compatible con kappa_sigma_kernel)
    grid_nocrop = astroloom_rs.LensRemapGrid(
        w, h, focal_length_norm_x=0.62, focal_length_norm_y=0.62, k1=0.12, k2=0.04, auto_crop=False
    )
    assert grid_nocrop.crop_scale == pytest.approx(1.0)
    out_nocrop = grid_nocrop.remap_image_f32(img)
    assert not np.isnan(out_nocrop).any()
    assert out_nocrop[0, 0, 0] == pytest.approx(-1.0)

    # Verificar compatibilidad directa con kappa_sigma_kernel (ignora -1.0)
    frame_valid = np.full((h, w, 3), 0.4, dtype=np.float32)
    stack = np.stack([out_nocrop.reshape(-1), frame_valid.reshape(-1), frame_valid.reshape(-1)], axis=0)
    weights = np.ones(3, dtype=np.float32)
    res = astroloom_rs.kappa_sigma_kernel(stack, 2.5, weights)
    # En la esquina (índice 0), debe ignorar el -1.0 y devolver 0.4
    assert res[0] == pytest.approx(0.4, abs=1e-5)


def test_tca_shifts_red_and_blue_channels():
    h, w = 80, 120
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Crear un punto brillante blanco cerca de una esquina
    img[12:15, 100:103, :] = 1.0

    grid_no_tca = astroloom_rs.LensRemapGrid(w, h, k1=0.0, auto_crop=False)
    grid_tca = astroloom_rs.LensRemapGrid(
        w,
        h,
        k1=0.0,
        tca_red=(0.02, 0.0, 0.0),
        tca_blue=(-0.02, 0.0, 0.0),
        auto_crop=False,
    )
    out_plain = grid_no_tca.remap_image_f32(img)
    out_tca = grid_tca.remap_image_f32(img)

    # En el interior, el canal G debe ser idéntico; R y B deben haberse desplazado radialmente
    assert np.allclose(out_tca[2:-2, 2:-2, 1], out_plain[2:-2, 2:-2, 1], atol=1e-5)
    assert not np.allclose(out_tca[2:-2, 2:-2, 0], out_plain[2:-2, 2:-2, 0], atol=1e-3)
    assert not np.allclose(out_tca[2:-2, 2:-2, 2], out_plain[2:-2, 2:-2, 2], atol=1e-3)


def test_vignette_gain_applied_only_when_enabled():
    h, w = 64, 96
    img = np.full((h, w, 3), 0.5, dtype=np.float32)

    grid_off = astroloom_rs.LensRemapGrid(
        w, h, vignette_coeffs=(-0.4, 0.0, 0.0), apply_vignette=False, auto_crop=False
    )
    out_off = grid_off.remap_image_f32(img)
    assert out_off[0, 0, 0] == pytest.approx(0.5, abs=1e-4)

    grid_on = astroloom_rs.LensRemapGrid(
        w, h, vignette_coeffs=(-0.4, 0.0, 0.0), apply_vignette=True, auto_crop=False
    )
    out_on = grid_on.remap_image_f32(img)
    # Centro ~0.5, esquina > 0.5
    assert out_on[h // 2, w // 2, 0] == pytest.approx(0.5, abs=1e-3)
    assert out_on[0, 0, 0] > 0.55


def test_remap_mask_bilinear_stays_bounded():
    h, w = 64, 96
    mask = np.zeros((h, w), dtype=np.float32)
    mask[: h // 2, :] = 1.0  # Mitad superior cielo, inferior suelo

    grid = astroloom_rs.LensRemapGrid(
        w, h, focal_length_norm_x=0.62, focal_length_norm_y=0.62, k1=-0.08, auto_crop=True
    )
    out_mask = grid.remap_mask_f32(mask)
    assert out_mask.shape == (h, w)
    assert out_mask.dtype == np.float32
    assert float(out_mask.min()) >= 0.0
    assert float(out_mask.max()) <= 1.0
    assert out_mask[5, w // 2] == pytest.approx(1.0)
    assert out_mask[h - 5, w // 2] == pytest.approx(0.0)


def test_lens_remap_odd_and_tiny_dimensions_and_nocrop_mask():
    """Dimensiones impares y pequeñas (15x17) y remap_mask_f32 sin auto_crop."""
    h, w = 15, 17
    img = np.full((h, w, 3), 0.3, dtype=np.float32)
    grid = astroloom_rs.LensRemapGrid(w, h, k1=0.05, auto_crop=False)
    out = grid.remap_image_f32(img)
    assert out.shape == (h, w, 3) and np.isfinite(out).all()

    mask = np.ones((h, w), dtype=np.float32)
    out_m = grid.remap_mask_f32(mask)
    assert out_m.shape == (h, w) and np.isfinite(out_m).all()
    assert float(out_m.min()) >= 0.0 and float(out_m.max()) <= 1.0
