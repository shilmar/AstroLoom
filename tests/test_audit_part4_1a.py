"""Tests de paridad y precisión para Parte 4.1 (Sección A: acumuladores f64 y WGPU wavelets)."""

from unittest.mock import patch

import astroloom_rs
import numpy as np
import pytest

from core.stretch import realce_multiescala_ondiculas


def test_kappa_sigma_kernel_precision_over_100_frames():
    """Acumuladores f64 en kappa_sigma_kernel mantienen precisión con >100 tomas."""
    n_frames = 200
    n_pixels = 64
    rng = np.random.default_rng(42)
    # Valor base ~1.0 + pequeñas variaciones de señal; pesos heterogéneos
    base = np.full((n_frames, n_pixels), 0.5, dtype=np.float32)
    base += rng.normal(0.0, 1e-4, size=(n_frames, n_pixels)).astype(np.float32)
    weights = rng.uniform(0.1, 10.0, size=n_frames).astype(np.float32)

    out = astroloom_rs.kappa_sigma_kernel(base, 10.0, weights)
    expected = np.average(base.astype(np.float64), axis=0, weights=weights.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
def test_realce_multiescala_ondiculas_wgpu_parity_and_fallback():
    """realce_multiescala_ondiculas usa WGPU si está disponible y cae a CPU si falla."""
    rng = np.random.default_rng(7)
    img = rng.uniform(0.05, 0.75, size=(512, 512, 3)).astype(np.float32)
    mask = np.ones((512, 512), dtype=np.float32)

    from core import gpu_backend as gpu_be

    if not gpu_be.is_wgpu_available():
        pytest.skip("WGPU no disponible en este entorno")

    cpu_ref = astroloom_rs.atrous_wavelets_enhance_rs(img, 0.4, 0.2, mask, None, 1)
    out = realce_multiescala_ondiculas(img, fuerza_estructura=0.4, reduccion_fondo=0.2, sky_mask=mask)
    np.testing.assert_allclose(out, cpu_ref, rtol=1e-3, atol=1e-3)

    # Si WGPU falla en tiempo de ejecución, debe hacer fallback limpio a CPU
    was_avail = gpu_be.is_wgpu_available()
    try:
        with patch.object(astroloom_rs, "atrous_wavelets_enhance_wgpu_rs", side_effect=RuntimeError("mock wgpu fail")):
            out_fb = realce_multiescala_ondiculas(img, fuerza_estructura=0.4, reduccion_fondo=0.2, sky_mask=mask)
    finally:
        if was_avail:
            gpu_be._init_gpu_backends(force=True)
    np.testing.assert_allclose(out_fb, cpu_ref, rtol=1e-5, atol=1e-5)


def test_deconv_spatial_preserves_symmetric_centroid():
    """La convolución espacial de deconvolución preserva simetría en PSF Gaussiana."""
    h, w = 65, 65
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = 32.0, 32.0
    img = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * 3.0 ** 2)).astype(np.float32)

    ky, kx = np.mgrid[-4:5, -4:5].astype(np.float32)
    psf = np.exp(-(kx ** 2 + ky ** 2) / (2.0 * 1.2 ** 2)).astype(np.float32)
    psf /= psf.sum()

    out = astroloom_rs.richardson_lucy_deconv_rs(img, psf, iterations=5)
    assert out.shape == (h, w)
    # Simetría horizontal y vertical exacta dentro de tolerancia float32
    np.testing.assert_allclose(out, out[:, ::-1], atol=1e-5)
    np.testing.assert_allclose(out, out[::-1, :], atol=1e-5)
