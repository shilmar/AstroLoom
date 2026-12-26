"""Tests unitarios y de integración para el ajuste fotométrico conjunto y viñeteado en Panorámicas."""

import numpy as np
import pytest

from core.panorama.photometry import (
    apply_photometric_vignette,
    build_normalized_r2_map,
    solve_joint_photometry,
)


def _make_synthetic_mosaic(
    n_panels: int = 3,
    panel_h: int = 120,
    panel_w: int = 160,
    stride_x: int = 90,
    true_a: float = 0.35,
    true_b: float = 0.15,
    true_gains_rgb: np.ndarray | None = None,
    outlier_frac: float = 0.0,
    seed: int = 123,
):
    """Genera un mosaico sintético con viñeteo radial y ganancias RGB conocidas."""
    rng = np.random.default_rng(seed)
    canvas_w = panel_w + stride_x * (n_panels - 1)
    canvas_h = panel_h

    # Escena base con gradiente suave de cielo nocturno (evitando saturación y negro puro)
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    scene = np.empty((canvas_h, canvas_w, 3), dtype=np.float32)
    scene[..., 0] = 0.28 + 0.12 * (xx / canvas_w) + 0.06 * (yy / canvas_h)
    scene[..., 1] = 0.24 + 0.08 * (xx / canvas_w) + 0.08 * (yy / canvas_h)
    scene[..., 2] = 0.32 + 0.05 * (xx / canvas_w) + 0.10 * (yy / canvas_h)

    if true_gains_rgb is None:
        true_gains_rgb = np.ones((n_panels, 3), dtype=np.float32)

    r2 = build_normalized_r2_map(panel_h, panel_w)
    vig_falloff = np.exp(-(true_a * r2 + true_b * (r2 * r2))).astype(np.float32)

    imgs, masks, r2s, corners = [], [], [], []
    for i in range(n_panels):
        x0 = i * stride_x
        patch = scene[:, x0 : x0 + panel_w].copy()
        # Aplicar degradación inversa a la corrección esperada: I_obs = S / (g * exp(a*r² + b*r⁴))
        obs = patch * vig_falloff[:, :, np.newaxis] / true_gains_rgb[i][np.newaxis, np.newaxis, :]
        if outlier_frac > 0.0 and i == 1:
            n_out = int(panel_h * panel_w * outlier_frac)
            oy = rng.integers(0, panel_h, size=n_out)
            ox = rng.integers(0, panel_w, size=n_out)
            obs[oy, ox] = np.clip(obs[oy, ox] * 2.4, 0.0, 0.94)
        obs = np.clip(obs, 0.0, 1.0).astype(np.float32)
        imgs.append(obs)
        masks.append(np.full((panel_h, panel_w), 255, dtype=np.uint8))
        r2s.append(r2.copy())
        corners.append((x0, 0))

    return scene, imgs, masks, r2s, corners


def test_joint_photometry_recovers_vignette_and_rgb_gains():
    """Recupera con precisión viñeteo radial compartido (a, b) y ganancias por canal RGB."""
    true_gains = np.array(
        [
            [1.18, 0.92, 0.85],
            [0.95, 1.04, 1.12],
            [0.89, 1.05, 1.06],
        ],
        dtype=np.float32,
    )
    # Normalizar referencia en log-espacio a media 0 por canal (gauge)
    true_gains_norm = np.exp(np.log(true_gains) - np.mean(np.log(true_gains), axis=0, keepdims=True))

    _, imgs, masks, r2s, corners = _make_synthetic_mosaic(
        n_panels=3, true_a=0.38, true_b=0.14, true_gains_rgb=true_gains
    )

    est_gains, est_a, est_b = solve_joint_photometry(imgs, masks, r2s, corners, estimate_vignette=True)

    assert est_gains.shape == (3, 3)
    np.testing.assert_allclose(est_gains, true_gains_norm, rtol=0.03, atol=0.02)
    # El perfil radial en esquinas (a + b) y en r=0.5..1.0 debe coincidir con alta precisión
    r_test = np.linspace(0.0, 1.0, 20)
    true_prof = np.exp(0.38 * r_test**2 + 0.14 * r_test**4)
    est_prof = np.exp(est_a * r_test**2 + est_b * r_test**4)
    np.testing.assert_allclose(est_prof, true_prof, rtol=0.03)

    # Verificar que aplicar la corrección elimina el escalón en el solapamiento
    c0 = apply_photometric_vignette(imgs[0].copy(), est_a, est_b, est_gains[0])
    c1 = apply_photometric_vignette(imgs[1].copy(), est_a, est_b, est_gains[1])
    raw_err = float(np.mean(np.abs(imgs[0][:, 90:] - imgs[1][:, :70])))
    corr_err = float(np.mean(np.abs(c0[:, 90:] - c1[:, :70])))
    assert corr_err < raw_err * 0.1


def test_joint_photometry_robust_to_outliers():
    """IRLS Huber rechaza outliers severos (paralaje/nubes) sin contaminar ganancias ni viñeteo."""
    true_gains = np.array(
        [
            [1.12, 0.94, 0.90],
            [0.89, 1.06, 1.11],
        ],
        dtype=np.float32,
    )
    true_gains_norm = np.exp(np.log(true_gains) - np.mean(np.log(true_gains), axis=0, keepdims=True))

    _, imgs, masks, r2s, corners = _make_synthetic_mosaic(
        n_panels=2, true_a=0.30, true_b=0.10, true_gains_rgb=true_gains, outlier_frac=0.15
    )

    est_gains, est_a, est_b = solve_joint_photometry(imgs, masks, r2s, corners, estimate_vignette=True)
    np.testing.assert_allclose(est_gains, true_gains_norm, rtol=0.05, atol=0.03)
    assert 0.25 <= (est_a + est_b) <= 0.55


def test_joint_photometry_gains_only_when_vignette_disabled():
    """Con estimate_vignette=False fija (a, b) = (0, 0) y resuelve solo ganancias RGB."""
    true_gains = np.array([[1.20, 0.88, 1.00], [0.83, 1.14, 1.00]], dtype=np.float32)
    true_gains_norm = np.exp(np.log(true_gains) - np.mean(np.log(true_gains), axis=0, keepdims=True))

    _, imgs, masks, r2s, corners = _make_synthetic_mosaic(
        n_panels=2, true_a=0.0, true_b=0.0, true_gains_rgb=true_gains
    )

    est_gains, est_a, est_b = solve_joint_photometry(imgs, masks, r2s, corners, estimate_vignette=False)
    assert est_a == 0.0 and est_b == 0.0
    np.testing.assert_allclose(est_gains, true_gains_norm, rtol=0.02, atol=0.01)


def test_joint_photometry_disconnected_and_dark_panels_safe():
    """Paneles sin solapamiento o completamente oscuros devuelven identidad sin NaN/Inf."""
    h, w = 64, 64
    r2 = build_normalized_r2_map(h, w)
    mask = np.full((h, w), 255, dtype=np.uint8)
    imgs = [np.full((h, w, 3), 0.3, dtype=np.float32), np.full((h, w, 3), 0.5, dtype=np.float32)]

    # Sin solapamiento
    gains, a, b = solve_joint_photometry(imgs, [mask, mask], [r2, r2], [(0, 0), (200, 0)])
    np.testing.assert_allclose(gains, np.ones((2, 3), dtype=np.float32))
    assert a == 0.0 and b == 0.0

    # Solapados pero por debajo del suelo de ruido (min_val)
    dark = [np.full((h, w, 3), 0.002, dtype=np.float32), np.full((h, w, 3), 0.004, dtype=np.float32)]
    gains_d, ad, bd = solve_joint_photometry(dark, [mask, mask], [r2, r2], [(0, 0), (30, 0)])
    assert np.all(np.isfinite(gains_d))
    np.testing.assert_allclose(gains_d, np.ones((2, 3), dtype=np.float32))
    assert ad == 0.0 and bd == 0.0


def test_apply_photometric_vignette_inplace_and_bounds():
    """Aplica exp(a*r² + b*r⁴) * gain_rgb in-place respetando [0, 1] y paridad exacta."""
    h, w = 90, 110
    rng = np.random.default_rng(7)
    base = rng.uniform(0.1, 0.7, (h, w, 3)).astype(np.float32)
    r2 = build_normalized_r2_map(h, w)

    a, b = 0.25, 0.12
    gain = np.array([1.1, 0.95, 1.05], dtype=np.float32)
    expected = np.clip(base * np.exp(a * r2 + b * r2**2)[:, :, np.newaxis] * gain, 0.0, 1.0)

    actual = base.copy()
    ptr_before = actual.__array_interface__["data"][0]
    apply_photometric_vignette(actual, a, b, gain, strip_rows=32)
    ptr_after = actual.__array_interface__["data"][0]

    assert ptr_before == ptr_after
    np.testing.assert_allclose(actual, expected, atol=1e-5)
