"""Tests de fusión HDR solar, detección/optimización de centro lunar y estiramiento coronal."""
import time
from unittest.mock import patch

import astroloom_rs
import cv2
import numpy as np
import pytest

import core.eclipse as eclipse
from core.eclipse import (
    apply_asinh_stretch,
    detect_eclipse_disk,
    fuse_hdr_bracketing,
    optimize_center_circular_flux,
)


def _create_synthetic_solar(h=300, w=300, cx=150.35, cy=149.72, r=50.0):
    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)
    img = np.zeros((h, w), dtype=np.float32)
    outside = dist > r
    img[outside] = np.clip(1.0 / ((dist[outside] - (r - 1.0)) ** 0.5), 0.0, 1.0)
    return cv2.GaussianBlur(img, (5, 5), 1.0)


def _create_synthetic_lunar(h=300, w=300, cx=150.35, cy=149.72, r=50.0):
    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)
    img = np.zeros((h, w), dtype=np.float32)
    img[dist <= r] = 1.0
    return cv2.GaussianBlur(img, (9, 9), 2.0)


def test_fuse_hdr_solar_3d_and_2d():
    """Verifica fusión HDR solar en 3D RGB y 2D monocromo (rangos, forma y determinismo)."""
    h, w = 60, 60
    imgs_3d = [np.random.RandomState(i).uniform(0.0, 1.0, (h, w, 3)).astype(np.float32) for i in range(4)]
    exps_3d = [0.005, 0.05, 0.25, 1.0]
    lunar_mask = (30.0, 30.0, 12.0)

    res_3d = fuse_hdr_bracketing(
        imgs_3d, exps_3d, mode="solar", lunar_mask_params=lunar_mask,
        subtract_sky=True, gradual_handover=True, auto_wb_corona=True, asinh_stretch=10.0,
    )
    assert res_3d.shape == (h, w, 3) and np.isfinite(res_3d).all()
    assert 0.0 <= float(res_3d.min()) <= float(res_3d.max()) <= 1.0

    imgs_2d = [np.random.RandomState(i).uniform(0.0, 1.0, (h, w)).astype(np.float32) for i in range(3)]
    exps_2d = [0.01, 0.1, 1.0]
    res_2d = fuse_hdr_bracketing(
        imgs_2d, exps_2d, mode="solar", lunar_mask_params=lunar_mask,
        subtract_sky=True, gradual_handover=True, auto_wb_corona=False, asinh_stretch=0.0,
    )
    assert res_2d.shape == (h, w) and np.isfinite(res_2d).all()
    assert 0.0 <= float(res_2d.min()) <= float(res_2d.max()) <= 1.0


def test_fuse_hdr_solar_fallback_unweighted():
    """Verifica que píxeles saturados a 1.0 en todas las tomas conservan pico brillante sin NaN/agujero negro."""
    h, w = 24, 24
    imgs = []
    for _ in range(3):
        im = np.full((h, w, 3), 0.1, dtype=np.float32)
        im[8:16, 8:16, :] = 1.0
        imgs.append(im)
    exps = [0.01, 0.1, 1.0]

    res = fuse_hdr_bracketing(imgs, exps, mode="solar", subtract_sky=False)
    assert np.isfinite(res).all()
    assert float(res[12, 12, 0]) > 0.9
    assert float(res[12, 12, 0]) > float(res[2, 2, 0]) + 0.5


def test_fuse_hdr_unclipped_preserves_prominence_and_lupton_color():
    """Verify clip_highlights=False preserves >1.0 prominence peaks and Lupton asinh keeps R>G>B."""
    h, w = 80, 80
    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.hypot(x - 40.0, y - 40.0)
    corona = np.where(dist >= 15.0, 0.3 / np.maximum(dist - 13.0, 1.0), 0.0).astype(np.float32)
    prom = ((x - 56.0) ** 2 + (y - 40.0) ** 2) <= 4.0

    imgs = []
    exps = [0.002, 0.05, 0.5]
    for t in exps:
        rgb = np.stack([corona, corona, corona], axis=-1) * (t / 0.05)
        rgb[prom, 0] += 8.0 * (t / 0.05)
        rgb[prom, 1] += 2.0 * (t / 0.05)
        rgb[prom, 2] += 1.5 * (t / 0.05)
        rgb[40, 56, 0] += 25.0 * (t / 0.05)
        rgb[40, 56, 1] += 5.0 * (t / 0.05)
        rgb[40, 56, 2] += 3.0 * (t / 0.05)
        imgs.append(np.clip(rgb, 0.0, 1.0).astype(np.float32))

    res_hdr = fuse_hdr_bracketing(
        imgs, exps, mode="solar", lunar_mask_params=(40.0, 40.0, 15.0),
        subtract_sky=False, auto_wb_corona=True, clip_highlights=False,
    )
    assert res_hdr.max() > 1.2, "Prominence peak should remain > 1.0 before stretching"

    stretched = apply_asinh_stretch(
        res_hdr, stretch_factor=80.0, shoulder_threshold=0.78, white_point=3.5, color_preserve=0.90
    )
    assert 0.0 <= float(stretched.min()) <= float(stretched.max()) < 1.0
    prom_center = stretched[40, 56]
    assert prom_center[0] > prom_center[1] * 1.4 and prom_center[1] > prom_center[2]


def test_detect_eclipse_disk_dark_frame():
    """Verify adaptive pre-stretch detects lunar limb on very dark (~1/3200s) solar frames."""
    h, w = 240, 240
    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.hypot(x - 125.0, y - 115.0)
    corona = np.where(dist >= 42.0, 0.004 * np.exp(-(dist - 42.0) / 18.0), 0.0002).astype(np.float32)
    img = np.stack([corona, corona, corona], axis=-1)

    cx, cy, r = detect_eclipse_disk(img, mode="solar", expected_radius=42.0, expected_center=(123.0, 117.0))
    assert abs(cx - 125.0) < 2.0
    assert abs(cy - 115.0) < 2.0
    assert abs(r - 42.0) < 2.0


def test_optimize_center_solar_accuracy():
    """Verify center optimization converges to synthetic solar center within < 1.5 px."""
    img = _create_synthetic_solar()
    res = optimize_center_circular_flux(img, 147.0, 153.0, 50.0, mode="solar", max_search_dist=15.0)
    err = np.hypot(res[0] - 150.35, res[1] - 149.72)
    assert err < 1.5, f"Optimized center too far from true center: err={err:.2f}"


def test_optimize_center_lunar_accuracy():
    """Verify center optimization converges to synthetic lunar center within < 1.0 px."""
    img = _create_synthetic_lunar()
    res = optimize_center_circular_flux(img, 148.0, 152.0, 50.0, mode="lunar", max_search_dist=15.0)
    err = np.hypot(res[0] - 150.35, res[1] - 149.72)
    assert err < 1.0, f"Lunar center too far from true center: err={err:.2f}"


def test_optimize_center_boundary_safety():
    """Verify that optimization near image boundary does not panic or diverge out of bounds."""
    img = _create_synthetic_solar(h=100, w=100, cx=20.0, cy=20.0, r=15.0)
    res = astroloom_rs.optimize_center_circular_flux_rs(img, 10.0, 10.0, 15.0, "solar", 10.0)
    assert 0.0 <= res[0] < 100.0
    assert 0.0 <= res[1] < 100.0


def test_asinh_stretch_3d_and_2d():
    """Verifica monotonicidad, punto negro y hombro de apply_asinh_stretch (3D, 2D y lineal)."""
    ramp = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    ramp_3d = np.broadcast_to(ramp[None, :, None], (8, 64, 3)).copy()
    out_3d = eclipse.apply_asinh_stretch(ramp_3d, stretch_factor=45.0, black_point=0.05, shoulder_threshold=0.65)
    assert out_3d.shape == ramp_3d.shape and np.isfinite(out_3d).all()
    assert 0.0 <= float(out_3d.min()) <= float(out_3d.max()) <= 1.0
    # Píxeles bajo black_point quedan en 0 y la curva es monótona creciente
    assert np.all(out_3d[0, :3, 0] == 0.0)
    assert np.all(np.diff(out_3d[0, :, 0]) >= -1e-6)

    out_2d = eclipse.apply_asinh_stretch(ramp_3d[..., 0], stretch_factor=25.0, black_point=0.02)
    assert out_2d.shape == (8, 64) and np.isfinite(out_2d).all()

    out_lin = eclipse.apply_asinh_stretch(ramp_3d, stretch_factor=0.5, black_point=0.05)
    assert np.allclose(out_lin[0, 32, 0], max(0.0, float(ramp[32]) - 0.05), atol=1e-4)


def test_balance_coronal_white_balance():
    """Verifica balance_coronal_white_balance: neutraliza anillo, 2D no-op y radio insuficiente."""
    np.random.seed(77)
    h, w = 200, 200
    cx, cy, r = 100.0, 100.0, 40.0
    base = np.full((h, w, 3), 0.40, dtype=np.float32)
    base[..., 0] *= 1.3
    base[..., 2] *= 0.8

    bal_rs, gains_rs = eclipse.balance_coronal_white_balance(base, cx, cy, r, ring_range=(1.2, 1.8))
    assert bal_rs.shape == base.shape and np.isfinite(bal_rs).all()
    assert gains_rs[0] < gains_rs[2], "Debe reducir rojo y subir azul ante tinte cálido"

    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.hypot(x - cx, y - cy)
    ring = (dist >= 1.25 * r) & (dist <= 1.75 * r)
    assert np.allclose(bal_rs[ring, 0].mean(), bal_rs[ring, 1].mean(), atol=0.02)
    assert np.allclose(bal_rs[ring, 2].mean(), bal_rs[ring, 1].mean(), atol=0.02)

    img_2d = base[..., 0].copy()
    bal_2d_rs, gains_2d_rs = eclipse.balance_coronal_white_balance(img_2d, cx, cy, r)
    assert gains_2d_rs == (1.0, 1.0, 1.0)
    assert np.array_equal(bal_2d_rs, img_2d)

    _, gains_tiny_rs = eclipse.balance_coronal_white_balance(base, cx, cy, 0.5)
    assert gains_tiny_rs == (1.0, 1.0, 1.0)
