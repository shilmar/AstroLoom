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


def test_fuse_hdr_solar_3d_parity():
    """Verify 3D HDR solar fusion parity between Rust acceleration and Python reference."""
    h, w = 60, 60
    imgs = [np.random.RandomState(i).uniform(0.0, 1.0, (h, w, 3)).astype(np.float32) for i in range(4)]
    exps = [0.005, 0.05, 0.25, 1.0]
    lunar_mask = (30.0, 30.0, 12.0)

    res_rust = fuse_hdr_bracketing(
        imgs, exps, mode="solar", lunar_mask_params=lunar_mask,
        subtract_sky=True, gradual_handover=True, auto_wb_corona=True, asinh_stretch=10.0,
    )
    with patch("core.eclipse.HAS_RUST", False):
        res_py = fuse_hdr_bracketing(
            imgs, exps, mode="solar", lunar_mask_params=lunar_mask,
            subtract_sky=True, gradual_handover=True, auto_wb_corona=True, asinh_stretch=10.0,
        )

    max_diff = np.max(np.abs(res_rust - res_py))
    assert max_diff < 1e-4, f"3D Parity difference too large: {max_diff:.6e}"
    assert res_rust.shape == (h, w, 3)
    assert 0.0 <= res_rust.min() <= res_rust.max() <= 1.0


def test_fuse_hdr_solar_2d_parity():
    """Verify 2D Monochrome HDR solar fusion parity."""
    h, w = 60, 60
    imgs = [np.random.RandomState(i).uniform(0.0, 1.0, (h, w)).astype(np.float32) for i in range(3)]
    exps = [0.01, 0.1, 1.0]
    lunar_mask = (30.0, 30.0, 12.0)

    res_rust = fuse_hdr_bracketing(
        imgs, exps, mode="solar", lunar_mask_params=lunar_mask,
        subtract_sky=True, gradual_handover=True, auto_wb_corona=False, asinh_stretch=0.0,
    )
    with patch("core.eclipse.HAS_RUST", False):
        res_py = fuse_hdr_bracketing(
            imgs, exps, mode="solar", lunar_mask_params=lunar_mask,
            subtract_sky=True, gradual_handover=True, auto_wb_corona=False, asinh_stretch=0.0,
        )

    max_diff = np.max(np.abs(res_rust - res_py))
    assert max_diff < 1e-4, f"2D Parity difference too large: {max_diff:.6e}"
    assert res_rust.shape == (h, w)
    assert 0.0 <= res_rust.min() <= res_rust.max() <= 1.0


def test_fuse_hdr_solar_fallback_unweighted():
    """Verify fallback handling when pixels are completely saturated across all frames."""
    h, w = 20, 20
    imgs = [np.ones((h, w, 3), dtype=np.float32) for _ in range(3)]
    exps = [0.01, 0.1, 1.0]

    res = fuse_hdr_bracketing(imgs, exps, mode="solar", subtract_sky=False)
    assert not np.any(np.isnan(res))
    assert not np.any(np.isinf(res))


def test_fuse_hdr_unclipped_preserves_prominence_and_parity():
    """Verify clip_highlights=False preserves >1.0 prominence peaks with Rust/Python parity."""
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

    res_rust = fuse_hdr_bracketing(
        imgs, exps, mode="solar", lunar_mask_params=(40.0, 40.0, 15.0),
        subtract_sky=False, auto_wb_corona=True, clip_highlights=False,
    )
    with patch("core.eclipse.HAS_RUST", False):
        res_py = fuse_hdr_bracketing(
            imgs, exps, mode="solar", lunar_mask_params=(40.0, 40.0, 15.0),
            subtract_sky=False, auto_wb_corona=True, clip_highlights=False,
        )

    assert np.allclose(res_rust, res_py, rtol=1e-4, atol=1e-4)
    assert res_rust.max() > 1.2, "Prominence peak should remain > 1.0 before stretching"

    stretched = apply_asinh_stretch(
        res_rust, stretch_factor=80.0, shoulder_threshold=0.78, white_point=3.5, color_preserve=0.90
    )
    with patch("core.eclipse.HAS_RUST", False):
        stretched_py = apply_asinh_stretch(
            res_rust, stretch_factor=80.0, shoulder_threshold=0.78, white_point=3.5, color_preserve=0.90
        )
    assert np.allclose(stretched, stretched_py, rtol=1e-4, atol=1e-4)
    assert 0.0 <= stretched.min() <= stretched.max() < 1.0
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


def test_optimize_center_solar_parity():
    """Verify Rust center optimization matches Python reference to < 1e-4 px in solar mode."""
    img = _create_synthetic_solar()
    init_cx, init_cy = 147.0, 153.0
    radius = 50.0

    res_rs = astroloom_rs.optimize_center_circular_flux_rs(img, init_cx, init_cy, radius, "solar", 15.0)
    res_py = optimize_center_circular_flux(img, init_cx, init_cy, radius, mode="solar", max_search_dist=15.0)

    diff = np.hypot(res_rs[0] - res_py[0], res_rs[1] - res_py[1])
    assert diff < 1e-4, f"Parity diff too large: {diff:.6e} px"
    err = np.hypot(res_rs[0] - 150.35, res_rs[1] - 149.72)
    assert err < 1.5, f"Optimized center too far from true center: err={err:.2f}"


def test_optimize_center_lunar_parity():
    """Verify Rust center optimization matches Python reference to < 1e-4 px in lunar mode."""
    img = _create_synthetic_lunar()
    init_cx, init_cy = 148.0, 152.0
    radius = 50.0

    res_rs = astroloom_rs.optimize_center_circular_flux_rs(img, init_cx, init_cy, radius, "lunar", 15.0)
    res_py = optimize_center_circular_flux(img, init_cx, init_cy, radius, mode="lunar", max_search_dist=15.0)

    diff = np.hypot(res_rs[0] - res_py[0], res_rs[1] - res_py[1])
    assert diff < 1e-4, f"Lunar parity diff too large: {diff:.6e} px"
    err = np.hypot(res_rs[0] - 150.35, res_rs[1] - 149.72)
    assert err < 1.0, f"Lunar center too far from true center: err={err:.2f}"


def test_optimize_center_boundary_safety():
    """Verify that optimization near image boundary does not panic or diverge out of bounds."""
    img = _create_synthetic_solar(h=100, w=100, cx=20.0, cy=20.0, r=15.0)
    res = astroloom_rs.optimize_center_circular_flux_rs(img, 10.0, 10.0, 15.0, "solar", 10.0)
    assert 0.0 <= res[0] < 100.0
    assert 0.0 <= res[1] < 100.0


def test_asinh_stretch_3d_and_2d():
    """Verifica propiedades matemáticas de apply_asinh_stretch en Rust (3D, 2D y lineal)."""
    np.random.seed(99)
    img_3d = np.random.uniform(0.0, 1.2, (200, 200, 3)).astype(np.float32)
    out_rs_3d = eclipse.apply_asinh_stretch(img_3d, stretch_factor=45.0, black_point=0.01, shoulder_threshold=0.65)
    assert out_rs_3d.shape == img_3d.shape and np.isfinite(out_rs_3d).all()
    assert 0.0 <= float(out_rs_3d.min()) <= float(out_rs_3d.max()) <= 1.0

    img_2d = np.random.uniform(0.0, 1.2, (200, 200)).astype(np.float32)
    out_rs_2d = eclipse.apply_asinh_stretch(img_2d, stretch_factor=25.0, black_point=0.02)
    assert out_rs_2d.shape == img_2d.shape and np.isfinite(out_rs_2d).all()
    assert 0.0 <= float(out_rs_2d.min()) <= float(out_rs_2d.max()) <= 1.0

    out_rs_lin = eclipse.apply_asinh_stretch(img_3d, stretch_factor=0.5, black_point=0.05)
    assert out_rs_lin.shape == img_3d.shape and np.isfinite(out_rs_lin).all()


def test_balance_coronal_white_balance():
    """Verifica balance_coronal_white_balance en Rust (RGB, 2D y anillo insuficiente)."""
    np.random.seed(77)
    h, w = 300, 300
    cx, cy, r = 150.0, 150.0, 60.0
    img = np.random.uniform(0.05, 0.95, (h, w, 3)).astype(np.float32)
    img[..., 0] *= 1.3
    img[..., 2] *= 0.8
    img = np.clip(img, 0.0, 1.0)

    bal_rs, gains_rs = eclipse.balance_coronal_white_balance(img, cx, cy, r, ring_range=(1.2, 1.8))
    assert bal_rs.shape == img.shape and np.isfinite(bal_rs).all()
    assert gains_rs[0] < gains_rs[2], "Debe reducir rojo y subir azul ante tinte cálido"

    img_2d = img[..., 0].copy()
    bal_2d_rs, gains_2d_rs = eclipse.balance_coronal_white_balance(img_2d, cx, cy, r)
    assert gains_2d_rs == (1.0, 1.0, 1.0)
    assert np.array_equal(bal_2d_rs, img_2d)

    bal_tiny_rs, gains_tiny_rs = eclipse.balance_coronal_white_balance(img, cx, cy, 0.5)
    assert gains_tiny_rs == (1.0, 1.0, 1.0)


def test_asinh_speed_on_4mp_image():
    """Verifica rendimiento de Asinh Stretch en Rust en imagen de 4 MP (2000x2000 RGB)."""
    img_4mp = np.random.uniform(0.0, 1.0, (2000, 2000, 3)).astype(np.float32)
    t0 = time.perf_counter()
    out = eclipse.apply_asinh_stretch(img_4mp, stretch_factor=30.0)
    t_rs = time.perf_counter() - t0
    assert out.shape == img_4mp.shape and np.isfinite(out).all()
    assert t_rs < 2.0, f"Asinh 4MP demasiado lento: {t_rs:.2f}s"
