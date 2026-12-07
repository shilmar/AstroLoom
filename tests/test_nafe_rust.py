import numpy as np
import pytest
from core import eclipse
import astroloom_rs


def test_nafe_rust_available():
    """Verifica que la función nativa apply_nafe_rs está expuesta en astroloom_rs."""
    assert hasattr(astroloom_rs, "apply_nafe_rs")


def test_nafe_rust_determinism_and_bounds():
    """Verifica determinismo y rango [0, 1] de la FFT 2D NAFE en Rust."""
    rng = np.random.RandomState(42)
    img = rng.rand(160, 160, 3).astype(np.float32)
    cx, cy, r = 80.0, 80.0, 30.0

    assert eclipse.HAS_RUST is True
    res_1 = eclipse.apply_nafe(img, cx, cy, radius_min=r, n=33, level_step=0.03)
    res_2 = eclipse.apply_nafe(img, cx, cy, radius_min=r, n=33, level_step=0.03)

    assert res_1.shape == img.shape and np.isfinite(res_1).all()
    assert 0.0 <= float(res_1.min()) <= float(res_1.max()) <= 1.0
    assert np.allclose(res_1, res_2, atol=1e-6)


def test_nafe_rust_2d_and_3d():
    """Verifica el soporte para matrices mono-canal 2D y RGB 3D."""
    rng = np.random.RandomState(99)
    cx, cy, r = 50.0, 50.0, 20.0

    # 2D
    img_2d = rng.rand(100, 100).astype(np.float32)
    res_2d = eclipse.apply_nafe(img_2d, cx, cy, radius_min=r, n=31, level_step=0.04)
    assert res_2d.shape == (100, 100)
    assert res_2d.dtype == np.float32
    assert 0.0 <= res_2d.min() <= res_2d.max() <= 1.0

    # 3D
    img_3d = rng.rand(100, 100, 3).astype(np.float32)
    res_3d = eclipse.apply_nafe(img_3d, cx, cy, radius_min=r, n=31, level_step=0.04)
    assert res_3d.shape == (100, 100, 3)
    assert res_3d.dtype == np.float32
    assert 0.0 <= res_3d.min() <= res_3d.max() <= 1.0


def test_nafe_rust_flat_input():
    """Verifica la propiedad de Druckmüller: una entrada plana produce 0.5 exacto."""
    h, w = 80, 80
    cx, cy, r = 40.0, 40.0, 15.0
    flat_img = np.full((h, w), 0.5, dtype=np.float32)

    # Con blend_ratio=1.0 y sin overlay para ver la salida pura ecualizada
    res = eclipse.apply_nafe(flat_img, cx, cy, radius_min=r, n=31, blend_ratio=1.0, use_overlay=False)

    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)
    valid = dist >= (r - 2.5)

    assert np.allclose(res[valid], 0.5, atol=1e-3)


def test_nafe_rust_lunar_mask():
    """Verifica que el disco lunar interior se enmascara limpiamente a 0.0."""
    h, w = 100, 100
    cx, cy, r = 50.0, 50.0, 25.0
    img = np.ones((h, w, 3), dtype=np.float32) * 0.7

    res = eclipse.apply_nafe(img, cx, cy, radius_min=r, n=31)

    # Puntos dentro del limbo lunar
    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)
    inner_moon = dist < (r - 2.5)
    assert np.all(res[inner_moon] == 0.0)
