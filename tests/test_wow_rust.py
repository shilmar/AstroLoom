import numpy as np
import pytest
from core import eclipse
import astroloom_rs


def test_wow_rust_available():
    """Verifica que la función nativa apply_wow_edge_aware_rs está expuesta en astroloom_rs."""
    assert hasattr(astroloom_rs, "apply_wow_edge_aware_rs")


def test_wow_rust_determinism_and_bounds():
    """Verifica determinismo y rango [0, 1] de apply_wow_edge_aware en Rust."""
    rng = np.random.RandomState(42)
    img = rng.rand(180, 180, 3).astype(np.float32)
    cx, cy, r = 90.0, 90.0, 35.0

    assert eclipse.HAS_RUST is True
    res_1 = eclipse.apply_wow_edge_aware(img, cx, cy, radius_min=r, n_scales=5)
    res_2 = eclipse.apply_wow_edge_aware(img, cx, cy, radius_min=r, n_scales=5)

    assert res_1.shape == img.shape and np.isfinite(res_1).all()
    assert 0.0 <= float(res_1.min()) <= float(res_1.max()) <= 1.0
    assert np.allclose(res_1, res_2, atol=1e-6)


def test_wow_rust_2d_and_3d():
    """Verifica el soporte para matrices mono-canal 2D y RGB 3D."""
    rng = np.random.RandomState(123)
    cx, cy, r = 60.0, 60.0, 20.0

    # Test 2D
    img_2d = rng.rand(120, 120).astype(np.float32)
    res_2d = eclipse.apply_wow_edge_aware(img_2d, cx, cy, radius_min=r, n_scales=4)
    assert res_2d.shape == (120, 120)
    assert res_2d.dtype == np.float32
    assert 0.0 <= res_2d.min() <= res_2d.max() <= 1.0

    # Test 3D
    img_3d = rng.rand(120, 120, 3).astype(np.float32)
    res_3d = eclipse.apply_wow_edge_aware(img_3d, cx, cy, radius_min=r, n_scales=4)
    assert res_3d.shape == (120, 120, 3)
    assert res_3d.dtype == np.float32
    assert 0.0 <= res_3d.min() <= res_3d.max() <= 1.0


def test_wow_rust_lunar_mask():
    """Verifica que el disco lunar interior se enmascara limpiamente a 0.0."""
    h, w = 150, 150
    img = np.ones((h, w, 3), dtype=np.float32) * 0.8
    cx, cy, r = 75.0, 75.0, 30.0

    res = eclipse.apply_wow_edge_aware(img, cx, cy, radius_min=r, n_scales=4)

    # El centro exacto debe ser exactamente 0.0
    assert res[int(cy), int(cx), 0] == 0.0
    assert res[int(cy), int(cx), 1] == 0.0
    assert res[int(cy), int(cx), 2] == 0.0

    # Comprobar puntos dentro de radius_min - 2.5
    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)
    inner_moon = dist < (r - 2.5)
    assert np.all(res[inner_moon] == 0.0)
