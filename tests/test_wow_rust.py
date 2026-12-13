import numpy as np
from core import eclipse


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


def test_wow_enhances_radial_filament_contrast():
    """Verifica que WOW realce filamentos finos coronales sobre una caída radial suave."""
    h, w = 160, 160
    cx, cy, r = 80.0, 80.0, 24.0
    yy, xx = np.indices((h, w), dtype=np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    theta = np.arctan2(yy - cy, xx - cx)
    base = np.where(dist >= r, 0.35 * (r / np.maximum(dist, 1.0)) ** 2, 0.0)
    # Filamento estrecho positivo en theta ~ 0
    filament = (dist >= r + 4.0) & (np.abs(theta) < 0.06)
    base[filament] += 0.04
    img = np.stack([base] * 3, axis=-1).astype(np.float32)

    out = eclipse.apply_wow_edge_aware(img, cx, cy, radius_min=r, n_scales=4, blend_ratio=0.8)
    ring_bg = (dist >= 40.0) & (dist <= 65.0) & (np.abs(theta) > 0.3)
    ring_fil = (dist >= 40.0) & (dist <= 65.0) & (np.abs(theta) < 0.04)
    orig_contrast = float(img[ring_fil, 0].mean() - img[ring_bg, 0].mean())
    wow_contrast = float(out[ring_fil, 0].mean() - out[ring_bg, 0].mean())
    assert wow_contrast > orig_contrast * 1.15
