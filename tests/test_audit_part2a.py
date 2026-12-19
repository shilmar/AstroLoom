"""Tests de verificación para la Parte 2A de la auditoría (#16, #20, #21, #26)."""

from __future__ import annotations

import os
import threading
from unittest import mock

import cv2
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# #16 — Presupuesto de bytes LRU en _GRID_CACHE y clear_lens_grid_cache()
# ---------------------------------------------------------------------------


def test_lens_grid_cache_respects_byte_budget_and_clear():
    from core import lens_profiles

    lens_profiles.clear_lens_grid_cache()
    cfg_tca_vig = {
        "k1": -0.05,
        "tca_red": (1.0, 0.0, 0.0, 0.0),
        "tca_blue": (1.0, 0.0, 0.0, 0.0),
        "vignette_coeffs": (0.1, 0.0, 0.0),
        "apply_vignette": True,
    }
    # 45 MP con TCA+vig = 45_000_000 * 28B ~= 1.26 GB cada rejilla (> 50% de 1.5 GB)
    with mock.patch("astroloom_rs.LensRemapGrid", side_effect=lambda *a, **kw: object()):
        g1 = lens_profiles.get_or_build_lens_grid(8192, 5464, cfg_tca_vig)
        assert len(lens_profiles._GRID_CACHE) == 1
        g2 = lens_profiles.get_or_build_lens_grid(8190, 5464, cfg_tca_vig)
        # Al insertar la segunda (~2.5 GB combinados > 1.5 GB), debe expulsar la primera
        assert g1 is not g2
        assert len(lens_profiles._GRID_CACHE) == 1
        total_b = sum(lens_profiles._grid_key_bytes(k) for k in lens_profiles._GRID_CACHE)
        assert total_b <= lens_profiles._MAX_GRID_CACHE_BYTES

        cleared = lens_profiles.clear_lens_grid_cache()
        assert cleared == 1
        assert len(lens_profiles._GRID_CACHE) == 0


# ---------------------------------------------------------------------------
# #21 — apply_dust_healing: una sola copia + luma única + paridad
# ---------------------------------------------------------------------------


def test_apply_dust_healing_single_full_luma_and_parity():
    from core import dust

    rng = np.random.default_rng(42)
    img = (0.35 + 0.03 * rng.standard_normal((128, 128, 3))).clip(0.0, 1.0).astype(np.float32)
    # 3 motas oscuras bien separadas
    spots = [
        {"x": 0.25, "y": 0.25, "radius": 0.04},
        {"x": 0.70, "y": 0.30, "radius": 0.04},
        {"x": 0.50, "y": 0.75, "radius": 0.04},
    ]
    for s in spots:
        cx, cy, r = int(s["x"] * 128), int(s["y"] * 128), max(2, int(s["radius"] * 128))
        cv2.circle(img, (cx, cy), r, (0.05, 0.05, 0.05), -1)

    orig_copy = img.copy()

    # Contar llamadas full-res a _to_luma
    full_luma_calls = 0
    real_to_luma = dust._to_luma

    def counting_to_luma(arr):
        nonlocal full_luma_calls
        if arr.shape[:2] == img.shape[:2]:
            full_luma_calls += 1
        return real_to_luma(arr)

    with mock.patch.object(dust, "_to_luma", side_effect=counting_to_luma):
        healed_batch = dust.apply_dust_healing(img, spots, mode="heal")

    # No muta el array de entrada y solo calcula luma full-res una vez
    assert np.array_equal(img, orig_copy)
    assert full_luma_calls == 1

    # Paridad con heal_single_spot secuencial
    ref = img.copy()
    for s in spots:
        ref = dust.heal_single_spot(ref, s, mode="heal")
    assert np.allclose(healed_batch, ref, atol=1e-5)


# ---------------------------------------------------------------------------
# #26 — Clarity una sola pasada + fondos polinómicos 1D + coronal_filters sin np.indices
# ---------------------------------------------------------------------------


def test_apply_texture_clarity_calls_guided_filter_once():
    import astroloom_rs
    from core.sharpening import apply_texture_clarity

    rng = np.random.default_rng(7)
    img = rng.uniform(0.1, 0.9, size=(64, 64, 3)).astype(np.float32)
    sky_mask = np.zeros((64, 64), dtype=np.float32)
    sky_mask[:32, :] = 1.0

    with mock.patch.object(
        astroloom_rs, "self_guided_filter_rs", wraps=astroloom_rs.self_guided_filter_rs
    ) as spy:
        out_sky = apply_texture_clarity(img, strength=0.4, radius=4.0, sky_mask=sky_mask, scope="sky")
        assert spy.call_count == 1
        assert out_sky.dtype == np.float32
        assert np.isfinite(out_sky).all()

        spy.reset_mock()
        out_gnd = apply_texture_clarity(img, strength=0.4, radius=4.0, sky_mask=sky_mask, scope="ground")
        assert spy.call_count == 1
        assert out_gnd.dtype == np.float32
        assert np.isfinite(out_gnd).all()


@pytest.mark.parametrize("degree", [1, 2])
def test_subtract_twilight_gradient_1d_broadcast_accuracy(degree: int):
    from core.eclipse.hdr import subtract_twilight_gradient

    h, w = 96, 128
    y = ((np.arange(h, dtype=np.float32) - h * 0.5) / (h * 0.5))[:, None]
    x = ((np.arange(w, dtype=np.float32) - w * 0.5) / (w * 0.5))[None, :]
    grad = 0.25 + 0.08 * x - 0.06 * y
    if degree == 2:
        grad = grad + 0.04 * (x ** 2) - 0.03 * (y ** 2) + 0.02 * x * y

    img = np.stack([grad, grad * 0.9, grad * 0.8], axis=-1).astype(np.float32)
    out = subtract_twilight_gradient(
        img, center_x=w * 0.5, center_y=h * 0.5, radius=10.0, degree=degree, robust=True
    )
    assert out.dtype == np.float32
    assert out.shape == img.shape
    # El gradiente polinómico debe quedar prácticamente plano en la zona de cielo
    for ch in range(3):
        assert float(np.std(out[..., ch])) < 1e-3


@pytest.mark.parametrize("degree", [1, 2])
def test_extract_background_polynomial_1d_broadcast_accuracy(degree: int):
    from core.stretch import extract_background_polynomial

    h, w = 96, 128
    y = ((np.arange(h, dtype=np.float32) / (h - 1.0)) * 2.0 - 1.0)[:, None]
    x = ((np.arange(w, dtype=np.float32) / (w - 1.0)) * 2.0 - 1.0)[None, :]
    grad = 0.30 + 0.07 * x - 0.05 * y
    if degree == 2:
        grad = grad + 0.03 * (x ** 2) + 0.02 * (y ** 2) - 0.02 * x * y

    img = np.stack([grad, grad + 0.02, grad + 0.04], axis=-1).astype(np.float32)
    out = extract_background_polynomial(img, degree=degree)
    assert out.dtype == np.float32
    assert out.shape == img.shape
    for ch in range(3):
        assert float(np.std(out[..., ch])) < 2e-3


def test_coronal_filters_no_np_indices_and_smoke():
    import inspect
    from core.eclipse import coronal_filters

    src = inspect.getsource(coronal_filters)
    assert "np.indices(" not in src

    h, w = 64, 64
    y = np.arange(h, dtype=np.float32)[:, None] - 32.0
    x = np.arange(w, dtype=np.float32)[None, :] - 32.0
    r = np.hypot(x, y)
    val = np.clip(np.exp(-np.maximum(r - 10.0, 0.0) / 14.0), 0.0, 1.0).astype(np.float32)
    img = np.stack([val, val * 0.95, val * 0.9], axis=-1)

    out_b = coronal_filters.apply_coronal_highpass(
        img, strength=0.3, radius=5, radius_min=10.0, center_x=32.0, center_y=32.0
    )
    assert out_b.shape == img.shape and np.isfinite(out_b).all()


# ---------------------------------------------------------------------------
# #20 — stacking.py: medianas precalculadas, stream_stack_auto y fstack_*.bin
# ---------------------------------------------------------------------------


def test_load_image_as_float32_skips_median_when_pedestals_provided(tmp_path):
    from core import stacking

    fake_raw_path = tmp_path / "dummy.cr2"
    fake_raw_path.write_bytes(b"fake")

    master_dark = np.full((16, 16), 512.0, dtype=np.float32)
    master_bias = np.full((16, 16), 500.0, dtype=np.float32)

    class FakeRaw:
        def __init__(self):
            self.raw_image = np.full((16, 16), 1000, dtype=np.uint16)
            self.black_level_per_channel = [500, 500, 500, 500]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def postprocess(self, **kwargs):
            return np.full((16, 16, 3), 32768, dtype=np.uint16)

    with (
        mock.patch("rawpy.imread", return_value=FakeRaw()),
        mock.patch("numpy.median", side_effect=AssertionError("np.median no debería llamarse")),
    ):
        out = stacking.load_image_as_float32(
            str(fake_raw_path),
            color_space="srgb",
            master_dark=master_dark,
            master_bias=master_bias,
            dark_pedestal=512.0,
            bias_pedestal=500.0,
        )
    assert out.shape == (16, 16, 3)
    assert out.dtype == np.float32


def test_stream_stack_auto_no_rayon_oversubscription_and_file_mode(tmp_path):
    import astroloom_rs
    from core.stacking import save_frame_float32, stream_stack_auto

    rng = np.random.default_rng(123)
    h, w, c = 40, 32, 3
    frames = [rng.uniform(0.2, 0.8, size=(h, w, c)).astype(np.float32) for _ in range(5)]
    paths = []
    for i, fr in enumerate(frames):
        p = str(tmp_path / f"frame_{i}.bin")
        save_frame_float32(p, fr)
        paths.append(p)

    # Verificar que kappa_sigma_kernel nunca se ejecuta concurrentemente desde 2 hilos
    active = 0
    max_concurrent = 0
    lock = threading.Lock()
    real_ks = astroloom_rs.kappa_sigma_kernel

    def tracked_ks(*args, **kwargs):
        nonlocal active, max_concurrent
        with lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
        try:
            return real_ks(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    with mock.patch.object(astroloom_rs, "kappa_sigma_kernel", side_effect=tracked_ks):
        out_ram = stream_stack_auto(frames, (h, w, c), chunk_rows=10, kappa=2.2)
        out_file = stream_stack_auto(paths, (h, w, c), chunk_rows=10, kappa=2.2)

    assert max_concurrent == 1
    assert np.allclose(out_ram, out_file, atol=1e-6)


def test_focus_stack_ground_frames_cleans_temp_bins_on_success_and_cancel(tmp_path):
    from core.stacking import focus_stack_ground_frames

    # Guardar 2 imágenes PNG válidas en disco para disparar el cacheo fstack_*.bin
    paths = []
    for i in range(2):
        arr = np.full((32, 32, 3), 80 + i * 40, dtype=np.uint8)
        arr[10:22, 10:22] = 200 if i == 0 else 50
        p = str(tmp_path / f"gnd_{i}.png")
        cv2.imwrite(p, arr)
        paths.append(p)

    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Caso 1: éxito normal -> no deben quedar fstack_*.bin
    res = focus_stack_ground_frames(
        paths, align_frames=False, pyramid_levels=3, temp_dir=str(work_dir)
    )
    assert res.shape == (32, 32, 3)
    assert not any(f.startswith("fstack_") for f in os.listdir(work_dir))

    # Caso 2: cancelación a mitad -> tampoco deben quedar fstack_*.bin
    calls = 0

    def cancel_after_first():
        nonlocal calls
        calls += 1
        return calls >= 1

    with pytest.raises(InterruptedError):
        focus_stack_ground_frames(
            paths,
            align_frames=False,
            pyramid_levels=3,
            temp_dir=str(work_dir),
            cancel_check=cancel_after_first,
        )
    assert not any(f.startswith("fstack_") for f in os.listdir(work_dir))
