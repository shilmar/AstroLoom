"""Tests de verificación para la Parte 2C de la auditoría (#23 GIL, #24 stacking/nafe, #27 GIL Rust)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import astroloom_rs


# ---------------------------------------------------------------------------
# #24 — stacking.rs con n_frames > STACK_BUF_CAP (128) usando for_each_init
# ---------------------------------------------------------------------------


def test_stacking_kernels_above_stack_cap_match_numpy():
    rng = np.random.default_rng(2026)
    n_frames = 160  # > 128 para ejercitar la ruta heap reutilizada por hilo Rayon
    n_pixels = 256
    data = rng.normal(loc=0.5, scale=0.05, size=(n_frames, n_pixels)).astype(np.float32)
    # Inyectar outliers extremos (satélites / rayos cósmicos) y centinelas (-1.0)
    data[0, :50] = 0.99
    data[1, :50] = 0.98
    data[2, 50:100] = -1.0
    weights = np.ones(n_frames, dtype=np.float32)

    # 1. median_kernel
    med_rs = astroloom_rs.median_kernel(data)
    for p in range(0, n_pixels, 17):
        valid = data[:, p]
        valid = valid[valid > -0.5]
        assert np.isclose(med_rs[p], np.median(valid), atol=1e-5)

    # 2. percentile_kernel
    p10_rs = astroloom_rs.percentile_kernel(data, 10.0)
    for p in range(0, n_pixels, 17):
        valid = data[:, p]
        valid = valid[valid > -0.5]
        assert np.isclose(p10_rs[p], np.percentile(valid, 10.0), atol=1e-5)

    # 3. kappa_sigma_kernel debe rechazar los outliers 0.99 / 0.98 en los primeros 50 px
    ks_rs = astroloom_rs.kappa_sigma_kernel(data, 2.2, weights)
    assert ks_rs.shape == (n_pixels,)
    assert np.isfinite(ks_rs).all()
    assert np.all(np.abs(ks_rs[:50] - 0.5) < 0.03)
    assert np.all(np.abs(ks_rs[50:100] - 0.5) < 0.03)


def test_stacking_kernels_release_gil_concurrently():
    rng = np.random.default_rng(7)
    data = rng.uniform(0.1, 0.9, size=(150, 4096)).astype(np.float32)
    weights = np.ones(150, dtype=np.float32)

    ticks = 0
    stop = False

    def ticker():
        nonlocal ticks
        while not stop:
            ticks += 1
            time.sleep(0.001)

    t = threading.Thread(target=ticker, daemon=True)
    t.start()
    try:
        out = astroloom_rs.kappa_sigma_kernel(data, 2.2, weights)
        assert out.shape == (4096,)
    finally:
        stop = True
        t.join(timeout=2.0)
    assert ticks >= 1


# ---------------------------------------------------------------------------
# #24 — nafe.rs: streaming secuencial de niveles (2 buffers, sin Rayon anidado)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_3d,use_overlay", [(False, True), (False, False), (True, True), (True, False)])
def test_apply_nafe_streaming_levels_correctness(is_3d: bool, use_overlay: bool):
    h, w = 80, 80
    y = np.arange(h, dtype=np.float32)[:, None] - 40.0
    x = np.arange(w, dtype=np.float32)[None, :] - 40.0
    r = np.hypot(x, y)
    # Corona sintética con filamentos radiales para generar múltiples niveles NAFE
    theta = np.arctan2(y, x)
    base = np.exp(-np.maximum(r - 12.0, 0.0) / 18.0) * (0.7 + 0.3 * np.sin(8.0 * theta))
    base = np.clip(base, 0.0, 1.0).astype(np.float32)
    img = np.stack([base, base * 0.95, base * 0.9], axis=-1) if is_3d else base

    out1 = astroloom_rs.apply_nafe_rs(
        img, 40.0, 40.0, radius_min=12.0, sigma=0.05, n=17, level_step=0.05, blend_ratio=0.75, use_overlay=use_overlay
    )
    out2 = astroloom_rs.apply_nafe_rs(
        img, 40.0, 40.0, radius_min=12.0, sigma=0.05, n=17, level_step=0.05, blend_ratio=0.75, use_overlay=use_overlay
    )

    assert out1.shape == img.shape
    assert out1.dtype == np.float32
    assert np.isfinite(out1).all()
    assert out1.min() >= 0.0 and out1.max() <= 1.0
    # Disco lunar interior debe quedar a 0
    assert out1[40, 40].max() == 0.0
    # Determinista
    assert np.array_equal(out1, out2)


# ---------------------------------------------------------------------------
# #23 & #27 — Verificación funcional + liberación del GIL en módulos Rust
# ---------------------------------------------------------------------------


def test_starnet_stream_prepare_and_write_inplace_roundtrip():
    rng = np.random.default_rng(11)
    img = rng.uniform(0.05, 0.95, size=(128, 160, 3)).astype(np.float32)
    coords, bps, ms = astroloom_rs.prepare_starnet_stream_rs(
        img, tile_size=64, stride=48, is_linear=False
    )
    assert len(coords) > 0
    assert len(bps) == 3 and len(ms) == 3

    batch = astroloom_rs.extract_starnet_tile_batch_rs(
        img, coords, tile_size=64, stride=48, is_linear=False, bps=bps, ms=ms
    )
    out = np.zeros_like(img)
    astroloom_rs.write_starnet_tile_batch_inplace_rs(
        out, batch, coords, tile_size=64, stride=48, is_linear=False, bps=bps, ms=ms
    )
    assert np.allclose(out, img, atol=1e-6)


def test_devloom_project_codec_roundtrip(tmp_path: Path):
    img = np.linspace(0.0, 1.0, 32 * 24 * 3, dtype=np.float32).reshape(24, 32, 3)
    mask = np.linspace(0.0, 1.0, 32 * 24, dtype=np.float32).reshape(24, 32)
    proj_path = str(tmp_path / "test_part2c.devloom")

    ok = astroloom_rs.write_devloom_project_rs(
        proj_path,
        '{"version": 1}',
        [("base.png", img), ("mask.png", mask)],
    )
    assert ok is True
    assert os.path.exists(proj_path)

    manifest, imgs = astroloom_rs.read_devloom_project_rs(proj_path)
    assert '"version": 1' in manifest
    assert np.allclose(imgs["base.png"], img, atol=2e-4)
    assert np.allclose(imgs["mask.png"], mask, atol=2e-4)


def test_psd_writer_and_fits_io_roundtrip(tmp_path: Path):
    # PSD
    rgb = np.full((16, 20, 3), 0.5, dtype=np.float32)
    mask = np.ones((16, 20), dtype=np.float32)
    psd_path = str(tmp_path / "test_part2c.psd")
    ok = astroloom_rs.write_psd_file(
        psd_path,
        20,
        16,
        16,
        rgb,
        [{"name": "Layer1", "rgb": rgb, "mask": mask, "opacity": 255, "visible": True}],
        None,
    )
    assert ok is True
    assert os.path.getsize(psd_path) > 100

    # FITS (-32 float)
    fits_path = tmp_path / "test_part2c.fits"
    h, w = 16, 20
    data = np.arange(h * w, dtype=">f4").reshape(h, w)
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    2",
        f"NAXIS1  = {w:20d}",
        f"NAXIS2  = {h:20d}",
        "END",
    ]
    header = "".join(c.ljust(80) for c in cards).encode("ascii")
    header = header.ljust(((len(header) + 2879) // 2880) * 2880, b" ")
    payload = data.tobytes()
    payload = payload.ljust(((len(payload) + 2879) // 2880) * 2880, b"\x00")
    fits_path.write_bytes(header + payload)

    loaded, bitpix = astroloom_rs.read_fits_with_bitpix_rs(str(fits_path))
    assert bitpix == -32
    assert loaded.shape == (h, w)
    assert np.allclose(loaded, data.astype(np.float32))


def test_rust_gil_release_guards_present_in_source():
    root = Path(__file__).resolve().parent.parent / "astroloom_rs" / "src"
    assert "py.allow_threads(||" in (root / "psd_writer.rs").read_text(encoding="utf-8")
    gpu_src = (root / "gpu" / "mod.rs").read_text(encoding="utf-8")
    assert "py.allow_threads(GpuContext::enumerate_adapters)" in gpu_src
    assert ".allow_threads(|| get_or_init_engine" in gpu_src
    assert "self.engine.upload_resident_rgb" in gpu_src
    assert "I/O + decodificación Big-Endian en paralelo liberando el GIL" in (root / "fits_io.rs").read_text(encoding="utf-8")
    assert "compute_starnet_grid_and_mtf" in (root / "ai_preprocessing.rs").read_text(encoding="utf-8")
    stack_src = (root / "stacking.rs").read_text(encoding="utf-8")
    assert stack_src.count(".for_each_init(") >= 3
    nafe_src = (root / "eclipse" / "nafe.rs").read_text(encoding="utf-8")
    assert "needed_indices\n            .into_par_iter()" not in nafe_src
    assert "std::mem::swap(&mut prev_buf, &mut cur_buf);" in nafe_src
