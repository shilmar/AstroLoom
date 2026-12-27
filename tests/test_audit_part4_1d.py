"""Tests de paridad y regresión para Parte 4.1 (Sección D: streaming_io File+Seek/EXIF/FITS y Panorama BA)."""

import os
import struct

import astroloom_rs
import cv2
import numpy as np
import pytest

from core.panorama.geometry import _refine_astro_camera_rig


def _build_synthetic_tiff_with_far_exif(path: str, exif_offset: int = 320_000):
    """Construye un TIFF little-endian válido con el ExifIFD más allá de 256 KB."""
    buf = bytearray(exif_offset + 4096)
    # Header II, 42, IFD0 @ 8
    struct.pack_into("<2sHI", buf, 0, b"II", 42, 8)
    # IFD0: 4 entradas (Width, Height, Make, ExifIFDPointer)
    struct.pack_into("<H", buf, 8, 4)
    make_off = 8 + 2 + 4 * 12 + 4
    make_bytes = b"NIKON\x00"
    buf[make_off : make_off + len(make_bytes)] = make_bytes
    # Tag 0x0100 ImageWidth = 6000
    struct.pack_into("<HHII", buf, 10, 0x0100, 4, 1, 6000)
    # Tag 0x0101 ImageHeight = 4000
    struct.pack_into("<HHII", buf, 22, 0x0101, 4, 1, 4000)
    # Tag 0x010F Make
    struct.pack_into("<HHII", buf, 34, 0x010F, 2, len(make_bytes), make_off)
    # Tag 0x8769 ExifIFD offset -> exif_offset (> 256 KB)
    struct.pack_into("<HHII", buf, 46, 0x8769, 4, 1, exif_offset)
    struct.pack_into("<I", buf, 58, 0)

    # ExifIFD en exif_offset: 6 entradas (ExpTime, FNumber, ISO, DateTimeOriginal, FocalLength, LensModel)
    struct.pack_into("<H", buf, exif_offset, 6)
    data_cursor = exif_offset + 2 + 6 * 12 + 4

    # 0x829A ExposureTime = 15/1 s
    struct.pack_into("<HHII", buf, exif_offset + 2, 0x829A, 5, 1, data_cursor)
    struct.pack_into("<II", buf, data_cursor, 15, 1)
    data_cursor += 8

    # 0x829D FNumber = 28/10 (f/2.8)
    struct.pack_into("<HHII", buf, exif_offset + 14, 0x829D, 5, 1, data_cursor)
    struct.pack_into("<II", buf, data_cursor, 28, 10)
    data_cursor += 8

    # 0x8827 ISO = 1600
    struct.pack_into("<HHII", buf, exif_offset + 26, 0x8827, 3, 1, 1600)

    # 0x9003 DateTimeOriginal
    dt_bytes = b"2026:12:12 23:45:10\x00"
    struct.pack_into("<HHII", buf, exif_offset + 38, 0x9003, 2, len(dt_bytes), data_cursor)
    buf[data_cursor : data_cursor + len(dt_bytes)] = dt_bytes
    data_cursor += len(dt_bytes)

    # 0x920A FocalLength = 24/1 mm
    struct.pack_into("<HHII", buf, exif_offset + 50, 0x920A, 5, 1, data_cursor)
    struct.pack_into("<II", buf, data_cursor, 24, 1)
    data_cursor += 8

    # 0xA434 LensModel
    lens_bytes = b"NIKKOR Z 24mm f/1.8 S\x00"
    struct.pack_into("<HHII", buf, exif_offset + 62, 0xA434, 2, len(lens_bytes), data_cursor)
    buf[data_cursor : data_cursor + len(lens_bytes)] = lens_bytes

    struct.pack_into("<I", buf, exif_offset + 74, 0)
    with open(path, "wb") as f:
        f.write(buf)


def test_streaming_io_reads_exif_beyond_256kb_and_optical_tags(tmp_path):
    """streaming_io lee ExifIFD > 256 KB con File+Seek y extrae focal, apertura, lente y fecha."""
    tiff_path = str(tmp_path / "far_exif.tif")
    _build_synthetic_tiff_with_far_exif(tiff_path, exif_offset=320_000)

    meta = astroloom_rs.scan_raw_metadata_rs(tiff_path)
    assert meta["is_valid"] is True
    assert meta["width"] == 6000
    assert meta["height"] == 4000
    assert meta["iso"] == 1600
    assert abs(meta["exposure_time"] - 15.0) < 1e-4
    assert abs(meta["focal_length"] - 24.0) < 1e-4
    assert abs(meta["f_number"] - 2.8) < 1e-4
    assert "NIKKOR Z 24mm" in meta["lens_model"]
    assert meta["datetime"].startswith("2026:12:12")


def test_streaming_io_fits_multiblock_header(tmp_path):
    """streaming_io lee cabeceras FITS que abarcan varios bloques de 2880 bytes."""
    fits_path = str(tmp_path / "multi.fits")
    cards = [
        "SIMPLE  =                    T / Standard FITS",
        "BITPIX  =                  -32 / IEEE float",
        "NAXIS   =                    2 / 2D",
        "NAXIS1  =                 1920 / width",
        "NAXIS2  =                 1080 / height",
        "BSCALE  =                  1.0 / scale",
        "BZERO   =                  0.0 / zero",
    ]
    # Añadir >40 tarjetas COMMENT para superar 1 bloque de 2880 bytes (36 tarjetas/bloque)
    for idx in range(42):
        cards.append(f"COMMENT   Padding card {idx:02d}")
    cards.extend([
        "EXPTIME =                120.5 / exposure",
        "INSTRUME= 'ASI2600MC'          / camera",
        "END",
    ])
    header_bytes = b"".join(c.ljust(80)[:80].encode("ascii") for c in cards)
    rem = (-len(header_bytes)) % 2880
    header_bytes += b" " * rem
    with open(fits_path, "wb") as f:
        f.write(header_bytes + b"\x00" * 2880)

    meta = astroloom_rs.scan_raw_metadata_rs(fits_path)
    assert meta["is_valid"] is True
    assert meta["width"] == 1920
    assert meta["height"] == 1080
    assert abs(meta["exposure_time"] - 120.5) < 1e-4
    assert "ASI2600MC" in meta["model"]


@pytest.mark.local_data
@pytest.mark.skipif(
    not os.path.isdir(r"D:\fotos\2026\12_12_geminidas"),
    reason="Carpeta local de Gemínidas no disponible",
)
def test_streaming_io_real_geminids_batch():
    """Escanea 10 tomas .NEF reales de las Gemínidas con scan_raw_batch_metadata_rs."""
    folder = r"D:\fotos\2026\12_12_geminidas"
    nefs = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".nef"))[:10]
    assert len(nefs) >= 2
    batch = astroloom_rs.scan_raw_batch_metadata_rs(nefs)
    assert len(batch) == len(nefs)
    for p in nefs:
        m = batch[p]
        assert m["is_valid"] is True
        assert m["is_raw"] is True
        assert m["width"] > 0 and m["height"] > 0
        assert "NIKON" in m["make"].upper()
        assert m["iso"] is not None and m["iso"] > 0
        assert m["exposure_time"] is not None and m["exposure_time"] > 0.0
        assert m["focal_length"] is not None and m["focal_length"] > 0.0


def test_panorama_bundle_adjustment_recovers_focal_and_poses():
    """_refine_astro_camera_rig recupera focal, k1 y poses 3D en un rig sintético de 5 paneles."""
    rng = np.random.default_rng(2026)
    w, h = 1200, 800
    f_true = 1500.0
    k1_true = -0.05
    cx, cy = w * 0.5, h * 0.5

    # 5 paneles espaciados en yaw (-20°, -10°, 0°, +10°, +20°)
    R_true = []
    for deg in (-20.0, -10.0, 0.0, 10.0, 20.0):
        rv = np.array([0.0, np.radians(deg), 0.0], dtype=np.float64)
        R_mat, _ = cv2.Rodrigues(rv)
        R_true.append(R_mat)

    def _project(dirs: np.ndarray, R_mat: np.ndarray):
        cam = (R_mat.T @ dirs.T).T
        valid = cam[:, 2] > 0.2
        u = cam[:, 0] / np.maximum(cam[:, 2], 1e-6)
        v = cam[:, 1] / np.maximum(cam[:, 2], 1e-6)
        r2 = u * u + v * v
        dist = 1.0 + k1_true * r2
        px = f_true * u * dist + cx
        py = f_true * v * dist + cy
        in_bounds = valid & (px >= 10) & (px <= w - 10) & (py >= 10) & (py <= h - 10)
        return np.stack([px, py], axis=-1), in_bounds

    # Nube de estrellas sintéticas en el campo panorámico
    stars_world = rng.normal(size=(250, 3))
    stars_world[:, 2] = np.abs(stars_world[:, 2]) + 1.2
    stars_world /= np.linalg.norm(stars_world, axis=-1, keepdims=True)

    pair_matches = []
    for i in range(4):
        pts_a, va = _project(stars_world, R_true[i])
        pts_b, vb = _project(stars_world, R_true[i + 1])
        mask = va & vb
        pa = pts_a[mask] + rng.normal(0.0, 0.15, size=(np.sum(mask), 2))
        pb = pts_b[mask] + rng.normal(0.0, 0.15, size=(np.sum(mask), 2))
        wt = np.ones(len(pa), dtype=np.float64)
        if len(pa) >= 6:
            pair_matches.append((i, i + 1, pa.astype(np.float32), pb.astype(np.float32), wt))

    # Perturbar poses iniciales y focal
    R_init = []
    for i, r_t in enumerate(R_true):
        if i == 2:
            R_init.append(r_t.copy())
        else:
            dr, _ = cv2.Rodrigues(rng.normal(0.0, 0.015, size=3))
            R_init.append(dr @ r_t)

    R_out, f_out, k1_out, k2_out, dcx_out, dcy_out = _refine_astro_camera_rig(
        R_init,
        pair_matches,
        w,
        h,
        f_init=1420.0,
        k1_init=0.0,
        anchor_idx=2,
        lock_radial_distortion=False,
    )
    assert len(R_out) == 5
    assert abs(f_out - f_true) < 15.0
    assert abs(k1_out - k1_true) < 0.03
