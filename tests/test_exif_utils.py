# tests/test_exif_utils.py
"""Pruebas unitarias para el lector EXIF unificado y su caché en core/exif_utils.py."""

import datetime
import os
import sys
import types

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.exif_utils import clear_exif_cache, read_fast_exif
from core.eclipse.disk_align import extract_exposure_info
from core.lens_profiles import extract_optical_exif
from core.meteors import extract_frame_timestamp
from core.panorama.models import extract_panel_metadata
from core.startrails import extract_shot_exif


def _write_test_jpeg(path, dt_str="2026:08:12 23:34:36"):
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    exif_obj = img.getexif()
    exif_obj[0x010F] = "NIKON CORPORATION"  # Make
    exif_obj[0x0110] = "NIKON Z5_2"         # Model
    exif_obj[0x829A] = (15, 1)              # ExposureTime
    exif_obj[0x8827] = 800                  # ISOSpeedRatings
    exif_obj[0x829D] = (28, 10)             # FNumber
    exif_obj[0x920A] = (21, 1)              # FocalLength
    exif_obj[0xA405] = 21                   # FocalLengthIn35mmFilm
    exif_obj[0xA434] = "21mm f/1.4"         # LensModel
    exif_obj[0x9003] = dt_str               # DateTimeOriginal
    img.save(path, exif=exif_obj)


def test_unified_exif_across_all_callers_and_cache_hit(tmp_path, monkeypatch):
    clear_exif_cache()
    jpg = tmp_path / "frame_01.jpg"
    _write_test_jpeg(jpg)
    expected_ts = datetime.datetime(2026, 8, 12, 23, 34, 36).timestamp()

    shot = extract_shot_exif(str(jpg))
    assert shot["exp"] == pytest.approx(15.0)
    assert shot["iso"] == 800
    assert shot["aperture"] == pytest.approx(2.8)
    assert shot["timestamp"] == pytest.approx(expected_ts)
    assert shot["time_str"] == "23:34:36"

    # Al leer de nuevo desde cualquier módulo debe servir desde caché sin reabrir PIL
    monkeypatch.setattr(Image, "open", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe reabrir disco")))

    assert extract_frame_timestamp(str(jpg)) == pytest.approx(expected_ts)

    ecl = extract_exposure_info(str(jpg))
    assert ecl["exposure_s"] == pytest.approx(15.0)
    assert ecl["iso"] == 800
    assert ecl["aperture"] == pytest.approx(2.8)
    assert ecl["timestamp"] == pytest.approx(expected_ts)

    pano = extract_panel_metadata(str(jpg), 0)
    assert pano.focal_length_mm == pytest.approx(21.0)
    assert pano.iso == 800
    assert pano.exposure_s == pytest.approx(15.0)
    assert pano.timestamp == pytest.approx(expected_ts)
    assert pano.time_str == "23:34:36"

    opt = extract_optical_exif(str(jpg))
    assert "NIKON" in opt.make.upper()
    assert opt.lens_model == "21mm f/1.4"
    assert opt.focal_length_mm == pytest.approx(21.0)
    assert opt.aperture_f == pytest.approx(2.8)


def test_rawpy_fallback_only_when_needed_and_handles_datetime(tmp_path, monkeypatch):
    clear_exif_cache()
    cr3 = tmp_path / "sample.cr3"
    cr3.write_bytes(b"dummy")

    dt = datetime.datetime(2026, 8, 13, 1, 2, 3)

    class _FakeRaw:
        other = types.SimpleNamespace(
            shutter_speed=10.0,
            iso_speed=1600,
            aperture=2.0,
            focal_len=24.0,
            timestamp=dt,
        )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    calls = {"rawpy": 0}

    def _fake_imread(path):
        calls["rawpy"] += 1
        return _FakeRaw()

    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=_fake_imread, ThumbFormat=types.SimpleNamespace(JPEG=1)))

    # Sin allow_raw_other no debe invocar rawpy
    fast_only = read_fast_exif(str(cr3))
    assert calls["rawpy"] == 0
    assert "timestamp" not in fast_only

    # Con allow_raw_other y require=("timestamp",) sí debe invocar rawpy una vez y parsear datetime
    ts = extract_frame_timestamp(str(cr3))
    assert ts == pytest.approx(dt.timestamp())
    assert calls["rawpy"] == 1

    # Segunda consulta con allow_raw_other debe salir de caché
    shot = extract_shot_exif(str(cr3))
    assert shot["exp"] == pytest.approx(10.0)
    assert shot["iso"] == 1600
    assert shot["aperture"] == pytest.approx(2.0)
    assert calls["rawpy"] == 1


def test_rust_fast_path_maps_canonical_keys_without_rawpy(tmp_path, monkeypatch):
    clear_exif_cache()
    raw_path = tmp_path / "night_01.cr3"
    raw_path.write_bytes(b"dummy")
    expected_ts = datetime.datetime(2026, 8, 12, 23, 34, 36).timestamp()

    import astroloom_rs

    monkeypatch.setattr(
        astroloom_rs,
        "scan_raw_metadata_rs",
        lambda _p: {
            "is_valid": True,
            "exposure_time": 20.0,
            "iso": 3200,
            "f_number": 1.8,
            "focal_length": 24.0,
            "focal_length_35mm": 24,
            "make": "NIKON",
            "model": "Z6",
            "lens_model": "NIKKOR Z 24mm f/1.8 S",
            "datetime": "2026:08:12 23:34:36",
        },
    )

    def _boom(_p):
        raise AssertionError("rawpy.imread no debe abrirse si Rust ya entregó los campos EXIF")

    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=_boom, ThumbFormat=types.SimpleNamespace(JPEG=1)))

    exif = read_fast_exif(
        str(raw_path),
        require=("exp", "iso", "aperture", "focal_length_mm", "focal_length_35mm", "lens_model", "timestamp"),
        allow_raw_thumb=True,
        allow_raw_other=True,
    )
    assert exif["exp"] == pytest.approx(20.0)
    assert exif["iso"] == 3200
    assert exif["aperture"] == pytest.approx(1.8)
    assert exif["focal_length_mm"] == pytest.approx(24.0)
    assert exif["focal_length_35mm"] == pytest.approx(24.0)
    assert exif["lens_model"] == "NIKKOR Z 24mm f/1.8 S"
    assert exif["timestamp"] == pytest.approx(expected_ts)


def test_extract_shot_exif_consumes_rust_batch_item_without_disk_reread(tmp_path, monkeypatch):
    clear_exif_cache()
    raw_path = tmp_path / "trail_01.nef"
    raw_path.write_bytes(b"dummy")
    expected_ts = datetime.datetime(2026, 8, 12, 23, 34, 36).timestamp()

    import core.exif_utils as exif_mod

    monkeypatch.setattr(
        exif_mod,
        "read_fast_exif",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe reabrir disco si meta_batch_item ya está completo")),
    )

    shot = extract_shot_exif(
        str(raw_path),
        meta_batch_item={
            "exposure_time": 15.0,
            "iso": 1600,
            "f_number": 2.8,
            "datetime": "2026:08:12 23:34:36",
        },
    )
    assert shot["exp"] == pytest.approx(15.0)
    assert shot["iso"] == 1600
    assert shot["aperture"] == pytest.approx(2.8)
    assert shot["timestamp"] == pytest.approx(expected_ts)
    assert shot["time_str"] == "23:34:36"


def test_read_fast_exif_reads_fits_header_via_rust(tmp_path):
    clear_exif_cache()
    fits_path = tmp_path / "light_01.fits"
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                   16",
        "NAXIS2  =                   16",
        "EXPTIME =                 30.0",
        "DATE-OBS= '2026-08-12T23:34:36'",
        "INSTRUME= 'ASI2600MC'",
        "END",
    ]
    header = bytearray(b" " * 2880)
    for i, c in enumerate(cards):
        raw = c.encode("ascii")[:80]
        header[i * 80 : i * 80 + len(raw)] = raw
    fits_path.write_bytes(bytes(header) + b"\x00" * 2880)

    expected_ts = datetime.datetime(2026, 8, 12, 23, 34, 36).timestamp()
    exif = read_fast_exif(str(fits_path), require=("exp", "timestamp"), allow_fits=True)
    assert exif["exp"] == pytest.approx(30.0)
    assert exif["timestamp"] == pytest.approx(expected_ts)
    assert exif["model"] == "ASI2600MC"
