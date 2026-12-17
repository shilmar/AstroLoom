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
