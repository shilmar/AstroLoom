import json
import os
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from core import exif_utils, i18n, stacking, viewer_io
from core.icc_manager import get_icc_profile_bytes


def _write_synthetic_fits(path: Path, data_i16: np.ndarray, bzero: float = 32768.0, bscale: float = 1.0) -> None:
    h, w = data_i16.shape
    cards = [
        "SIMPLE  =                    T / file conforms to FITS standard",
        "BITPIX  =                   16 / signed 16-bit integer",
        "NAXIS   =                    2",
        f"NAXIS1  = {w:20d}",
        f"NAXIS2  = {h:20d}",
        f"BSCALE  = {bscale:20.1f}",
        f"BZERO   = {bzero:20.1f}",
        "END",
    ]
    header = bytearray(b" " * 2880)
    for i, c in enumerate(cards):
        raw = c.encode("ascii")[:80]
        header[i * 80 : i * 80 + len(raw)] = raw
    payload = data_i16.astype(">i2").tobytes()
    pad_len = (2880 - (len(payload) % 2880)) % 2880
    path.write_bytes(bytes(header) + payload + b"\x00" * pad_len)


def test_exif_utils_merges_thumb_and_raw_other_single_open(monkeypatch, tmp_path):
    fake_raw = tmp_path / "sample.cr3"
    fake_raw.write_bytes(b"fake")

    open_calls = {"count": 0}

    class _FakeRaw:
        def __init__(self):
            self.other = SimpleNamespace(
                shutter_speed=0.25,
                iso_speed=1600,
                aperture=2.8,
                focal_len=24.0,
                timestamp=1700000000.0,
            )

        def extract_thumb(self):
            raise RuntimeError("no thumb")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_imread(_path):
        open_calls["count"] += 1
        return _FakeRaw()

    import rawpy
    monkeypatch.setattr(rawpy, "imread", _fake_imread)

    # Clear cache entry if any
    with exif_utils._EXIF_CACHE_LOCK:
        exif_utils._EXIF_CACHE.clear()

    data = exif_utils.read_fast_exif(
        str(fake_raw),
        allow_fits=False,
        allow_raw_thumb=True,
        allow_raw_other=True,
        require=("exp", "iso", "aperture", "focal_length_mm", "timestamp"),
    )
    assert data["exp"] == pytest.approx(0.25)
    assert data["iso"] == 1600
    assert data["aperture"] == pytest.approx(2.8)
    assert data["focal_length_mm"] == pytest.approx(24.0)
    assert data["timestamp"] == pytest.approx(1700000000.0)
    assert open_calls["count"] == 1


def test_viewer_io_devloom_reads_zip_manifest_without_decoding_images(monkeypatch, tmp_path):
    devloom = tmp_path / "test_project.devloom"
    manifest = {
        "source_image": {"filename": "milky.tif", "absolute_path": "/tmp/milky.tif"},
        "has_starnet": True,
        "geometry_corrected": False,
        "lens_profile_name": "Nikkor Z 14-24",
        "mask_layers": [{"name": "Cielo"}],
        "developer_state": {"exposure": 0.5, "contrast": 0.0},
    }
    with zipfile.ZipFile(devloom, "w") as zf:
        zf.writestr("project.json", json.dumps(manifest))
        zf.writestr("base.png", b"\x89PNG\r\n\x1a\n")

    import astroloom_rs

    def _boom(_path):
        raise AssertionError("read_devloom_project_rs must not be called for metadata")

    monkeypatch.setattr(astroloom_rs, "read_devloom_project_rs", _boom)

    rows = viewer_io.extract_file_metadata(str(devloom))
    kv = {(sec, k): v for sec, k, v in rows}
    assert kv[("Proyecto .devloom", "Imagen origen")] == "milky.tif"
    assert kv[("Proyecto .devloom", "StarNet++")] == "Sí"
    assert kv[("Proyecto .devloom", "Perfil de lente")] == "Nikkor Z 14-24"
    assert kv[("Proyecto .devloom", "Capas locales")] == "1"
    assert kv[("Revelado", "exposure")] == "0.5"


@pytest.mark.local_data
def test_viewer_io_real_nef_metadata_fast_path(monkeypatch):
    nef = Path("fotos_prueba/_DSC5847.NEF")
    if not nef.exists():
        pytest.skip("fotos_prueba/_DSC5847.NEF not present")

    import rawpy

    def _boom(_path):
        raise AssertionError("rawpy.imread should not be needed for standard NEF metadata")

    monkeypatch.setattr(rawpy, "imread", _boom)

    rows = viewer_io.extract_file_metadata(str(nef))
    keys = {k for _, k, _ in rows}
    assert any("Dimensiones" in k for k in keys)
    assert any(k in keys for k in ("ISO", "Exposición", "Focal", "Cámara", "Marca"))


def test_stacking_tiff_single_open_with_icc(monkeypatch, tmp_path):
    tif_path = tmp_path / "icc_test.tif"
    arr = np.full((8, 8, 3), 32768, dtype=np.uint16)
    icc_bytes = get_icc_profile_bytes("srgb")
    tifffile.imwrite(str(tif_path), arr, extratags=[(34675, "B", len(icc_bytes), icc_bytes, False)])

    orig_tiff_file = tifffile.TiffFile
    open_calls = {"count": 0}

    class _CountingTiffFile(orig_tiff_file):
        def __init__(self, *args, **kwargs):
            open_calls["count"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(tifffile, "TiffFile", _CountingTiffFile)

    out = stacking.load_image_as_float32(str(tif_path), color_space="adobe")
    assert out.shape == (8, 8, 3)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
    assert open_calls["count"] == 1


def test_stacking_fits_single_open_bitpix16(monkeypatch, tmp_path):
    fits_path = tmp_path / "bzero_test.fits"
    # i16 with BZERO=32768 represents unsigned 0..65535
    raw_i16 = np.array([[-32768, 0], [16384, 32767]], dtype=np.int16)
    _write_synthetic_fits(fits_path, raw_i16, bzero=32768.0, bscale=1.0)

    from core import fits_io

    def _boom(_path):
        raise AssertionError("get_fits_bitpix should not reopen FITS separately")

    monkeypatch.setattr(fits_io, "get_fits_bitpix", _boom)

    out = stacking.load_image_as_float32(str(fits_path))
    assert out.shape == (2, 2, 3)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[..., 0], [[0.0, 32768.0 / 65535.0], [49152.0 / 65535.0, 1.0]], atol=1e-5)


def test_i18n_pattern_prefix_index_matches_linear_scan():
    mgr = i18n.I18nManager(default_lang="es")
    mgr.load_language("en")
    assert len(mgr._pattern_rules) > 0

    es_flat = mgr._flatten_strings(mgr._fallback_translations)
    tgt_flat = mgr._flatten_strings(mgr._translations)

    # Test every single ui_patterns.* rule with concrete sample values
    tested = 0
    for key, es_val in es_flat.items():
        if not key.startswith("ui_patterns.") or not tgt_flat.get(key):
            continue
        sample = re.sub(r"\{\d+\}", "42", es_val)
        # Skip ones already in exact _text_map
        if sample in mgr._text_map:
            continue
        # Compare against linear scan
        expected = sample
        for pat, tgt_tpl in mgr._pattern_rules:
            pm = pat.match(sample)
            if pm is not None:
                groups = pm.groupdict()
                expected = re.sub(r"\{(\d+)\}", lambda gm: groups.get(f"g{gm.group(1)}", gm.group(0)), tgt_tpl)
                break
        assert mgr.translate_text(sample) == expected, f"Mismatch for {key}: {sample!r}"
        tested += 1

    assert tested > 100
    assert mgr.translate_text("Texto totalmente inexistente XYZ_999") == "Texto totalmente inexistente XYZ_999"


def test_i18n_retranslate_roundtrip_es_en_es():
    import sys
    from PySide6.QtWidgets import QApplication, QPushButton
    from gui.ui_translator import retranslate_widget_tree

    app = QApplication.instance() or QApplication(sys.argv)
    assert app is not None

    mgr = i18n.get_i18n()
    prev = mgr.get_current_language()
    try:
        btn = QPushButton("Cancelar")
        mgr.load_language("en")
        retranslate_widget_tree(btn)
        en_text = btn.text()
        assert en_text != "Cancelar"

        mgr.load_language("es")
        retranslate_widget_tree(btn)
        assert btn.text() == "Cancelar"
    finally:
        mgr.load_language(prev)
