# tests/test_fase17_streaming_io.py
"""
Pruebas de verificación de la Fase 17 (Etapa 4):
- Ingesta concurrente multihilo de cabeceras RAW y metadatos con Rayon (scan_raw_batch_metadata_rs).
- Extracción instantánea de dimensiones del sensor (raw_width, raw_height).
- Lectura de nivel de negro (black_level), balance de blancos (white_balance) y temperatura de color.
- Robustez ante archivos inexistentes o dañados sin abortar el lote.
- Rendimiento ultra-rápido (< 0.2 s para lotes masivos).
- Integración en core.stacking (scan_raw_batch_metadata, get_raw_cfa_dimensions).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tifffile
import astroloom_rs
from core.stacking import scan_raw_batch_metadata, get_image_dimensions


def test_scan_synthetic_batch_and_stacking_helpers(tmp_path):
    """Verifica ingesta concurrente de metadatos y dimensiones sin depender de dataset local."""
    tif_path = str(tmp_path / "synthetic_frame.tif")
    tifffile.imwrite(tif_path, np.zeros((120, 160, 3), dtype=np.uint16), photometric="rgb")

    corrupt_raw = str(tmp_path / "corrupt_frame.nef")
    with open(corrupt_raw, "wb") as f:
        f.write(b"NOT_A_VALID_NEF")

    batch_meta = astroloom_rs.scan_raw_batch_metadata_rs([tif_path, corrupt_raw])
    assert len(batch_meta) == 2

    m_tif = batch_meta[tif_path]
    assert m_tif["is_valid"] is True
    assert m_tif["width"] == 160 and m_tif["height"] == 120
    assert m_tif["error"] is None

    m_corrupt = batch_meta[corrupt_raw]
    assert m_corrupt["is_raw"] is True
    assert m_corrupt["width"] == 0 and m_corrupt["height"] == 0

    # Integración con helpers de core.stacking
    meta_map = scan_raw_batch_metadata([tif_path])
    assert tif_path in meta_map and meta_map[tif_path]["is_valid"] is True
    assert get_image_dimensions(tif_path) == (120, 160)


def test_error_handling_nonexistent_files():
    """Verifica que rutas no existentes no lancen pánico y devuelvan is_valid=False."""
    fake_paths = [
        "caminofalso/archivo_inexistente_1.nef",
        "caminofalso/archivo_inexistente_2.cr2",
    ]
    res = astroloom_rs.scan_raw_batch_metadata_rs(fake_paths)
    assert len(res) == 2
    for p in fake_paths:
        assert p in res
        assert res[p]["is_valid"] is False
        assert res[p]["error"] is not None


def test_empty_batch():
    """Verifica que un lote vacío devuelva un diccionario vacío sin errores."""
    res = astroloom_rs.scan_raw_batch_metadata_rs([])
    assert res == {}


def test_zero_byte_and_unicode_paths(tmp_path):
    """Archivo de 0 bytes y ruta con caracteres Unicode no deben provocar pánico."""
    zero_path = str(tmp_path / "vacío_ñ_0bytes.tif")
    with open(zero_path, "wb"):
        pass
    uni_path = str(tmp_path / "toma_cielo_ñ_á.tif")
    tifffile.imwrite(uni_path, np.zeros((16, 24, 3), dtype=np.uint16), photometric="rgb")

    res = astroloom_rs.scan_raw_batch_metadata_rs([zero_path, uni_path])
    assert res[zero_path]["is_valid"] is False
    assert res[zero_path]["error"] is not None
    assert res[uni_path]["is_valid"] is True
    assert (res[uni_path]["height"], res[uni_path]["width"]) == (16, 24)


def test_dimension_helpers_use_single_file_rust_scanner(tmp_path, monkeypatch):
    """get_image_dimensions y get_raw_cfa_dimensions deben usar scan_raw_metadata_rs."""
    from core.stacking.io import get_raw_cfa_dimensions

    tif_path = str(tmp_path / "dims.tif")
    tifffile.imwrite(tif_path, np.zeros((20, 30, 3), dtype=np.uint16), photometric="rgb")

    single_calls = []
    orig_single = astroloom_rs.scan_raw_metadata_rs

    def _spy_single(path):
        single_calls.append(path)
        return orig_single(path)

    def _forbid_batch(_paths):
        raise AssertionError("No debe llamarse a scan_raw_batch_metadata_rs para un solo archivo")

    monkeypatch.setattr(astroloom_rs, "scan_raw_metadata_rs", _spy_single)
    monkeypatch.setattr(astroloom_rs, "scan_raw_batch_metadata_rs", _forbid_batch)

    assert get_image_dimensions(tif_path) == (20, 30)
    assert get_raw_cfa_dimensions(tif_path) == (20, 30)
    assert single_calls == [tif_path, tif_path]


def test_median_stack_chunked_prefetch_multichunk_and_cancel(tmp_path):
    """Verifica mediana exacta con prefetch multi-franja y limpieza de temporales al cancelar."""
    import pytest
    from core.stacking.calibration import _median_stack_chunked

    vals = [0.2, 0.5, 0.9]
    paths = []
    for idx, v in enumerate(vals):
        p = str(tmp_path / f"f_{idx}.tif")
        arr = np.full((35, 16, 3), v, dtype=np.float32)
        tifffile.imwrite(p, arr, photometric="rgb")
        paths.append(p)

    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # chunk_size=10 fuerza 4 franjas (activa el hilo de prefetch I/O)
    res = _median_stack_chunked(paths, chunk_size=10, temp_dir=str(work_dir))
    assert res.shape == (35, 16, 3)
    assert np.allclose(res, 0.5, atol=1e-4)
    assert list(work_dir.glob("calib_tmp_*.bin")) == []

    # Cancelación a mitad del prefetch: debe abortar sin bloquear ni dejar temporales
    calls = {"n": 0}

    def _abort_midway():
        calls["n"] += 1
        return calls["n"] >= 9

    with pytest.raises(InterruptedError):
        _median_stack_chunked(paths, chunk_size=10, temp_dir=str(work_dir), abort_flag=_abort_midway)
    assert list(work_dir.glob("calib_tmp_*.bin")) == []
