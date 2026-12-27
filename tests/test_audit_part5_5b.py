"""Tests de verificación para la Auditoría Parte 5.5b:
- Limpieza de re-exports de `gui/worker.py` + `StackingWorker`/`SubstackingWorker` sobre `BaseCancelableWorker`
- `BlinkDialog`: lock de caché `_cache_lock`, guarda de generación `_cache_gen`, cierre no bloqueante y carga vía `core/viewer_io.py`
- Exportación asíncrona fuera del hilo UI (`run_async_export` / `ExportTaskWorker`).
"""

from __future__ import annotations

import ast
import pathlib
import threading
import time

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QWidget

from gui.base_worker import BaseCancelableWorker
from gui.dialog_blink import BlinkDialog, _fast_load_and_stretch
from gui.export_utils import ExportTaskWorker, run_async_export, save_flat_image
from gui.worker import StackingWorker, SubstackingWorker


def test_no_production_ai_worker_imports_from_gui_worker():
    ai_names = {
        "StarNetWorker",
        "AIDenoiseWorker",
        "ModelDownloadWorker",
        "AIHorizonWorker",
        "QualityCullingWorker",
    }
    gui_root = pathlib.Path(__file__).resolve().parents[1] / "gui"
    offenders: list[str] = []
    for py_file in sorted(gui_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "gui.worker":
                bad = [alias.name for alias in node.names if alias.name in ai_names]
                if bad:
                    offenders.append(f"{py_file.relative_to(gui_root)}:{bad}")
    assert offenders == [], f"Unexpected AI worker imports from gui.worker: {offenders}"
    assert issubclass(StackingWorker, BaseCancelableWorker)
    assert issubclass(SubstackingWorker, BaseCancelableWorker)


def test_blink_fast_load_uses_viewer_io_and_handles_tiff(tmp_path):
    tif_path = tmp_path / "sample_16bit.tif"
    arr = np.zeros((64, 96, 3), dtype=np.uint16)
    arr[16:48, 24:72, :] = 32768
    tifffile.imwrite(str(tif_path), arr)

    out = _fast_load_and_stretch(str(tif_path), auto_stretch=False, max_dim=1280)
    assert out is not None
    assert out.dtype == np.uint8
    assert out.shape == (64, 96, 3)
    assert int(out[32, 48, 0]) > 100


def test_blink_dialog_cache_lock_and_generation_guard(qapp, tmp_path):
    paths: list[str] = []
    for idx in range(3):
        p = tmp_path / f"frame_{idx}.tif"
        img = np.full((32, 32, 3), 10000 + idx * 5000, dtype=np.uint16)
        tifffile.imwrite(str(p), img)
        paths.append(str(p))

    dlg = BlinkDialog(paths)
    try:
        assert hasattr(dlg, "_cache_lock")
        old_gen = dlg._cache_gen
        # Simular toggle de stretch que avanza la generación
        dlg._on_stretch_toggled(False)
        assert dlg._cache_gen == old_gen + 1

        # Un worker rezagado de una generación anterior no debe escribir en _cache.
        # Usar una ruta fuera de la precarga activa de gen+1 para evitar carrera en el test.
        stale_path = str(tmp_path / "stale_frame.tif")
        tifffile.imwrite(stale_path, np.full((32, 32, 3), 12345, dtype=np.uint16))
        dlg._worker_load(stale_path, auto_stretch=True, gen=old_gen)
        with dlg._cache_lock:
            assert stale_path not in dlg._cache

        # La generación vigente sí debe poder escribir en _cache
        dlg._worker_load(stale_path, auto_stretch=False, gen=dlg._cache_gen)
        with dlg._cache_lock:
            assert stale_path in dlg._cache
    finally:
        dlg.reject()
        qapp.processEvents()


def test_run_async_export_success_error_and_double_click_guard(qapp, tmp_path):
    owner = QWidget()
    out_path = str(tmp_path / "out.tif")
    img = np.full((32, 32, 3), 0.4, dtype=np.float32)

    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    results: list[str] = []
    errors: list[str] = []
    gate = threading.Event()

    def _slow_save() -> str:
        worker_tids.append(threading.get_ident())
        gate.wait(2.0)
        return save_flat_image(out_path, img, "tiff16")

    w1 = run_async_export(owner, _slow_save, results.append, errors.append)
    assert isinstance(w1, ExportTaskWorker)
    # Segunda llamada mientras el primero corre debe ignorarse
    w2 = run_async_export(owner, lambda: "dup", results.append, errors.append)
    assert w2 is None

    gate.set()
    deadline = time.monotonic() + 3.0
    while not results and not errors and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert errors == []
    assert len(results) == 1 and "TIFF 16-bit" in results[0]
    assert worker_tids and worker_tids[0] != main_tid
    assert pathlib.Path(out_path).exists()

    # Esperar limpieza de _export_worker tras QThread.finished
    deadline = time.monotonic() + 2.0
    while getattr(owner, "_export_worker", None) is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert getattr(owner, "_export_worker", None) is None

    # Error path
    err_box: list[str] = []
    w_err = run_async_export(
        owner,
        lambda: (_ for _ in ()).throw(RuntimeError("disk full")),
        results.append,
        err_box.append,
    )
    assert w_err is not None
    deadline = time.monotonic() + 2.0
    while (not err_box or w_err.isRunning() or getattr(owner, "_export_worker", None) is not None) and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert err_box == ["disk full"]
    assert not w_err.isRunning()
    owner.close()


@pytest.mark.perf
def test_web_export_dialog_defers_large_float_normalization_to_worker(qapp):
    from gui.dialog_web_export import WebExportDialog

    # >4 MP float32 buffer (e.g. panorámica): debe abrir al instante y normalizar en WebExportWorker
    big = np.zeros((2100, 2100, 3), dtype=np.float32)
    t0 = time.monotonic()
    dlg = WebExportDialog(image_buffer=big, default_filename="pano_test")
    init_elapsed = time.monotonic() - t0
    try:
        assert dlg._is_rendering is True
        assert dlg._worker is not None
        assert (dlg._orig_w, dlg._orig_h) == (2100, 2100)
        assert init_elapsed < 1.0

        deadline = time.monotonic() + 5.0
        while dlg._base_8bit is None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert dlg._base_8bit is not None
        assert dlg._base_8bit.dtype == np.uint8
        assert dlg._base_8bit.shape == (2100, 2100, 3)
    finally:
        dlg.reject()
        qapp.processEvents()


def test_export_panorama_layered_psd_per_panel_crop_and_fallback(tmp_path):
    from core.panorama.models import PanoramaResult
    from core.panorama.stitcher import _spill_panel_layer
    from core.psd_export import export_panorama_layered_psd

    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()

    comp = np.full((120, 200, 3), 0.3, dtype=np.float32)
    mask_full = np.full((120, 200), 255, dtype=np.uint8)
    p1_rgb = np.full((100, 120, 3), 0.4, dtype=np.float32)
    p1_mask = np.full((100, 120), 255, dtype=np.uint8)
    p2_rgb = np.full((100, 110, 3), 0.6, dtype=np.float32)
    p2_mask = np.full((100, 110), 255, dtype=np.uint8)

    e1 = _spill_panel_layer(str(spill_dir), 0, "DSC_0001.NEF", p1_rgb, p1_mask, 0, 10)
    e2 = _spill_panel_layer(str(spill_dir), 1, "DSC_0002.NEF", p2_rgb, p2_mask, 90, 10)
    assert e1 is not None and e2 is not None

    ann = np.zeros((120, 200, 4), dtype=np.uint8)
    ann[20:40, 20:40, :] = [255, 255, 0, 200]

    res = PanoramaResult(
        image=comp,
        cropped_image=comp[10:110, 20:180].copy(),
        crop_rect=(20, 10, 160, 100),
        mask=mask_full,
        panels_stitched=2,
        total_panels=2,
        resolution=(200, 120),
        projection="cylindrical",
        processing_time_s=0.1,
        annotation_rgba=ann,
        panel_layers=[e1, e2],
        panel_layers_dir=str(spill_dir),
    )

    psd_full = str(tmp_path / "pano_full.psd")
    ok, desc, n_layers = export_panorama_layered_psd(psd_full, res, cropped=False, depth=16)
    assert ok and n_layers == 3 and "3 capas" in desc
    assert pathlib.Path(psd_full).read_bytes()[:4] == b"8BPS"

    psd_crop = str(tmp_path / "pano_crop.psd")
    ok_c, _, n_layers_c = export_panorama_layered_psd(psd_crop, res, cropped=True, depth=16)
    assert ok_c and n_layers_c == 3

    # Cleanup elimina la carpeta temporal y el fallback sin paneles escribe 1 sola capa (no 2 duplicadas)
    res.cleanup_panel_layers()
    assert not spill_dir.exists()
    res.annotation_rgba = None
    psd_fallback = str(tmp_path / "pano_single.psd")
    ok_f, _, n_layers_f = export_panorama_layered_psd(psd_fallback, res, cropped=False, depth=16)
    assert ok_f and n_layers_f == 1

    # Verificar escritura PSB v2 explícita (.psb) con longitudes de 64 bits exactas
    import struct
    from core.psd_export import write_psd_layers

    psb_path = str(tmp_path / "large_test.psb")
    saved = write_psd_layers(
        psb_path,
        200,
        120,
        16,
        comp,
        [{
            "name": "Panel 01 - EvenName",
            "top": 10,
            "left": 5,
            "bottom": 110,
            "right": 125,
            "blend_mode": "norm",
            "opacity": 255,
            "visible": True,
            "rgb": p1_rgb,
            "mask": p1_mask.astype(np.float32) / 255.0,
        }],
    )
    assert saved == psb_path
    raw = pathlib.Path(psb_path).read_bytes()
    sig, ver = struct.unpack(">4sH", raw[:6])
    assert sig == b"8BPS" and ver == 2
    # Header(26) + ColorMode(4) + ImageResources(4) = 34 -> Layer&Mask section_len (u64) + layer_info_len (u64) + count (i16)
    lm_len, li_len, n_lyr = struct.unpack(">QQh", raw[34:52])
    assert n_lyr == 1
    assert lm_len == 8 + li_len + 4
    # Verificar que el bloque Merged Image Data encaja exactamente al final del archivo
    merged_offset = 34 + 8 + lm_len
    expected_merged = 2 + 200 * 120 * 2 * 3
    assert len(raw) == merged_offset + expected_merged
