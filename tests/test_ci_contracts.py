"""Pruebas rápidas de contrato CI: ausencia de tests fantasma, empaquetado, i18n, core sin cobertura y cancelación modal."""
from __future__ import annotations

import ast
import glob
import json
import os
import re
import sys
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QProgressDialog
from tests.conftest import close_widget


def test_no_ghost_pytest_files():
    """Garantiza que ningún archivo tests/test_*.py quede vacío de funciones test_*."""
    test_files = sorted(glob.glob(os.path.join(REPO_ROOT, "tests", "test_*.py")))
    assert test_files, "No se encontraron archivos de test en tests/"

    ghosts = []
    for path in test_files:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        has_test = any(
            (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_"))
            or (
                isinstance(n, ast.ClassDef)
                and n.name.startswith("Test")
                and any(
                    isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_")
                    for m in n.body
                )
            )
            for n in tree.body
        )
        if not has_test:
            ghosts.append(os.path.relpath(path, REPO_ROOT))

    assert not ghosts, f"Archivos de test sin funciones test_* recolectables por pytest: {ghosts}"


def test_pyinstaller_spec_datas_and_excluded_imports():
    """Verifica que los recursos de Astroloom.spec existen y ningún módulo importa dependencias excluidas al arrancar."""
    spec_path = os.path.join(REPO_ROOT, "Astroloom.spec")
    with open(spec_path, "r", encoding="utf-8") as f:
        spec_tree = ast.parse(f.read(), filename=spec_path)

    datas_src = []
    excludes = set()
    for node in spec_tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "datas":
                datas_src = [src for src, _dst in ast.literal_eval(node.value)]
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for kw in node.value.keywords:
                if kw.arg == "excludes":
                    excludes.update(ast.literal_eval(kw.value))

    assert datas_src, "No se pudo leer datas de Astroloom.spec"
    for rel in datas_src:
        assert os.path.exists(os.path.join(REPO_ROOT, rel)), f"Falta recurso declarado en Astroloom.spec: {rel}"

    top_excludes = {e.split(".")[0] for e in excludes if "." not in e}
    qt_excludes = {e for e in excludes if "." in e}

    py_files = (
        glob.glob(os.path.join(REPO_ROOT, "core", "**", "*.py"), recursive=True)
        + glob.glob(os.path.join(REPO_ROOT, "gui", "**", "*.py"), recursive=True)
        + [os.path.join(REPO_ROOT, "run_app.py")]
    )
    bad_imports = []
    for path in py_files:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in qt_excludes or alias.name.split(".")[0] in top_excludes:
                        bad_imports.append((os.path.relpath(path, REPO_ROOT), alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in qt_excludes or node.module.split(".")[0] in top_excludes:
                    bad_imports.append((os.path.relpath(path, REPO_ROOT), node.module))

    assert not bad_imports, f"Imports top-level excluidos en Astroloom.spec: {bad_imports}"


def test_pyside6_filter_and_headless_opencv():
    """Verifica opencv-python-headless y el filtro de binarios/traducciones Qt6 en Astroloom.spec."""
    req_lines = [
        line.strip()
        for line in open(os.path.join(REPO_ROOT, "requirements.txt"), encoding="utf-8")
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any(line.startswith("opencv-python-headless") for line in req_lines)
    assert not any(re.match(r"^opencv-python(?!-headless)\b", line) for line in req_lines)

    spec_src = open(os.path.join(REPO_ROOT, "Astroloom.spec"), encoding="utf-8").read()
    spec_tree = ast.parse(spec_src, filename="Astroloom.spec")
    wanted_names = {"_EXCLUDED_QT6_LIBS", "_EXCLUDED_QT6_PLUGINS", "_KEPT_QT_TRANSLATIONS"}
    ns = {}
    for node in spec_tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in wanted_names
        ):
            ns[node.targets[0].id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "_keep_pyside6_entry":
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, "Astroloom.spec", "exec"), ns)

    keep = ns["_keep_pyside6_entry"]
    for must_keep in (
        "PySide6/Qt6Core.dll",
        "PySide6/Qt6Svg.dll",
        "PySide6/plugins/iconengines/qsvgicon.dll",
        "PySide6/plugins/platforms/qwindows.dll",
        "PySide6/plugins/platforms/qoffscreen.dll",
        "PySide6/translations/qtbase_es.qm",
        "PySide6/translations/qtbase_en.qm",
        "cv2/cv2.pyd",
        "locales/es.json",
    ):
        assert keep((must_keep, "", "DATA")), f"No debe excluirse: {must_keep}"

    for must_drop in (
        "PySide6\\Qt6Quick.dll",
        "PySide6/libQt6Quick.so.6",
        "PySide6/Qt6Qml.dll",
        "PySide6/Qt6QmlModels.dll",
        "PySide6/Qt6Network.dll",
        "PySide6/Qt6Pdf.dll",
        "PySide6/Qt6VirtualKeyboard.dll",
        "PySide6/plugins/imageformats/qpdf.dll",
        "PySide6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll",
        "PySide6/plugins/generic/qtuiotouchplugin.dll",
        "PySide6/translations/qtbase_fr.qm",
        "PySide6/translations/qt_help_es.qm",
        "PySide6/qml/QtQuick/qmldir",
    ):
        assert not keep((must_drop, "", "BINARY")), f"Debe excluirse: {must_drop}"


def test_imagecodecs_trimmed_and_roundtrips(tmp_path):
    """Verifica el recorte de imagecodecs en Astroloom.spec y la lectura/escritura TIFF/LZ4."""
    import imagecodecs
    import tifffile

    spec_src = open(os.path.join(REPO_ROOT, "Astroloom.spec"), encoding="utf-8").read()
    spec_tree = ast.parse(spec_src, filename="Astroloom.spec")
    kept = None
    for node in spec_tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_KEPT_IMAGECODECS_SUBMODULES"
        ):
            kept = set(ast.literal_eval(node.value))
            break

    assert kept is not None, "Falta _KEPT_IMAGECODECS_SUBMODULES en Astroloom.spec"
    assert "collect_all('imagecodecs')" not in spec_src
    for req in ("imagecodecs._lz4", "imagecodecs._zlib", "imagecodecs._deflate", "imagecodecs._imcd", "imagecodecs._zstd"):
        assert req in kept
    for bloat in ("imagecodecs._avif", "imagecodecs._jpegxl", "imagecodecs._tiff", "imagecodecs._jetraw", "imagecodecs._heif"):
        assert bloat not in kept

    # Roundtrip LZ4 (usado por core/buffer_cache.py) y TIFF comprimidos (zlib/deflate/lzw/zstd)
    payload = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    encoded = imagecodecs.lz4_encode(memoryview(payload.view(np.uint8)), level=1)
    decoded = np.empty_like(payload)
    imagecodecs.lz4_decode(encoded, out=memoryview(decoded.view(np.uint8)))
    assert np.array_equal(decoded, payload)

    arr_u16 = (np.arange(32 * 32 * 3, dtype=np.uint16) * 19).reshape(32, 32, 3)
    for comp in ("zlib", "lzw", "zstd"):
        p = tmp_path / f"roundtrip_{comp}.tif"
        tifffile.imwrite(str(p), arr_u16, compression=comp, photometric="rgb")
        assert np.array_equal(tifffile.imread(str(p)), arr_u16)


def test_i18n_locales_key_and_placeholder_parity():
    """Valida JSON, paridad de claves y placeholders {var} entre locales/es.json y locales/en.json."""
    locales_dir = os.path.join(REPO_ROOT, "locales")
    with open(os.path.join(locales_dir, "es.json"), "r", encoding="utf-8") as f:
        es = json.load(f)
    with open(os.path.join(locales_dir, "en.json"), "r", encoding="utf-8") as f:
        en = json.load(f)

    def _flatten(obj, prefix=""):
        flat = {}
        for k, v in obj.items():
            if k == "_meta":
                continue
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(_flatten(v, key))
            else:
                flat[key] = v
        return flat

    es_flat = _flatten(es)
    en_flat = _flatten(en)
    assert set(es_flat.keys()) == set(en_flat.keys()), (
        f"Desajuste de claves i18n: faltan en EN={sorted(set(es_flat) - set(en_flat))}, "
        f"faltan en ES={sorted(set(en_flat) - set(es_flat))}"
    )

    ph_re = re.compile(r"\{([a-zA-Z0-9_]+)\}")
    for key in es_flat:
        assert isinstance(es_flat[key], str) and isinstance(en_flat[key], str), f"Valor no string en i18n: {key}"
        assert bool(es_flat[key].strip()) == bool(en_flat[key].strip()), (
            f"Desajuste de texto vacío/no vacío para '{key}'"
        )
        assert set(ph_re.findall(es_flat[key])) == set(ph_re.findall(en_flat[key])), (
            f"Placeholders distintos para '{key}'"
        )


def test_star_diffusion_modes_and_sky_mask():
    """Cubre core/star_diffusion.py: identidad, modos de fusión, stars_layer y protección del suelo."""
    from core.star_diffusion import apply_star_diffusion

    h, w = 96, 96
    img = np.full((h, w, 3), 0.04, dtype=np.float32)
    # Estrella brillante en cielo (mitad superior) y luz terrestre (mitad inferior)
    yy, xx = np.ogrid[:h, :w]
    sky_star = np.exp(-(((xx - 48) ** 2 + (yy - 24) ** 2) / 3.5)).astype(np.float32)
    ground_lamp = np.exp(-(((xx - 48) ** 2 + (yy - 76) ** 2) / 3.5)).astype(np.float32)
    img[..., 0] += 0.9 * sky_star + 0.85 * ground_lamp
    img[..., 1] += 0.7 * sky_star + 0.75 * ground_lamp
    img[..., 2] += 0.4 * sky_star + 0.60 * ground_lamp
    img = np.clip(img, 0.0, 1.0)

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:48, :] = 1.0

    ident = apply_star_diffusion(img, strength=0.0)
    assert ident is img

    for mode in ("screen", "soft_light", "additive"):
        out = apply_star_diffusion(
            img,
            strength=0.6,
            radius=12.0,
            threshold=0.25,
            color_boost=0.5,
            halo_mode=mode,
            sky_mask=sky_mask,
        )
        assert out.shape == img.shape and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0 + 1e-5
        assert np.allclose(out[56:, :, :], img[56:, :, :], atol=1e-5)
        if mode in ("screen", "additive"):
            # El halo difuso alrededor de la estrella en cielo (excluyendo el núcleo exacto) debe iluminarse
            halo_ring = (yy >= 8) & (yy <= 40) & (np.hypot(xx - 48, yy - 24) >= 5.0)
            assert float(out[..., 0][halo_ring].mean()) > float(img[..., 0][halo_ring].mean()) + 1e-3

    stars_only = np.zeros_like(img)
    stars_only[:48] = img[:48]
    out_sl = apply_star_diffusion(
        img, strength=0.5, radius=10.0, threshold=0.25, sky_mask=sky_mask, stars_layer=stars_only
    )
    assert out_sl.shape == img.shape and np.isfinite(out_sl).all()


def test_work_gate_budget_oversized_and_cancel():
    """Cubre core/work_gate.py: límite de concurrencia, progreso con tarea gigante y cancelación."""
    from core.work_gate import WorkGate, estimate_frame_work_bytes

    est = estimate_frame_work_bytes(1000, 1000, channels=3, working_multiplier=3.5)
    assert est == 1000 * 1000 * 3 * 4 * 3.5

    mib = 1024 * 1024
    gate = WorkGate(limit_bytes=2 * mib)
    assert gate.limit_bytes == 2 * mib

    # Una tarea individual mayor al límite no debe provocar deadlock si held == 0
    with gate.hold(3 * mib):
        assert gate.held_bytes == 3 * mib
    assert gate.held_bytes == 0

    # Concurrencia acotada al presupuesto (3 tareas de 1 MiB con límite 2 MiB -> máx 2 MiB en vuelo)
    gate_conc = WorkGate(limit_bytes=2 * mib)

    def _worker():
        with gate_conc.hold(1 * mib):
            time.sleep(0.03)

    threads = [threading.Thread(target=_worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)
    assert gate_conc.max_observed_held <= 2 * mib
    assert gate_conc.max_observed_active <= 2

    # Cancelación mientras espera en el gate
    cancelled = threading.Event()
    with gate.hold(2 * mib):
        cancelled.set()
        with pytest.raises(InterruptedError):
            gate.acquire(1 * mib, cancel_check=cancelled.is_set)


def test_project_manager_stackloom_roundtrip(tmp_path):
    """Cubre core/project_manager.py: guardado/carga .stackloom ZIP único y máscara PNG 16-bit."""
    import zipfile
    from core.project_manager import ProjectManager

    pm = ProjectManager()
    pm.data["mode"] = "tracked_equatorial"
    pm.data["parameters"]["kappa"] = 2.75
    pm.data["light_frames"] = ["img_01.nef", "img_02.nef"]

    mask = np.linspace(0.0, 1.0, 32 * 40, dtype=np.float32).reshape(32, 40)
    proj_file = str(tmp_path / "sesion.stackloom")
    fake_cfg = {"masks_dir": str(tmp_path / "mascaras")}

    with patch("core.project_manager.load_config", return_value=fake_cfg):
        assert pm.save(proj_file, mask_array=mask) is True
        assert zipfile.is_zipfile(proj_file)
        assert not (tmp_path / "mascaras").exists()
        with zipfile.ZipFile(proj_file, "r") as zf:
            assert sorted(zf.namelist()) == ["mask.png", "session.json"]
        pm2 = ProjectManager()
        loaded_data, loaded_mask = pm2.load(proj_file)

    assert loaded_data["mode"] == "tracked_equatorial"
    assert loaded_data["parameters"]["kappa"] == 2.75
    assert loaded_data["mask_path"] == "mask.png"
    assert loaded_mask is not None and loaded_mask.shape == (32, 40)
    assert np.allclose(loaded_mask, mask, atol=1e-4)


def test_project_manager_stackloom_legacy_json_fallback(tmp_path):
    """Compatibilidad con sesiones .stackloom JSON legacy + PNG externo en masks_dir."""
    import cv2
    import json
    from core.project_manager import ProjectManager

    masks_dir = tmp_path / "mascaras"
    masks_dir.mkdir()
    mask = np.linspace(0.0, 1.0, 16 * 20, dtype=np.float32).reshape(16, 20)
    cv2.imwrite(str(masks_dir / "old_mask.png"), (mask * 65535.0).round().astype(np.uint16))

    legacy_file = tmp_path / "old.stackloom"
    legacy_file.write_text(
        json.dumps({"version": "1.2", "mode": "fixed_tripod", "mask_path": "mascaras/old_mask.png"}),
        encoding="utf-8",
    )

    pm = ProjectManager()
    with patch("core.project_manager.load_config", return_value={"masks_dir": str(masks_dir)}):
        loaded_data, loaded_mask = pm.load(str(legacy_file))

    assert loaded_data["mode"] == "fixed_tripod"
    assert loaded_mask is not None and np.allclose(loaded_mask, mask, atol=1e-4)


def test_modal_worker_cancellation_and_no_dialog_leak(qapp, tmp_path):
    """Verifica cancelación de run_callable_task_modal y ausencia de QProgressDialog huérfanos tras load_project."""
    import tifffile
    from gui.developer.async_worker import run_callable_task_modal
    from gui.tab_developer import DeveloperTab

    started = threading.Event()
    holder = type("H", (), {"_w": None})()

    def _cancellable_job(worker):
        started.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if worker.is_cancelled():
                raise InterruptedError("cancelled")
            time.sleep(0.01)
        return "done"

    def _cancel_when_started():
        if started.is_set() and holder._w is not None:
            holder._w.cancel()
        else:
            QTimer.singleShot(10, _cancel_when_started)

    QTimer.singleShot(10, _cancel_when_started)
    with pytest.raises(InterruptedError):
        run_callable_task_modal(None, _cancellable_job, pass_worker=True, worker_holder=(holder, "_w"))
    assert holder._w is None

    tab = DeveloperTab()
    try:
        img_path = str(tmp_path / "leak_check.tif")
        proj_path = str(tmp_path / "leak_check.devloom")
        tifffile.imwrite(img_path, np.full((32, 32, 3), 10000, dtype=np.uint16))
        tab.load_image_direct(img_path, auto_stretch=False)
        assert tab._do_save_project(proj_path) is True
        assert tab.load_project(proj_path) is True
        from PySide6.QtCore import QCoreApplication, QEvent
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()

        orphan_dialogs = [
            w for w in qapp.topLevelWidgets()
            if isinstance(w, QProgressDialog) and w.parent() is tab
        ]
        assert not orphan_dialogs, "QProgressDialog quedó vivo sin deleteLater() tras load_project"
    finally:
        close_widget(tab, qapp)
