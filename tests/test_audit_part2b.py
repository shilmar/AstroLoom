"""Tests unitarios y de UI headless para la Parte 2B de la auditoría (#18, #19, #22, #23)."""

from __future__ import annotations

import inspect
import os
import time
from unittest import mock

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ---------------------------------------------------------------------------
# #18 y #22 — MainWindow: pestañas 0 y 1 cargadas, 2..8 bajo demanda,
#             on_tab_deactivated() y cierre limpio
# ---------------------------------------------------------------------------


def test_mainwindow_eager_stacker_developer_and_lazy_secondary_tabs(qapp):
    from core import lens_profiles, onnx_runtime
    from gui.main_window import MainWindow

    win = MainWindow()
    try:
        # Dejar correr el event loop para verificar que NO hay precarga en segundo plano
        t_end = time.monotonic() + 0.35
        while time.monotonic() < t_end:
            qapp.processEvents()
            time.sleep(0.02)

        assert set(win._loaded_tabs.keys()) == {0, 1}, (
            f"Solo pestañas 0 y 1 deben cargarse al arrancar, se cargaron: {set(win._loaded_tabs.keys())}"
        )
        assert not hasattr(win, "_preload_queue")

        # Simular imagen cargada en Revelador + cachés globales pobladas
        dev = win._loaded_tabs[1]
        sentinel_img = np.zeros((16, 16, 3), dtype=np.float32)
        dev.image_32bit = sentinel_img
        onnx_runtime._SESSION_CACHE["dummy_model"] = object()  # type: ignore[assignment]
        lens_profiles._GRID_CACHE[("dummy",)] = object()

        # Cambiar al Revelador (1) y luego a Ajustes (8) bajo demanda
        win.tab_widget.setCurrentIndex(1)
        qapp.processEvents()
        win.tab_widget.setCurrentIndex(8)
        qapp.processEvents()

        assert 8 in win._loaded_tabs
        assert 2 not in win._loaded_tabs
        # Al salir del Revelador se limpian cachés recreables pero NO la imagen del usuario
        assert dev.image_32bit is sentinel_img
        assert len(onnx_runtime._SESSION_CACHE) == 0
        assert len(lens_profiles._GRID_CACHE) == 0
    finally:
        win.close()
        qapp.processEvents()


def test_viewer_tab_cleans_active_tasks_after_load(qapp, tmp_path):
    from gui.tab_viewer import ViewerTab

    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.full((32, 32, 3), 128, dtype=np.uint8))

    viewer = ViewerTab()
    try:
        viewer.load_file(str(img_path), slot="A")
        assert viewer._thread_pool.waitForDone(5000)
        qapp.processEvents()

        assert viewer._data_a is not None
        assert len(viewer._active_tasks) == 0
    finally:
        viewer.shutdown()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# #19 — Presupuesto de RAM en Undo/Redo y limpieza de _cache_starless_pre_img
# ---------------------------------------------------------------------------


def test_undo_stack_ram_budget_preserves_continuity_and_latest_heavy():
    from gui.developer.history_presets import HistoryPresetsMixin

    class DummyHistory(HistoryPresetsMixin):
        def __init__(self):
            self.MAX_UNDO_STEPS = 50
            self.MAX_UNDO_RAM_BYTES = 10_000  # 10 KB para test rápido
            self.undo_stack = []
            self.redo_stack = []

    h = DummyHistory()
    # 1. Pasos paramétricos livianos no se recortan por presupuesto RAM
    for i in range(10):
        h.undo_stack.append({"exposure": float(i)})
        h._trim_history_stacks()
    assert len(h.undo_stack) == 10

    # 2. Dos snapshots pesados de 6 KB (total 12 KB > 10 KB): expulsa el más antiguo + previos
    h.undo_stack.append({"type": "crop", "image_32bit": np.zeros(1500, dtype=np.float32)})  # 6 KB
    h._trim_history_stacks()
    assert len(h.undo_stack) == 11

    h.undo_stack.append({"exposure": 99.0})
    h.undo_stack.append({"type": "bg_extract", "image_32bit": np.zeros(1500, dtype=np.float32)})  # 6 KB
    h._trim_history_stacks()

    # Debe conservar el paso intermedio + el último snapshot pesado (6 KB <= 10 KB)
    assert len(h.undo_stack) == 2
    assert h.undo_stack[0] == {"exposure": 99.0}
    assert h.undo_stack[1]["type"] == "bg_extract"

    # 3. Un único snapshot > presupuesto se conserva para permitir Ctrl+Z del último cambio
    h.undo_stack.clear()
    h.undo_stack.append({"type": "crop", "image_32bit": np.zeros(5000, dtype=np.float32)})  # 20 KB > 10 KB
    h._trim_history_stacks()
    assert len(h.undo_stack) == 1

    # 4. Redo pesado se vacía antes de tocar undo_stack
    h.undo_stack = [{"type": "crop", "image_32bit": np.zeros(1500, dtype=np.float32)}]  # 6 KB
    h.redo_stack = [{"type": "bg_extract", "image_32bit": np.zeros(1500, dtype=np.float32)}]  # 6 KB
    h._trim_history_stacks()
    assert len(h.redo_stack) == 0
    assert len(h.undo_stack) == 1


def test_invalidate_pipeline_caches_clears_starless_pre_img():
    from gui.developer.render_engine import RenderMixin

    class DummyRender(RenderMixin):
        def __init__(self):
            self._cache_starless_pre_key = ("k",)
            self._cache_starless_pre_img = np.ones((8, 8, 3), dtype=np.float32)

        def _release_wgpu_resident(self):
            pass

    r = DummyRender()
    r._invalidate_pipeline_caches()
    assert r._cache_starless_pre_key is None
    assert r._cache_starless_pre_img is None


# ---------------------------------------------------------------------------
# #23 — Tope de paralelismo en exportación PSD
# ---------------------------------------------------------------------------


def test_psd_export_parallelism_is_capped():
    from gui.developer import io_project_manager

    src = inspect.getsource(io_project_manager)
    assert "min(4, len(tasks))" not in src
    assert "psd_workers = 1 if (h_full * w_full >= 30_000_000) else min(2, len(tasks))" in src
