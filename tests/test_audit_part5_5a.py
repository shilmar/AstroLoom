"""Tests de verificación para la Auditoría Parte 5.5a:
- `BaseCancelableWorker` y `stop_qthread_safe` (`gui/base_worker.py`)
- Cero subclases de `QThread` en `gui/` sombreando `QThread.finished`
- Contrato `shutdown()` en las 9 pestañas e invocación desde `MainWindow.closeEvent`.
"""

from __future__ import annotations

import ast
import pathlib
import threading
import time

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QCloseEvent

from gui.base_worker import BaseCancelableWorker, _DETACHED_WORKERS, stop_qthread_safe
from gui.eclipse_worker import EclipseWorker
from gui.tab_eclipse import EclipseTab
from gui.tab_eclipse_collage import EclipseAnalysisWorker, EclipseCollageTab
from gui.tab_developer import DeveloperTab
from gui.tab_meteors import MeteorTab, MeteorWorker
from gui.tab_panorama import PanoramaStitchWorker, PanoramaTab
from gui.tab_settings import SettingsTab
from gui.tab_stacker import StackerTab
from gui.tab_startrails import StartrailsTab, StartrailWorker
from gui.tab_viewer import ViewerTab
from gui.widgets.series_table_widget import MetadataScanWorker


def test_no_qthread_subclass_shadows_finished_signal():
    gui_root = pathlib.Path(__file__).resolve().parents[1] / "gui"
    offenders: list[str] = []
    for py_file in sorted(gui_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = {
                b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
                for b in node.bases
            }
            if not (bases & {"QThread", "BaseCancelableWorker"}):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id == "finished":
                            offenders.append(f"{py_file.relative_to(gui_root)}:{node.name}")
    assert offenders == [], f"QThread subclasses shadowing QThread.finished: {offenders}"


def test_six_migrated_workers_inherit_base_and_expose_task_finished():
    workers = (
        EclipseWorker,
        EclipseAnalysisWorker,
        MeteorWorker,
        PanoramaStitchWorker,
        StartrailWorker,
        MetadataScanWorker,
    )
    for cls in workers:
        assert issubclass(cls, BaseCancelableWorker), f"{cls.__name__} must inherit BaseCancelableWorker"
        assert hasattr(cls, "task_finished"), f"{cls.__name__} missing task_finished signal"
        assert "finished" not in cls.__dict__, f"{cls.__name__} must not shadow QThread.finished"


def test_stop_qthread_safe_cancels_cooperative_and_detaches_slow_thread(qapp):
    # 1. Worker cooperativo que termina rápido al cancelar
    started_fast = threading.Event()

    class _FastWorker(BaseCancelableWorker):
        task_finished = Signal(str)

        def run(self):
            started_fast.set()
            while not self.is_cancelled():
                time.sleep(0.01)

    fast = _FastWorker()
    fast.start()
    assert started_fast.wait(2.0)
    assert fast.cancel_and_wait(timeout_ms=1000) is True
    assert not fast.isRunning()

    # 2. Worker lento que ignora cancelación más allá del timeout: debe desvincularse sin abortar
    started_slow = threading.Event()
    release_slow = threading.Event()

    class _SlowWorker(BaseCancelableWorker):
        def run(self):
            started_slow.set()
            release_slow.wait(5.0)

    parent = QObject()
    slow = _SlowWorker(parent=parent)
    slow.start()
    assert started_slow.wait(2.0)

    stopped_immediately = stop_qthread_safe(slow, timeout_ms=30)
    assert stopped_immediately is False
    assert slow.parent() is None
    assert slow in _DETACHED_WORKERS

    # Destruir el padre mientras el hilo sigue vivo no debe fallar
    del parent
    qapp.processEvents()

    release_slow.set()
    assert slow.wait(2000)
    deadline = time.monotonic() + 2.0
    while slow in _DETACHED_WORKERS and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert slow not in _DETACHED_WORKERS


def test_all_tabs_define_shutdown_and_main_window_invokes_them(qapp):
    tab_classes = (
        StackerTab,
        DeveloperTab,
        EclipseTab,
        EclipseCollageTab,
        StartrailsTab,
        MeteorTab,
        PanoramaTab,
        ViewerTab,
        SettingsTab,
    )
    for cls in tab_classes:
        assert callable(getattr(cls, "shutdown", None)), f"{cls.__name__} missing shutdown()"

    from gui.main_window import MainWindow

    called: list[str] = []

    class _DummyTab:
        def __init__(self, name: str):
            self.name = name

        def shutdown(self) -> None:
            called.append(self.name)

    class _DummyWin:
        def __init__(self):
            self._loaded_tabs = {0: _DummyTab("stacker"), 2: _DummyTab("eclipse")}
            self._update_worker = None
            self.cleaned = False

        def _cleanup_temp_files(self) -> None:
            self.cleaned = True

    win = _DummyWin()
    ev = QCloseEvent()
    MainWindow.closeEvent(win, ev)
    assert ev.isAccepted()
    assert called == ["stacker", "eclipse"]
    assert win.cleaned is True
