"""Fixtures y utilidades compartidas para la suite de pruebas de AstroLoom."""
from __future__ import annotations

import os
import sys
import time
from typing import Callable

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def wait_until(predicate: Callable[[], bool], timeout_s: float = 5.0, app=None) -> bool:
    """Bombea eventos de Qt hasta que predicate() sea True o venza timeout_s."""
    from PySide6.QtWidgets import QApplication

    qt_app = app or QApplication.instance()
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        if qt_app is not None:
            qt_app.processEvents()
        time.sleep(0.01)
    if qt_app is not None:
        qt_app.processEvents()
    return True


def close_widget(widget, app=None) -> None:
    """Cierra un widget/diálogo Qt de forma segura liberando temporizadores y DeferredDelete."""
    if widget is None:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    qt_app = app or QApplication.instance()
    # Si es MainWindow con DeveloperTab sucio, evitar que closeEvent abra un QMessageBox modal en teardown
    loaded = getattr(widget, "_loaded_tabs", None)
    if isinstance(loaded, dict):
        dev = loaded.get(1)
        if dev is not None and hasattr(dev, "_check_unsaved_changes"):
            dev._check_unsaved_changes = lambda: True

    try:
        widget.close()
    except Exception:
        pass
    try:
        widget.deleteLater()
    except Exception:
        pass
    if qt_app is not None:
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qt_app.processEvents()


@pytest.fixture(autouse=True)
def _flush_qt_deferred_deletes():
    """Garantiza limpieza de objetos Qt diferidos y ThreadPool al terminar cada test."""
    yield
    try:
        from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        QThreadPool.globalInstance().waitForDone(2000)
    except Exception:
        pass
