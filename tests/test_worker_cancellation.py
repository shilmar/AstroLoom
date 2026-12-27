import os
import sys
import threading
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from gui.ai_workers import AIHorizonWorker, AIDenoiseWorker, StarNetWorker
from gui.tab_startrails import StartrailWorker
from gui.tab_meteors import MeteorWorker


def _run_and_cancel_qthread(qapp, worker, started_evt: threading.Event, success_sig, cancelled_sig):
    finished_called = []
    cancelled_called = []
    errors_called = []
    success_sig.connect(lambda *_: finished_called.append(True))
    cancelled_sig.connect(lambda *_: cancelled_called.append(True))
    err_sig = getattr(worker, "error_occurred", None) or getattr(worker, "error", None)
    if err_sig is not None:
        err_sig.connect(lambda msg: errors_called.append(msg))

    worker.start()
    assert started_evt.wait(timeout=3.0), "El QThread no arrancó a tiempo"
    worker.cancel()
    assert worker.wait(3000), "El QThread no finalizó tras cancel()"
    qapp.processEvents()

    assert len(finished_called) == 0, "No debe emitirse señal de éxito tras cancelar"
    assert len(errors_called) == 0, f"No debe emitirse error tras cancelar: {errors_called}"
    assert len(cancelled_called) >= 1, "Debe emitirse cancelled() al abortar en QThread"


def test_ai_horizon_worker_qthread_cancellation(qapp, monkeypatch):
    """Verifica cancelación cooperativa real en QThread para AIHorizonWorker."""
    import core.ai_horizon as ai_horizon_mod

    started = threading.Event()

    def fake_detect(*args, cancel_check=None, **kwargs):
        assert cancel_check is not None, "AIHorizonWorker debe pasar cancel_check"
        started.set()
        deadline = threading.Event()
        while not cancel_check():
            deadline.wait(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(ai_horizon_mod, "auto_detect_sky_mask", fake_detect)
    worker = AIHorizonWorker(np.zeros((32, 32, 3), dtype=np.float32), force_algorithmic=True)
    _run_and_cancel_qthread(qapp, worker, started, worker.finished_success, worker.cancelled)


def test_starnet_worker_qthread_cancellation(qapp, monkeypatch):
    """Verifica cancelación cooperativa real en QThread para StarNetWorker."""
    import gui.ai_workers as ai_workers_mod

    started = threading.Event()

    def fake_starnet(*args, cancel_check=None, **kwargs):
        started.set()
        deadline = threading.Event()
        while not (cancel_check and cancel_check()):
            deadline.wait(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(ai_workers_mod, "run_starnet_onnx", fake_starnet)
    worker = StarNetWorker(np.zeros((32, 32, 3), dtype=np.float32))
    _run_and_cancel_qthread(qapp, worker, started, worker.finished_success, worker.cancelled)


def test_ai_denoise_worker_qthread_cancellation(qapp, monkeypatch):
    """Verifica cancelación cooperativa real en QThread para AIDenoiseWorker."""
    import core.ai_denoise as ai_denoise_mod

    started = threading.Event()

    def fake_denoise(*args, cancel_check=None, **kwargs):
        started.set()
        deadline = threading.Event()
        while not (cancel_check and cancel_check()):
            deadline.wait(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(ai_denoise_mod, "run_nafnet_tiled_inference", fake_denoise)
    worker = AIDenoiseWorker(np.zeros((32, 32, 3), dtype=np.float32))
    _run_and_cancel_qthread(qapp, worker, started, worker.finished_success, worker.cancelled)


def test_startrail_worker_qthread_cancellation(qapp, monkeypatch):
    """Verifica cancelación cooperativa real en QThread para StartrailWorker."""
    import gui.tab_startrails as startrails_mod

    started = threading.Event()

    def fake_generate(*args, abort_flag=None, **kwargs):
        started.set()
        deadline = threading.Event()
        while not (abort_flag and abort_flag()):
            deadline.wait(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(startrails_mod, "generate_startrail", fake_generate)
    worker = StartrailWorker(params={"files": ["a.tif", "b.tif"], "mode": "max"})
    _run_and_cancel_qthread(qapp, worker, started, worker.task_finished, worker.cancelled)


def test_meteor_worker_qthread_cancellation(qapp, monkeypatch):
    """Verifica cancelación cooperativa real en QThread para MeteorWorker (comprueba _is_cancelled)."""
    import core.meteors as core_meteors_mod
    import gui.tab_meteors as meteors_mod

    started = threading.Event()
    worker = MeteorWorker(task_type="scan_meteors", params={"files": ["a.tif", "b.tif"]})

    def fake_load(path):
        return np.zeros((32, 32, 3), dtype=np.float32), 1.0

    def fake_detect(*args, **kwargs):
        started.set()
        deadline = threading.Event()
        while not worker._is_cancelled:
            deadline.wait(0.01)
        return []

    monkeypatch.setattr(meteors_mod, "load_fast_meteor_frame", fake_load)
    monkeypatch.setattr(core_meteors_mod, "load_fast_meteor_frame", fake_load)
    monkeypatch.setattr(meteors_mod, "detect_streaks_in_frame", fake_detect)
    _run_and_cancel_qthread(qapp, worker, started, worker.task_finished, worker.cancelled)
