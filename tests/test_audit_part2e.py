"""Tests Parte 2E (#27 Qt): timeline coalescido, QSS del slider y cargas fuera del hilo UI."""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pump(qapp, cond, timeout=3.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end and not cond():
        qapp.processEvents()
        time.sleep(0.005)
    return cond()


def test_timeline_metadata_updates_are_coalesced(qapp, monkeypatch):
    from gui.widgets.session_timeline_widget import SessionTimelineWidget

    n = 300
    files = [f"f{i}.cr2" for i in range(n)]
    w = SessionTimelineWidget(mode="startrails")
    w.set_data(files)

    calls = {"gaps": 0}
    real = w._recompute_gaps

    def counting():
        calls["gaps"] += 1
        real()

    monkeypatch.setattr(w, "_recompute_gaps", counting)

    base = 1_700_000_000.0
    for i, p in enumerate(files):
        # Hueco artificial tras la toma 150
        ts = base + i * 10.0 + (600.0 if i > 150 else 0.0)
        w.update_item_metadata(p, {"timestamp": ts, "exp": 5.0})

    assert calls["gaps"] == 0  # nada recalculado de forma síncrona por toma
    gaps = w.get_gaps()  # el getter fuerza el volcado pendiente
    assert calls["gaps"] == 1
    assert len(gaps) == 1
    assert gaps[0]["from_idx"] == 150 and gaps[0]["to_idx"] == 151


def test_timeline_timer_flush_and_unknown_path(qapp):
    from gui.widgets.session_timeline_widget import SessionTimelineWidget

    w = SessionTimelineWidget(mode="general")
    w.set_data(["a.tif", "b.tif", "c.tif", "d.tif"])
    w.update_item_metadata("no_existe.tif", {"timestamp": 1.0})  # sin efecto ni excepción
    for i, p in enumerate(["a.tif", "b.tif", "c.tif", "d.tif"]):
        w.update_item_metadata(p, {"timestamp": 1_700_000_000.0 + i * 5.0 + (500.0 if i == 3 else 0.0), "exp": 2.0})
    assert _pump(qapp, lambda: not w._derived_dirty)
    assert len(w._gaps) == 1


def test_precision_slider_restyles_only_when_modified_state_changes(qapp):
    from gui.widgets.precision_slider import PrecisionSliderRow as PrecisionSlider

    s = PrecisionSlider("Test", 0, 100, 50)
    s.slider.setValue(50)  # estado inicial: valor por defecto
    count = {"n": 0}
    real = s.lbl_title.setStyleSheet

    def counting(css):
        count["n"] += 1
        real(css)

    s.lbl_title.setStyleSheet = counting  # type: ignore[method-assign]
    s.slider.setValue(60)  # default -> modificado: 1 re-estilo
    after_first = count["n"]
    for v in range(61, 90):
        s.slider.setValue(v)
    assert count["n"] == after_first == 1
    s.slider.setValue(50)  # vuelve al default: 1 re-estilo más
    assert count["n"] == 2


def test_run_latest_wins_off_ui_thread_and_discards_stale(qapp):
    from gui.base_worker import run_latest_wins

    owner = QWidget()
    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    results: list[str] = []
    errors: list[str] = []
    gate = threading.Event()

    def slow():
        worker_tids.append(threading.get_ident())
        gate.wait(2.0)
        return "viejo"

    def fast():
        worker_tids.append(threading.get_ident())
        return "nuevo"

    run_latest_wins(owner, "k", slow, results.append, errors.append)
    run_latest_wins(owner, "k", fast, results.append, errors.append)
    assert _pump(qapp, lambda: "nuevo" in results)
    gate.set()
    time.sleep(0.2)
    qapp.processEvents()

    assert results == ["nuevo"]  # el resultado obsoleto se descarta
    assert all(t != main_tid for t in worker_tids)

    def boom():
        raise RuntimeError("fallo de lectura")

    run_latest_wins(owner, "e", boom, results.append, errors.append)
    assert _pump(qapp, lambda: bool(errors))
    assert "fallo de lectura" in errors[0]


def test_stacker_reference_preview_loads_async(qapp, tmp_path, monkeypatch):
    import cv2
    from gui.stacker import files_culling

    p = tmp_path / "ref.png"
    cv2.imwrite(str(p), np.full((24, 32, 3), 100, dtype=np.uint8))

    tids: list[int] = []
    real = files_culling.load_image_as_float32

    def spy(path, *a, **k):
        tids.append(threading.get_ident())
        return real(path, *a, **k)

    monkeypatch.setattr(files_culling, "load_image_as_float32", spy)

    class Dummy(files_culling.FilesCullingMixin if hasattr(files_culling, "FilesCullingMixin") else object):
        pass

    mixin_cls = next(
        c for c in vars(files_culling).values()
        if isinstance(c, type) and hasattr(c, "load_frame_to_canvas") and c.__module__ == files_culling.__name__
    )

    shown = []

    class Host(QWidget):
        load_frame_to_canvas = mixin_cls.load_frame_to_canvas
        _display_ref_image = lambda self, img: shown.append(img.shape)  # noqa: E731

        def log_message(self, *_):
            pass

    host = Host()
    host.load_frame_to_canvas(str(p))
    assert _pump(qapp, lambda: bool(shown))
    assert shown[0] == (24, 32, 3)
    assert tids and tids[0] != threading.get_ident()
