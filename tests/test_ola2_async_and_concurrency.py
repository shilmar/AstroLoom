# tests/test_ola2_async_and_concurrency.py
"""Pruebas de regresión para la Ola 2 (desbloqueo UI Qt, progreso/cancelación y concurrencia)."""

import os
import sys
import threading
import time
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import tifffile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _spin_until(qapp, pred, timeout_s: float = 3.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return bool(pred())


def test_limit_opencv_threads_nested_restores_previous():
    from core.work_gate import limit_opencv_threads

    prev = int(cv2.getNumThreads())
    with limit_opencv_threads(1):
        assert int(cv2.getNumThreads()) == 1
        with limit_opencv_threads(1):
            assert int(cv2.getNumThreads()) == 1
        assert int(cv2.getNumThreads()) == 1
    assert int(cv2.getNumThreads()) == prev


def test_async_video_frame_writer_writes_all_frames_and_jpgs(tmp_path):
    from core.io_utils import AsyncVideoFrameWriter

    written = []

    class _FakeVW:
        def write(self, frame):
            written.append(int(frame[0, 0, 0]))

    w = AsyncVideoFrameWriter(_FakeVW(), maxsize=2, jpeg_quality=90)
    jpg_paths = []
    for i in range(5):
        fr = np.full((16, 16, 3), i * 10, dtype=np.uint8)
        jp = str(tmp_path / f"f_{i:02d}.jpg")
        jpg_paths.append(jp)
        w.write(fr, jp)
    w.close()

    assert written == [0, 10, 20, 30, 40]
    assert all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in jpg_paths)


def test_stream_stack_auto_progress_and_cancellation():
    from core.stacking.compositing import stream_stack_auto

    frames = [np.full((40, 20, 3), 0.25 + 0.01 * i, dtype=np.float32) for i in range(3)]
    progress_events = []

    out = stream_stack_auto(
        frames,
        (40, 20, 3),
        chunk_rows=10,
        progress_callback=lambda cur, tot: progress_events.append((cur, tot)),
    )
    assert out.shape == (40, 20, 3)
    assert progress_events == [(1, 4), (2, 4), (3, 4), (4, 4)]

    # Cancelación en mitad del apilado
    cancel_at = {"flag": False}
    seen_before_cancel = []

    def _on_prog(cur, tot):
        seen_before_cancel.append(cur)
        if cur >= 2:
            cancel_at["flag"] = True

    with pytest.raises(InterruptedError):
        stream_stack_auto(
            frames,
            (40, 20, 3),
            chunk_rows=10,
            progress_callback=_on_prog,
            cancel_check=lambda: cancel_at["flag"],
        )
    assert seen_before_cancel == [1, 2]


def test_substacking_calibration_honors_abort_flag(tmp_path):
    from core.substacking import run_rolling_substack

    f1 = str(tmp_path / "l1.tif")
    f2 = str(tmp_path / "l2.tif")
    d1 = str(tmp_path / "d1.tif")
    arr = np.full((32, 32, 3), 0.2, dtype=np.float32)
    tifffile.imwrite(f1, arr, photometric="rgb")
    tifffile.imwrite(f2, arr, photometric="rgb")
    tifffile.imwrite(d1, arr, photometric="rgb")

    with pytest.raises(InterruptedError):
        run_rolling_substack(
            files=[f1, f2],
            output_video_path=str(tmp_path / "out.mp4"),
            dark_files=[d1],
            abort_flag=lambda: True,
        )


def test_compose_meteor_shower_producer_consumer_groups_by_file(tmp_path, monkeypatch):
    from core.meteors import compositing as comp_mod
    from core.meteors.models import MeteorCandidate

    h, w = 80, 100
    base = np.full((h, w, 3), 0.10, dtype=np.float32)
    src = base.copy()
    cv2.line(src, (15, 20), (45, 20), (0.95, 0.95, 0.95), 2)
    cv2.line(src, (55, 55), (85, 55), (0.95, 0.95, 0.95), 2)
    p_shared = str(tmp_path / "shared_m.tif")
    tifffile.imwrite(p_shared, src, photometric="rgb")

    load_calls = []
    real_load = comp_mod._load_meteor_source_frame

    def _spy_load(fp, lens_cfg, last_loaded):
        load_calls.append(fp)
        return real_load(fp, lens_cfg, last_loaded)

    monkeypatch.setattr(comp_mod, "_load_meteor_source_frame", _spy_load)

    c1 = MeteorCandidate(
        id=1, frame_index=1, filepath=p_shared, filename="shared_m.tif",
        start_pt=(15.0, 20.0), end_pt=(45.0, 20.0), bbox=(13, 18, 47, 22),
        length_px=30.0, thickness_px=2.0, is_meteor=True,
    )
    c2 = MeteorCandidate(
        id=2, frame_index=1, filepath=p_shared, filename="shared_m.tif",
        start_pt=(55.0, 55.0), end_pt=(85.0, 55.0), bbox=(53, 53, 87, 57),
        length_px=30.0, thickness_px=2.0, is_meteor=True,
    )
    out = comp_mod.compose_meteor_shower_image(base, [c1, c2], {1: np.eye(3, dtype=np.float32)})
    assert len(load_calls) == 1
    assert float(np.max(out[17:23, 15:45])) > 0.5
    assert float(np.max(out[52:58, 55:85])) > 0.5


def test_lens_profile_widget_detect_from_image_async(qapp, tmp_path):
    from PIL import Image
    from core.lens_profiles import LensProfileManager
    from gui.widgets.lens_profile_widget import LensProfileWidget
    from tests.conftest import close_widget

    img_path = tmp_path / "sample_async.jpg"
    img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    ex = img.getexif()
    ex[0x010F] = "NIKON CORPORATION"
    ex[0x920A] = (24, 1)
    img.save(img_path, exif=ex)

    mgr = LensProfileManager(local_dir=tmp_path, acr_dirs=[], extra_local_dirs=[])
    w = LensProfileWidget(manager=mgr)
    events = []
    w.config_changed.connect(lambda: events.append(True))
    try:
        w.detect_from_image_async(str(img_path))
        assert _spin_until(qapp, lambda: len(events) >= 1)
        assert w._last_exif is not None
        assert "NIKON" in w._last_exif.make.upper()
    finally:
        close_widget(w, qapp)


def test_startrails_and_meteors_send_to_developer_async(qapp, tmp_path, monkeypatch):
    from gui.tab_startrails import StartrailsTab
    from gui.tab_meteors import MeteorTab
    from tests.conftest import close_widget

    monkeypatch.chdir(tmp_path)
    img = np.full((24, 32, 3), 0.35, dtype=np.float32)

    st_tab = StartrailsTab()
    mt_tab = MeteorTab()
    try:
        emitted_st = []
        st_tab.export_to_developer.connect(emitted_st.append)
        st_tab.final_startrail_img = img
        st_tab._on_send_to_developer_clicked()
        assert _spin_until(qapp, lambda: len(emitted_st) == 1)
        assert os.path.isfile(emitted_st[0])

        emitted_mt = []
        mt_tab.export_to_developer.connect(emitted_mt.append)
        mt_tab.composite_result = img
        mt_tab._on_send_to_developer_clicked()
        assert _spin_until(qapp, lambda: len(emitted_mt) == 1)
        assert os.path.isfile(emitted_mt[0])
    finally:
        close_widget(mt_tab, qapp)
        close_widget(st_tab, qapp)


def test_ai_horizon_worker_rectifies_lens_off_ui_thread(qapp, monkeypatch):
    from gui.ai_workers import AIHorizonWorker
    import core.lens_profiles as lp_mod
    import core.ai_horizon as ah_mod

    ui_tid = threading.get_ident()
    rectify_tids = []

    def _fake_rectify(arr, _cfg):
        rectify_tids.append(threading.get_ident())
        return arr.copy()

    def _fake_detect(arr, **_kw):
        return np.ones(arr.shape[:2], dtype=np.float32), "FakeAlgo"

    monkeypatch.setattr(lp_mod, "apply_lens_correction_to_frame", _fake_rectify)
    monkeypatch.setattr(ah_mod, "auto_detect_sky_mask", _fake_detect)

    done = []
    worker = AIHorizonWorker(
        image_rgb=np.full((32, 32, 3), 0.2, dtype=np.float32),
        lens_config={"lens_name": "TestLens"},
    )
    worker.finished_success.connect(lambda m, name: done.append((m, name)))
    worker.start()
    try:
        assert _spin_until(qapp, lambda: len(done) == 1)
        assert len(rectify_tids) == 1
        assert rectify_tids[0] != ui_tid
        assert worker.rectified_image is not None
    finally:
        worker.wait(1000)
