"""Pruebas de detección, clasificación, vista compuesta y exportación PSD de meteoros."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_synthetic_meteor_frames(tmp_path):
    f1 = str(tmp_path / "frame_001.tif")
    f2 = str(tmp_path / "frame_002.tif")
    f3 = str(tmp_path / "frame_003.tif")

    base = np.zeros((400, 600, 3), dtype=np.uint16)
    for sy, sx in [(50, 100), (120, 300), (250, 450), (80, 520), (320, 150), (200, 200), (350, 350)]:
        base[max(0, sy - 2) : min(400, sy + 3), max(0, sx - 2) : min(600, sx + 3)] = 40000

    tifffile.imwrite(f1, base)
    f2_img = base.copy()
    cv2.line(f2_img, (150, 150), (280, 280), (62000, 60000, 58000), 2)
    tifffile.imwrite(f2, f2_img)
    tifffile.imwrite(f3, base)
    return base, [f1, f2, f3]


def test_meteor_table_scan_fuse_and_highlight(qapp, tmp_path):
    from gui.tab_meteors import MeteorCandidate, MeteorTab, MeteorWorker

    base, files = _make_synthetic_meteor_frames(tmp_path)
    tab = MeteorTab()
    try:
        # 1. Ingesta y columnas de la tabla de tomas
        tab.add_series_files(files)
        assert tab.table_files.rowCount() == 3

        col_ref = tab.table_widget_files.col_ref
        col_name = tab.table_widget_files.col_name
        col_time = tab.table_widget_files.col_time
        for r in range(3):
            ref_txt = tab.table_files.item(r, col_ref).text()
            fn_txt = tab.table_files.item(r, col_name).text()
            time_txt = tab.table_files.item(r, col_time).text()
            assert len(fn_txt) > 0
            assert len(time_txt) > 0
            assert ref_txt == ("● REF" if r == 0 else "")

        # 2. Escaneo paralelo
        worker = MeteorWorker(
            "scan_meteors",
            {
                "files": files,
                "ref_idx": 0,
                "sensitivity_sigma": 3.0,
                "min_length_px": 15.0,
                "max_length_px": 2000.0,
                "filter_airplanes": True,
                "radiant_tolerance_deg": 10.0,
            },
        )
        scan_result = None

        def _on_finished(res, _task_type):
            nonlocal scan_result
            scan_result = res

        worker.finished.connect(_on_finished)
        worker.run()
        assert scan_result is not None

        cands = scan_result["candidates"]
        assert len(cands) >= 1
        assert cands[0].line_continuity >= 0.70

        tab.candidates = cands
        tab.homographies_map = scan_result["homographies"]
        tab.radiant_point = scan_result["radiant_pt"]
        tab._refresh_cull_table()
        assert tab.table_cull.rowCount() == len(cands)

        # 3. Fusión y alternancia de vista
        assert not tab.btn_view_composite.isEnabled()
        fuse_worker = MeteorWorker(
            "fuse_meteors",
            {
                "base_img": base.astype(np.float32) / 65535.0,
                "candidates": tab.candidates,
                "homographies": tab.homographies_map,
                "boost_flux": 1.0,
                "include_sporadics": tab.chk_include_sporadics.isChecked(),
                "ground_mask": None,
            },
        )
        fuse_worker.finished.connect(lambda res, _t: setattr(tab, "dummy_fused", res))
        fuse_worker.run()
        assert hasattr(tab, "dummy_fused")

        tab._on_worker_finished(tab.dummy_fused, "fuse_meteors")
        assert tab.btn_view_composite.isEnabled()
        assert tab.btn_view_composite.isChecked()
        assert tab.composite_result is not None
        assert "Compuesto final" in tab.lbl_view_status.text()

        tab.table_cull.selectRow(0)
        assert tab.btn_view_composite.isChecked()
        assert tab.current_preview_img is tab.composite_result

        tab.btn_view_composite.setChecked(False)
        assert "Toma" in tab.lbl_view_status.text()
        tab.btn_view_composite.setChecked(True)
        assert "Compuesto final" in tab.lbl_view_status.text()

        # 4. Resaltado múltiple en distintos fotogramas
        tab.chk_highlight_all.setChecked(True)
        assert len(tab.canvas.highlight_streaks_multi) == len(tab.candidates)
        tab.chk_highlight_all.setChecked(False)
        assert len(tab.canvas.highlight_streaks_multi) == 0

        cand_a = MeteorCandidate(
            id=10, frame_index=0, filename="f1.tif", filepath="f1.tif",
            start_pt=(10, 10), end_pt=(50, 50), bbox=(5, 5, 55, 55),
            length_px=56.0, angle_deg=45.0, thickness_px=2.0, peak_flux=1.0, mean_flux=0.5,
            line_continuity=1.0, is_meteor=True, reprojected_start=(10, 10), reprojected_end=(50, 50),
        )
        cand_b = MeteorCandidate(
            id=11, frame_index=1, filename="f2.tif", filepath="f2.tif",
            start_pt=(100, 100), end_pt=(150, 150), bbox=(95, 95, 155, 155),
            length_px=70.0, angle_deg=45.0, thickness_px=2.0, peak_flux=1.0, mean_flux=0.5,
            line_continuity=1.0, is_meteor=True, reprojected_start=(105, 105), reprojected_end=(155, 155),
        )
        cand_c = MeteorCandidate(
            id=12, frame_index=2, filename="f3.tif", filepath="f3.tif",
            start_pt=(200, 200), end_pt=(250, 250), bbox=(195, 195, 255, 255),
            length_px=70.0, angle_deg=45.0, thickness_px=2.0, peak_flux=1.0, mean_flux=0.5,
            line_continuity=1.0, is_meteor=False, is_airplane=True, reprojected_start=(205, 205), reprojected_end=(255, 255),
        )
        tab.candidates = [cand_a, cand_b, cand_c]
        tab._refresh_cull_table()
        tab.chk_highlight_all.setChecked(True)
        assert len(tab.canvas.highlight_streaks_multi) == 2
        assert {r["id"] for r in tab.canvas.highlight_streaks_multi} == {10, 11}
        tab.chk_highlight_all.setChecked(False)
        assert len(tab.canvas.highlight_streaks_multi) == 0
    finally:
        tab.close()
        tab.deleteLater()
        qapp.processEvents()


def test_meteor_airplane_beacon_discrimination():
    from core.meteors import detect_streaks_in_frame

    h_p, w_p = 350, 350
    bg_p = np.zeros((h_p, w_p, 3), dtype=np.float32)
    bg_p[..., 0], bg_p[..., 1], bg_p[..., 2] = 0.035, 0.045, 0.075

    plane_frame = bg_p.copy()
    cv2.line(plane_frame, (100, 80), (140, 280), (0.035, 0.125, 0.075), 2)
    for py, px in zip(np.linspace(80, 280, 10), np.linspace(104, 144, 10)):
        cv2.circle(plane_frame, (int(round(px)), int(round(py))), 3, (0.135, 0.045, 0.075), -1)

    plane_cands = detect_streaks_in_frame(
        img_curr=plane_frame,
        img_bg=bg_p,
        filepath="airplane_test.tif",
        frame_idx=0,
        sensitivity_sigma=3.0,
        min_length_px=20.0,
    )
    assert len(plane_cands) >= 1
    assert plane_cands[0].is_airplane is True
    assert plane_cands[0].is_meteor is False


def test_meteor_layered_psd_export(tmp_path):
    from core.meteors import export_meteor_layered_psd
    from gui.tab_meteors import MeteorCandidate

    base = np.zeros((120, 160, 3), dtype=np.float32)
    cand = MeteorCandidate(
        id=1, frame_index=0, filename="f1.tif", filepath="f1.tif",
        start_pt=(20, 20), end_pt=(80, 80), bbox=(15, 15, 85, 85),
        length_px=84.8, angle_deg=45.0, thickness_px=2.0, peak_flux=0.9, mean_flux=0.4,
        line_continuity=1.0, is_meteor=True, reprojected_start=(20, 20), reprojected_end=(80, 80),
    )
    psd_path = str(tmp_path / "test_output.psd")
    psd_ok = export_meteor_layered_psd(
        output_path=psd_path,
        base_image=base,
        candidates=[cand],
        homographies_map={0: np.eye(3, dtype=np.float32)},
        boost_flux=1.0,
    )
    assert psd_ok is True
    assert os.path.isfile(psd_path) and os.path.getsize(psd_path) > 1000
