import json
import os
import sys
import zipfile
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.meteors import MeteorCandidate, save_meteor_session, load_meteor_session


def test_meteor_session_save_and_load_roundtrip(tmp_path):
    session_file = tmp_path / "perseids.meteorloom"
    ref_mask = np.zeros((32, 40), dtype=np.float32)
    ref_mask[:20, :] = 1.0  # cielo arriba, suelo abajo

    shared_mask_0 = np.ones((32, 40), dtype=np.float32)
    shared_mask_0[24:, :] = 0.0
    mask_4 = np.ones((32, 40), dtype=np.float32)
    mask_4[22:, :] = 0.0
    frame_masks = {
        0: shared_mask_0,
        1: shared_mask_0,
        2: shared_mask_0,
        3: shared_mask_0,
        4: mask_4,
    }

    cand = MeteorCandidate(
        id=1,
        frame_index=2,
        filepath="frame_002.nef",
        filename="frame_002.nef",
        bbox=(5, 5, 25, 20),
        start_pt=(5.0, 5.0),
        end_pt=(25.0, 20.0),
        length_px=25.0,
        reprojected_start=(5.0, 5.0),
        reprojected_end=(25.0, 20.0),
        is_meteor=True,
    )
    H = np.eye(3, dtype=np.float32)

    ok = save_meteor_session(
        str(session_file),
        {
            "files": ["a.nef", "b.nef"],
            "excluded_files": ["b.nef"],
            "ref_idx": 0,
            "scanned_files": ["a.nef", "b.nef"],
            "scanned_ref_idx": 0,
            "parameters": {"mount_mode": "star_tracker", "mask_mode": "every_4", "boost_flux": 1.5},
            "radiant_point": (12.5, 8.0),
            "candidates": [cand],
            "homographies": {0: H, 1: None},
            "astrometry": {
                "solved_poses": {0: np.eye(3, dtype=np.float64), 1: np.eye(3, dtype=np.float64)},
                "focal_px": 1200.0,
                "timestamps": {0: 1700000000.0, 1: 1700001800.0},
                "ref_idx": 0,
                "size_full": (40, 32),
            },
            "target_time_ts": 1700000900.0,
        },
        ref_mask=ref_mask,
        frame_masks=frame_masks,
    )
    assert ok
    assert session_file.exists()

    # Verificar contenedor ZIP único (.meteorloom) y deduplicación de PNGs (0..3 comparten máscara)
    assert zipfile.is_zipfile(session_file)
    assert not (tmp_path / "perseids_masks.zip").exists()
    assert not (tmp_path / "mascaras").exists()
    with zipfile.ZipFile(session_file, "r") as zf:
        assert sorted(zf.namelist()) == ["mask_f0000.png", "mask_f0004.png", "mask_ref.png", "session.json"]

    loaded, loaded_ref_mask, loaded_frame_masks = load_meteor_session(str(session_file))
    assert loaded["parameters"]["mount_mode"] == "star_tracker"
    assert loaded["parameters"]["mask_mode"] == "every_4"
    assert loaded["excluded_files"] == ["b.nef"]
    assert loaded["radiant_point"] == (12.5, 8.0)
    assert len(loaded["candidates"]) == 1
    assert loaded["candidates"][0].start_pt == (5.0, 5.0)
    assert np.allclose(loaded["homographies"][0], H)
    assert loaded["homographies"][1] is None
    assert loaded_ref_mask is not None and np.allclose(loaded_ref_mask, ref_mask, atol=1.0 / 255.0)
    assert set(loaded_frame_masks.keys()) == {0, 1, 2, 3, 4}
    assert np.allclose(loaded_frame_masks[2], shared_mask_0, atol=1.0 / 255.0)
    assert np.allclose(loaded_frame_masks[4], mask_4, atol=1.0 / 255.0)
    assert loaded["target_time_ts"] == pytest.approx(1700000900.0)
    assert loaded["astrometry"]["focal_px"] == pytest.approx(1200.0)
    assert loaded["astrometry"]["size_full"] == (40, 32)
    assert loaded["astrometry"]["timestamps"][1] == pytest.approx(1700001800.0)
    assert np.allclose(loaded["astrometry"]["solved_poses"][0], np.eye(3))


def test_load_meteor_session_legacy_json_plus_external_zip(tmp_path):
    """Compatibilidad con sesiones legacy: .meteorloom JSON plano + _masks.zip externo."""
    import cv2

    mask = np.ones((16, 20), dtype=np.float32)
    mask[10:, :] = 0.0
    ok, buf = cv2.imencode(".png", (mask * 255.0).astype(np.uint8))
    assert ok

    ext_zip = tmp_path / "legacy_masks.zip"
    with zipfile.ZipFile(ext_zip, "w") as zf:
        zf.writestr("mask_ref.png", buf.tobytes())

    legacy_file = tmp_path / "legacy.meteorloom"
    legacy_file.write_text(
        json.dumps(
            {
                "session_type": "meteors",
                "version": "1.1",
                "files": ["a.nef"],
                "masks_zip": "legacy_masks.zip",
                "mask_path": "mask_ref.png",
                "frame_masks": {"0": "mask_ref.png"},
            }
        ),
        encoding="utf-8",
    )

    loaded, ref_mask, frame_masks = load_meteor_session(str(legacy_file))
    assert loaded["files"] == ["a.nef"]
    assert ref_mask is not None and np.allclose(ref_mask, mask, atol=1.0 / 255.0)
    assert 0 in frame_masks and np.allclose(frame_masks[0], mask, atol=1.0 / 255.0)


def test_load_meteor_session_rejects_stacker_project(tmp_path):
    bad_file = tmp_path / "stacker.stackloom"
    bad_file.write_text(json.dumps({"version": "1.2", "mode": "fixed_tripod"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_meteor_session(str(bad_file))


def test_star_tracker_skips_homographies_and_computes_every_4_masks(tmp_path):
    from gui.tab_meteors import MeteorWorker

    files = [str(tmp_path / f"f{i}.tif") for i in range(5)]
    fake_img = np.zeros((20, 20, 3), dtype=np.float32)

    ai_calls = []

    def fake_auto_mask(img, feather_radius=7, threshold=0.5):
        idx = len(ai_calls)
        ai_calls.append(idx)
        m = np.full((20, 20), 0.25 * (idx + 1), dtype=np.float32)
        return m, "mock"

    worker = MeteorWorker(
        "scan_meteors",
        {
            "files": files,
            "ref_idx": 1,
            "mount_mode": "star_tracker",
            "mask_mode": "every_4",
            "ground_mask": None,
        },
    )

    emitted = []
    worker.task_finished.connect(lambda res, t: emitted.append((res, t)))

    with (
        patch("gui.tab_meteors.load_fast_meteor_frame", return_value=(fake_img, 1.0)),
        patch("gui.tab_meteors.ThreadSafeFrameCache.get_or_load", return_value=(fake_img, 1.0)),
        patch("core.ai_horizon.auto_detect_sky_mask", side_effect=fake_auto_mask),
        patch("gui.tab_meteors.detect_streaks_in_frame", return_value=[]),
        patch("gui.tab_meteors.resolve_meteor_homographies") as mock_resolve,
    ):
        worker._run_scan()

    mock_resolve.assert_not_called()
    assert len(ai_calls) == 3  # keyframes 0, 4 + ref_idx 1
    assert len(emitted) == 1
    res, task = emitted[0]
    assert task == "scan_meteors"
    assert all(v is None for v in res["homographies"].values())
    assert set(res["frame_masks"].keys()) == {0, 1, 2, 3, 4}
    # Frame 2 y 3 reutilizan la máscara del keyframe 0; ref_idx=1 tiene la suya propia
    assert res["frame_masks"][2] is res["frame_masks"][0]
    assert res["ref_mask"] is res["frame_masks"][1]


def test_star_tracker_reuses_cached_masks_without_recomputing(tmp_path):
    from gui.tab_meteors import MeteorWorker

    files = [str(tmp_path / f"f{i}.tif") for i in range(4)]
    fake_img = np.zeros((20, 20, 3), dtype=np.float32)
    cached = {i: np.full((20, 20), 0.5, dtype=np.float32) for i in range(4)}

    worker = MeteorWorker(
        "scan_meteors",
        {
            "files": files,
            "ref_idx": 0,
            "mount_mode": "star_tracker",
            "mask_mode": "every_4",
            "cached_frame_masks": cached,
        },
    )

    emitted = []
    worker.task_finished.connect(lambda res, t: emitted.append((res, t)))

    with (
        patch("gui.tab_meteors.load_fast_meteor_frame", return_value=(fake_img, 1.0)),
        patch("gui.tab_meteors.ThreadSafeFrameCache.get_or_load", return_value=(fake_img, 1.0)),
        patch("core.ai_horizon.auto_detect_sky_mask") as mock_ai,
        patch("gui.tab_meteors.detect_streaks_in_frame", return_value=[]),
    ):
        worker._run_scan()

    mock_ai.assert_not_called()
    assert len(emitted) == 1
    assert emitted[0][0]["frame_masks"] == cached

