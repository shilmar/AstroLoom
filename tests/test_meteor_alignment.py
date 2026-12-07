import os
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.meteors import (
    MeteorCandidate,
    _is_suspicious_static_homography,
    extract_sky_mask,
    homography_from_so3,
    predict_so3_from_timestamps,
    rebase_meteor_homographies,
    resolve_meteor_homographies,
)


class _DummyCache:
    def __init__(self, frames):
        self.frames = frames

    def get_or_load(self, fp):
        return self.frames[fp], 2.0


class TestMeteorAlignment(unittest.TestCase):
    def test_homography_from_so3_pure_roll(self):
        theta = np.deg2rad(10.0)
        R, _ = cv2.Rodrigues(np.array([0.0, 0.0, theta]))
        H = homography_from_so3(R, focal_px=2000.0, width=1000, height=800)
        self.assertIsNotNone(H)
        pt = np.array([[[600.0, 400.0]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, H)[0, 0]
        exp_x = 500.0 + 100.0 * np.cos(theta)
        exp_y = 400.0 + 100.0 * np.sin(theta)
        self.assertAlmostEqual(float(out[0]), exp_x, places=2)
        self.assertAlmostEqual(float(out[1]), exp_y, places=2)

    def test_predict_so3_from_timestamps_interpolates_and_extrapolates(self):
        axis = np.array([0.3, -0.5, 0.8], dtype=np.float64)
        axis /= np.linalg.norm(axis)
        omega = axis * np.deg2rad(15.041 / 3600.0)  # sidereal rate

        R0 = np.eye(3, dtype=np.float64)
        R120, _ = cv2.Rodrigues(omega * 120.0)
        R60_true, _ = cv2.Rodrigues(omega * 60.0)
        R180_true, _ = cv2.Rodrigues(omega * 180.0)

        poses = {0: R0, 2: R120}
        ts = {0: 1000.0, 1: 1060.0, 2: 1120.0, 3: 1180.0}

        R60_pred = predict_so3_from_timestamps(poses, ts, ref_idx=0, target_idx=1)
        R180_pred = predict_so3_from_timestamps(poses, ts, ref_idx=0, target_idx=3)
        self.assertIsNotNone(R60_pred)
        self.assertIsNotNone(R180_pred)
        self.assertTrue(np.allclose(R60_pred, R60_true, atol=1e-6))
        self.assertTrue(np.allclose(R180_pred, R180_true, atol=1e-6))

    def test_extract_sky_mask_polarity(self):
        m = np.zeros((40, 40), dtype=np.uint8)
        m[:20, :] = 255  # top is bright (sky=1)
        sky1 = extract_sky_mask(m, (40, 40), erode_px=0)
        self.assertEqual(int(sky1[5, 5]), 1)
        self.assertEqual(int(sky1[35, 5]), 0)

        m_inv = 255 - m  # top is dark (inverted mask, sky still top)
        sky2 = extract_sky_mask(m_inv, (40, 40), erode_px=0)
        self.assertEqual(int(sky2[5, 5]), 1)
        self.assertEqual(int(sky2[35, 5]), 0)

    def test_resolve_meteor_homographies_chained_fallback(self):
        img = np.zeros((100, 100, 3), dtype=np.float32)
        files = ["f0.nef", "f1.nef", "f2.nef"]
        cache = _DummyCache({f: img for f in files})

        H10 = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        H21 = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        def fake_direct(img_target, img_ref=None, ref_asterisms=None, scale_factor=1.0):
            # Fail direct 2->0, succeed 1->0 and 2->1
            if ref_asterisms is not None:
                return None
            return H21 if img_target is img else None

        call_count = {"n": 0}

        def fake_direct_ordered(img_target, img_ref=None, ref_asterisms=None, scale_factor=1.0, ground_mask=None):
            call_count["n"] += 1
            if ref_asterisms is not None:
                return None  # Tier 2 direct fails
            # Tier 3: first step 2->1, second step 1->0
            return H21 if call_count["n"] == 2 else H10

        with patch("core.plate_solver.HAS_RUST_PLATE_SOLVER", False), \
             patch("core.meteors.compute_frame_homography_to_ref", side_effect=fake_direct_ordered):
            hmap = resolve_meteor_homographies(
                files=files,
                ref_idx=0,
                target_indices=[2],
                frame_cache=cache,
                ref_img_scan=img,
                scale_ref=2.0,
                ref_asterisms=("dummy", "dummy", "dummy"),
            )
        self.assertIn(2, hmap)
        self.assertIsNotNone(hmap[2])
        self.assertAlmostEqual(float(hmap[2][0, 2]), 15.0, places=4)
        self.assertAlmostEqual(float(hmap[2][1, 2]), -3.0, places=4)

    def test_is_suspicious_static_homography(self):
        H_id = np.eye(3, dtype=np.float32)
        self.assertFalse(_is_suspicious_static_homography(H_id, dt_sec=10.0, width=6000, height=4000))
        self.assertTrue(_is_suspicious_static_homography(H_id, dt_sec=120.0, width=6000, height=4000))
        H_moved = np.array([[1.0, 0.0, 25.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        self.assertFalse(_is_suspicious_static_homography(H_moved, dt_sec=120.0, width=6000, height=4000))

    def test_rebase_meteor_homographies(self):
        img = np.zeros((100, 100, 3), dtype=np.float32)
        files = ["f0.nef", "f1.nef", "f2.nef"]
        old_map = {
            0: np.eye(3, dtype=np.float32),
            2: np.array([[1.0, 0.0, 20.0], [0.0, 1.0, -4.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        }
        # H_{0 -> 1} shifts by (+5, +2)
        H_0_to_1 = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        cand = MeteorCandidate(
            id=1, frame_index=2, filepath="f2.nef", filename="f2.nef",
            start_pt=(10.0, 10.0), end_pt=(30.0, 20.0),
        )
        with patch("core.meteors.load_fast_meteor_frame", return_value=(img, 2.0)), \
             patch("core.meteors.resolve_meteor_homographies", return_value={1: np.eye(3, dtype=np.float32), 0: H_0_to_1}):
            new_map = rebase_meteor_homographies(files, old_ref_idx=0, new_ref_idx=1, homographies_map=old_map, candidates=[cand])

        self.assertAlmostEqual(float(new_map[2][0, 2]), 25.0, places=4)
        self.assertAlmostEqual(float(new_map[2][1, 2]), -2.0, places=4)
        self.assertAlmostEqual(cand.reprojected_start[0], 35.0, places=3)
        self.assertAlmostEqual(cand.reprojected_start[1], 8.0, places=3)


if __name__ == "__main__":
    unittest.main()
