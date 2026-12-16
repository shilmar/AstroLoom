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
    _rotation_from_homography,
    build_meteor_proxy_cache,
    compute_virtual_time_homographies,
    extract_sky_mask,
    homography_from_so3,
    predict_so3_at_timestamp,
    predict_so3_from_timestamps,
    rebase_meteor_homographies,
    render_meteor_proxy_at_time,
    resolve_meteor_homographies,
    warp_sky_to_time,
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

    def test_rotation_from_homography_and_virtual_time_homographies(self):
        theta = np.deg2rad(6.0)
        R_true, _ = cv2.Rodrigues(np.array([0.0, 0.0, theta]))
        H_true = homography_from_so3(R_true, focal_px=1500.0, width=1000, height=800)
        R_rec = _rotation_from_homography(H_true, focal_px=1500.0, width=1000, height=800)
        self.assertIsNotNone(R_rec)
        self.assertTrue(np.allclose(R_rec, R_true, atol=1e-4))

        R0 = np.eye(3, dtype=np.float64)
        R2, _ = cv2.Rodrigues(np.array([0.0, 0.0, theta]))
        astro = {
            "solved_poses": {0: R0, 2: R2},
            "timestamps": {0: 1000.0, 1: 1050.0, 2: 1100.0},
            "ref_idx": 0,
            "focal_px": 1500.0,
            "size_full": (1000, 800),
        }
        R_half = predict_so3_at_timestamp(astro["solved_poses"], astro["timestamps"], 0, 1050.0)
        self.assertIsNotNone(R_half)
        R_half_true, _ = cv2.Rodrigues(np.array([0.0, 0.0, theta * 0.5]))
        self.assertTrue(np.allclose(R_half, R_half_true, atol=1e-6))

        H_ref_to_t, hmap_t = compute_virtual_time_homographies(
            astro, {0: np.eye(3, dtype=np.float32), 2: H_true}, target_ts=1050.0
        )
        self.assertIsNotNone(H_ref_to_t)
        # Star at (600, 400) in ref rotated by -theta/2 in target t
        pt = np.array([[[600.0, 400.0]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, H_ref_to_t)[0, 0]
        exp_x = 500.0 + 100.0 * np.cos(-theta * 0.5)
        exp_y = 400.0 + 100.0 * np.sin(-theta * 0.5)
        self.assertAlmostEqual(float(out[0]), exp_x, places=2)
        self.assertAlmostEqual(float(out[1]), exp_y, places=2)
        # Frame 2 -> t has +theta/2 relative rotation
        out2 = cv2.perspectiveTransform(pt, hmap_t[2])[0, 0]
        exp2_x = 500.0 + 100.0 * np.cos(theta * 0.5)
        exp2_y = 400.0 + 100.0 * np.sin(theta * 0.5)
        self.assertAlmostEqual(float(out2[0]), exp2_x, places=2)
        self.assertAlmostEqual(float(out2[1]), exp2_y, places=2)

    def test_warp_sky_to_time_preserves_static_ground_and_proxy_render(self):
        h, w = 200, 300
        base = np.full((h, w, 3), 0.04, dtype=np.float32)
        # Bright star in sky (top half) and distinct ground marker (bottom half)
        cv2.circle(base, (150, 40), 3, (0.95, 0.95, 0.95), -1)
        base[130:, :, :] = 0.25
        base[155:175, 130:170, :] = 0.85

        # ground_mask: 1=sky, 0=ground
        gmask = np.zeros((h, w), dtype=np.float32)
        gmask[:120, :] = 1.0

        theta = np.deg2rad(12.0)
        R, _ = cv2.Rodrigues(np.array([0.0, 0.0, -theta]))
        H_sky = homography_from_so3(R, focal_px=400.0, width=w, height=h)
        warped = warp_sky_to_time(base, H_sky, ground_mask=gmask, feather_px=2)

        # Ground marker must remain unchanged
        self.assertGreater(float(np.mean(warped[155:175, 130:170])), 0.80)
        # Original sky star position should now be sky background
        self.assertLess(float(np.mean(warped[40, 150])), 0.10)

        # Proxy cache + render with a shower meteor and an out-of-bounds meteor + sporadic
        src_frame = base.copy()
        cv2.line(src_frame, (100, 50), (140, 70), (0.95, 0.85, 0.7), 2)
        src_oob = base.copy()
        cv2.line(src_oob, (20, 40), (60, 40), (0.9, 0.9, 0.9), 2)
        cand = MeteorCandidate(
            id=1, frame_index=0, filepath="mem.tif", filename="mem.tif",
            bbox=(96, 46, 144, 74), start_pt=(100.0, 50.0), end_pt=(140.0, 70.0),
            length_px=44.7, thickness_px=2.0, is_meteor=True, is_sporadic=False,
        )
        # Frame 1 shifts by (-90, 0) into ref -> meteor ends up out-of-bounds in ref at x < 0
        H_oob_to_ref = np.array([[1.0, 0.0, -90.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        cand_oob = MeteorCandidate(
            id=2, frame_index=1, filepath="oob.tif", filename="oob.tif",
            bbox=(16, 36, 64, 44), start_pt=(20.0, 40.0), end_pt=(60.0, 40.0),
            length_px=40.0, thickness_px=2.0, is_meteor=True, is_sporadic=True,
            reprojected_start=(-70.0, 40.0), reprojected_end=(-30.0, 40.0),
        )
        def fake_fast_load(fp, max_dim=2400):
            return (src_oob, 1.0) if fp == "oob.tif" else (src_frame, 1.0)

        with patch("core.meteors.load_fast_meteor_frame", side_effect=fake_fast_load):
            cache = build_meteor_proxy_cache(
                base_image=base,
                candidates=[cand, cand_oob],
                homographies_map={0: np.eye(3, dtype=np.float32), 1: H_oob_to_ref},
                ground_mask=gmask,
                size_full=(w, h),
                max_dim=150,
                feather_px=2,
            )
        self.assertLessEqual(max(cache["size_p"]), 150)
        self.assertGreater(cache["pad_size"][0], cache["size_p"][0])
        self.assertTrue(cache["has_shower"])
        self.assertTrue(cache["has_sporadics"])

        # Shift ref -> t by (+90, 0): out-of-bounds sporadic meteor enters frame!
        H_shift_in = np.array([[1.0, 0.0, 90.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rendered_no_sp = render_meteor_proxy_at_time(
            cache, H_ref_to_t_full=H_shift_in, boost_flux=1.5, include_sporadics=False
        )
        rendered_with_sp = render_meteor_proxy_at_time(
            cache, H_ref_to_t_full=H_shift_in, boost_flux=1.5, include_sporadics=True
        )
        self.assertEqual(rendered_with_sp.shape[:2], (cache["size_p"][1], cache["size_p"][0]))
        # Sporadic meteor brought into (x=20..60, y=40) in full-res -> x=10..30, y=20 in 150px proxy
        self.assertLess(float(np.max(rendered_no_sp[15:25, 8:32])), 0.15)
        self.assertGreater(float(np.max(rendered_with_sp[15:25, 8:32])), 0.50)


if __name__ == "__main__":
    unittest.main()
