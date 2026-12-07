import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.plate_solver import (
    HAS_RUST_PLATE_SOLVER,
    get_catalog_path,
    solve_frame,
    build_star_anchors_between_frames,
    clear_solve_cache,
)

CATALOG_LITE = get_catalog_path("lite")


class TestPlateSolver(unittest.TestCase):
    @unittest.skipIf(
        not HAS_RUST_PLATE_SOLVER or not CATALOG_LITE,
        "astroloom_rs o catálogo lite no disponible",
    )
    def test_synthetic_roundtrip_and_anchors(self):
        """Verifica resolución sintética exacta (RA/Dec, focal, k1) y generación de StarAnchors."""
        with open(CATALOG_LITE, "rb") as f:
            header = f.read(64)
            magic, ver, _, _, _, _, _, n_stars, _, _, stars_off, _, _, _ = struct.unpack(
                "<8sIBBHHHIIIQQQQ", header
            )
            self.assertEqual(magic, b"ALCAT001")
            self.assertEqual(ver, 1)
            f.seek(stars_off)
            raw_stars = f.read(n_stars * 24)

        star_struct = struct.Struct("<IfffhhI")
        cat_u, cat_mag = [], []
        for i in range(n_stars):
            _, ux, uy, uz, mag_m, _, _ = star_struct.unpack_from(raw_stars, i * 24)
            if mag_m <= 6800:
                cat_u.append((ux, uy, uz))
                cat_mag.append(mag_m / 1000.0)
        cat_u = np.array(cat_u, dtype=np.float64)
        cat_mag = np.array(cat_mag, dtype=np.float64)

        def render_synthetic_frame(ra_deg: float, dec_deg: float, focal_px: float = 900.0, k1: float = -0.015):
            w, h = 1000, 1500
            cx, cy = w * 0.5, h * 0.5
            ra, dec = math.radians(ra_deg), math.radians(dec_deg)
            z_axis = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
            north = np.array([0.0, 0.0, 1.0])
            x_axis = np.cross(z_axis, north)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            R = np.column_stack([x_axis, y_axis, z_axis])

            d_cam = cat_u @ R
            mask = d_cam[:, 2] > 0.3
            d_cam = d_cam[mask]
            mags = cat_mag[mask]
            tx = d_cam[:, 0] / d_cam[:, 2]
            ty = d_cam[:, 1] / d_cam[:, 2]
            r2 = tx * tx + ty * ty
            dist = 1.0 + k1 * r2
            px = cx + focal_px * tx * dist
            py = cy + focal_px * ty * dist

            img = np.full((h, w), 0.02, dtype=np.float32)
            for x, y, m in zip(px, py, mags):
                ix, iy = int(round(x)), int(round(y))
                if 6 <= ix < w - 6 and 6 <= iy < h - 6:
                    amp = float(min(0.95, 0.08 * (2.512 ** (6.8 - m))))
                    for dy in range(-3, 4):
                        for dx in range(-3, 4):
                            g = math.exp(-((ix + dx - x) ** 2 + (iy + dy - y) ** 2) / (2.0 * 1.15 ** 2))
                            img[iy + dy, ix + dx] += amp * g
            return np.clip(img, 0.0, 1.0), R

        clear_solve_cache()
        img_a, R_true_a = render_synthetic_frame(305.0, 42.0, focal_px=900.0, k1=-0.015)
        img_b, R_true_b = render_synthetic_frame(318.0, 40.0, focal_px=900.0, k1=-0.015)

        sol_a = solve_frame(img_a, focal_px_hint=880.0, catalog_path=CATALOG_LITE)
        sol_b = solve_frame(img_b, focal_px_hint=880.0, catalog_path=CATALOG_LITE)

        self.assertIsNotNone(sol_a)
        self.assertIsNotNone(sol_b)
        self.assertAlmostEqual(sol_a["ra_deg"], 305.0, delta=0.15)
        self.assertAlmostEqual(sol_a["dec_deg"], 42.0, delta=0.15)
        self.assertAlmostEqual(sol_a["focal_px"], 900.0, delta=12.0)
        self.assertAlmostEqual(sol_a["k1"], -0.015, delta=0.008)
        self.assertLess(sol_a["rms_px"], 1.5)
        self.assertTrue(sol_a.get("reliable", False))

        pair = build_star_anchors_between_frames(sol_a, sol_b, "A.fits", "B.fits")
        self.assertTrue(pair["sky_only"])
        self.assertGreaterEqual(len(pair["anchors"]), 25)
        self.assertEqual(pair["anchors"][0]["source"], "plate_solve")
        R_true_rel = R_true_a.T @ R_true_b
        err_mat = pair["rotation_b_to_a"].T @ R_true_rel
        err_deg = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(err_mat) - 1.0) * 0.5))))
        self.assertLess(err_deg, 0.25)

    @unittest.skipIf(not HAS_RUST_PLATE_SOLVER, "astroloom_rs no disponible")
    def test_invalid_catalog_raises(self):
        import astroloom_rs

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_cat = Path(tmpdir) / "corrupt.bin"
            bad_cat.write_bytes(b"NOTALCAT" + b"\x00" * 60)
            pts = np.zeros((10, 4), dtype=np.float32)
            with self.assertRaises(ValueError):
                astroloom_rs.plate_solve_stars_rs(pts, 1000, 1000, str(bad_cat))

    def test_level_rotations_preserves_so3_and_rig_refines_mustache_distortion(self):
        """Verifica que _level_and_center_rotations preserve R_i.T @ R_j y que _refine_astro_camera_rig modele (k1, k2)."""
        import cv2
        from core.panorama import (
            _level_and_center_rotations,
            _refine_astro_camera_rig,
            _warp_panel_with_distortion,
        )

        pitch = math.radians(34.0)
        Rp = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]])
        R_tilt, _ = cv2.Rodrigues(np.array([0.45, -0.35, 0.85]))
        rmats = []
        for deg in (-30.0, 0.0, 30.0):
            yw = math.radians(deg)
            Ry = np.array([[math.cos(yw), 0.0, math.sin(yw)], [0.0, 1.0, 0.0], [-math.sin(yw), 0.0, math.cos(yw)]])
            rmats.append(R_tilt @ Ry @ Rp)

        leveled = _level_and_center_rotations(rmats, level_horizon=True, half_fov_v_rad=0.68)
        for i in range(len(rmats) - 1):
            rel_orig = rmats[i].T @ rmats[i + 1]
            rel_lvl = leveled[i].astype(np.float64).T @ leveled[i + 1].astype(np.float64)
            np.testing.assert_allclose(rel_lvl, rel_orig, atol=1e-5)

        # Verificar refinamiento conjunto (f, k1, k2, dcx, dcy) sobre distorsión bigote sintética
        w, h = 4000, 6000
        f_true, k1_true, k2_true, dcx_true, dcy_true = 3680.0, -0.055, 0.044, 14.0, -10.0
        rng = np.random.default_rng(7)
        pair_matches = []
        for i in range(2):
            pts_a, pts_b = [], []
            for _ in range(45):
                # Rayos compartidos entre panel i e i+1
                yw_mid = math.radians(-15.0 + 30.0 * i + rng.uniform(-8.0, 8.0))
                el_mid = math.radians(34.0 + rng.uniform(-28.0, 28.0))
                u_world = R_tilt @ np.array([
                    math.cos(el_mid) * math.sin(yw_mid),
                    -math.sin(el_mid),
                    math.cos(el_mid) * math.cos(yw_mid),
                ])
                c0 = rmats[i].T @ u_world
                c1 = rmats[i + 1].T @ u_world
                if c0[2] > 0.3 and c1[2] > 0.3:
                    for c_vec, acc in ((c0, pts_a), (c1, pts_b)):
                        tx, ty = c_vec[0] / c_vec[2], c_vec[1] / c_vec[2]
                        r2 = tx * tx + ty * ty
                        dist = 1.0 + k1_true * r2 + k2_true * r2 * r2
                        acc.append([w * 0.5 + dcx_true + f_true * tx * dist, h * 0.5 + dcy_true + f_true * ty * dist])
            pair_matches.append((i, i + 1, np.array(pts_a), np.array(pts_b), np.ones(len(pts_a))))

        # Perturbar ligeramente poses e intrínsecos iniciales
        R_pert = [rmats[0], rmats[1], rmats[2] @ cv2.Rodrigues(np.array([0.004, -0.006, 0.003]))[0]]
        R_opt, f_opt, k1_opt, k2_opt, dcx_opt, dcy_opt = _refine_astro_camera_rig(
            R_pert, pair_matches, w, h, f_init=3590.0, k1_init=-0.015, anchor_idx=1
        )
        self.assertAlmostEqual(f_opt, f_true, delta=8.0)
        self.assertAlmostEqual(k1_opt, k1_true, delta=0.008)
        self.assertAlmostEqual(k2_opt, k2_true, delta=0.008)

        # Verificar que _warp_panel_with_distortion alinee puntos distorsionados a < 1 px
        warper = cv2.PyRotationWarper("spherical", float(f_opt * 0.1))
        K_sm = np.array([[f_opt * 0.1, 0, w * 0.05], [0, f_opt * 0.1, h * 0.05], [0, 0, 1]], dtype=np.float32)
        p_a = pair_matches[0][2][0] * 0.1
        p_b = pair_matches[0][3][0] * 0.1
        im_a = np.zeros((h // 10, w // 10), dtype=np.float32)
        im_b = np.zeros((h // 10, w // 10), dtype=np.float32)
        cv2.circle(im_a, (int(round(p_a[0])), int(round(p_a[1]))), 2, 1.0, -1)
        cv2.circle(im_b, (int(round(p_b[0])), int(round(p_b[1]))), 2, 1.0, -1)
        ca, wa = _warp_panel_with_distortion(warper, im_a, K_sm, R_opt[0].astype(np.float32), k1_opt, k2_opt, dcx_opt * 0.1, dcy_opt * 0.1)
        cb, wb = _warp_panel_with_distortion(warper, im_b, K_sm, R_opt[1].astype(np.float32), k1_opt, k2_opt, dcx_opt * 0.1, dcy_opt * 0.1)
        ya_w, xa_w = np.where(wa > 0.2)
        yb_w, xb_w = np.where(wb > 0.2)
        dist_canvas = math.hypot((ca[0] + xa_w.mean()) - (cb[0] + xb_w.mean()), (ca[1] + ya_w.mean()) - (cb[1] + yb_w.mean()))
        self.assertLess(dist_canvas, 1.0)

    @unittest.skipIf(
        not HAS_RUST_PLATE_SOLVER or not CATALOG_LITE,
        "astroloom_rs o catálogo lite no disponible",
    )
    def test_random_star_cloud_rejected(self):
        """Una nube aleatoria de 180 puntos no debe producir un falso positivo."""
        import astroloom_rs

        rng = np.random.default_rng(42)
        pts = np.column_stack([
            rng.uniform(20.0, 980.0, 180),
            rng.uniform(20.0, 1380.0, 180),
            rng.uniform(0.2, 1.0, 180),
            rng.uniform(0.3, 0.95, 180),
        ]).astype(np.float32)
        sol = astroloom_rs.plate_solve_stars_rs(pts, 1000, 1400, CATALOG_LITE, None, 0.40, 0.025)
        self.assertIsNone(sol)


if __name__ == "__main__":
    unittest.main()
