import unittest
import numpy as np

from core.plate_solver import HAS_RUST_PLATE_SOLVER, get_catalog_path, solve_frame, clear_solve_cache
from core.sky_annotations import (
    load_sky_annotations,
    build_rectilinear_annotations,
    render_sky_annotations_rgba,
)

CATALOG_LITE = get_catalog_path("lite")


class TestSkyAnnotations(unittest.TestCase):
    def test_catalog_integrity(self):
        data = load_sky_annotations()
        self.assertEqual(len(data["constellations"]), 88)
        self.assertGreaterEqual(len(data["named_stars"]), 300)
        self.assertGreaterEqual(len(data.get("dso", [])), 100)
        names = {s[3] for s in data["named_stars"]}
        for bright in ("Vega", "Polaris", "Deneb", "Altair"):
            self.assertIn(bright, names)
        dso_names = " ".join(d[3] for d in data["dso"])
        self.assertIn("M31", dso_names)
        self.assertIn("M57", dso_names)

    @unittest.skipIf(
        not HAS_RUST_PLATE_SOLVER or not CATALOG_LITE,
        "astroloom_rs o catálogo lite no disponible",
    )
    def test_render_annotations_on_solved_frame(self):
        import math, struct

        with open(CATALOG_LITE, "rb") as f:
            header = f.read(64)
            _, _, _, _, _, _, _, n_stars, _, _, stars_off, _, _, _ = struct.unpack(
                "<8sIBBHHHIIIQQQQ", header
            )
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

        w, h, focal_px, k1 = 1000, 1500, 900.0, -0.015
        ra, dec = math.radians(305.0), math.radians(42.0)  # Región de Cisne / Vega
        z_axis = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
        x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R = np.column_stack([x_axis, y_axis, z_axis])

        d_cam = cat_u @ R
        mask = d_cam[:, 2] > 0.3
        d_cam, mags = d_cam[mask], cat_mag[mask]
        tx, ty = d_cam[:, 0] / d_cam[:, 2], d_cam[:, 1] / d_cam[:, 2]
        dist = 1.0 + k1 * (tx * tx + ty * ty)
        px = w * 0.5 + focal_px * tx * dist
        py = h * 0.5 + focal_px * ty * dist

        img = np.full((h, w), 0.02, dtype=np.float32)
        for x, y, m in zip(px, py, mags):
            ix, iy = int(round(x)), int(round(y))
            if 6 <= ix < w - 6 and 6 <= iy < h - 6:
                amp = float(min(0.95, 0.08 * (2.512 ** (6.8 - m))))
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        img[iy + dy, ix + dx] += amp * math.exp(
                            -((ix + dx - x) ** 2 + (iy + dy - y) ** 2) / (2.0 * 1.15 ** 2)
                        )

        clear_solve_cache()
        sol = solve_frame(np.clip(img, 0.0, 1.0), focal_px_hint=880.0, catalog_path=CATALOG_LITE)
        self.assertIsNotNone(sol)

        # Máscara de suelo en la mitad inferior para verificar recorte de cielo
        sky_mask = np.ones((h, w), dtype=np.float32)
        sky_mask[int(h * 0.65):, :] = 0.0

        polylines, labels = build_rectilinear_annotations(sol, w, h, sky_mask=sky_mask)
        self.assertGreater(len(polylines), 5)
        label_texts = {l["text"] for l in labels}
        self.assertTrue("CYGNUS" in label_texts or "Deneb" in label_texts)
        self.assertNotIn("Arcturus", label_texts)

        rgba = render_sky_annotations_rgba(w, h, polylines, labels)
        self.assertEqual(rgba.shape, (h, w, 4))
        self.assertGreater(int(np.count_nonzero(rgba[: int(h * 0.6), :, 3])), 500)
        # El suelo (por debajo del horizonte) debe permanecer transparente
        self.assertEqual(int(np.count_nonzero(rgba[int(h * 0.68):, :, 3])), 0)

    @unittest.skipIf(
        not HAS_RUST_PLATE_SOLVER or not CATALOG_LITE,
        "astroloom_rs o catálogo lite no disponible",
    )
    def test_developer_raster_layer_pipeline_and_ui_signal(self):
        """Verifica generate_sky_annotation_layer_data + MaskLayer + apply_all_mask_layers y señal UI."""
        import math, struct, sys
        from PySide6.QtWidgets import QApplication
        from core.mask_layers import MaskLayer, LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_RASTER, apply_all_mask_layers
        from core.sky_annotations import generate_sky_annotation_layer_data
        from gui.widgets.mask_layers_widget import MaskLayersWidget

        with open(CATALOG_LITE, "rb") as f:
            header = f.read(64)
            _, _, _, _, _, _, _, n_stars, _, _, stars_off, _, _, _ = struct.unpack(
                "<8sIBBHHHIIIQQQQ", header
            )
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

        w, h, focal_px, k1 = 1000, 1500, 900.0, -0.015
        ra, dec = math.radians(305.0), math.radians(42.0)
        z_ax = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
        x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0]))
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R = np.column_stack([x_ax, y_ax, z_ax])
        d_cam = cat_u @ R
        m = d_cam[:, 2] > 0.3
        d_cam, mags = d_cam[m], cat_mag[m]
        tx, ty = d_cam[:, 0] / d_cam[:, 2], d_cam[:, 1] / d_cam[:, 2]
        dist = 1.0 + k1 * (tx * tx + ty * ty)
        px, py = w * 0.5 + focal_px * tx * dist, h * 0.5 + focal_px * ty * dist
        img_g = np.full((h, w), 0.02, dtype=np.float32)
        for x, y, mg in zip(px, py, mags):
            ix, iy = int(round(x)), int(round(y))
            if 6 <= ix < w - 6 and 6 <= iy < h - 6:
                amp = float(min(0.95, 0.08 * (2.512 ** (6.8 - mg))))
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        img_g[iy + dy, ix + dx] += amp * math.exp(-((ix + dx - x) ** 2 + (iy + dy - y) ** 2) / (2.0 * 1.15 ** 2))
        img_rgb = np.repeat(np.clip(img_g, 0.0, 1.0)[..., None], 3, axis=-1)

        clear_solve_cache()
        res = generate_sky_annotation_layer_data(img_rgb)
        self.assertIsNotNone(res)
        rgb_f32, alpha_f32, sol = res
        self.assertEqual(rgb_f32.shape, (h, w, 3))
        self.assertEqual(alpha_f32.shape, (h, w))

        layer = MaskLayer(
            name="Constelaciones y Estrellas",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=rgb_f32,
            blend_mode="normal",
            opacity=0.90,
        )
        layer.set_brush_mask(alpha_f32)
        comp = apply_all_mask_layers(img_rgb, [layer], master_sky_mask=None)
        diff = np.abs(comp - img_rgb).max(axis=-1)
        self.assertGreater(int(np.count_nonzero(diff > 0.05)), 500)
        self.assertGreater(int(np.count_nonzero(diff < 1e-4)), int(h * w * 0.85))

        app = QApplication.instance() or QApplication(sys.argv)
        widget = MaskLayersWidget()
        self.assertTrue(widget.chk_annot_constellations.isChecked())
        self.assertTrue(widget.chk_annot_stars.isChecked())
        self.assertTrue(widget.chk_annot_dso.isChecked())
        fired = []
        widget.sky_annotations_requested.connect(lambda: fired.append(True))
        widget.btn_add_sky_annotations.click()
        self.assertEqual(fired, [True])

        # Verificar filtro de solo DSO (sin constelaciones ni estrellas)
        _, labels_dso_only = build_rectilinear_annotations(
            sol, w, h, show_constellations=False, show_constellation_names=False, show_star_names=False, show_dso=True
        )
        self.assertTrue(all(l["kind"] == "dso" for l in labels_dso_only))


if __name__ == "__main__":
    unittest.main()
