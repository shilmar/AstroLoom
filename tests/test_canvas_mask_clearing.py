import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gui.canvas import MaskCanvas
from tests.conftest import close_widget


def test_canvas_clear_mask(qapp):
    canvas = MaskCanvas(enable_masking=True)
    try:
        img_f32 = np.ones((50, 50, 3), dtype=np.float32) * 0.5
        canvas.load_image(img_f32)

        mask = np.ones((50, 50), dtype=np.float32)
        canvas.set_refined_mask(mask, mode="bicolor")

        assert canvas.last_mask_array is not None
        assert canvas.refined_overlay is not None
        assert canvas._mask_overlay_buf is not None
        assert canvas._mask_overlay_qimage is not None

        canvas.clear_mask()

        assert canvas.last_mask_array is None
        assert canvas.refined_overlay is None
        assert canvas._mask_overlay_buf is None
        assert canvas._mask_overlay_qimage is None
    finally:
        close_widget(canvas, qapp)


def test_canvas_clear_all_masking(qapp):
    canvas = MaskCanvas(enable_masking=True)
    try:
        img_f32 = np.ones((50, 50, 3), dtype=np.float32) * 0.5
        canvas.load_image(img_f32)

        mask = np.ones((50, 50), dtype=np.float32)
        canvas.set_refined_mask(mask, mode="bicolor")

        canvas.clear_all_masking()

        assert canvas.last_mask_array is None
        assert canvas.refined_overlay is None
        assert canvas._mask_overlay_buf is None
        assert canvas._mask_overlay_qimage is None
    finally:
        close_widget(canvas, qapp)


def test_canvas_load_image_after_clearing_mask_does_not_retain_overlay(qapp):
    canvas = MaskCanvas(enable_masking=True)
    try:
        img1 = np.ones((50, 50, 3), dtype=np.float32) * 0.5
        canvas.load_image(img1)

        mask = np.ones((50, 50), dtype=np.float32)
        canvas.set_refined_mask(mask, mode="bicolor")
        canvas.clear_all_masking()

        img2 = np.ones((50, 50, 3), dtype=np.float32) * 0.8
        canvas.load_image(img2)

        assert canvas.last_mask_array is None
        assert canvas.refined_overlay is None
        assert canvas._mask_overlay_buf is None
        assert canvas._mask_overlay_qimage is None
        assert canvas.base_pixmap.toImage().pixelColor(25, 25).red() > 190
    finally:
        close_widget(canvas, qapp)


def test_scribbles_persist_and_map_across_external_zoom_100_and_fit(qapp):
    from PySide6.QtCore import QPoint

    canvas = MaskCanvas(enable_masking=True)
    try:
        canvas.external_zoom_handler = True
        canvas.resize(800, 600)

        full_shape = (2000, 3000)
        fit_img = np.ones((1067, 1600, 3), dtype=np.float32) * 0.2
        canvas.set_external_crop(None, full_shape)
        canvas.load_image(fit_img)
        fit_pixmap = canvas.base_pixmap.copy()

        canvas.is_zoomed = True
        canvas.set_external_crop((1500, 1000, 1900, 1400), full_shape, sensor_center=(1700.0, 1200.0))
        crop_img = np.ones((400, 400, 3), dtype=np.float32) * 0.2
        canvas.load_image(crop_img)

        canvas.set_brush_mode(2)
        canvas.set_brush_radius(20)
        canvas.paint_on_scribble(QPoint(200, 200), QPoint(200, 200))

        scribbles = canvas.get_scribbles_matrix()
        assert scribbles is not None
        sh, sw = scribbles.shape
        exp_x = int(round(1700.0 / 3000.0 * sw))
        exp_y = int(round(1200.0 / 2000.0 * sh))
        assert scribbles[exp_y, exp_x] == 2
        assert scribbles[10, 10] == 0

        canvas.restore_base_pixmap(fit_pixmap)
        assert canvas.get_scribbles_matrix()[exp_y, exp_x] == 2

        canvas.set_external_crop(None, full_shape)
        canvas.load_image(np.ones((533, 800, 3), dtype=np.float32) * 0.2)
        assert canvas.get_scribbles_matrix()[exp_y, exp_x] == 2

        canvas.is_zoomed = True
        canvas.set_external_crop((1400, 900, 1800, 1300), full_shape, sensor_center=(1600.0, 1100.0))
        canvas.load_image(crop_img)
        assert canvas.get_scribbles_matrix()[exp_y, exp_x] == 2
    finally:
        close_widget(canvas, qapp)
