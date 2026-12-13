import os
import sys
import numpy as np
from PySide6.QtCore import QRectF

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tests.conftest import close_widget


def test_crop_preserves_and_crops_ai_denoise_caches(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        # Gradiente vertical no uniforme para verificar que se recorta la franja y=[20:70]
        h, w = 100, 200
        y_ramp = np.linspace(0.0, 0.99, h, dtype=np.float32)[:, None, None]
        tab.image_32bit = np.broadcast_to(y_ramp, (h, w, 3)).copy()
        tab.image_starless = np.broadcast_to(y_ramp * 0.8, (h, w, 3)).copy()
        tab.image_stars = np.ones((h, w, 3), dtype=np.float32) * 0.1
        tab.current_mask = np.ones((h, w), dtype=np.float32)

        tab._cache_starless_ai = np.broadcast_to(y_ramp * 0.85, (h, w, 3)).copy()
        tab._cache_ground_ai = np.broadcast_to(y_ramp * 0.95, (h, w, 3)).copy()
        tab.starless_ai_denoise_enabled = True
        tab.denoise_strength = 1.0

        # Cut 20% off top and 30% off bottom -> y=[20..70)
        tab.canvas.crop_rect_norm = QRectF(0.0, 0.2, 1.0, 0.5)
        tab.canvas.crop_angle = 0.0
        tab._apply_crop()

        assert tab.image_32bit.shape[:2] == (50, 200)
        assert tab.image_starless.shape[:2] == (50, 200)
        assert tab._cache_starless_ai is not None and tab._cache_starless_ai.shape[:2] == (50, 200)
        assert tab._cache_ground_ai is not None and tab._cache_ground_ai.shape[:2] == (50, 200)
        assert np.allclose(tab.image_32bit, y_ramp[20:70], atol=1e-4)
        assert np.allclose(tab._cache_starless_ai, y_ramp[20:70] * 0.85, atol=1e-4)

        proc = tab._process_starless_base(tab.image_starless, is_full_res=True)
        assert proc.shape[:2] == (50, 200)
        assert tab._cache_starless_ai is not None

        tab.undo()
        assert tab.image_32bit.shape[:2] == (100, 200)
        assert tab._cache_starless_ai.shape[:2] == (100, 200)
        assert tab._cache_ground_ai.shape[:2] == (100, 200)

        tab.redo()
        assert tab.image_32bit.shape[:2] == (50, 200)
        assert np.allclose(tab.image_32bit, y_ramp[20:70], atol=1e-4)
    finally:
        close_widget(tab, qapp)


def test_mismatched_cache_safeguard(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        h, w = 50, 200
        tab.image_32bit = np.ones((h, w, 3), dtype=np.float32) * 0.5
        tab.image_starless = np.ones((h, w, 3), dtype=np.float32) * 0.4
        tab._cache_starless_ai = np.ones((100, 100, 3), dtype=np.float32) * 0.45
        tab.starless_ai_denoise_enabled = True
        tab.denoise_strength = 1.0

        proc = tab._process_starless_base(tab.image_starless, is_full_res=True)
        assert tab._cache_starless_ai is None
        assert proc.shape[:2] == (50, 200)
    finally:
        close_widget(tab, qapp)


def test_crop_preserves_and_crops_raster_layers_and_masks(qapp):
    from gui.tab_developer import DeveloperTab
    from core.mask_layers import MASK_TYPE_GRADIENT_RADIAL

    tab = DeveloperTab()
    try:
        h, w = 100, 200
        tab.image_32bit = np.ones((h, w, 3), dtype=np.float32) * 0.5

        coronal_filter = np.ones((h, w, 3), dtype=np.float32) * 0.8
        tab.mask_layers_widget.add_raster_layer("Filtro Coronal MGN", coronal_filter, blend_mode="screen", opacity=0.5)
        raster_layer = tab.mask_layers_widget.layers[0]
        assert raster_layer.image_data.shape[:2] == (100, 200)

        brush_layer = tab.mask_layers_widget.add_new_layer()
        brush_layer.name = "Máscara Pincel"
        brush_layer.set_brush_mask(np.ones((h, w), dtype=np.float32) * 0.9)

        grad_layer = tab.mask_layers_widget.add_new_layer(MASK_TYPE_GRADIENT_RADIAL)
        grad_layer.name = "Gradiente Radial"
        grad_layer.radial_center = (0.5, 0.5)
        grad_layer.radial_radius_x = 0.25
        grad_layer.radial_radius_y = 0.25

        tab.canvas.set_dust_spots([
            {"x": 0.5, "y": 0.45, "radius": 15, "strength": 1.0},
            {"x": 0.5, "y": 0.05, "radius": 15, "strength": 1.0},
        ])

        tab.canvas.crop_rect_norm = QRectF(0.0, 0.2, 1.0, 0.5)
        tab.canvas.crop_angle = 0.0
        tab._apply_crop()

        assert tab.image_32bit.shape[:2] == (50, 200)
        assert raster_layer.image_data.shape[:2] == (50, 200)
        assert brush_layer.brush_mask.shape[:2] == (50, 200)
        assert abs(grad_layer.radial_center[0] - 0.5) < 1e-4
        assert abs(grad_layer.radial_center[1] - 0.6) < 1e-4
        assert abs(grad_layer.radial_radius_x - 0.25) < 1e-4
        assert abs(grad_layer.radial_radius_y - 0.50) < 1e-4

        spots = tab.canvas.get_dust_spots()
        assert len(spots) == 1
        assert abs(spots[0]["y"] - 0.5) < 1e-4

        tab.undo()
        assert tab.image_32bit.shape[:2] == (100, 200)
        r_undo = next(l for l in tab.mask_layers_widget.layers if l.name == "Filtro Coronal MGN")
        b_undo = next(l for l in tab.mask_layers_widget.layers if l.name == "Máscara Pincel")
        g_undo = next(l for l in tab.mask_layers_widget.layers if l.name == "Gradiente Radial")
        assert r_undo.image_data.shape[:2] == (100, 200)
        assert b_undo.brush_mask.shape[:2] == (100, 200)
        assert abs(g_undo.radial_center[1] - 0.5) < 1e-4
        assert abs(g_undo.radial_radius_y - 0.25) < 1e-4
        assert len(tab.canvas.get_dust_spots()) == 2

        tab.redo()
        assert tab.image_32bit.shape[:2] == (50, 200)
        r_redo = next(l for l in tab.mask_layers_widget.layers if l.name == "Filtro Coronal MGN")
        b_redo = next(l for l in tab.mask_layers_widget.layers if l.name == "Máscara Pincel")
        g_redo = next(l for l in tab.mask_layers_widget.layers if l.name == "Gradiente Radial")
        assert r_redo.image_data.shape[:2] == (50, 200)
        assert b_redo.brush_mask.shape[:2] == (50, 200)
        assert abs(g_redo.radial_center[1] - 0.6) < 1e-4
        assert len(tab.canvas.get_dust_spots()) == 1
    finally:
        close_widget(tab, qapp)

