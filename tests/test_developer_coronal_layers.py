"""
Test suite for Phase A of Developer Coronal Layers & Generic Raster Layers.
Verifies MaskLayer raster extensions, blend modes, mathematical parity,
zoom/crop handling, and pipeline integration.
"""
import pytest
import numpy as np
import cv2

from core.mask_layers import (
    MaskLayer,
    LAYER_KIND_IMAGE,
    LAYER_KIND_ADJUSTMENT,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_BRUSH,
    BLEND_MODE_NORMAL,
    BLEND_MODE_SCREEN,
    BLEND_MODE_LUMINOSITY,
    BLEND_MODE_SOFT_LIGHT,
    BLEND_MODE_OVERLAY,
    BLEND_MODE_MULTIPLY,
    ALL_BLEND_MODES,
    apply_normal_blend,
    apply_screen_blend,
    apply_luminosity_blend,
    apply_soft_light_blend,
    apply_overlay_blend,
    apply_multiply_blend,
    apply_blend_mode,
    apply_all_mask_layers,
    compute_layer_mask,
    get_canvas_below_layer,
)


def _calc_luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


class TestMaskLayerModel:
    """Test MaskLayer dataclass extensions and serialization."""

    def test_default_blend_mode(self):
        layer = MaskLayer(name="Test Layer")
        assert layer.blend_mode == BLEND_MODE_NORMAL
        assert layer.image_data is None

    def test_raster_layer_creation(self):
        data = np.zeros((100, 100, 3), dtype=np.float32)
        layer = MaskLayer(
            name="Coronal MGN",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=data,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.6,
        )
        assert layer.layer_kind == LAYER_KIND_IMAGE
        assert layer.mask_type == MASK_TYPE_IMAGE_RASTER
        assert layer.blend_mode == BLEND_MODE_LUMINOSITY
        assert layer.image_data is not None

    def test_serialization_excludes_heavy_image_data(self):
        data = np.ones((50, 50, 3), dtype=np.float32)
        layer = MaskLayer(
            name="Coronal WOW",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=data,
            blend_mode=BLEND_MODE_SOFT_LIGHT,
            opacity=0.45,
        )
        d = layer.to_dict()
        assert "image_data" not in d
        assert d["blend_mode"] == BLEND_MODE_SOFT_LIGHT
        assert d["opacity"] == 0.45
        assert d["mask_type"] == MASK_TYPE_IMAGE_RASTER

        reconstructed = MaskLayer.from_dict(d)
        assert reconstructed.blend_mode == BLEND_MODE_SOFT_LIGHT
        assert reconstructed.image_data is None
        assert reconstructed.opacity == 0.45


class TestBlendModesMath:
    """Test mathematical formulas and properties of each blend mode."""

    def test_all_blend_modes_defined(self):
        expected = ["normal", "screen", "luminosity", "soft_light", "overlay", "multiply"]
        assert ALL_BLEND_MODES == expected

    def test_normal_blend(self):
        b = np.full((10, 10, 3), 0.2, dtype=np.float32)
        f = np.full((10, 10, 3), 0.8, dtype=np.float32)
        res = apply_normal_blend(b, f, 0.5)
        np.testing.assert_allclose(res, 0.5, atol=1e-5)

        # Weight = 0 should return base, Weight = 1 should return top
        np.testing.assert_allclose(apply_normal_blend(b, f, 0.0), b, atol=1e-5)
        np.testing.assert_allclose(apply_normal_blend(b, f, 1.0), f, atol=1e-5)

    def test_screen_blend(self):
        b = np.full((10, 10, 3), 0.3, dtype=np.float32)
        f = np.full((10, 10, 3), 0.4, dtype=np.float32)
        # Expected: 1 - (1 - 0.3)(1 - 0.4) = 1 - 0.7 * 0.6 = 1 - 0.42 = 0.58
        res = apply_screen_blend(b, f, 1.0)
        np.testing.assert_allclose(res, 0.58, atol=1e-5)

    def test_luminosity_blend_preserves_target_luminance(self):
        np.random.seed(42)
        # Base with distinct colors
        b = np.random.uniform(0.1, 0.9, size=(30, 30, 3)).astype(np.float32)
        # Top monochrome filter or color filter with higher/lower luminance
        f = np.random.uniform(0.2, 0.8, size=(30, 30, 3)).astype(np.float32)

        res = apply_luminosity_blend(b, f, 1.0)
        target_luma = _calc_luma(f)
        result_luma = _calc_luma(res)

        # Result luminance must match top luminance within float32 tolerance
        np.testing.assert_allclose(result_luma, target_luma, atol=1e-4)
        assert res.min() >= 0.0
        assert res.max() <= 1.0

    def test_luminosity_blend_2d_input(self):
        b = np.full((20, 20, 3), 0.3, dtype=np.float32)
        b[..., 0] = 0.6  # Reddish
        f_gray = np.full((20, 20), 0.75, dtype=np.float32)

        res = apply_luminosity_blend(b, f_gray, 1.0)
        res_luma = _calc_luma(res)
        np.testing.assert_allclose(res_luma, 0.75, atol=1e-4)

    def test_soft_light_blend(self):
        # Neutral gray top (0.5) should leave base virtually unchanged
        b = np.array([[[0.2, 0.5, 0.8]]], dtype=np.float32)
        f_mid = np.full((1, 1, 3), 0.5, dtype=np.float32)
        res = apply_soft_light_blend(b, f_mid, 1.0)
        np.testing.assert_allclose(res, b, atol=1e-5)

        # Dark top should darken
        f_dark = np.full((1, 1, 3), 0.2, dtype=np.float32)
        res_dark = apply_soft_light_blend(b, f_dark, 1.0)
        assert (res_dark <= b).all()

        # Bright top should lighten
        f_bright = np.full((1, 1, 3), 0.8, dtype=np.float32)
        res_bright = apply_soft_light_blend(b, f_bright, 1.0)
        assert (res_bright >= b).all()

    def test_overlay_blend(self):
        b_low = np.full((5, 5, 3), 0.25, dtype=np.float32)
        f = np.full((5, 5, 3), 0.6, dtype=np.float32)
        # For B <= 0.5: 2 * B * F = 2 * 0.25 * 0.6 = 0.30
        res_low = apply_overlay_blend(b_low, f, 1.0)
        np.testing.assert_allclose(res_low, 0.30, atol=1e-5)

        b_high = np.full((5, 5, 3), 0.75, dtype=np.float32)
        # For B > 0.5: 1 - 2 * (1 - 0.75) * (1 - 0.6) = 1 - 2 * 0.25 * 0.4 = 1 - 0.2 = 0.8
        res_high = apply_overlay_blend(b_high, f, 1.0)
        np.testing.assert_allclose(res_high, 0.80, atol=1e-5)

    def test_multiply_blend(self):
        b = np.full((10, 10, 3), 0.5, dtype=np.float32)
        f = np.full((10, 10, 3), 0.4, dtype=np.float32)
        # B * F = 0.5 * 0.4 = 0.2
        res = apply_multiply_blend(b, f, 1.0)
        np.testing.assert_allclose(res, 0.2, atol=1e-5)

    def test_blend_mode_with_2d_mask(self):
        b = np.zeros((20, 20, 3), dtype=np.float32)
        f = np.ones((20, 20, 3), dtype=np.float32)
        # Left half 0.0, right half 1.0
        mask = np.zeros((20, 20), dtype=np.float32)
        mask[:, 10:] = 1.0

        res = apply_normal_blend(b, f, mask)
        np.testing.assert_allclose(res[:, :10, :], 0.0)
        np.testing.assert_allclose(res[:, 10:, :], 1.0)


class TestCompositionAndPipeline:
    """Test full multi-layer composition in apply_all_mask_layers."""

    def test_coronal_stack_composition(self):
        """Simulate a realistic eclipse coronal processing stack."""
        h, w = 120, 160
        # 1. Base HDR image (solar corona glow)
        base = np.full((h, w, 3), 0.15, dtype=np.float32)
        base[40:80, 60:100] = 0.65

        # 2. MGN filter (high frequency streamers) in Luminosity mode
        mgn_data = np.full((h, w, 3), 0.45, dtype=np.float32)
        mgn_layer = MaskLayer(
            name="03 - MGN Multiescala",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=mgn_data,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.50,
        )

        # 3. WOW filter in Soft Light mode
        wow_data = np.full((h, w, 3), 0.55, dtype=np.float32)
        wow_layer = MaskLayer(
            name="02 - WOW Bilateral",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=wow_data,
            blend_mode=BLEND_MODE_SOFT_LIGHT,
            opacity=0.30,
        )

        # 4. NRGF in Screen mode
        nrgf_data = np.full((h, w, 3), 0.10, dtype=np.float32)
        nrgf_layer = MaskLayer(
            name="01 - NRGF",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=nrgf_data,
            blend_mode=BLEND_MODE_SCREEN,
            opacity=0.20,
        )

        # Layers in UI order (top to bottom: NRGF, WOW, MGN)
        stack = [nrgf_layer, wow_layer, mgn_layer]

        result = apply_all_mask_layers(base, stack)
        assert result.shape == (h, w, 3)
        assert result.dtype == np.float32
        assert not np.isnan(result).any()
        assert not np.isinf(result).any()
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_zoom_crop_100_percent_alignment(self):
        """Verify pixel-accurate cropping at 100% zoom."""
        full_h, full_w = 400, 600
        crop_rect = (100, 100, 200, 200)  # 100x100 subregion

        base = np.zeros((100, 100, 3), dtype=np.float32)
        full_raster = np.zeros((full_h, full_w, 3), dtype=np.float32)
        # Mark specific pixels inside the cropped region
        full_raster[120:140, 120:140] = 0.9

        raster_layer = MaskLayer(
            name="Full Res Overlay",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=full_raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
        )

        result = apply_all_mask_layers(
            base,
            [raster_layer],
            crop_rect=crop_rect,
            full_image_shape=(full_h, full_w),
        )

        assert result.shape == (100, 100, 3)
        # Crop subregion coordinates (120:140 in full -> 20:40 in crop)
        np.testing.assert_allclose(result[20:40, 20:40], 0.9, atol=1e-4)
        np.testing.assert_allclose(result[0:15, 0:15], 0.0, atol=1e-4)

    def test_pyramid_resolution_rescaling(self):
        """Verify seamless downsampling when preview canvas differs from raster data."""
        canvas_h, canvas_w = 100, 150
        canvas = np.full((canvas_h, canvas_w, 3), 0.2, dtype=np.float32)

        # Raster data at 4x resolution
        high_res = np.full((canvas_h * 4, canvas_w * 4, 3), 0.8, dtype=np.float32)
        raster_layer = MaskLayer(
            name="High Res Filter",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=high_res,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=0.5,
        )

        result = apply_all_mask_layers(canvas, [raster_layer])
        assert result.shape == (canvas_h, canvas_w, 3)
        # 0.5 * 0.2 + 0.5 * 0.8 = 0.5
        np.testing.assert_allclose(result, 0.5, atol=1e-4)

    def test_raster_layer_local_curve_and_adjustments(self):
        """Verify that exposure and contrast adjustments on a raster layer apply prior to blending."""
        canvas = np.full((50, 50, 3), 0.2, dtype=np.float32)
        raster = np.full((50, 50, 3), 0.25, dtype=np.float32)

        layer = MaskLayer(
            name="Adjusted Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
            exposure=1.0,  # +1 EV doubles brightness to 0.50
        )

        result = apply_all_mask_layers(canvas, [layer])
        np.testing.assert_allclose(result, 0.50, atol=1e-3)

    def test_raster_layer_with_brush_mask(self):
        """Verify painting a brush mask onto a raster layer masks its blending."""
        canvas = np.full((40, 40, 3), 0.1, dtype=np.float32)
        raster = np.full((40, 40, 3), 0.9, dtype=np.float32)

        bmask = np.zeros((40, 40), dtype=np.float32)
        bmask[:, 20:] = 1.0  # Only right half painted

        layer = MaskLayer(
            name="Masked Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            brush_mask=bmask,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
        )

        result = apply_all_mask_layers(canvas, [layer])
        np.testing.assert_allclose(result[:, :20], 0.1, atol=1e-4)
        np.testing.assert_allclose(result[:, 20:], 0.9, atol=1e-4)

    def test_backwards_compatibility_standard_layers(self):
        """Ensure standard adjustment layers and StarNet layers are completely unaffected."""
        h, w = 60, 80
        img = np.full((h, w, 3), 0.3, dtype=np.float32)

        # Standard adjustment layer
        adj_layer = MaskLayer(
            name="Exposure Boost",
            layer_kind=LAYER_KIND_ADJUSTMENT,
            mask_type=MASK_TYPE_BRUSH,
            brush_mask=np.ones((h, w), dtype=np.float32),
            exposure=0.5,
            opacity=1.0,
        )
        res = apply_all_mask_layers(img, [adj_layer])
        assert res.shape == (h, w, 3)
        assert res.mean() > img.mean()

    def test_pipeline_integration(self):
        """Verify end-to-end execution of apply_developer_pipeline with a raster layer."""
        from gui.developer.pipeline import apply_developer_pipeline
        from gui.developer.developer_state import DeveloperState

        h, w = 100, 100
        raw_rgb = np.full((h, w, 3), 0.2, dtype=np.float32)
        state = DeveloperState()

        raster = np.full((h, w, 3), 0.7, dtype=np.float32)
        layer = MaskLayer(
            name="Pipeline Overlay",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=0.5,
        )

        out = apply_developer_pipeline(raw_rgb, state, mask_layers=[layer], is_preview=True)
        assert out.shape == (h, w, 3)
        assert not np.isnan(out).any()
        assert out.mean() > 0.35


class TestRustParityAndAcceleration:
    """Test Rust Rayon acceleration kernels and mathematical parity against Python/NumPy."""

    @pytest.mark.parametrize("mode", ALL_BLEND_MODES)
    def test_blend_modes_rust_scalar(self, mode, monkeypatch):
        import core.mask_layers as ml
        np.random.seed(123)
        h, w = 40, 50
        canvas = np.random.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
        top = np.random.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)

        monkeypatch.setattr(ml, "HAS_RUST", True)
        res_rs = ml.apply_blend_mode(canvas, top, mode, 0.65)
        monkeypatch.setattr(ml, "HAS_RUST", False)
        res_py = ml.apply_blend_mode(canvas, top, mode, 0.65)
        assert res_rs.shape == canvas.shape and np.isfinite(res_rs).all()
        assert np.allclose(res_rs, res_py, atol=1e-2)

    @pytest.mark.parametrize("mode", ALL_BLEND_MODES)
    def test_blend_modes_rust_mask(self, mode, monkeypatch):
        import core.mask_layers as ml
        np.random.seed(456)
        h, w = 40, 50
        canvas = np.random.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
        top = np.random.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
        mask = np.random.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)

        monkeypatch.setattr(ml, "HAS_RUST", True)
        res_rs = ml.apply_blend_mode(canvas, top, mode, mask)
        monkeypatch.setattr(ml, "HAS_RUST", False)
        res_py = ml.apply_blend_mode(canvas, top, mode, mask)
        assert res_rs.shape == canvas.shape and np.isfinite(res_rs).all()
        assert np.allclose(res_rs, res_py, atol=1e-2)

    def test_project_io_raster_layer_roundtrip(self, tmp_path):
        """Verify that .devloom packages raster layers losslessly with integrated 16-bit encoding."""
        from core.project_io import save_devloom_project, load_devloom_project
        proj_file = str(tmp_path / "test_coronal_proj.devloom")

        h, w = 50, 60
        raster_data = np.random.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
        layer = MaskLayer(
            name="Coronal MGN High Res",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster_data,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.75,
        )

        ok = save_devloom_project(proj_file, developer_state={}, mask_layers=[layer])
        assert ok is True

        read_res = load_devloom_project(proj_file)
        loaded_layers = read_res["mask_layers"]
        assert len(loaded_layers) == 1
        loaded_dict = loaded_layers[0]

        assert loaded_dict["blend_mode"] == BLEND_MODE_LUMINOSITY
        assert loaded_dict["opacity"] == 0.75
        assert loaded_dict["mask_type"] == MASK_TYPE_IMAGE_RASTER
        assert "image_data" in loaded_dict
        loaded_img = loaded_dict["image_data"]
        assert loaded_img.shape == (h, w, 3)

        # 16-bit PNG quantization tolerance is 1/65535 ~ 1.5e-5
        diff = float(np.max(np.abs(raster_data - loaded_img)))
        assert diff < 2e-4, f"Diferencia en recarga de capa ráster: {diff}"


class TestMaskLayersWidgetUI:
    """Test UI widgets integration for Phase C (MaskLayersWidget blend mode & brush)."""

    @pytest.fixture(autouse=True)
    def setup_qt(self):
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])

    def test_widget_creation_and_raster_addition(self):
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        widget = MaskLayersWidget()

        assert hasattr(widget, "combo_blend_mode")
        assert hasattr(widget, "container_blend_mode")
        assert not widget.container_blend_mode.isVisible()

        # Add a raster layer
        test_img = np.ones((60, 80, 3), dtype=np.float32) * 0.5
        layer = widget.add_raster_layer(
            name="Coronal Composite",
            image_data=test_img,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.85
        )

        assert layer.mask_type == MASK_TYPE_IMAGE_RASTER
        assert layer.blend_mode == BLEND_MODE_LUMINOSITY
        assert layer.opacity == 0.85
        assert layer.supports_brush is True
        assert layer.is_raster_image is True

        # Check UI updates (widgets are not hidden when selected)
        assert not widget.container_blend_mode.isHidden()
        assert widget.combo_blend_mode.currentData() == BLEND_MODE_LUMINOSITY
        assert not widget.panel_brush.isHidden()

    def test_blend_mode_combo_interaction(self):
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        widget = MaskLayersWidget()
        test_img = np.ones((30, 40, 3), dtype=np.float32)
        layer = widget.add_raster_layer(
            name="Coronal MGN",
            image_data=test_img,
            blend_mode=BLEND_MODE_NORMAL
        )

        assert layer.blend_mode == BLEND_MODE_NORMAL

        # Change combo to Soft Light
        idx = widget.combo_blend_mode.findData(BLEND_MODE_SOFT_LIGHT)
        assert idx >= 0
        widget.combo_blend_mode.setCurrentIndex(idx)

        assert layer.blend_mode == BLEND_MODE_SOFT_LIGHT

    def test_raster_layer_brush_interaction(self):
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        widget = MaskLayersWidget()
        test_img = np.ones((40, 40, 3), dtype=np.float32)
        layer = widget.add_raster_layer("Raster Brush Test", test_img)

        # Slider adjustments
        widget.slider_b_radius.setValue(48)
        widget._on_brush_param_changed()
        assert layer.brush_radius == 48

        # Erase mode
        widget._set_brush_mode("erase")
        assert layer.brush_mode == "erase"
        assert widget.btn_b_erase.isChecked()

        # Clear brush mask
        layer.brush_mask = np.ones((40, 40), dtype=np.float32)
        widget._clear_brush_mask()
        assert layer.brush_mask is None

    def test_raster_layer_thumbnail_2d_and_3d(self):
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        widget = MaskLayersWidget()

        # 3D color raster
        img_3d = np.random.uniform(0, 1, size=(50, 50, 3)).astype(np.float32)
        layer_3d = widget.add_raster_layer("Layer 3D", img_3d)
        pix_3d = widget._get_layer_thumbnail_pixmap(layer_3d)
        assert pix_3d is not None
        assert not pix_3d.isNull()
        assert pix_3d.width() > 0
        assert pix_3d.height() > 0

        # 2D grayscale filter output (e.g. NAFE or Larson-Sekanina)
        img_2d = np.random.uniform(0, 1, size=(50, 50)).astype(np.float32)
        layer_2d = widget.add_raster_layer("Layer 2D", img_2d)
        pix_2d = widget._get_layer_thumbnail_pixmap(layer_2d)
        assert pix_2d is not None
        assert not pix_2d.isNull()
        assert pix_2d.width() > 0
        assert pix_2d.height() > 0


class TestPhaseDIntegration:
    """Test Phase D integration between Eclipse tab and Developer tab."""

    @pytest.fixture(autouse=True)
    def setup_qt(self):
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])

    def test_coronal_stack_dialog(self):
        from gui.dialog_coronal_stack import CoronalStackDialog
        dlg = CoronalStackDialog()

        # Recommended by default
        layers = dlg.get_selected_layers()
        ids = [l["id"] for l in layers]
        assert "nrgf" in ids
        assert "mgn" in ids
        assert "wow" in ids
        assert "nafe" in ids

        # Select none
        dlg._select_none()
        assert len(dlg.get_selected_layers()) == 0

        # Select all
        dlg._select_all()
        assert len(dlg.get_selected_layers()) == 9

        # Restore recommended
        dlg._select_recommended()
        selected = dlg.get_selected_layers()
        assert len(selected) == 4
        mgn_cfg = next(l for l in selected if l["id"] == "mgn")
        assert mgn_cfg["blend_mode"] == BLEND_MODE_LUMINOSITY
        assert mgn_cfg["opacity"] == 0.40

    def test_developer_load_coronal_stack(self, tmp_path):
        import tifffile
        from gui.tab_developer import DeveloperTab

        base_file = str(tmp_path / "test_base.tif")
        h, w = 60, 80
        base_img = np.random.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
        tifffile.imwrite(base_file, base_img, photometric='rgb')

        dev_tab = DeveloperTab()
        try:
            raster_layers = [
                {
                    "name": "01 - NRGF",
                    "image_data": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                    "blend_mode": BLEND_MODE_SCREEN,
                    "opacity": 0.15
                },
                {
                    "name": "03 - MGN Multiescala",
                    "image_data": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                    "blend_mode": BLEND_MODE_LUMINOSITY,
                    "opacity": 0.40
                },
            ]

            dev_tab.load_coronal_stack(base_file, raster_layers)

            assert dev_tab.image_32bit is not None
            assert dev_tab.image_32bit.shape[:2] == (h, w)

            # Layers in mask_layers_widget: [MGN (top, 0), NRGF (1), Fondo Base (bottom, 2)]
            layers = dev_tab.mask_layers_widget.layers
            assert len(layers) == 3
            assert layers[0].name == "03 - MGN Multiescala"
            assert layers[0].blend_mode == BLEND_MODE_LUMINOSITY
            assert layers[0].opacity == 0.40
            assert layers[1].name == "01 - NRGF"
            assert layers[1].blend_mode == BLEND_MODE_SCREEN
            assert layers[1].opacity == 0.15
            assert layers[2].mask_type == MASK_TYPE_IMAGE_BASE
        finally:
            from tests.conftest import close_widget
            close_widget(dev_tab, None)

    def test_eclipse_worker_compute_coronal_stack(self, tmp_path):
        from gui.tab_eclipse import EclipseWorker

        h, w = 64, 64
        base_img = np.random.uniform(0.1, 0.8, size=(h, w, 3)).astype(np.float32)
        out_base = str(tmp_path / "hdr_base_out.tif")

        selected_configs = [
            {
                "id": "nrgf",
                "name": "01 - NRGF",
                "blend_mode": BLEND_MODE_SCREEN,
                "opacity": 0.15,
            },
            {
                "id": "wow",
                "name": "02 - WOW",
                "blend_mode": BLEND_MODE_LUMINOSITY,
                "opacity": 0.25,
            }
        ]

        params = {
            "base_image": base_img,
            "cx": 32.0,
            "cy": 32.0,
            "radius": 15.0,
            "selected_configs": selected_configs,
            "out_base_path": out_base,
        }

        worker = EclipseWorker("compute_coronal_stack", params)

        finished_results = []
        worker.task_finished.connect(lambda res, task: finished_results.append((res, task)))

        # Run synchronously for unit testing
        worker.run()

        assert len(finished_results) == 1
        (res_path, computed_layers), task_type = finished_results[0]
        assert task_type == "compute_coronal_stack"
        assert res_path == out_base
        assert len(computed_layers) == 3
        assert computed_layers[0]["name"] == "01 - NRGF"
        assert computed_layers[0]["blend_mode"] == BLEND_MODE_SCREEN
        assert computed_layers[0]["opacity"] == 0.15
        assert computed_layers[0]["image_data"].shape[:2] == (h, w)
        assert computed_layers[1]["name"] == "02 - WOW"
        assert computed_layers[2]["name"] == "Fondo Exterior (2R)"
        assert computed_layers[2]["layer_type"] == "gradient_radial"


class TestEdgeCasesAndRobustness:
    """Tests for defensive handling, non-standard dimensions, NaNs, and zero opacities."""

    def test_nan_inf_handling_in_raster_layer(self):
        canvas = np.ones((40, 50, 3), dtype=np.float32) * 0.5
        bad_raster = np.ones((40, 50, 3), dtype=np.float32) * 0.5
        bad_raster[10, 10, :] = np.nan
        bad_raster[20, 20, :] = np.inf
        bad_raster[30, 30, :] = -np.inf

        layer = MaskLayer(
            name="Bad Raster Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=bad_raster,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.8
        )

        res = apply_all_mask_layers(canvas, [layer])
        assert not np.isnan(res).any(), "La salida de composición contiene NaNs"
        assert not np.isinf(res).any(), "La salida de composición contiene Infs"
        assert res.shape == (40, 50, 3)

    def test_zero_opacity_layer_is_noop(self):
        canvas = np.random.uniform(0.2, 0.8, size=(30, 30, 3)).astype(np.float32)
        raster = np.random.uniform(0.0, 1.0, size=(30, 30, 3)).astype(np.float32)
        layer = MaskLayer(
            name="Zero Opacity Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.0
        )
        res = apply_all_mask_layers(canvas, [layer])
        diff = float(np.max(np.abs(res - canvas)))
        assert diff == 0.0

    def test_disabled_layer_is_skipped(self):
        canvas = np.random.uniform(0.2, 0.8, size=(30, 30, 3)).astype(np.float32)
        raster = np.random.uniform(0.0, 1.0, size=(30, 30, 3)).astype(np.float32)
        layer = MaskLayer(
            name="Disabled Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_SCREEN,
            opacity=1.0,
            enabled=False
        )
        res = apply_all_mask_layers(canvas, [layer])
        diff = float(np.max(np.abs(res - canvas)))
        assert diff == 0.0

    def test_raster_layer_dimension_mismatch_compositing(self):
        canvas = np.ones((60, 80, 3), dtype=np.float32) * 0.4
        small_raster = np.ones((30, 40, 3), dtype=np.float32) * 0.8
        layer = MaskLayer(
            name="Small Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=small_raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=0.5
        )
        res = apply_all_mask_layers(canvas, [layer])
        assert res.shape == (60, 80, 3)
        # Expected value: 0.5 * 0.4 + 0.5 * 0.8 = 0.6
        np.testing.assert_allclose(res, 0.6, atol=1e-3)

    @pytest.mark.parametrize("mode", ALL_BLEND_MODES)
    def test_grayscale_2d_raster_layer_compositing(self, mode):
        canvas = np.random.uniform(0.2, 0.8, size=(30, 30, 3)).astype(np.float32)
        raster_2d = np.random.uniform(0.1, 0.9, size=(30, 30)).astype(np.float32)
        layer = MaskLayer(
            name="2D Filter Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster_2d,
            blend_mode=mode,
            opacity=0.5
        )
        res = apply_all_mask_layers(canvas, [layer])
        assert res.shape == (30, 30, 3)
        assert not np.isnan(res).any()
        assert (res >= 0.0).all() and (res <= 1.0).all()

    @pytest.mark.parametrize("mode", ALL_BLEND_MODES)
    def test_1channel_3d_raster_layer_compositing(self, mode):
        canvas = np.random.uniform(0.2, 0.8, size=(30, 30, 3)).astype(np.float32)
        raster_1ch = np.random.uniform(0.1, 0.9, size=(30, 30, 1)).astype(np.float32)
        layer = MaskLayer(
            name="1-Channel Filter Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster_1ch,
            blend_mode=mode,
            opacity=0.5
        )
        res = apply_all_mask_layers(canvas, [layer])
        assert res.shape == (30, 30, 3)
        assert not np.isnan(res).any()


class TestMainWindowFullSignalFlow:
    """Test full signal roundtrip from Eclipse Tab through MainWindow to Developer Tab."""

    @pytest.fixture(autouse=True)
    def setup_qt(self):
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])

    def test_main_window_eclipse_to_developer_signal_flow(self, tmp_path):
        import tifffile
        from gui.main_window import MainWindow

        win = MainWindow()
        try:
            # Create temporary base TIFF
            base_path = str(tmp_path / "mw_test_base.tif")
            h, w = 40, 50
            base_img = np.random.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
            tifffile.imwrite(base_path, base_img, photometric='rgb')

            raster_layers = [
                {
                    "name": "01 - NRGF",
                    "image_data": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                    "blend_mode": BLEND_MODE_SCREEN,
                    "opacity": 0.15
                },
                {
                    "name": "03 - MGN Multiescala",
                    "image_data": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                    "blend_mode": BLEND_MODE_LUMINOSITY,
                    "opacity": 0.40
                },
            ]

            # Initially not on Developer tab (e.g. on Stacker tab 0)
            win.tab_widget.setCurrentIndex(0)
            assert win.tab_widget.currentIndex() == 0

            # Emit stack export signal from Eclipse tab
            win.tab_eclipse.export_coronal_stack_to_developer.emit(base_path, raster_layers)

            # Verify automatic switch to Developer tab (index 1)
            assert win.tab_widget.currentIndex() == 1

            # Verify developer tab loaded base and layers
            dev = win.tab_developer
            assert dev.image_32bit is not None
            assert dev.image_32bit.shape[:2] == (h, w)
            assert len(dev.mask_layers_widget.layers) == 3
            assert dev.mask_layers_widget.layers[0].name == "03 - MGN Multiescala"
            assert dev.mask_layers_widget.layers[1].name == "01 - NRGF"
            assert dev.mask_layers_widget.layers[2].mask_type == MASK_TYPE_IMAGE_BASE
        finally:
            from tests.conftest import close_widget
            close_widget(win, self.app)


class TestProjectIOMultipleRasterLayersWithBrush:
    """Test full multi-layer project IO with brush masks, blend modes, and reload."""

    def test_save_and_reload_multiple_coronal_layers(self, tmp_path):
        from core.project_io import save_devloom_project, load_devloom_project

        proj_path = str(tmp_path / "coronal_full_stack.devloom")
        h, w = 40, 50

        # Layer 1: NRGF with Screen
        nrgf_img = np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32)
        nrgf_layer = MaskLayer(
            name="01 - NRGF",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=nrgf_img,
            blend_mode=BLEND_MODE_SCREEN,
            opacity=0.15
        )

        # Layer 2: MGN with Luminosity and painted brush mask
        mgn_img = np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32)
        brush_m = np.random.uniform(0, 1, size=(h, w)).astype(np.float32)
        mgn_layer = MaskLayer(
            name="03 - MGN Multiescala",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=mgn_img,
            blend_mode=BLEND_MODE_LUMINOSITY,
            opacity=0.40,
            brush_mask=brush_m
        )

        ok = save_devloom_project(proj_path, developer_state={}, mask_layers=[nrgf_layer, mgn_layer])
        assert ok is True

        res = load_devloom_project(proj_path)
        loaded = res["mask_layers"]
        assert len(loaded) == 2

        # Verify Layer 0 (NRGF)
        assert loaded[0]["name"] == "01 - NRGF"
        assert loaded[0]["blend_mode"] == BLEND_MODE_SCREEN
        assert loaded[0]["opacity"] == 0.15
        diff_nrgf = float(np.max(np.abs(nrgf_img - loaded[0]["image_data"])))
        assert diff_nrgf < 2e-4

        # Verify Layer 1 (MGN)
        assert loaded[1]["name"] == "03 - MGN Multiescala"
        assert loaded[1]["blend_mode"] == BLEND_MODE_LUMINOSITY
        assert loaded[1]["opacity"] == 0.40
        diff_mgn = float(np.max(np.abs(mgn_img - loaded[1]["image_data"])))
        assert diff_mgn < 2e-4
        assert loaded[1]["brush_mask"] is not None
        diff_brush = float(np.max(np.abs(brush_m - loaded[1]["brush_mask"])))
        assert diff_brush < 1e-2  # 8-bit PNG brush mask quantization tolerance ~ 1/255


class TestPsdWriterBlendModesIntegration:
    """Test astroloom_rs PSD writer support for all astronomical blend mode keys."""

    def test_psd_writer_coronal_blend_modes(self, tmp_path):
        import astroloom_rs
        psd_path = str(tmp_path / "test_blend_modes.psd")
        w, h = 64, 48

        composite_rgb = np.random.uniform(0.1, 0.8, size=(h, w, 3)).astype(np.float32)

        layers = [
            {
                "name": "Fondo Base",
                "rgb": composite_rgb,
                "blend_mode": "norm",
                "opacity": 255,
                "visible": True,
            },
            {
                "name": "01 - NRGF",
                "rgb": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                "blend_mode": "screen",
                "opacity": 38,
                "visible": True,
            },
            {
                "name": "09 - NAFE",
                "rgb": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                "blend_mode": "soft_light",
                "opacity": 51,
                "visible": True,
            },
            {
                "name": "02 - WOW",
                "rgb": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                "blend_mode": "luminosity",
                "opacity": 64,
                "visible": True,
            },
            {
                "name": "03 - MGN",
                "rgb": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                "blend_mode": "overlay",
                "opacity": 102,
                "visible": True,
            },
            {
                "name": "Density Mask",
                "rgb": np.random.uniform(0, 1, size=(h, w, 3)).astype(np.float32),
                "blend_mode": "multiply",
                "opacity": 128,
                "visible": False,
            },
        ]

        astroloom_rs.write_psd_file(
            psd_path,
            w,
            h,
            16,
            composite_rgb,
            layers
        )

        with open(psd_path, "rb") as f:
            header = f.read(26)
        assert header[:4] == b"8BPS"
        assert int.from_bytes(header[4:6], "big") == 1  # version 1
        assert int.from_bytes(header[14:18], "big") == h
        assert int.from_bytes(header[18:22], "big") == w
        assert int.from_bytes(header[22:24], "big") == 16  # 16-bit depth


class TestRasterLayerMaskAndDualThumbnail:
    def test_raster_layer_dual_thumbnail_and_mask_workflow(self):
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        widget = MaskLayersWidget()
        h, w = 40, 50
        test_img = np.ones((h, w, 3), dtype=np.float32) * 0.7
        layer = widget.add_raster_layer("Blue Hour Foreground", test_img, blend_mode="normal")

        assert hasattr(widget, "btn_add_raster")
        assert layer.active_target == "image"
        assert layer.brush_mask is None

        # Check placeholder mask thumbnail
        pix_empty_mask = widget._get_raster_mask_thumbnail_pixmap(layer)
        assert pix_empty_mask is not None
        assert not pix_empty_mask.isNull()

        # Add white mask
        widget._add_raster_layer_mask_white()
        assert layer.brush_mask is not None
        assert layer.brush_mask.shape == (h, w)
        assert np.allclose(layer.brush_mask, 1.0)
        assert layer.active_target == "mask"
        assert layer.brush_mode == "erase"

        # Check active mask thumbnail
        pix_mask = widget._get_raster_mask_thumbnail_pixmap(layer)
        assert pix_mask is not None
        assert not pix_mask.isNull()

        # Switch to image target
        layer.active_target = "image"
        widget._update_list_and_props_state()
        assert layer.active_target == "image"

        # Remove mask
        widget._remove_raster_layer_mask()
        assert layer.brush_mask is None
        assert layer.active_target == "image"

    def test_psd_export_includes_raster_layers_with_masks(self, tmp_path):
        import os
        from core.psd_export import export_developer_psd
        from core.mask_layers import MaskLayer, MASK_TYPE_IMAGE_RASTER
        h, w = 30, 40
        comp = np.zeros((h, w, 3), dtype=np.float32)
        raster_data = np.ones((h, w, 3), dtype=np.float32) * 0.8
        brush_m = np.ones((h, w), dtype=np.float32) * 0.5
        layer = MaskLayer(
            name="Narrowband Ha",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster_data,
            brush_mask=brush_m,
            blend_mode="luminosity",
            opacity=0.9
        )
        out_psd = str(tmp_path / "test_raster_export.psd")
        export_developer_psd(
            filepath=out_psd,
            composite_image=comp,
            starless_image=None,
            stars_image=None,
            ground_image=None,
            sky_mask=None,
            adjustment_layers=[layer]
        )
        assert os.path.exists(out_psd)
        with open(out_psd, "rb") as f:
            header = f.read(4)
        assert header == b"8BPS"

    def test_raster_layer_transform_identity(self):
        layer = MaskLayer(name="Test Layer")
        assert layer.is_transform_identity() is True
        layer.offset_x = 0.05
        assert layer.is_transform_identity() is False
        layer.offset_x = 0.0
        layer.scale_x = 1.2
        assert layer.is_transform_identity() is False
        layer.scale_x = 1.0
        layer.scale_y = 0.8
        assert layer.is_transform_identity() is False
        layer.scale_y = 1.0
        layer.angle = 15.0
        assert layer.is_transform_identity() is False

    def test_raster_layer_independent_scale_x_and_y(self):
        # Canvas negro 100x100
        canvas = np.zeros((100, 100, 3), dtype=np.float32)
        raster = np.ones((100, 100, 3), dtype=np.float32)
        # Escala X = 50% (estrecho), Escala Y = 100% (altura completa)
        layer = MaskLayer(
            name="Anamorphic Scale",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
            scale_x=0.5,
            scale_y=1.0
        )
        res = apply_all_mask_layers(canvas, [layer])
        # Laterales x < 20 y x > 80 deben ser negros (fondo intacto)
        assert np.allclose(res[:, :20, :], 0.0)
        assert np.allclose(res[:, 80:, :], 0.0)
        # Centro x en [35..65] debe estar completamente cubierto por la capa blanca
        assert np.allclose(res[:, 35:65, :], 1.0)

    def test_raster_layer_in_zoom_100_crop(self):
        full_h, full_w = 1000, 1000
        crop_rect = (400, 400, 600, 600)
        cw, ch = 200, 200
        canvas_crop = np.zeros((ch, cw, 3), dtype=np.float32)
        raster = np.ones((full_h, full_w, 3), dtype=np.float32) * 0.8
        
        # Capa sin transformación espacial en Zoom 100%
        layer_ident = MaskLayer(name="Raster Ident", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_RASTER, image_data=raster)
        res_ident = apply_all_mask_layers(canvas_crop, [layer_ident], crop_rect=crop_rect, full_image_shape=(full_h, full_w))
        assert np.allclose(res_ident, 0.8, atol=1e-3), "Capa idéntica en zoom 100% debe coincidir con el valor ráster"

        # Capa con transformación espacial (offset y escala independientes) en Zoom 100%
        layer_trans = MaskLayer(
            name="Raster Moved",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            offset_x=0.05,
            offset_y=-0.05,
            scale_x=0.9,
            scale_y=1.1,
            angle=10.0
        )
        res_trans = apply_all_mask_layers(canvas_crop, [layer_trans], crop_rect=crop_rect, full_image_shape=(full_h, full_w))
        assert not np.isnan(res_trans).any()
        assert not np.isinf(res_trans).any()
        # Debe contener datos de la capa ráster (no estar completamente vacía ni a cero)
        assert np.mean(res_trans) > 0.5, "La capa transformada en zoom 100% no debe perderse ni volverse negra"

    def test_raster_layer_translation_preserves_uncovered_canvas(self):
        # Lienzo base gris uniforme (0.5)
        canvas = np.ones((50, 100, 3), dtype=np.float32) * 0.5
        # Capa ráster blanca (1.0)
        raster = np.ones((50, 100, 3), dtype=np.float32) * 1.0
        # Capa desplazada 50% hacia la derecha
        layer = MaskLayer(
            name="Shifted Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
            offset_x=0.5,
            offset_y=0.0
        )
        res = apply_all_mask_layers(canvas, [layer])
        # La mitad izquierda (x: 0 a 40) debe conservar el valor 0.5 del fondo original intacto
        left_area = res[:, :40, :]
        assert np.allclose(left_area, 0.5, atol=1e-3), "El área no cubierta debe preservar el fondo sin volverse negra"
        # La mitad derecha cubierta (x: 60 a 100) debe tener el blanco de la capa
        right_area = res[:, 60:, :]
        assert np.allclose(right_area, 1.0, atol=1e-3), "El área cubierta debe mostrar la capa ráster"

    def test_raster_layer_scale_and_rotation(self):
        canvas = np.zeros((60, 60, 3), dtype=np.float32)
        raster = np.ones((60, 60, 3), dtype=np.float32)
        # Reducir escala a 40% y rotar 45 grados
        layer = MaskLayer(
            name="Scaled and Rotated",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
            scale_x=0.4,
            scale_y=0.4,
            angle=45.0
        )
        res = apply_all_mask_layers(canvas, [layer])
        # Las esquinas del lienzo deben ser completamente negras (fondo intacto)
        assert res[0, 0, 0] == 0.0
        assert res[0, -1, 0] == 0.0
        assert res[-1, 0, 0] == 0.0
        assert res[-1, -1, 0] == 0.0
        # El centro debe estar cubierto (blanco)
        assert res[30, 30, 0] > 0.9

    def test_mask_layers_widget_transform_controls(self):
        import sys
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        widget = MaskLayersWidget()
        raster_data = np.ones((40, 40, 3), dtype=np.float32)
        layer = widget.add_raster_layer("Transform Test", raster_data)
        widget.select_layer_by_id(layer.id)

        assert hasattr(widget, "grp_transform")
        assert not widget.grp_transform.isHidden()
        assert hasattr(widget, "slider_trans_scale_x")
        assert hasattr(widget, "slider_trans_scale_y")
        assert hasattr(widget, "chk_link_scales")

        # Desplazamiento desde lienzo
        widget.set_layer_transform_from_canvas(0.15, -0.20)
        assert abs(layer.offset_x - 0.15) < 1e-4
        assert abs(layer.offset_y - (-0.20)) < 1e-4
        assert widget.slider_trans_x.value() == 15
        assert widget.slider_trans_y.value() == -20

        # Segundo desplazamiento relativo incremental desde lienzo
        widget.set_layer_transform_from_canvas(0.05, 0.10)
        assert abs(layer.offset_x - 0.20) < 1e-4
        assert abs(layer.offset_y - (-0.10)) < 1e-4
        assert widget.slider_trans_x.value() == 20
        assert widget.slider_trans_y.value() == -10

        # Escala desde lienzo (con proporciones vinculadas)
        widget.chk_link_scales.setChecked(True)
        widget.set_layer_scale_from_canvas(1.5)
        assert abs(layer.scale_x - 1.5) < 1e-4
        assert abs(layer.scale_y - 1.5) < 1e-4
        assert widget.slider_trans_scale_x.value() == 150
        assert widget.slider_trans_scale_y.value() == 150

        # Segundo evento de escala incremental (rueda de ratón multiplicativa)
        widget.set_layer_scale_from_canvas(1.1)
        assert abs(layer.scale_x - 1.65) < 1e-4
        assert abs(layer.scale_y - 1.65) < 1e-4
        assert widget.slider_trans_scale_x.value() == 165
        assert widget.slider_trans_scale_y.value() == 165

        # Desvincular proporciones y modificar solo Escala X
        widget.chk_link_scales.setChecked(False)
        widget.slider_trans_scale_x.setValue(200)
        assert abs(layer.scale_x - 2.0) < 1e-4
        assert abs(layer.scale_y - 1.65) < 1e-4  # Y no debe cambiar
        assert widget.slider_trans_scale_y.value() == 165

        # Restablecer
        widget._reset_layer_transform()
        assert layer.offset_x == 0.0
        assert layer.offset_y == 0.0
        assert layer.scale_x == 1.0
        assert layer.scale_y == 1.0
        assert layer.angle == 0.0
        assert widget.slider_trans_x.value() == 0
        assert widget.slider_trans_scale_x.value() == 100
        assert widget.slider_trans_scale_y.value() == 100
        assert widget.chk_link_scales.isChecked() is True

    def test_psd_export_with_transformed_raster_layer(self, tmp_path):
        import os
        from core.psd_export import export_developer_psd
        from core.mask_layers import MaskLayer, MASK_TYPE_IMAGE_RASTER
        h, w = 40, 40
        comp = np.zeros((h, w, 3), dtype=np.float32)
        raster_data = np.ones((h, w, 3), dtype=np.float32) * 0.7
        layer = MaskLayer(
            name="Transformed Raster",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster_data,
            offset_x=0.1,
            offset_y=-0.1,
            scale=0.8,
            angle=15.0
        )
        out_psd = str(tmp_path / "test_transformed_raster.psd")
        export_developer_psd(
            filepath=out_psd,
            composite_image=comp,
            starless_image=None,
            stars_image=None,
            ground_image=None,
            sky_mask=None,
            adjustment_layers=[layer]
        )
        assert os.path.exists(out_psd)
        with open(out_psd, "rb") as f:
            header = f.read(4)
        assert header == b"8BPS"

    def test_canvas_map_point_fit_mode_scaling(self):
        """Verifica que en modo Fit las coordenadas del ratón en el proxy se escalen con precisión al lienzo maestro."""
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QPixmap, QImage
        from gui.canvas import MaskCanvas

        app = QApplication.instance() or QApplication([])
        canvas = MaskCanvas()

        # Simular base_pixmap de previsualización (1068 x 1600)
        qimg = QImage(1068, 1600, QImage.Format_RGB888)
        qimg.fill(0)
        canvas.base_pixmap = QPixmap.fromImage(qimg)

        # Máscara de pincel maestra (3417 x 5116)
        canvas.layer_brush_mask = np.zeros((5116, 3417), dtype=np.float32)
        canvas.is_zoomed = False

        # Clic en el proxy cerca del árbol: x=700, y=1200
        ipt = QPoint(700, 1200)
        screen_r = 30
        mask_pt, mask_r = canvas._map_point_to_layer_mask(ipt, screen_r)

        expected_x = int(round(700.0 * (3417.0 / 1068.0)))
        expected_y = int(round(1200.0 * (5116.0 / 1600.0)))

        assert mask_pt is not None
        assert abs(mask_pt.x() - expected_x) <= 1
        assert abs(mask_pt.y() - expected_y) <= 1
        assert mask_r > screen_r  # El radio debe escalar proporcionalmente a la resolución maestra

    def test_get_layer_image_shape_prioritizes_master_reference(self):
        """Verifica que la forma de la máscara se asigne siempre a la resolución del lienzo base y no a la de la capa ráster importada."""
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        widget = MaskLayersWidget()

        # Canvas maestro de 5116 x 3417
        master_img = np.zeros((5116, 3417, 3), dtype=np.float32)
        widget.set_getters(img_getter=lambda: master_img, mask_getter=lambda: None)

        # Capa ráster de otra resolución / aspect ratio (4000 x 6000)
        raster_data = np.zeros((4000, 6000, 3), dtype=np.float32)
        layer = MaskLayer(
            name="Test Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster_data
        )

        h_m, w_m = widget._get_layer_image_shape(layer)
        h_d, w_d = widget.grp_mask_def._get_layer_image_shape(layer)
        assert (h_m, w_m) == (5116, 3417), f"Esperado (5116, 3417), obtenido ({h_m}, {w_m})"
        assert (h_d, w_d) == (5116, 3417), f"MaskDefinitionWidget debe coincidir con MaskLayersWidget, obtenido ({h_d}, {w_d})"

        widget.set_getters(img_getter=lambda: None, mask_getter=lambda: None)
        assert widget._get_layer_image_shape(layer) == (4000, 6000)
        assert widget.grp_mask_def._get_layer_image_shape(layer) == (4000, 6000)
        widget.close()
        widget.deleteLater()

    def test_add_raster_layer_mask_black_and_white(self):
        """Verifica la creación directa de máscara blanca (revelar) y negra (ocultar)."""
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        widget = MaskLayersWidget()
        master_img = np.zeros((100, 150, 3), dtype=np.float32)
        widget.set_getters(img_getter=lambda: master_img, mask_getter=lambda: None)

        layer = widget.add_raster_layer(name="Test Layer", image_data=master_img.copy())
        widget.select_layer_by_id(layer.id)

        # Probar Máscara Blanca
        widget._add_raster_layer_mask_white()
        assert layer.brush_mask is not None
        assert layer.brush_mask.shape == (100, 150)
        assert np.all(layer.brush_mask == 1.0)
        assert layer.active_target == "mask"
        assert layer.brush_mode == "erase"

        # Probar Máscara Negra
        widget._add_raster_layer_mask_black()
        assert layer.brush_mask is not None
        assert layer.brush_mask.shape == (100, 150)
        assert np.all(layer.brush_mask == 0.0)
        assert layer.active_target == "mask"
        assert layer.brush_mode == "paint"

    def test_add_raster_layer_mask_ground_and_sky_from_master(self):
        """Verifica la asignación de máscara de suelo y cielo en capa ráster a partir de la máscara maestra."""
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        widget = MaskLayersWidget()
        master_img = np.zeros((100, 150, 3), dtype=np.float32)
        # Máscara maestra: 1.0 en cielo (arriba), 0.0 en suelo (abajo)
        master_mask = np.zeros((100, 150), dtype=np.float32)
        master_mask[:50, :] = 1.0  # Cielo arriba

        widget.set_getters(img_getter=lambda: master_img, mask_getter=lambda: master_mask)

        layer = widget.add_raster_layer(name="Toma Hora Azul", image_data=master_img.copy())
        widget.select_layer_by_id(layer.id)

        # 1. Probar Máscara Suelo: suelo visible (1.0 abajo), cielo oculto (0.0 arriba)
        widget._add_raster_layer_mask_ground(source_choice="master")
        assert layer.brush_mask is not None
        assert layer.brush_mask.shape == (100, 150)
        assert np.all(layer.brush_mask[:50, :] == 0.0)  # Cielo oculto
        assert np.all(layer.brush_mask[50:, :] == 1.0)  # Suelo revelado
        assert layer.active_target == "mask"

        # 2. Probar Máscara Cielo: cielo visible (1.0 arriba), suelo oculto (0.0 abajo)
        widget._add_raster_layer_mask_sky(source_choice="master")
        assert layer.brush_mask is not None
        assert layer.brush_mask.shape == (100, 150)
        assert np.all(layer.brush_mask[:50, :] == 1.0)  # Cielo revelado
        assert np.all(layer.brush_mask[50:, :] == 0.0)  # Suelo oculto
        assert layer.active_target == "mask"

    def test_add_raster_layer_mask_ground_ai_detection(self):
        """Verifica la detección automática de horizonte con IA/algoritmo sobre la capa ráster y emisión de señal."""
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        widget = MaskLayersWidget()
        # Imagen sintética: mitad superior clara (cielo hora azul), mitad inferior oscura (suelo)
        synthetic_img = np.zeros((100, 100, 3), dtype=np.float32)
        synthetic_img[:50, :, 0] = 0.3
        synthetic_img[:50, :, 1] = 0.5
        synthetic_img[:50, :, 2] = 0.9  # Azul cielo crepúsculo

        widget.set_getters(img_getter=lambda: synthetic_img, mask_getter=lambda: None)

        layer = widget.add_raster_layer(name="Hora Azul Ráster", image_data=synthetic_img.copy())
        widget.select_layer_by_id(layer.id)

        received_masks = []
        widget.master_mask_updated.connect(lambda m: received_masks.append(m))

        widget._add_raster_layer_mask_ground(source_choice="raster")
        assert layer.brush_mask is not None
        assert layer.brush_mask.shape == (100, 100)
        assert layer.brush_mask.min() >= 0.0
        assert layer.brush_mask.max() <= 1.0
        # Debe haberse emitido la señal de sincronización de máscara maestra
        assert len(received_masks) == 1
        assert received_masks[0].shape == (100, 100)

    def test_invert_selected_brush_mask(self):
        """Verifica que invertir la máscara alterne valores (1.0 - m) y conmute modo de pincel."""
        from gui.widgets.mask_layers_widget import MaskLayersWidget
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        widget = MaskLayersWidget()
        master_img = np.zeros((100, 150, 3), dtype=np.float32)
        widget.set_getters(img_getter=lambda: master_img, mask_getter=lambda: None)

        layer = widget.add_raster_layer(name="Test Layer", image_data=master_img.copy())
        widget.select_layer_by_id(layer.id)

        # Crear máscara negra parcial: mitad izquierda 0.0, mitad derecha 1.0
        mask_test = np.zeros((100, 150), dtype=np.float32)
        mask_test[:, 75:] = 1.0
        layer.brush_mask = mask_test
        layer.brush_mode = "paint"

        # Invertir
        widget.invert_selected_brush_mask()
        assert np.all(layer.brush_mask[:, :75] == 1.0)
        assert np.all(layer.brush_mask[:, 75:] == 0.0)
        assert layer.brush_mode == "erase"

        # Invertir nuevamente
        widget.invert_selected_brush_mask()
        assert np.all(layer.brush_mask[:, :75] == 0.0)
        assert np.all(layer.brush_mask[:, 75:] == 1.0)
        assert layer.brush_mode == "paint"

    def test_layer_move_and_brush_toggle(self):
        """Verifica que conmutar el modo mover desactive el pincel sin lanzar AttributeError."""
        from PySide6.QtWidgets import QApplication
        from gui.tab_developer import DeveloperTab
        from tests.conftest import close_widget

        app = QApplication.instance() or QApplication([])
        tab = DeveloperTab()
        try:
            tab.canvas.set_layer_brush_enabled(True)
            assert tab.canvas.layer_brush_active is True
            tab._on_layer_move_tool_toggled(True)
            assert tab.canvas.layer_brush_active is False
            assert tab.canvas.layer_move_active is True

            tab._on_layer_move_tool_toggled(False)
            assert tab.canvas.layer_move_active is False
        finally:
            close_widget(tab, app)


class TestDeconvGroundSeparation:
    """Verifica que la deconvolución óptica y ajustes de capa preserven la nitidez del suelo."""

    def test_deconv_draft_scrubbing_preserves_ground_sharpness(self):
        from gui.developer.developer_state import DeveloperState
        from gui.developer.pipeline import apply_developer_pipeline
        from core.mask_layers import (
            MaskLayer, MASK_TYPE_IMAGE_STARS, MASK_TYPE_IMAGE_GROUND,
            MASK_TYPE_IMAGE_STARLESS, LAYER_KIND_IMAGE
        )

        h, w = 1000, 1600
        mask = np.zeros((h, w, 3), dtype=np.float32)
        mask[:500, :] = 1.0  # cielo arriba, suelo abajo

        target = np.ones((h, w, 3), dtype=np.float32) * 0.2
        np.random.seed(42)
        target[500:, :] = np.random.rand(500, 1600, 3).astype(np.float32)

        stars_img = np.zeros((h, w, 3), dtype=np.float32)
        stars_l = MaskLayer('Estrellas', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS)
        gnd_l = MaskLayer('Suelo', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_GROUND)
        starless_l = MaskLayer('Starless', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARLESS)
        starless_l.exposure = 0.5

        layers = [stars_l, gnd_l, starless_l]

        state0 = DeveloperState()
        state0.deconv_iterations = 0

        state22 = DeveloperState()
        state22.deconv_iterations = 22

        res0 = apply_developer_pipeline(
            target_img=target, state=state0, precomputed_mask=mask,
            image_stars=stars_img, image_starless=target, mask_layers=layers,
            is_preview=True, is_scrubbing=True
        )
        res22 = apply_developer_pipeline(
            target_img=target, state=state22, precomputed_mask=mask,
            image_stars=stars_img, image_starless=target, mask_layers=layers,
            is_preview=True, is_scrubbing=True
        )

        lap0 = cv2.Laplacian(res0[500:, :, 0], cv2.CV_32F).var()
        lap22 = cv2.Laplacian(res22[500:, :, 0], cv2.CV_32F).var()

        assert abs(lap0 - lap22) < 1e-4, f"El suelo se degradó durante el arrastre con deconvolución: {lap0} vs {lap22}"

    def test_starless_exposure_adjustment_isolates_sky(self):
        from core.mask_layers import (
            MaskLayer, apply_all_mask_layers,
            MASK_TYPE_IMAGE_STARS, MASK_TYPE_IMAGE_GROUND,
            MASK_TYPE_IMAGE_STARLESS, LAYER_KIND_IMAGE
        )

        h, w = 100, 100
        mask = np.zeros((h, w, 3), dtype=np.float32)
        mask[:50, :] = 1.0

        comp = np.zeros((h, w, 3), dtype=np.float32)
        comp[:50, :] = 0.2
        comp[50:, :] = 0.8

        stars_l = MaskLayer('Estrellas', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS)
        gnd_l = MaskLayer('Suelo', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_GROUND)
        starless_l = MaskLayer('Starless', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARLESS)
        starless_l.exposure = 1.0  # +1 EV

        layers = [stars_l, gnd_l, starless_l]
        res = apply_all_mask_layers(comp, layers, master_sky_mask=mask)

        assert abs(res[25, 25, 0] - 0.4) < 1e-3, "La exposición del cielo no se aplicó al cielo"
        assert abs(res[75, 75, 0] - 0.8) < 1e-3, "La exposición del cielo contaminó el suelo"

    def test_layer_slider_pressed_preserves_native_preview_resolution(self):
        from gui.tab_developer import DeveloperTab
        from PySide6.QtWidgets import QApplication
        from tests.conftest import close_widget
        app = QApplication.instance() or QApplication([])

        tab = DeveloperTab()
        try:
            tab._on_layer_slider_pressed()
            assert tab._is_slider_pressed is True
            assert tab._is_scrubbing_heavy_slider is False
            assert tab._is_scrubbing_layer_slider is True

            tab._on_slider_interaction_finished()
            assert tab._is_slider_pressed is False
            assert tab._is_scrubbing_layer_slider is False
        finally:
            close_widget(tab, app)

    def test_raster_transform_from_canvas_accumulates_offset_and_scales(self):
        from gui.widgets.mask_layers.special_layers_panels import RasterTransformPanel
        from core.mask_layers import MaskLayer, LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_RASTER
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])

        layer = MaskLayer('Coronal', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_RASTER)
        layer.image_data = np.zeros((100, 100, 3), dtype=np.float32)
        panel = RasterTransformPanel()
        panel.set_layer_getter(lambda: layer)
        panel.update_for_layer(layer)

        assert layer.offset_x == 0.0
        assert layer.offset_y == 0.0
        assert layer.scale == 1.0

        # Incremental move from canvas
        panel.set_layer_transform_from_canvas(0.05, -0.02)
        assert abs(layer.offset_x - 0.05) < 1e-4
        assert abs(layer.offset_y - (-0.02)) < 1e-4
        assert panel.slider_trans_x.value() == 5
        assert panel.slider_trans_y.value() == -2

        # Second incremental move
        panel.set_layer_transform_from_canvas(0.03, 0.01)
        assert abs(layer.offset_x - 0.08) < 1e-4
        assert abs(layer.offset_y - (-0.01)) < 1e-4
        assert panel.slider_trans_x.value() == 8
        assert panel.slider_trans_y.value() == -1

        # Multiplicative scaling
        panel.set_layer_scale_from_canvas(1.10)
        assert abs(layer.scale_x - 1.10) < 1e-4
        assert abs(layer.scale_y - 1.10) < 1e-4
        assert panel.slider_trans_scale_x.value() == 110

        panel.set_layer_scale_from_canvas(1.10)
        assert abs(layer.scale_x - 1.21) < 1e-4
        assert panel.slider_trans_scale_x.value() == 121

    def test_raster_horizon_mask_ground_and_sky_polarity_and_shape(self):
        from gui.widgets.mask_layers.mask_definition_panels import MaskDefinitionWidget
        from core.mask_layers import MaskLayer, LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_RASTER
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])

        h_r, w_r = 120, 160
        h_c, w_c = 100, 100
        layer = MaskLayer('Capa Ráster', layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_RASTER)
        layer.image_data = np.zeros((h_r, w_r, 3), dtype=np.float32)

        # Master sky mask in scene (50x80): top half sky (1.0), bottom half ground (0.0)
        master_mask = np.zeros((50, 80), dtype=np.float32)
        master_mask[:25, :] = 1.0

        def_widget = MaskDefinitionWidget()
        try:
            def_widget.set_getters(
                img_getter=lambda: np.zeros((h_c, w_c, 3), dtype=np.float32),
                mask_getter=lambda: master_mask,
                stars_getter=lambda: None,
                starless_getter=lambda: None,
                layers_getter=lambda: [layer],
                selected_layer_getter=lambda: layer
            )

            # Test Ground Mask (1.0 ground / bottom, 0.0 sky / top) en espacio del lienzo maestro
            def_widget._apply_raster_horizon_mask(is_ground=True, source_choice="master")
            assert layer.brush_mask is not None
            assert layer.brush_mask.shape == (h_c, w_c), "Debe ajustarse al espacio de coordenadas del lienzo base"
            assert layer.brush_mask.ndim == 2, "La máscara debe ser bidimensional"
            assert layer.brush_mode == "erase"
            assert np.all(layer.brush_mask[:40, :] < 0.1)
            assert np.all(layer.brush_mask[60:, :] > 0.9)

            # Test Sky Mask (1.0 sky / top, 0.0 ground / bottom)
            def_widget._apply_raster_horizon_mask(is_ground=False, source_choice="master")
            assert layer.brush_mask is not None
            assert layer.brush_mask.shape == (h_c, w_c)
            assert np.all(layer.brush_mask[:40, :] > 0.9)
            assert np.all(layer.brush_mask[60:, :] < 0.1)

            # Test 3D master mask squeezing y respaldo a dimensiones del ráster sin imagen base
            master_3d = np.zeros((50, 80, 3), dtype=np.float32)
            master_3d[:25, :, :] = 1.0
            def_widget._master_mask_getter = lambda: master_3d
            def_widget._image_reference_getter = lambda: None
            def_widget._apply_raster_horizon_mask(is_ground=True, source_choice="master")
            assert layer.brush_mask.ndim == 2
            assert layer.brush_mask.shape == (h_r, w_r)
        finally:
            def_widget.close()
            def_widget.deleteLater()

    def test_raster_layer_limit_mask_without_brush_mask(self):
        """Una capa ráster sin brush_mask debe respetar limit_mask (sky/ground) al aplicarse."""
        from core.mask_layers import (
            MaskLayer, apply_all_mask_layers,
            LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_RASTER,
            LIMIT_MASK_SKY, LIMIT_MASK_GROUND,
        )

        h, w = 40, 40
        base = np.full((h, w, 3), 0.20, dtype=np.float32)
        raster = np.full((h, w, 3), 0.80, dtype=np.float32)
        sky_mask = np.zeros((h, w), dtype=np.float32)
        sky_mask[:20, :] = 1.0

        layer_sky = MaskLayer(
            name="Ráster Cielo",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            limit_mask=LIMIT_MASK_SKY,
        )
        assert layer_sky.brush_mask is None
        out_sky = apply_all_mask_layers(base, [layer_sky], master_sky_mask=sky_mask, use_cache=False)
        assert np.allclose(out_sky[:20, :, :], 0.80, atol=1e-4)
        assert np.allclose(out_sky[20:, :, :], 0.20, atol=1e-4)

        layer_gnd = MaskLayer(
            name="Ráster Suelo",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raster,
            limit_mask=LIMIT_MASK_GROUND,
        )
        out_gnd = apply_all_mask_layers(base, [layer_gnd], master_sky_mask=sky_mask, use_cache=False)
        assert np.allclose(out_gnd[:20, :, :], 0.20, atol=1e-4)
        assert np.allclose(out_gnd[20:, :, :], 0.80, atol=1e-4)











