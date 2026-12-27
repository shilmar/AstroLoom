import pytest
import numpy as np
import cv2
from core.mask_layers import (
    MaskLayer,
    apply_all_mask_layers,
    LAYER_KIND_IMAGE,
    MASK_TYPE_IMAGE_RASTER,
    BLEND_MODE_NORMAL,
    BLEND_MODE_SCREEN,
    HAS_RUST
)


class TestPhase1Optimizations:
    """Verifica las optimizaciones de la Fase 1 del informe de rendimiento."""

    def test_sanitize_image_data_on_ingest(self):
        """Verifica que el saneamiento de NaN/Inf, tipos y canales se ejecuta en la ingesta."""
        # 1. Array con NaN e Inf y tipo uint8
        u8_data = np.zeros((10, 10), dtype=np.uint8)
        u8_data[2, 2] = 255
        layer = MaskLayer(
            name="U8 Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=u8_data
        )
        assert layer.image_data.dtype == np.float32
        assert layer.image_data.ndim == 3
        assert layer.image_data.shape == (10, 10, 3)
        assert np.isclose(layer.image_data[2, 2, 0], 1.0)

        # 2. Array float32 con NaNs e Infs
        nan_data = np.full((8, 8, 3), 0.5, dtype=np.float32)
        nan_data[0, 0, 0] = np.nan
        nan_data[1, 1, 1] = np.inf
        nan_data[2, 2, 2] = -np.inf
        layer_nan = MaskLayer(
            name="NaN Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=nan_data
        )
        assert not np.isnan(layer_nan.image_data).any()
        assert not np.isinf(layer_nan.image_data).any()
        assert layer_nan.image_data[0, 0, 0] == 0.0
        assert layer_nan.image_data[1, 1, 1] == 1.0
        assert layer_nan.image_data[2, 2, 2] == 0.0

        # 3. set_image_data helper
        layer_nan.set_image_data(np.array([[np.nan, 2.0]], dtype=np.float32))
        assert layer_nan.image_data.ndim == 3
        assert not np.isnan(layer_nan.image_data).any()

    def test_raster_layer_rust_adjustments(self):
        """Verifica que las capas ráster ejecutan los ajustes tonales con Rust."""
        canvas = np.full((50, 50, 3), 0.2, dtype=np.float32)
        raw_img = np.full((50, 50, 3), 0.4, dtype=np.float32)

        layer = MaskLayer(
            name="Raster Rust",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raw_img,
            blend_mode=BLEND_MODE_NORMAL,
            opacity=1.0,
            exposure=0.5,
            contrast=0.1,
            saturation=1.2,
            temp=0.05,
            tint=-0.05,
            highlights=0.1,
            shadows=0.1
        )

        res = apply_all_mask_layers(canvas, [layer])
        assert res.shape == (50, 50, 3)
        assert res.dtype == np.float32
        assert not np.isnan(res).any()
        assert not np.isinf(res).any()
        # El resultado debe reflejar el estirado/ajuste
        assert np.mean(res) > 0.4

    def test_layer_image_provider_thumbnail_downsampling(self):
        """Verifica que _get_layer_image_for_histogram escala previo a ajustes."""
        from types import SimpleNamespace
        from gui.developer.canvas_tools.layer_tools import LayerCanvasToolsController

        tab = SimpleNamespace(
            image_32bit=np.zeros((100, 100, 3), dtype=np.float32),
            preview_proxy=np.zeros((50, 50, 3), dtype=np.float32),
        )
        ctrl = LayerCanvasToolsController(tab)

        raw_24mp_sim = np.full((2000, 3000, 3), 0.3, dtype=np.float32)
        layer = MaskLayer(
            name="Large Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=raw_24mp_sim,
            exposure=0.2
        )

        # 1. Llamada para miniatura (target_size especificado)
        img_thumb, m_thumb, is_stars = ctrl._get_layer_image_for_histogram(layer, target_size=(48, 48))
        assert img_thumb is not None
        assert img_thumb.shape == (48, 48, 3)
        assert is_stars is False

        # 2. Llamada para histograma (sin target_size, debe usar proxy o <= 1024)
        img_hist, _, _ = ctrl._get_layer_image_for_histogram(layer, target_size=None)
        assert img_hist is not None
        # Como preview_proxy es (50, 50), debe adoptar esa resolución
        assert img_hist.shape == (50, 50, 3)
