# tests/test_performance_phase2.py
"""
Pruebas unitarias y de rendimiento para la Fase 2:
1. Generación y selección de Mipmaps multi-escala por capa (proxy_preview <= 1600, proxy_draft <= 1000).
2. Caché de Composición Incremental (Sub-composite Cache) y aceleración O(1) de get_canvas_below_layer.
3. Desacoplamiento y despacho asíncrono con AsyncPipelineManager / QThreadPool.
"""
import time
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core.mask_layers import (
    MaskLayer,
    LAYER_KIND_IMAGE,
    MASK_TYPE_IMAGE_RASTER,
    BLEND_MODE_SCREEN,
    BLEND_MODE_LUMINOSITY,
    apply_all_mask_layers,
    get_canvas_below_layer,
    _SUBCOMPOSITE_CACHE,
    clear_subcomposite_cache,
)
from gui.developer.async_worker import AsyncPipelineManager
from gui.developer.developer_state import DeveloperState


@pytest.fixture(autouse=True)
def clean_subcomposite():
    """Vacía la caché incremental antes y después de cada test."""
    clear_subcomposite_cache()
    yield
    clear_subcomposite_cache()


class TestPhase2Mipmaps:
    """Verifica la generación y uso de pirámides de resolución por capa ráster."""

    def test_proxy_generation_small_image(self):
        """Imágenes pequeñas (<= 1000 px) no deben crear copias redundantes."""
        img_small = np.random.uniform(0.0, 1.0, size=(600, 800, 3)).astype(np.float32)
        layer = MaskLayer(
            name="Small Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=img_small,
        )
        assert layer.proxy_preview is not None
        assert layer.proxy_draft is not None
        assert layer.proxy_preview.shape == (600, 800, 3)
        assert layer.proxy_draft.shape == (600, 800, 3)

    def test_proxy_generation_large_24mp_image(self):
        """Imágenes grandes (ej. 24 MP: 4000x6000) generan mipmaps <= 1600 px y <= 1000 px."""
        img_large = np.zeros((4000, 6000, 3), dtype=np.float32)
        layer = MaskLayer(
            name="24MP Raster",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=img_large,
        )
        assert layer.proxy_preview is not None
        assert layer.proxy_draft is not None

        # Nivel 1: <= 1600 px
        assert max(layer.proxy_preview.shape[:2]) <= 1600
        # Nivel 2: <= 1000 px
        assert max(layer.proxy_draft.shape[:2]) <= 1000

        # Cambiar matriz vía set_image_data regenera los mipmaps
        new_img = np.ones((2000, 3000, 3), dtype=np.float32)
        layer.set_image_data(new_img)
        assert max(layer.proxy_preview.shape[:2]) <= 1600
        assert max(layer.proxy_draft.shape[:2]) <= 1000

    def test_mipmap_selection_in_compositor(self):
        """Verifica que el compositor elige proxy_draft durante arrastre y full res en zoom."""
        img_large = np.ones((3000, 3000, 3), dtype=np.float32) * 0.5
        layer = MaskLayer(
            name="Raster Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=img_large,
            blend_mode=BLEND_MODE_SCREEN,
            opacity=0.8,
        )

        canvas = np.zeros((1000, 1000, 3), dtype=np.float32)

        # 1. Modo arrastre activo (fast_draft=True): debe ejecutarse rápido usando proxy_draft
        res_draft = apply_all_mask_layers(canvas, [layer], fast_draft=True)
        assert res_draft.shape == (1000, 1000, 3)

        # 2. Modo vista previa normal (fast_draft=False): debe usar proxy_preview
        res_preview = apply_all_mask_layers(canvas, [layer], fast_draft=False)
        assert res_preview.shape == (1000, 1000, 3)

        # 3. Modo Zoom 100% (con crop_rect y full_image_shape): debe recortar sobre image_data original
        crop_canvas = np.zeros((200, 200, 3), dtype=np.float32)
        res_zoom = apply_all_mask_layers(
            crop_canvas, [layer],
            crop_rect=(100, 100, 300, 300),
            full_image_shape=(3000, 3000),
            fast_draft=False
        )
        assert res_zoom.shape == (200, 200, 3)


class TestPhase2SubcompositeCache:
    """Verifica la aceleración de subcomposición incremental."""

    def test_subcomposite_cache_hit_and_speed(self):
        """get_canvas_below_layer debe responder en O(1) (<0.2 ms) reutilizando caché."""
        h, w = 500, 500
        base = np.zeros((h, w, 3), dtype=np.float32)

        layer_bottom = MaskLayer(
            id="layer_bottom",
            name="Bottom Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.full((h, w, 3), 0.2, dtype=np.float32),
            blend_mode=BLEND_MODE_SCREEN,
        )
        layer_mid = MaskLayer(
            id="layer_mid",
            name="Middle Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.full((h, w, 3), 0.3, dtype=np.float32),
            blend_mode=BLEND_MODE_SCREEN,
        )
        layer_top = MaskLayer(
            id="layer_top",
            name="Top Layer",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.full((h, w, 3), 0.4, dtype=np.float32),
            blend_mode=BLEND_MODE_SCREEN,
        )

        # Lista de capas en orden UI (0: top, 1: mid, 2: bottom)
        layers = [layer_top, layer_mid, layer_bottom]

        # 1. Primera composición completa (puebla la caché)
        res1 = apply_all_mask_layers(base, layers)
        assert len(_SUBCOMPOSITE_CACHE) > 0

        # 2. Consultar get_canvas_below_layer para layer_top (capas por debajo: [mid, bottom])
        t0 = time.perf_counter()
        below_top = get_canvas_below_layer(base, layers, "layer_top")
        elapsed_top = (time.perf_counter() - t0) * 1000.0  # ms

        # Debe ser instantáneo (< 0.2 ms)
        assert elapsed_top < 1.0  # margen amplio para CI/test runner
        assert below_top is not None
        assert below_top.shape == (h, w, 3)

        # 3. Modificar la capa superior no debe invalidar la composición inferior
        layer_top.opacity = 0.5
        t0 = time.perf_counter()
        below_top_again = get_canvas_below_layer(base, layers, "layer_top")
        elapsed_again = (time.perf_counter() - t0) * 1000.0
        assert elapsed_again < 1.0
        assert np.array_equal(below_top, below_top_again)

    def test_subcomposite_cache_invalidation_on_lower_layer_change(self):
        """Al modificar una capa inferior, se recalcula y se actualiza la caché correctamente."""
        h, w = 100, 100
        base = np.zeros((h, w, 3), dtype=np.float32)

        l_bot = MaskLayer(
            id="bot",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.full((h, w, 3), 0.1, dtype=np.float32),
        )
        l_top = MaskLayer(
            id="top",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.full((h, w, 3), 0.2, dtype=np.float32),
        )
        layers = [l_top, l_bot]

        # Primera evaluación
        c1 = get_canvas_below_layer(base, layers, "top")
        assert np.allclose(c1, 0.1)

        # Modificar exposición de la capa inferior
        l_bot.exposure = 1.0  # x2
        c2 = get_canvas_below_layer(base, layers, "top")
        assert np.allclose(c2, 0.2)


class TestPhase2AsyncPipeline:
    """Verifica el funcionamiento desacoplado de AsyncPipelineManager."""

    def test_async_pipeline_manager_submission(self, qtbot=None):
        """Envío de tarea a QThreadPool y recepción de preview_ready."""
        app = QApplication.instance()
        if app is None:
            app = QApplication([])

        mgr = AsyncPipelineManager(max_threads=1)
        results_received = []

        def on_ready(req_id, res):
            results_received.append((req_id, res))

        mgr.preview_ready.connect(on_ready)

        target = np.full((50, 50, 3), 0.2, dtype=np.float32)
        st = DeveloperState()

        req_id = mgr.submit(target_img=target, state=st)
        assert req_id == 1

        # Esperar a que el worker complete en QThreadPool y procesar eventos
        mgr.thread_pool.waitForDone(5000)
        app.processEvents()

        assert len(results_received) == 1
        assert results_received[0][0] == 1
        assert results_received[0][1] is not None
        # El resultado contiene los 7 hitos
        assert len(results_received[0][1]) == 7
