"""
Validación de rendimiento y verificación de integridad lógica para las propuestas del documento:
auditor_a_de_rendimiento_y_plan_de_optimizaci_n_para_antigravity.md
"""
import time
import copy
import dataclasses
import numpy as np
import cv2
import pytest

from core.mask_layers import (
    MaskLayer,
    MASK_TYPE_BRUSH,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    apply_all_mask_layers,
    compute_layer_mask,
    compute_curve_lut_from_points,
    HAS_RUST
)
from gui.developer.developer_state import DeveloperState


class TestAuditOptimizationsAndRisks:
    """Pruebas cuantitativas de rendimiento y verificación de riesgos lógicos."""

    # -------------------------------------------------------------------------
    # Hallazgo 1 & Tarea 1: asdict vs direct dict en MaskLayer
    # -------------------------------------------------------------------------
    def test_benchmark_to_dict_asdict_vs_direct(self):
        """Mide la diferencia de tiempo y verifica paridad estricta entre asdict y dict directo."""
        # Simular una máscara de pincel de 24 MP (4000x6000 float32 = 96 MB)
        brush_24mp = np.ones((4000, 6000), dtype=np.float32) * 0.5
        layer = MaskLayer(
            name="Pincel 24MP",
            mask_type=MASK_TYPE_BRUSH,
            brush_mask=brush_24mp,
            exposure=1.25,
            contrast=0.2,
            curve_points=[(0.0, 0.0), (0.4, 0.6), (1.0, 1.0)]
        )

        excluded = {
            "custom_mask", "custom_mask_version", "image_data", "image_data_version",
            "proxy_preview", "proxy_draft", "brush_mask", "curve_lut",
            "brush_mask_preview", "brush_mask_draft"
        }

        # 1. Medir serialización con dataclasses.asdict
        t0 = time.perf_counter()
        d_asdict = dataclasses.asdict(layer)
        for ex in excluded:
            d_asdict.pop(ex, None)
        t_asdict = (time.perf_counter() - t0) * 1000.0

        # 2. Medir to_dict nuevo de la clase
        t0 = time.perf_counter()
        d_direct = layer.to_dict(encode_mask=False)
        t_direct = (time.perf_counter() - t0) * 1000.0

        print(f"\n[BENCHMARK] to_dict asdict: {t_asdict:.2f} ms | directo: {t_direct:.4f} ms | ratio: {t_asdict/max(1e-4, t_direct):.1f}x")

        # Comprobar paridad funcional estricta sin umbrales de tiempo dependientes de CPU
        assert d_asdict == d_direct
        assert "brush_mask" not in d_direct

    # -------------------------------------------------------------------------
    # Hallazgo 2 & Tarea 1: shallow_snapshot vs deepcopy
    # -------------------------------------------------------------------------
    def test_shallow_snapshot_performance_and_isolation(self):
        """Verifica que shallow_snapshot es ultrarrápido y aísla escalares entre UI y Worker."""
        brush = np.zeros((1000, 1000), dtype=np.float32)
        brush[:10, :10] = 0.75
        layer = MaskLayer(
            name="Capa UI",
            mask_type=MASK_TYPE_BRUSH,
            brush_mask=brush,
            exposure=0.5,
            curve_points=[(0.0, 0.0), (1.0, 1.0)]
        )

        # Snapshot superficial CoW
        snap = layer.shallow_snapshot()

        # Aislamiento: modificar escalar en UI no muta el snapshot
        layer.exposure = 1.5
        assert snap.exposure == 0.5

        # Los tiles CoW se comparten sin materializar ni clonar bytes densos
        assert snap.__dict__.get("_brush_dense_cache") is None
        assert snap.brush_tiled is not None and layer.brush_tiled is not None
        assert snap.brush_tiled.unique_dense_tile_ids_and_bytes() == layer.brush_tiled.unique_dense_tile_ids_and_bytes()
        assert np.array_equal(snap.brush_mask, layer.brush_mask)

    def test_risk_analysis_dust_spots_in_developer_state(self, qapp):
        """Verifica que _capture_state(include_mask_layers=False) conserva dust_spots para el render."""
        from gui.tab_developer import DeveloperTab
        from tests.conftest import close_widget

        tab = DeveloperTab()
        try:
            tab.image_32bit = np.zeros((64, 64, 3), dtype=np.float32)
            spots = [{"x": 20.0, "y": 30.0, "radius": 8.0}]
            tab.canvas.set_dust_spots(spots)
            captured = tab._capture_state(include_mask_layers=False)
            assert captured.get("dust_spots") == spots
            state = DeveloperState.from_dict(captured)
            assert state.dust_spots == spots
        finally:
            close_widget(tab, qapp)

    def test_risk_analysis_id_cache_hazard(self):
        """Verifica que _array_cache_token exige versión monotónica y evita colisiones por id()/GC."""
        from core.mask_layers import _UNCACHEABLE, _array_cache_token, next_array_version

        arr_a = np.ones((50, 50), dtype=np.float32)
        # Sin versión explícita el array no es cacheable (evita stale hits por mutación in-place)
        assert _array_cache_token(arr_a) is _UNCACHEABLE

        ver_a = next_array_version()
        tok_a = _array_cache_token(arr_a, version=ver_a)

        # Reasignación / nueva versión genera token distinto incluso tras GC y misma forma/contenido
        del arr_a
        arr_b = np.ones((50, 50), dtype=np.float32)
        ver_b = next_array_version()
        assert _array_cache_token(arr_b, version=ver_b) != tok_a

    def test_bug_gnd_denoise_truncation(self, qapp):
        """Verifica que gnd_denoise_val (0..1) no se trunca a 0 al mover controles de suelo en DeveloperTab."""
        from gui.tab_developer import DeveloperTab
        from tests.conftest import close_widget

        tab = DeveloperTab()
        try:
            tab.on_gnd_denoise_changed(70)
            assert tab.gnd_denoise_val == pytest.approx(0.70, abs=1e-5)
            tab.on_gnd_ev_changed(50)
            assert tab.gnd_denoise_val == pytest.approx(0.70, abs=1e-5)
            assert tab.mask_layers_widget.grp_gnd_special.slider_gnd_special_dn.value() == 70
        finally:
            close_widget(tab, qapp)

    # -------------------------------------------------------------------------
    # Tarea 2: Mipmaps de brush_mask y Caché de Gradientes
    # -------------------------------------------------------------------------
    def test_brush_proxies_generation_and_invalidation(self):
        """Verifica la generación perezosa de proxies y su invalidación."""
        mask = np.ones((2000, 3000), dtype=np.float32)
        layer = MaskLayer(name="Test Brush Proxy", mask_type=MASK_TYPE_BRUSH, brush_mask=mask)

        # 1. Generación perezosa
        assert layer.brush_mask_preview is None
        assert layer.brush_mask_draft is None
        p_prev = layer.get_brush_proxy("preview")
        assert p_prev is not None
        assert max(p_prev.shape[:2]) <= 1600

        p_draft = layer.get_brush_proxy("draft")
        assert p_draft is not None
        assert max(p_draft.shape[:2]) <= 800

        # Versión inicial
        v0 = layer.brush_mask_version

        # 2. Invalidación
        layer.invalidate_brush_proxies()
        assert layer.brush_mask_version == v0 + 1
        assert layer.brush_mask_preview is None
        assert layer.brush_mask_draft is None

        # 3. set_brush_mask helper
        new_mask = np.zeros((1000, 1000), dtype=np.float32)
        layer.set_brush_mask(new_mask)
        assert layer.brush_mask_version == v0 + 2
        assert layer.has_brush_mask
        assert layer.brush_mask_shape == new_mask.shape
        assert np.array_equal(layer.brush_mask, new_mask)

    def test_gradient_caching_in_compute_layer_mask(self):
        """Verifica que compute_layer_mask cachea gradientes y recalcula solo al cambiar geometría."""
        base = np.zeros((500, 500, 3), dtype=np.float32)
        layer = MaskLayer(
            name="Test Grad Cache",
            mask_type=MASK_TYPE_GRADIENT_LINEAR,
            linear_p0=(0.2, 0.2),
            linear_p1=(0.8, 0.8)
        )

        # Primera llamada: calcula y guarda en caché
        m1 = compute_layer_mask(layer, base)
        assert getattr(layer, "_cached_grad_mask", None) is not None
        key1 = layer._cached_grad_key

        # Segunda llamada con idénticos parámetros: acierto de caché instantáneo
        m2 = compute_layer_mask(layer, base)
        assert layer._cached_grad_key == key1
        assert np.allclose(m1, m2)

        # Modificar punto final del gradiente: debe invalidar y recalcular
        layer.linear_p1 = (0.5, 0.5)
        m3 = compute_layer_mask(layer, base)
        assert layer._cached_grad_key != key1

    # -------------------------------------------------------------------------
    # Tarea 3: Capa de Estrellas no muta atributos en la instancia original
    # -------------------------------------------------------------------------
    def test_stars_layer_no_mutation_on_original_layer(self):
        """Verifica que apply_all_mask_layers no muta layer.temp / layer.tint del objeto original."""
        from core.mask_layers import LAYER_KIND_IMAGE
        canvas = np.full((100, 100, 3), 0.1, dtype=np.float32)
        stars = np.full((100, 100, 3), 0.5, dtype=np.float32)
        star_layer = MaskLayer(
            name="Estrellas",
            layer_kind=LAYER_KIND_IMAGE,
            mask_type=MASK_TYPE_IMAGE_STARS,
            exposure=0.5,
            temp=0.42,  # Valores no neutros
            tint=-0.35
        )

        res = apply_all_mask_layers(canvas, [star_layer], stars_image=stars, use_cache=False)
        assert res is not None
        # Debe incrementar brillo por exposure=0.5 manteniendo neutralidad espectral (temp/tint ignorados)
        assert float(res.mean()) > float(canvas.mean()) + 0.1
        assert np.allclose(res[..., 0], res[..., 1], atol=1e-5)
        assert np.allclose(res[..., 1], res[..., 2], atol=1e-5)
        # La instancia original conservó sus valores intactos
        assert star_layer.temp == 0.42
        assert star_layer.tint == -0.35

    # -------------------------------------------------------------------------
    # Auditoría: Deshacer / Rehacer integral de capas (Brush, Gradient, etc.)
    # -------------------------------------------------------------------------
    def test_layer_undo_redo_atomic_integrity(self, qapp):
        """Verifica que el historial de deshacer/rehacer preserve capas y máscaras sin pérdida."""
        from gui.tab_developer import DeveloperTab
        from tests.conftest import close_widget

        tab = DeveloperTab()
        try:
            tab.image_32bit = np.zeros((100, 100, 3), dtype=np.float32)
            tab._last_committed_state = tab._capture_state()

            # 1. Añadir gradiente lineal -> deshacer -> rehacer
            assert len(tab.mask_layers_widget.layers) == 0
            tab.mask_layers_widget.btn_add_linear.click()
            assert len(tab.mask_layers_widget.layers) == 1
            assert len(tab.undo_stack) == 1

            tab.undo()
            assert len(tab.mask_layers_widget.layers) == 0
            assert len(tab.redo_stack) == 1

            tab.redo()
            assert len(tab.mask_layers_widget.layers) == 1

            # 2. Arrastre de gradiente en lienzo -> deshacer restaura geometría
            layer = tab.mask_layers_widget.layers[0]
            initial_p0 = layer.linear_p0
            layer.linear_p0 = (0.2, 0.8)
            tab._on_canvas_gradient_drag_finished()
            assert layer.linear_p0 == (0.2, 0.8)

            tab.undo()
            restored_layer = tab.mask_layers_widget.layers[0]
            assert restored_layer.linear_p0 == initial_p0
            assert tab.canvas.active_gradient_layer is restored_layer

            # 3. Preservación estricta de máscara de pincel
            tab.mask_layers_widget.btn_add_brush.click()
            brush_l = tab.mask_layers_widget.layers[0]
            brush_m = np.ones((100, 100), dtype=np.float32) * 0.77
            brush_l.set_brush_mask(brush_m)
            tab._commit_action()

            grad_l = tab.mask_layers_widget.layers[1]
            grad_l.linear_p0 = (0.33, 0.44)
            tab._on_canvas_gradient_drag_finished()

            # Deshacer arrastre de gradiente: la máscara de pincel vecina debe seguir intacta
            tab.undo()
            brush_l_restored = tab.mask_layers_widget.layers[0]
            assert brush_l_restored.brush_mask is not None
            assert np.isclose(brush_l_restored.brush_mask[0, 0], 0.77)

            # 4. Eliminar capa y deshacer para recuperar
            layers_count = len(tab.mask_layers_widget.layers)
            tab.mask_layers_widget.list_layers.setCurrentRow(0)
            tab.mask_layers_widget.btn_delete.click()
            assert len(tab.mask_layers_widget.layers) == layers_count - 1

            tab.undo()
            assert len(tab.mask_layers_widget.layers) == layers_count
            assert tab.mask_layers_widget.layers[0].brush_mask is not None
        finally:
            close_widget(tab, qapp)

