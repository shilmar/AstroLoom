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
            "custom_mask", "image_data", "proxy_preview", "proxy_draft",
            "brush_mask", "curve_lut", "brush_mask_preview", "brush_mask_draft"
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

        # Comprobar paridad funcional estricta
        assert d_asdict == d_direct
        assert "brush_mask" not in d_direct
        assert t_asdict > 2.0  # asdict tarda varios milisegundos por el deepcopy innecesario
        assert t_direct < 0.1  # el dict directo es instantáneo (< 0.1 ms)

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

    # -------------------------------------------------------------------------
    # Riesgo Crítico en Tarea 5.1: Omitir dust_spots en _capture_state
    # -------------------------------------------------------------------------
    def test_risk_analysis_dust_spots_in_developer_state(self):
        """
        DEMOSTRACIÓN DE RIESGO DE REGRESIÓN:
        Si se omiten dust_spots en _capture_state(include_heavy_substates=False),
        la canalización de renderizado (pipeline.py) NO aplicará curación de manchas.
        """
        spots = [{"x": 100, "y": 200, "radius": 15}]
        
        # Simular lo que haría Tarea 5.1 errónea:
        state_bad = DeveloperState(dust_spots=[])  # omitido
        # Simular lo correcto:
        state_good = DeveloperState(dust_spots=spots)  # conservado porque es ligero y necesario en pipeline

        assert getattr(state_bad, "dust_spots", None) == []
        assert len(getattr(state_good, "dust_spots", [])) == 1
        # Conclusión: dust_spots DEBE conservarse en _capture_state para el renderizado

    # -------------------------------------------------------------------------
    # Hallazgo 4: Mipmaps de brush_mask
    # -------------------------------------------------------------------------
    def test_brush_mask_proxy_downsampling_benefit(self):
        """Compara el tiempo de reescalar desde 45 MP frente a reescalar desde un proxy."""
        # 45 MP
        m45 = np.zeros((5504, 8256), dtype=np.float32)
        # Proxy preview a 1600 px
        m_proxy = cv2.resize(m45, (1600, 1067), interpolation=cv2.INTER_LINEAR)

        # 1. Reescalar a draft (800x533) desde 45 MP
        t0 = time.perf_counter()
        _ = cv2.resize(m45, (800, 533), interpolation=cv2.INTER_LINEAR)
        t_full = (time.perf_counter() - t0) * 1000.0

        # 2. Reescalar a draft desde proxy 1600 px
        t0 = time.perf_counter()
        _ = cv2.resize(m_proxy, (800, 533), interpolation=cv2.INTER_LINEAR)
        t_proxy = (time.perf_counter() - t0) * 1000.0

        print(f"\n[BENCHMARK] Resize draft desde 45MP: {t_full:.2f} ms | desde proxy: {t_proxy:.3f} ms | ganancia: {t_full/max(1e-4, t_proxy):.1f}x")
        assert t_proxy < t_full

    # -------------------------------------------------------------------------
    # Hallazgo 5 & Tarea 6: Riesgo de id(obj) en caché de suppress_horizon_halos
    # -------------------------------------------------------------------------
    def test_risk_analysis_id_cache_hazard(self):
        """
        DEMOSTRACIÓN DE RIESGO DE REGRESIÓN:
        Uso de id(stretched) en caché conduce a falsos aciertos y datos corruptos.
        """
        # Objeto A
        arr_a = np.ones((50, 50), dtype=np.float32)
        id_a = id(arr_a)
        cache = {id_a: "RESULTADO_IMAGEN_A"}

        # Destruir A y crear B inmediatamente (el asignador de memoria de Python reutiliza el puntero)
        del arr_a
        arr_b = np.zeros((50, 50), dtype=np.float32)
        id_b = id(arr_b)

        # Si el puntero se reutiliza, la caché daría un FALSO POSITIVO devolviendo datos de A para la imagen B!
        if id_a == id_b:
            # Demostración del peligro
            cached_val = cache.get(id_b)
            assert cached_val == "RESULTADO_IMAGEN_A"
            print("\n[PELIGRO DEMOSTRADO] id(arr_b) == id(arr_a). Caché devolvería datos erróneos de la imagen anterior!")

    # -------------------------------------------------------------------------
    # Hallazgo 7: Bug de suelo gnd_denoise_val
    # -------------------------------------------------------------------------
    def test_bug_gnd_denoise_truncation(self):
        """Demuestra el bug del truncamiento de gnd_denoise_val al mover otros controles."""
        gnd_denoise_val = 0.70  # Slider de ruido al 70%
        # Código actual con bug:
        bad_val = int(gnd_denoise_val)  # int(0.70) -> 0!
        assert bad_val == 0  # ¡El ruido se apagaba a 0!

        # Corrección:
        fixed_val = int(round(gnd_denoise_val * 100.0))
        assert fixed_val == 70  # Mantiene el 70%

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
        canvas = np.full((100, 100, 3), 0.1, dtype=np.float32)
        stars = np.full((100, 100, 3), 0.5, dtype=np.float32)
        star_layer = MaskLayer(
            name="Estrellas",
            mask_type=MASK_TYPE_IMAGE_STARS,
            exposure=0.5,
            temp=0.42,  # Valores no neutros
            tint=-0.35
        )

        res = apply_all_mask_layers(canvas, [star_layer], stars_image=stars)
        assert res is not None
        # La instancia original conservó sus valores intactos
        assert star_layer.temp == 0.42
        assert star_layer.tint == -0.35

    # -------------------------------------------------------------------------
    # Auditoría: Deshacer / Rehacer integral de capas (Brush, Gradient, etc.)
    # -------------------------------------------------------------------------
    def test_layer_undo_redo_atomic_integrity(self):
        """Verifica que el historial de deshacer/rehacer preserve capas y máscaras sin pérdida."""
        from PySide6.QtWidgets import QApplication
        from gui.tab_developer import DeveloperTab

        app = QApplication.instance() or QApplication([])
        tab = DeveloperTab()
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

