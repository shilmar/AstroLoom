# tests/test_pipeline_features.py
"""
Tests unitarios para funcionalidades de curvas, GPU y refinamiento de máscaras en AstroLoom:
1. Monotonía Forzada en Curvas Tonales (core/stretch.py, gui/widgets/curve_widget.py, core/mask_layers.py)
2. Patrón Crash Sentinel para Inicialización GPU (core/gpu_backend.py)
3. Refinamiento de Bordes por Filtro Cruzado Guiado (guided_cross) (core/masking.py, core/mask_layers.py)
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.stretch import apply_curve_lut
from core.masking import refine_mask_guided_cross
from core.mask_layers import (
    MaskLayer,
    compute_layer_mask,
    compute_curve_lut_from_points,
    MASK_TYPE_BRUSH,
    MASK_TYPE_LUMA
)
import core.gpu_backend as gpu_be


# ==============================================================================
# 1. TEST: MONOTONÍA FORZADA EN CURVAS TONALES
# ==============================================================================

def test_stretch_curve_lut_monotonicity():
    """Verifica que apply_curve_lut fuerce la monotonicidad estricta para impedir inversiones tonales."""
    # LUT no monótona con caída/oscilación en las sombras/medios (solarización)
    non_monotonic_lut = np.array([0.0, 0.3, 0.1, 0.4, 0.2, 0.8, 0.7, 1.0], dtype=np.float32)
    # Expandir a 256 niveles
    x_old = np.linspace(0.0, 1.0, len(non_monotonic_lut))
    x_256 = np.linspace(0.0, 1.0, 256)
    lut_interpolated = np.interp(x_256, x_old, non_monotonic_lut).astype(np.float32)

    # Comprobar que la LUT original desciende en algún tramo
    diffs_orig = np.diff(lut_interpolated)
    assert np.any(diffs_orig < 0), "La LUT de prueba debe contener descensos no monótonos."

    # Imagen rampa monótonamente creciente
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32).reshape((1, 256, 1))
    ramp_rgb = np.repeat(ramp, 3, axis=2)

    # Aplicar la curva con apply_curve_lut
    curved = apply_curve_lut(ramp_rgb, lut_interpolated)

    # La salida a lo largo de la rampa debe ser monótonamente no decreciente
    curved_profile = curved[0, :, 0]
    diffs_out = np.diff(curved_profile)
    # Tolerancia mínima por cuantización uint8 en cv2.LUT
    assert np.all(diffs_out >= -1e-5), "apply_curve_lut no debe producir descensos en la luminancia de salida."


def test_mask_layers_curve_lut_monotonicity():
    """Verifica que compute_curve_lut_from_points garantice monotonicidad con cualquier conjunto de nodos."""
    # Puntos que descienden en Y
    points_dip = [(0.0, 0.0), (0.3, 0.6), (0.6, 0.2), (1.0, 1.0)]
    lut = compute_curve_lut_from_points(points_dip, resolution=256)

    diffs = np.diff(lut)
    assert np.all(diffs >= -1e-7), "La LUT de capa calculada debe ser monótonamente no decreciente."
    assert lut[0] >= 0.0 and lut[-1] <= 1.0


def test_curve_widget_mode_rgb_monotonicity():
    """Verifica que CurveWidget fuerce monotonicidad en modo RGB."""
    try:
        from PySide6.QtWidgets import QApplication
        from gui.widgets.curve_widget import CurveWidget, MODE_RGB
    except ImportError:
        pytest.skip("PySide6 no disponible para test visual de CurveWidget")

    app = QApplication.instance() or QApplication([])
    widget = CurveWidget()
    widget.mode = MODE_RGB
    # Puntos oscilantes
    widget.points = [(0.0, 0.0), (0.2, 0.7), (0.5, 0.3), (1.0, 1.0)]
    widget._update_lut()

    diffs = np.diff(widget.lut)
    assert np.all(diffs >= -1e-7), "CurveWidget en MODE_RGB debe forzar monotonicidad en self.lut."


# ==============================================================================
# 2. TEST: PATRÓN CRASH SENTINEL PARA INICIALIZACIÓN GPU
# ==============================================================================

def test_gpu_crash_sentinel_normal_operation():
    """Verifica que durante una inicialización normal el archivo marcador se limpie automáticamente."""
    marker_path = gpu_be.get_gpu_marker_path()
    # Si existía antes, limpiar
    if os.path.exists(marker_path):
        os.remove(marker_path)

    # Ejecutar init
    gpu_be._init_gpu_backends(force=True)

    # El marcador debe haberse eliminado al completar con éxito
    assert not os.path.exists(marker_path), "El marcador Crash Sentinel debe eliminarse tras una inicialización exitosa."
    assert not gpu_be._CRASH_SENTINEL_TRIGGERED


def test_gpu_crash_sentinel_catches_prior_crash():
    """Verifica que si existe un marcador previo (cuelgue de driver), desactive la GPU de forma segura."""
    marker_path = gpu_be.get_gpu_marker_path()

    # Simular que el proceso anterior se cerró abruptamente por un cuelgue nativo del driver C++
    os.makedirs(os.path.dirname(marker_path), exist_ok=True)
    with open(marker_path, "w", encoding="utf-8") as f:
        f.write("gpu-init-crashed\n")

    try:
        # Re-inicializar como si arrancara una nueva sesión de AstroLoom
        gpu_be._init_gpu_backends(force=False)

        # Debe detectar el centinela activo
        assert gpu_be._CRASH_SENTINEL_TRIGGERED, "El centinela de cuelgue debe estar activo."
        assert not gpu_be.is_gpu_available(), "La aceleración GPU debe deshabilitarse tras un cuelgue previo."
        assert not gpu_be.is_gpu_enabled()
        assert "CPU" in gpu_be.get_gpu_name()

        # Ahora limpiar centinela (acción manual de reset)
        if os.path.exists(marker_path):
            os.remove(marker_path)
        gpu_be._init_gpu_backends(force=True)
        assert not gpu_be._CRASH_SENTINEL_TRIGGERED
        assert not os.path.exists(marker_path)
    finally:
        if os.path.exists(marker_path):
            os.remove(marker_path)


# ==============================================================================
# 3. TEST: REFINAMIENTO DE BORDES POR FILTRO CRUZADO GUIADO (guided_cross)
# ==============================================================================

def test_guided_cross_refinement():
    """Verifica el comportamiento y la imantación de guided_cross a los bordes de la escena."""
    h, w = 100, 100
    # Crear una imagen sintética de alto contraste: mitad izquierda oscura (suelo/montaña), mitad derecha clara (cielo)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, 50:] = 0.8  # Cielo brillante en x >= 50

    # Crear una máscara tosca/desalineada que divide en x = 40 (10 px desfasada hacia la izquierda)
    coarse_mask = np.zeros((h, w), dtype=np.float32)
    coarse_mask[:, 40:] = 1.0

    # 1. Con strength = 0, debe retornar la máscara intacta
    unchanged = refine_mask_guided_cross(coarse_mask, img, strength=0.0)
    assert np.allclose(unchanged, coarse_mask)

    # 2. Con strength = 1.0 y radio adaptado, los bordes deben alinearse con la transición real de la imagen
    refined = refine_mask_guided_cross(coarse_mask, img, strength=1.0, radius=5, eps=0.01)

    assert refined.shape == (h, w)
    assert refined.dtype == np.float32
    assert np.all((refined >= 0.0) & (refined <= 1.0))

    # En la región de error (x entre 40 y 48), la máscara coarse era 1.0 pero la imagen es oscura (0.0).
    # El filtro guiado cruzado debe haber reducido notablemente la máscara en esa zona oscura.
    assert np.mean(refined[:, 40:48]) < np.mean(coarse_mask[:, 40:48])


def test_mask_layer_guided_cross_integration():
    """Verifica que MaskLayer integre guided_cross y persista sus parámetros."""
    h, w = 60, 60
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, 30:] = 0.9

    # Capa de pincel con máscara rectangular tosca
    brush_m = np.zeros((h, w), dtype=np.float32)
    brush_m[10:50, 20:55] = 1.0

    layer = MaskLayer(
        name="Test Guided Layer",
        mask_type=MASK_TYPE_BRUSH,
        brush_mask=brush_m,
        refine_edges=False,
        refine_strength=0.0
    )

    # Sin refinamiento
    m_unrefined = compute_layer_mask(layer, img)
    assert np.allclose(m_unrefined, brush_m)

    # Activando refinamiento guided_cross
    layer.refine_edges = True
    layer.refine_strength = 0.8
    layer.refine_radius = 4

    m_refined = compute_layer_mask(layer, img)
    assert not np.allclose(m_refined, brush_m), "La máscara calculada debe haberse refinado."
    assert np.all((m_refined >= 0.0) & (m_refined <= 1.0))

    # Comprobar serialización / deserialización
    d = layer.to_dict()
    assert d["refine_edges"] is True
    assert d["refine_strength"] == 0.8
    assert d["refine_radius"] == 4

    reconstructed = MaskLayer.from_dict(d)
    assert reconstructed.refine_edges is True
    assert reconstructed.refine_strength == 0.8
    assert reconstructed.refine_radius == 4


# ==============================================================================
# 4. TEST: DETECCIÓN Y CURACIÓN DE POLVO DEL SENSOR (core/dust.py)
# ==============================================================================

def test_dust_spot_detection_and_healing_synthetic():
    """Verifica la detección y curación de manchas de polvo del sensor en gradiente suave."""
    from core.dust import detect_dust_spots, apply_dust_healing

    w, h = 600, 400
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    # Gradiente de cielo crepuscular astronómico
    sky = 0.55 + 0.25 * (ys / h) + 0.05 * (xs / w)

    # 3 motas de polvo del sensor sintéticas con perfiles gaussianos suaves
    ground_truth = [(120.0, 90.0, 4.0), (400.0, 200.0, 6.0), (500.0, 330.0, 3.5)]
    for cx, cy, r in ground_truth:
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        sky -= 0.07 * np.exp(-d2 / (2.0 * r * r))

    img = np.repeat(np.clip(sky, 0.0, 1.0)[..., np.newaxis], 3, axis=2)

    # 1. Detección
    found = detect_dust_spots(img, sensitivity=50.0)
    assert len(found) == 3, f"Se esperaban 3 manchas, detectadas: {len(found)}"

    for cx, cy, _ in ground_truth:
        matched = any(
            abs(s["x"] * w - cx) < 3.0 and abs(s["y"] * h - cy) < 3.0 for s in found
        )
        assert matched, f"Mota en ({cx}, {cy}) no encontrada en las detecciones: {found}"

    # 2. Curación
    healed = apply_dust_healing(img, found, mode="heal")
    assert healed.shape == img.shape
    assert not np.any(np.isnan(healed))
    assert not np.any(np.isinf(healed))

    for cx, cy, _ in ground_truth:
        ix, iy = int(round(cx)), int(round(cy))
        # El nivel de luminancia en el centro de la mota debe haberse recuperado
        assert healed[iy, ix, 0] > img[iy, ix, 0] + 0.02


def test_dust_spot_donor_collision_avoidance():
    """Verifica que pick_donor_source evite donantes contaminados con otras manchas contiguas."""
    from core.dust import pick_donor_source

    w, h = 400, 400
    img = np.full((h, w, 3), 0.6, dtype=np.float32)

    target_spot = (0.5, 0.5)
    r_norm = 0.02

    # Mancha vecina colocada justo en el primer anillo concéntrico de búsqueda a la derecha
    neighbor_spot = {"x": 0.5 + r_norm * 2.5, "y": 0.5, "radius": r_norm}
    existing = [neighbor_spot]

    offset = pick_donor_source(img, target_spot, r_norm, existing_spots=existing)
    assert offset is not None
    # El candidato elegido no debe colisionar con la mancha vecina (dx no debe ser positivo hacia la derecha)
    dist_to_neighbor = np.hypot((0.5 + offset[0]) - neighbor_spot["x"], (0.5 + offset[1]) - neighbor_spot["y"])
    assert dist_to_neighbor >= (r_norm + neighbor_spot["radius"])


def test_dust_visualize_spots_high_pass():
    """Verifica que visualize_dust_spots genere una máscara de alto contraste con motas visibles."""
    from core.dust import visualize_dust_spots

    w, h = 400, 300
    img = np.full((h, w, 3), 0.5, dtype=np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)

    # Añadir una mota en (150, 150)
    d2 = (xs - 150) ** 2 + (ys - 150) ** 2
    img -= (0.12 * np.exp(-d2 / 20.0))[..., np.newaxis]

    vis = visualize_dust_spots(img, threshold=50.0)
    assert vis.shape == (h, w, 3)
    # En el centro de la mota debe ser blanco (> 0.5)
    assert vis[150, 150, 0] > 0.5
    # En una zona uniforme lejana debe ser negro (0.0)
    assert vis[50, 50, 0] == 0.0


def test_dust_pipeline_integration():
    """Verifica la integración no destructiva de manchas en apply_developer_pipeline."""
    from gui.developer.pipeline import apply_developer_pipeline
    from gui.developer.developer_state import DeveloperState

    w, h = 200, 200
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    raw = 0.5 + 0.1 * (ys / h)
    # Mota en (100, 100)
    d2 = (xs - 100) ** 2 + (ys - 100) ** 2
    raw -= 0.08 * np.exp(-d2 / 30.0)
    raw_rgb = np.repeat(np.clip(raw, 0, 1)[..., np.newaxis], 3, axis=2)

    state = DeveloperState()
    # 1. Sin manchas registradas
    out_orig = apply_developer_pipeline(raw_rgb, state, is_preview=True)
    val_orig = out_orig[100, 100, 0]

    # 2. Con mancha registrada en DeveloperState
    state.dust_spots = [{"x": 0.5, "y": 0.5, "radius": 0.03, "strength": 0.08}]
    out_healed = apply_developer_pipeline(raw_rgb, state, is_preview=True)
    val_healed = out_healed[100, 100, 0]

    assert val_healed > val_orig + 0.015, "La mancha debe haberse aclarado en el pipeline."

    # 3. Con visualización activa
    state.dust_visualize = True
    out_vis = apply_developer_pipeline(raw_rgb, state, is_preview=True)
    assert out_vis.shape == raw_rgb.shape


# ==============================================================================
# 5. TEST: HISTOGRAMA EN VIVO OPTIMIZADO (1-Pass)
# ==============================================================================

def test_histogram_1pass_numerical_equivalence_to_reference():
    """Verifica que el histograma fusionado 1-pass sea numéricamente equivalente al oráculo NumPy/OpenCV."""
    from core.histogram import compute_live_histogram, _compute_histogram_cv

    # Generar imagen sintética representativa
    np.random.seed(42)
    img_rgb = np.random.uniform(0.0, 1.0, (120, 120, 3)).astype(np.float32)

    # Cálculo con la función principal (Numba acelerado)
    hr, hg, hb, hl, clip_s, clip_h = compute_live_histogram(img_rgb, target_samples=0)

    # Cálculo directo con el fallback de referencia (OpenCV / NumPy)
    ref_raw = _compute_histogram_cv(img_rgb, step=1)
    ref_r = np.log1p(ref_raw[0].astype(np.float32))
    ref_g = np.log1p(ref_raw[1].astype(np.float32))
    ref_b = np.log1p(ref_raw[2].astype(np.float32))
    ref_l = np.log1p(ref_raw[3].astype(np.float32))
    max_val = max(float(ref_r.max()), float(ref_g.max()), float(ref_b.max()), float(ref_l.max()), 1e-5)
    ref_r /= max_val
    ref_g /= max_val
    ref_b /= max_val
    ref_l /= max_val

    # Máxima diferencia debe ser prácticamente nula (tolerancia de precisión float)
    assert np.allclose(hr, ref_r, atol=1e-5)
    assert np.allclose(hg, ref_g, atol=1e-5)
    assert np.allclose(hb, ref_b, atol=1e-5)
    assert np.allclose(hl, ref_l, atol=1e-5)


def test_histogram_data_types_and_edge_cases():
    """Verifica el soporte robusto de tipos: uint8, uint16, float32, mono 2D y recorte extremo."""
    from core.histogram import compute_live_histogram

    # 1. Entrada None o vacía
    res_none = compute_live_histogram(None)
    assert res_none == (None, None, None, None, False, False)
    res_empty = compute_live_histogram(np.zeros((0, 0, 3), dtype=np.float32))
    assert res_empty == (None, None, None, None, False, False)

    # 2. Imagen monocromática (2D)
    mono_img = np.linspace(0.0, 1.0, 10000, dtype=np.float32).reshape((100, 100))
    hr, hg, hb, hl, s_clip, h_clip = compute_live_histogram(mono_img)
    assert hr is not None and hr.shape == (256,)
    assert np.allclose(hr, hl)
    assert s_clip is True and h_clip is True

    # 3. uint8 y uint16
    u8_img = np.random.randint(0, 256, (60, 60, 3), dtype=np.uint8)
    hr_u8, _, _, _, _, _ = compute_live_histogram(u8_img)
    assert hr_u8 is not None and hr_u8.shape == (256,)

    u16_img = np.random.randint(0, 65536, (60, 60, 3), dtype=np.uint16)
    hr_u16, _, _, _, _, _ = compute_live_histogram(u16_img)
    assert hr_u16 is not None and hr_u16.shape == (256,)

    # 4. Comprobación de recorte (Clipping)
    pure_black = np.zeros((30, 30, 3), dtype=np.float32)
    _, _, _, _, s_black, h_black = compute_live_histogram(pure_black)
    assert s_black is True and h_black is False

    pure_white = np.ones((30, 30, 3), dtype=np.float32)
    _, _, _, _, s_white, h_white = compute_live_histogram(pure_white)
    assert s_white is False and h_white is True


def test_histogram_performance_and_subsampling():
    """Verifica que el cómputo adaptativo tome sub-milisegundo en imágenes grandes."""
    import time
    from core.histogram import compute_live_histogram

    # Simular una toma astronómica 4K (3840 x 2160)
    large_img = np.random.uniform(0.0, 1.0, (1080, 1920, 3)).astype(np.float32)

    # Primera pasada (asegurar JIT activo)
    _ = compute_live_histogram(large_img[:100, :100])

    t0 = time.perf_counter()
    hr, hg, hb, hl, _, _ = compute_live_histogram(large_img, target_samples=65536)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert hr is not None and hr.shape == (256,)
    # Debe ser inferior a 5 ms incluso en entornos de CI lentos (típicamente < 0.3 ms)
    assert elapsed_ms < 5.0, f"El cómputo de histograma tardó demasiado: {elapsed_ms:.2f} ms"


def test_live_rgb_histogram_widget_update():
    """Verifica la integración con el widget de interfaz LiveRGBHistogramWidget."""
    try:
        from PySide6.QtWidgets import QApplication
        from gui.widgets.live_histogram import LiveRGBHistogramWidget
    except ImportError:
        pytest.skip("PySide6 no disponible")

    app = QApplication.instance() or QApplication([])
    widget = LiveRGBHistogramWidget()

    img = np.random.uniform(0.0, 1.0, (80, 80, 3)).astype(np.float32)
    widget.update_from_image(img)

    assert widget._hist_r is not None
    assert widget._hist_g is not None
    assert widget._hist_b is not None
    assert widget._hist_lum is not None
    assert len(widget._hist_r) == 256
    assert 0.0 <= np.max(widget._hist_r) <= 1.0

    # Prueba con None (limpieza)
    widget.update_from_image(None)
    assert widget._hist_r is None


def test_developer_tab_state_and_project_restore():
    """Verifica que DeveloperTab inicialice developer_state y restaure proyectos sin AttributeError."""
    try:
        from PySide6.QtWidgets import QApplication
        from gui.tab_developer import DeveloperTab
        from gui.developer.developer_state import DeveloperState
    except ImportError:
        pytest.skip("PySide6 no disponible")

    app = QApplication.instance() or QApplication([])
    tab = DeveloperTab()

    # 1. DeveloperState debe estar presente e instanciado
    assert hasattr(tab, "developer_state"), "DeveloperTab debe tener atributo developer_state"
    assert isinstance(tab.developer_state, DeveloperState)

    # 2. Restauración de proyecto con manchas de polvo y parámetros
    test_state = {
        "dust_spots": [{"x": 0.42, "y": 0.73, "radius": 0.015}],
        "dust_sensitivity": 75,
        "dust_mode": "inpaint",
    }
    tab._restore_state(test_state)

    assert len(tab.canvas.get_dust_spots()) == 1
    assert len(tab.developer_state.dust_spots) == 1
    assert tab.developer_state.dust_sensitivity == 75
    assert tab.developer_state.dust_mode == "inpaint"
    assert tab.panel_dust.slider_sens.value() == 75

    # 3. Diagnóstico visualize spots
    tab._on_visualize_dust_toggled(True, 80)
    assert tab.developer_state.dust_visualize is True
    assert tab.developer_state.dust_visualize_threshold == 80

    # 4. Captura de estado
    captured = tab._capture_state()
    assert len(captured.get("dust_spots", [])) == 1
    assert captured.get("dust_sensitivity") == 75
    assert captured.get("dust_mode") == "inpaint"
    assert captured.get("dust_visualize") is True
    assert captured.get("dust_visualize_threshold") == 80


# ==============================================================================
# 7. TEST: FUNCIÓN 1-CLICK START ASTRO-REVEAL
# ==============================================================================

def test_1click_start_astro_reveal_math():
    """Verifica las funciones matemáticas nucleares del 1-Click Start Astro-Reveal."""
    from core.stretch import (
        calculate_sky_neutral_wb,
        calculate_sky_mtf_params,
        calculate_smart_ground_lift
    )

    # Sintetizar escena de paisaje nocturno: cielo arriba (y < 60), suelo abajo (y >= 60)
    img = np.zeros((100, 100, 3), dtype=np.float32)
    # Cielo con dominante cálida y estrellas
    img[:60, :, 0] = 0.040  # R
    img[:60, :, 1] = 0.035  # G
    img[:60, :, 2] = 0.030  # B (cielo tirando a cálido/rojizo)
    # Suelo oscuro
    img[60:, :, :] = 0.002

    mask_sky = np.zeros((100, 100), dtype=np.float32)
    mask_sky[:60, :] = 1.0  # Cielo

    # 1. Neutralización de fondo estelar
    temp, tint = calculate_sky_neutral_wb(img, mask_sky)
    assert -1.0 <= temp <= 1.0
    assert -1.0 <= tint <= 1.0
    # Como el cielo original tenía más rojo que azul, la compensación debe enfriar (temp < 0)
    assert temp < 0.0, f"Se esperaba corrección fría (temp < 0), obtenido {temp}"

    # 2. Auto-estirado de cielo
    bp, m = calculate_sky_mtf_params(img, mask_sky, target_background=0.20)
    assert 0.0 <= bp < 0.5
    assert 0.005 <= m <= 0.999

    # 3. Auto-estirado GHS de cielo
    from core.ghs import estimate_ghs_params
    ghs_params = estimate_ghs_params(img, target_background=0.18, sky_mask=mask_sky)
    assert 0.0 <= ghs_params["bp"] < 0.5
    assert 0.0 < ghs_params["sp"] < 1.0
    assert 0.5 <= ghs_params["d"] <= 15.0

    # 4. Smart Ground Lift sobre suelo oscuro
    gnd_ev, gnd_sh, gnd_dn, diag = calculate_smart_ground_lift(img, mask_sky)
    assert gnd_ev >= 0.0
    assert gnd_sh >= 0.0
    assert "Suelo" in diag


def test_1click_start_astro_reveal_ui():
    """Verifica la existencia del botón y ejecución de start_astro_reveal en DeveloperTab."""
    try:
        from PySide6.QtWidgets import QApplication
        from gui.tab_developer import DeveloperTab
    except ImportError:
        pytest.skip("PySide6 no disponible")

    app = QApplication.instance() or QApplication([])
    tab = DeveloperTab()

    # Botón disponible en la interfaz
    assert hasattr(tab, "btn_start_reveal"), "DeveloperTab debe tener btn_start_reveal"
    assert tab.btn_start_reveal is not None

    # Probar ejecución sobre lienzo sintético
    test_img = np.zeros((80, 80, 3), dtype=np.float32)
    test_img[:50, :, :] = 0.02
    test_img[50:, :, :] = 0.001
    tab.image_32bit = test_img
    tab.current_mask = None

    # Ejecución sin excepciones
    tab.start_astro_reveal()

    # Se deben haber actualizado los parámetros de estirado, WB y suelo
    assert tab.panel_stretch.mtf_val > 0.0
    assert -1.0 <= tab.temp_val <= 1.0
    assert -1.0 <= tab.tint_val <= 1.0



