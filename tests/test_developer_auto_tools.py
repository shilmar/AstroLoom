# tests/test_developer_auto_tools.py
"""
Suite de Pruebas Unitarias para las herramientas automáticas del Revelador (Tareas 5 a 8):
- Tarea 5: Estirado Estadístico Automático con Protección de Altas Luces (stat_stretch.py).
- Tarea 6: Claridad de Textura y Micro-contraste con Máscara de Medios Tonos (texture_clarity.py).
- Tarea 7: Extracción de Fondo Automática en 1-Clic guiada por horizonte (abe.py / gradient_abe.py).
- Tarea 8: Detección y Curación Selectiva de Manchas de Polvo y Defectos (blemish_blaster.py / dust.py).
"""
import os
import sys
import pytest
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.stretch import auto_statistical_stretch, calculate_sky_mtf_params, mtf_curve
from core.sharpening import apply_texture_clarity
from core.background_extraction import auto_extract_background_sky
from core.dust import (
    detect_dust_spots,
    pick_donor_source,
    heal_single_spot,
    apply_dust_healing,
    visualize_dust_spots
)


# =============================================================================
# TAREA 5: ESTIRADO ESTADÍSTICO AUTOMÁTICO (AUTO STATISTICAL STRETCH)
# =============================================================================

def test_auto_statistical_stretch_background_target():
    """Verifica que auto_statistical_stretch coloca el pedestal de fondo en el objetivo (~0.20)."""
    # Imagen sintética lineal oscura (mediana ~0.02 con dispersión de ruido gaussiano)
    rng = np.random.RandomState(42)
    h, w = 120, 160
    base_luma = 0.02 + rng.normal(0.0, 0.003, (h, w)).astype(np.float32)
    img_linear = np.clip(np.repeat(base_luma[..., np.newaxis], 3, axis=2), 0.0, 1.0)

    stretched, bp, m = auto_statistical_stretch(img_linear, target_background=0.20, highlight_protection=0.0)

    assert stretched.shape == (h, w, 3)
    assert stretched.dtype == np.float32
    assert 0.0 <= bp < 0.03
    assert 0.0 < m < 1.0

    # La mediana tras el estirado debe estar centrada en torno a 0.20 (+- 0.03)
    med_stretched = float(np.median(stretched))
    assert 0.17 <= med_stretched <= 0.23, f"Mediana tras estirado fuera de rango: {med_stretched:.4f}"


def test_auto_statistical_stretch_highlight_protection():
    """Verifica que highlight_protection comprime suavemente altas luces evitando saturación dura."""
    # Gradiente sintético que cubre desde fondo tenue hasta estrellas saturadas (0.005 a 0.90 lineal)
    x = np.linspace(0.005, 0.90, 500, dtype=np.float32)
    img_line = np.repeat(x[np.newaxis, :, np.newaxis], 3, axis=2)

    # Estirado sin protección de altas luces
    stretched_raw, _, _ = auto_statistical_stretch(img_line, target_background=0.20, highlight_protection=0.0)
    # Estirado con protección de altas luces (0.80)
    stretched_prot, _, _ = auto_statistical_stretch(img_line, target_background=0.20, highlight_protection=0.80)

    # En la zona de fondo tenue (primeros píxeles), ambas curvas deben ser prácticamente idénticas
    np.testing.assert_allclose(stretched_raw[0, :50, :], stretched_prot[0, :50, :], atol=1e-3)

    # En la zona de altas luces (últimos píxeles brillantes), la curva con protección debe ser menor
    # (comprimida suavemente hacia el hombro superior) preservando rango dinámico
    assert np.mean(stretched_prot[0, -50:, :]) < np.mean(stretched_raw[0, -50:, :])

    # Debe ser estrictamente monótona creciente (sin inversiones ni saltos negativos)
    diffs = np.diff(stretched_prot[0, :, 0])
    assert np.all(diffs >= -1e-6), "La curva con compresión de altas luces contiene artefactos no monótonos."


def test_auto_statistical_stretch_with_sky_mask():
    """Verifica que con sky_mask el estirado calcula parámetros solo con el cielo."""
    h, w = 100, 100
    img = np.full((h, w, 3), 0.035, dtype=np.float32)
    # Suelo muy oscuro (0.002) en la mitad inferior
    img[50:, :] = 0.002

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:50, :] = 1.0  # Mitad superior cielo

    # Estirado guiado por cielo
    stretched_sky, bp_sky, m_sky = auto_statistical_stretch(img, sky_mask=sky_mask, target_background=0.20)
    # Estirado global sin máscara
    stretched_glob, bp_glob, m_glob = auto_statistical_stretch(img, sky_mask=None, target_background=0.20)

    # El cielo (0.035) es más brillante que el promedio global (0.0185), por lo que requiere
    # menos estirado de medios tonos (m mayor) que el estirado global no guiado
    assert m_sky > m_glob


# =============================================================================
# TAREA 6: CLARIDAD DE TEXTURA Y MEDIOS TONOS (TEXTURE CLARITY)
# =============================================================================

def test_texture_clarity_neutral_and_isolation():
    """Verifica que strength=0 no altera la imagen y que la máscara de medios tonos aísla sombras y estrellas."""
    h, w = 80, 80
    img = np.zeros((h, w, 3), dtype=np.float32)

    # Región de sombras profundas (L = 0.02)
    img[0:30, :] = 0.02
    # Región de medios tonos con textura (L = 0.50 con modulación)
    y, x = np.mgrid[0:20, 0:w]
    img[30:50, :] = 0.50 + 0.04 * np.sin(x * 0.5)[..., np.newaxis]
    # Región de estrellas saturadas (L = 0.98)
    img[50:80, :] = 0.98

    # 1. Neutro: strength = 0.0
    out_neutral = apply_texture_clarity(img, strength=0.0)
    np.testing.assert_allclose(out_neutral, img, atol=1e-6)

    # 2. Aplicar claridad moderada (+1.0)
    out_enhanced = apply_texture_clarity(img, strength=1.0, radius=2.0)

    # Las sombras profundas deben sufrir una variación prácticamente nula (protección contra ruido)
    delta_shadows = np.abs(out_enhanced[0:30, :] - img[0:30, :])
    assert np.max(delta_shadows) < 0.015, f"Ruido amplificado en sombras: {np.max(delta_shadows):.4f}"

    # Las estrellas saturadas deben sufrir una variación despreciable (protección contra halos duros)
    delta_highlights = np.abs(out_enhanced[50:80, :] - img[50:80, :])
    assert np.max(delta_highlights) < 0.015, f"Halos generados en altas luces: {np.max(delta_highlights):.4f}"

    # Los medios tonos deben experimentar un realce mensurable de micro-contraste
    delta_midtones = np.abs(out_enhanced[30:50, :] - img[30:50, :])
    assert np.max(delta_midtones) > 0.008, "Los medios tonos no recibieron realce de claridad."


def test_texture_clarity_scope_masking():
    """Verifica el confinamiento de claridad mediante ámbitos ('ground' vs 'sky')."""
    h, w = 60, 60
    img = np.full((h, w, 3), 0.50, dtype=np.float32)
    # Añadir textura senoidal en toda la imagen
    y, x = np.mgrid[0:h, 0:w]
    img += (0.05 * np.sin(x * 0.8))[..., np.newaxis]
    img = np.clip(img, 0.0, 1.0)

    # Mitad superior cielo (1.0), mitad inferior suelo (0.0)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:30, :] = 1.0

    # Ámbito 'ground': el cielo debe permanecer intacto
    out_gnd = apply_texture_clarity(img, strength=1.5, sky_mask=sky_mask, scope="ground")
    np.testing.assert_allclose(out_gnd[:30, :], img[:30, :], atol=1e-5)
    assert not np.allclose(out_gnd[30:, :], img[30:, :])

    # Ámbito 'sky': el suelo debe permanecer intacto
    out_sky = apply_texture_clarity(img, strength=1.5, sky_mask=sky_mask, scope="sky")
    np.testing.assert_allclose(out_sky[30:, :], img[30:, :], atol=1e-5)
    assert not np.allclose(out_sky[:30, :], img[:30, :])


# =============================================================================
# TAREA 7: EXTRACCIÓN DE GRADIENTES EN 1-CLIC (ABE AUTOMÁTICO)
# =============================================================================

def test_auto_extract_background_sky_subtraction():
    """Verifica la extracción no supervisada ABE con sustracción de gradiente en 1 llamada."""
    h, w = 150, 200
    y, x = np.mgrid[:h, :w]

    # Gradiente sintético diagonal (0.10 a 0.35)
    gradient = 0.10 + 0.25 * ((x / w) * 0.6 + (y / h) * 0.4)
    img_linear = np.repeat(gradient[..., np.newaxis], 3, axis=2).astype(np.float32)

    # Ejecución 1-Clic
    corrected, bg_model = auto_extract_background_sky(
        img_linear,
        mode="subtraction",
        grid_cols=6,
        grid_rows=5,
        smoothing=0.20
    )

    assert corrected.shape == (h, w, 3)
    assert bg_model.shape == (h, w, 3)

    # La dispersión del gradiente debe haberse reducido drásticamente en la imagen corregida
    std_orig = float(np.std(img_linear))
    std_corr = float(np.std(corrected))
    assert std_corr < (std_orig * 0.25), f"Reducción insuficiente de gradiente: {std_corr:.4f} vs orig {std_orig:.4f}"


def test_auto_extract_background_sky_ground_protection():
    """Verifica que ABE preserva de forma idéntica los píxeles terrestres mediante sky_mask."""
    h, w = 120, 160
    img = np.full((h, w, 3), 0.20, dtype=np.float32)
    # El tercio inferior es suelo terrestre con textura
    img[80:, :] = 0.05

    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[80:, :] = 0.0  # Suelo

    corrected, _ = auto_extract_background_sky(img, sky_mask=sky_mask, mode="subtraction")

    # Los píxeles del suelo deben ser exactamente iguales a la imagen original (tolerancia estricta float32)
    np.testing.assert_allclose(corrected[80:, :], img[80:, :], atol=1e-5)


def test_auto_extract_background_sky_insufficient_sky_raises():
    """Verifica que lanza ValueError informativo si no hay suficiente cielo para muestrear."""
    h, w = 100, 100
    img = np.full((h, w, 3), 0.15, dtype=np.float32)
    # Suelo al 100% (cielo nulo)
    sky_mask = np.zeros((h, w), dtype=np.float32)

    with pytest.raises(ValueError, match="No se encontraron suficientes puntos"):
        auto_extract_background_sky(img, sky_mask=sky_mask)


# =============================================================================
# TAREA 8: PINCEL CORRECTOR DE MANCHAS / BLEMISH BLASTER (DUST)
# =============================================================================

def test_dust_spot_detection():
    """Verifica que detect_dust_spots identifica manchas circulares oscuras en cielo uniforme."""
    h, w = 400, 400
    # Fondo de cielo suave con valor 0.40
    img = np.full((h, w, 3), 0.40, dtype=np.float32)

    # Inyectar 2 manchas de polvo sintéticas (depresiones gaussianas)
    spots_sim = [(120, 150, 7), (260, 240, 8)]
    for sx, sy, r in spots_sim:
        y, x = np.ogrid[:h, :w]
        dist_sq = (x - sx)**2 + (y - sy)**2
        depression = 0.18 * np.exp(-dist_sq / (2.0 * (r / 2.0)**2))
        img[..., 0] -= depression.astype(np.float32)
        img[..., 1] -= depression.astype(np.float32)
        img[..., 2] -= depression.astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    detected = detect_dust_spots(img, sensitivity=70.0, max_spots=10)
    assert len(detected) >= 2, f"Se esperaban al menos 2 manchas, detectadas: {len(detected)}"

    # Verificar proximidad espacial de las manchas detectadas
    coords = [(int(round(s["x"] * w)), int(round(s["y"] * h))) for s in detected]
    for sx, sy, _ in spots_sim:
        match = any(abs(cx - sx) <= 8 and abs(cy - sy) <= 8 for cx, cy in coords)
        assert match, f"Mancha simulada en ({sx}, {sy}) no fue detectada cerca de {coords}"


def test_dust_spot_healing_modes():
    """Verifica que heal_single_spot neutraliza la depresión en modo 'heal', 'inpaint' y 'clone'."""
    h, w = 150, 150
    img = np.full((h, w, 3), 0.45, dtype=np.float32)

    # Mancha oscura en el centro (x=75, y=75, radio=8)
    cy, cx, r = 75, 75, 8
    y, x = np.ogrid[:h, :w]
    dist_sq = (x - cx)**2 + (y - cy)**2
    depression = 0.20 * np.exp(-dist_sq / (2.0 * 16.0))
    img -= depression[..., np.newaxis].astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    spot_dict = {
        "x": cx / w,
        "y": cy / h,
        "radius": r / max(h, w)
    }

    # 1. Modo Curar (Heal / Tonal Seamless Poisson)
    healed = heal_single_spot(img, spot_dict, mode="heal", opacity=1.0)
    center_val_orig = float(img[cy, cx, 0])
    center_val_healed = float(healed[cy, cx, 0])

    # El centro curado debe haber recuperado la luminosidad del entorno (~0.45)
    assert center_val_healed > center_val_orig
    assert abs(center_val_healed - 0.45) < 0.04, f"Fallo al curar mancha: centro {center_val_healed:.4f} vs fondo 0.45"

    # 2. Modo Inpainting Puro (sin donante)
    inpainted = heal_single_spot(img, spot_dict, mode="inpaint", opacity=1.0)
    center_val_inp = float(inpainted[cy, cx, 0])
    assert abs(center_val_inp - 0.45) < 0.04

    # 3. Modo Clonar Directo con donante offset explícito (+20 px en X)
    donor_offset = (20.0 / w, 0.0)
    cloned = heal_single_spot(img, spot_dict, source_offset=donor_offset, mode="clone", opacity=1.0)
    center_val_clone = float(cloned[cy, cx, 0])
    assert abs(center_val_clone - 0.45) < 0.04


def test_dust_spot_visualization():
    """Verifica que visualize_dust_spots genera el overlay de inspección en paso alto."""
    h, w = 100, 100
    img = np.full((h, w, 3), 0.35, dtype=np.float32)
    # Mancha oscura
    img[45:55, 45:55, :] = 0.15

    vis_overlay = visualize_dust_spots(img, threshold=50.0)
    assert vis_overlay is not None
    assert vis_overlay.shape[:2] == (h, w)
    # La salida debe resaltar los bordes de la mancha con alto contraste
    assert np.max(vis_overlay) > np.min(vis_overlay)


# =============================================================================
# INTEGRACIÓN UI: TAREAS 6 Y 7 EN PANELES DEL REVELADOR
# =============================================================================

@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_ui_wiring_tasks_5_6_and_7(qapp):
    """Verifica que el botón ABE 1-Clic, Claridad Textura y Auto-MTF con Prot. Estrellas están operativos."""
    from gui.developer.panels.panel_light_pollution import LightPollutionPanel
    from gui.developer.panels.panel_starnet import StarNetPanel
    from gui.developer.panels.panel_stretching import StretchingPanel

    # 1. Panel de Contaminación Lumínica: Botón ABE 1-Clic
    panel_lp = LightPollutionPanel()
    assert hasattr(panel_lp, "btn_auto_abe")
    assert "ABE" in panel_lp.btn_auto_abe.text()
    assert not panel_lp.btn_auto_abe.icon().isNull()

    # Verificar que el botón emite la señal auto_abe_requested
    abe_signal_emitted = []
    panel_lp.auto_abe_requested.connect(lambda: abe_signal_emitted.append(True))
    panel_lp.btn_auto_abe.click()
    assert len(abe_signal_emitted) == 1

    # 2. Panel StarNet: Slider de Claridad Textura (sin Claridad Gaussiana)
    panel_sn = StarNetPanel()
    assert not hasattr(panel_sn, "slider_clarity")
    assert hasattr(panel_sn, "slider_texture_clarity")
    assert panel_sn.slider_texture_clarity.value() == 0
    assert panel_sn.slider_texture_clarity.minimum() == -200
    assert panel_sn.slider_texture_clarity.maximum() == 200

    # Estado y persistencia
    st = panel_sn.get_state()
    assert "texture_clarity_val" in st
    assert "clarity_val" not in st

    panel_sn.set_state({"texture_clarity_val": 75, "clarity_val": -30})
    assert panel_sn.slider_texture_clarity.value() == 75

    # 3. Panel de Estirado: Auto-MTF Estadístico y Protección de Estrellas
    panel_str = StretchingPanel()
    assert hasattr(panel_str, "slider_mtf_hp")
    assert hasattr(panel_str, "spin_mtf_hp")
    assert panel_str.mtf_hp_val == 0.50

    st_str = panel_str.get_state()
    assert "mtf_hp_val" in st_str
    assert st_str["mtf_hp_val"] == 0.50

    panel_str.set_state({"mtf_hp_val": 0.80})
    assert panel_str.slider_mtf_hp.value() == 80
    assert panel_str.mtf_hp_val == 0.80


def test_ui_mask_layers_widget_clarity_controls(qapp):
    """Verifica que el panel de capas (Fondo Nebular) dispone solo de claridad de textura sincronizada."""
    from gui.widgets.mask_layers_widget import MaskLayersWidget

    widget = MaskLayersWidget()
    assert not hasattr(widget, "slider_sl_clarity")
    assert hasattr(widget, "slider_sl_texture_clarity")
    assert hasattr(widget, "starless_texture_clarity_changed")
    assert not hasattr(widget, "starless_clarity_changed")

    # Valores iniciales
    assert widget.slider_sl_texture_clarity.value() == 0

    # Emisión de señal al mover slider_sl_texture_clarity
    emitted = []
    widget.starless_texture_clarity_changed.connect(lambda v: emitted.append(v))
    widget.slider_sl_texture_clarity.setValue(45)
    assert len(emitted) == 1
    assert emitted[0] == 45
    assert widget.lbl_sl_texture_clarity.text() == "+0.45"

    # Sincronización desde set_starless_tone_values
    widget.set_starless_tone_values(
        dehaze=10, ond_est=15, ond_bg=5, contrast=30, denoise=25,
        texture_clarity=60
    )
    assert widget.slider_sl_texture_clarity.value() == 60
    assert widget.lbl_sl_texture_clarity.text() == "+0.60"

    # Presencia en get_all_sliders
    all_sliders = widget.get_all_sliders()
    assert widget.slider_sl_texture_clarity in all_sliders


def test_all_layers_clarity_and_texture_clarity(qapp):
    """Verifica que la claridad de textura funciona en el motor de capas (Suelo, Ráster, Pincel, etc.)."""
    from core.mask_layers import MaskLayer, apply_local_adjustments_to_image, MASK_TYPE_BRUSH
    from gui.widgets.mask_layers_widget import MaskLayersWidget

    # 1. Verificación del motor matemático
    h, w = 80, 80
    y, x = np.mgrid[:h, :w]
    pattern = 0.3 + 0.2 * np.sin(x / 4.0) * np.cos(y / 4.0)
    img = np.repeat(pattern[..., np.newaxis], 3, axis=2).astype(np.float32)

    # Máscara binaria que cubre solo la mitad izquierda (x < 40)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:, :40] = 1.0

    layer = MaskLayer(mask_type=MASK_TYPE_BRUSH, texture_clarity=1.0)
    res = apply_local_adjustments_to_image(img, mask, layer)

    # La mitad derecha (fuera de la máscara) debe ser estrictamente idéntica
    np.testing.assert_allclose(res[:, 40:, :], img[:, 40:, :], atol=1e-5)
    # La mitad izquierda (dentro de la máscara) debe haberse modificado con microcontraste
    assert not np.allclose(res[:, :40, :], img[:, :40, :])

    # 2. Verificación de UI en MaskLayersWidget
    widget = MaskLayersWidget()
    assert not hasattr(widget, "slider_adj_clarity")
    assert hasattr(widget, "slider_adj_texture_clarity")
    assert widget.slider_adj_texture_clarity in widget.get_all_sliders()

    # Añadir capa de pincel y seleccionarla
    brush_layer = MaskLayer(name="Test Pincel", mask_type=MASK_TYPE_BRUSH)
    widget.layers.append(brush_layer)
    widget.select_layer_by_id(brush_layer.id)

    # El deslizador de claridad de textura debe estar visible para capas de pincel
    assert not widget.row_adj_texture_clarity.isHidden()

    # Modificar deslizador y comprobar enlace bidireccional al modelo
    widget.slider_adj_texture_clarity.setValue(-50)
    assert brush_layer.texture_clarity == -0.50
    assert widget.lbl_adj_texture_clarity.text() == "-0.50"

    # Restablecer ajustes locales
    widget._reset_local_adjustments()
    assert brush_layer.texture_clarity == 0.0
    assert widget.slider_adj_texture_clarity.value() == 0


def test_calculate_sky_mtf_params_ignores_black_panorama_borders():
    """Panoramas with >50% black padding must not collapse Auto-MTF median to 0 and blow out the sky."""
    from core.stretch import calculate_sky_mtf_params, auto_statistical_stretch

    rng = np.random.default_rng(7)
    img = np.zeros((400, 800, 3), dtype=np.float32)
    # Only ~25% of the canvas has stitched night-sky signal (~0.08 luma + noise)
    img[100:300, 200:600] = np.clip(rng.normal(0.08, 0.015, (200, 400, 3)), 0.01, 1.0).astype(np.float32)

    bp, m = calculate_sky_mtf_params(img, sky_mask=None, target_background=0.20)
    assert bp < 0.08
    assert m > 0.01, f"MTF m collapsed to {m}, which would blow out the panorama sky"

    stretched, _, _ = auto_statistical_stretch(img, sky_mask=None, target_background=0.20)
    sky_mean = float(stretched[100:300, 200:600].mean())
    assert 0.15 < sky_mean < 0.35, f"Expected target background ~0.20, got {sky_mean}"



