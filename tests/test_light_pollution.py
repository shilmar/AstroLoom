"""Tests for parametric light pollution reduction, tint neutralization, and color swatch."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.light_pollution import (
    compute_light_pollution_dome,
    apply_parametric_light_pollution,
    estimate_light_pollution_center,
    LP_PRESET_TINTS
)
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline


def test_parametric_light_pollution_spectral_neutralization():
    h, w = 100, 100
    # Synthetic flat sky image with flat value 0.5 in all channels
    img = np.full((h, w, 3), 0.5, dtype=np.float32)

    # 1. Neutral tint: all channels should attenuate identically
    out_neutral = apply_parametric_light_pollution(
        img, strength=0.5, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=LP_PRESET_TINTS["neutral"], tint_strength=1.0, mode="attenuate"
    )
    center_val = out_neutral[90, 50]
    assert np.allclose(center_val[0], center_val[1], atol=1e-4)
    assert np.allclose(center_val[1], center_val[2], atol=1e-4)

    # 2. Sodium tint: R and G attenuated much more than B
    out_sodium = apply_parametric_light_pollution(
        img, strength=0.5, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=LP_PRESET_TINTS["sodium"], tint_strength=1.0, mode="attenuate"
    )
    center_val = out_sodium[90, 50]
    # R attenuated most (lowest remaining value), then G, then B attenuated least (highest remaining value)
    assert center_val[0] < center_val[1] < center_val[2]

    # 3. Custom green tint: G attenuated most
    out_green = apply_parametric_light_pollution(
        img, strength=0.5, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=(0.2, 1.0, 0.3), tint_strength=1.0, mode="attenuate"
    )
    center_val = out_green[90, 50]
    assert center_val[1] < center_val[0]
    assert center_val[1] < center_val[2]

    # 4. Custom blue tint: B attenuated most
    out_blue = apply_parametric_light_pollution(
        img, strength=0.5, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=(0.2, 0.3, 1.0), tint_strength=1.0, mode="attenuate"
    )
    center_val = out_blue[90, 50]
    assert center_val[2] < center_val[0]
    assert center_val[2] < center_val[1]

    # 5. Cold LED preset: B attenuated most (cold LED has R=0.75, G=0.92, B=1.0)
    out_cold = apply_parametric_light_pollution(
        img, strength=0.5, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=LP_PRESET_TINTS["cold_led"], tint_strength=1.0, mode="attenuate"
    )
    center_val = out_cold[90, 50]
    assert center_val[2] < center_val[1] < center_val[0]

    print("[PASS] Parametric LP spectral neutralization tests passed.")


def test_pipeline_tint_mapping():
    # Verify pipeline tint resolution for each index
    img = np.full((100, 100, 3), 0.5, dtype=np.float32)

    # Test custom green tint through pipeline
    state = DeveloperState(
        lp_val=50,
        lp_cx=0.5,
        lp_cy=0.9,
        lp_w=0.6,
        lp_h=0.45,
        lp_tint_idx=4,  # Custom
        lp_custom_tint=(0.1, 1.0, 0.2),  # Strongly green
        lp_tint_strength=100,
        lp_mode_idx=0,
        lp_legacy_1d=False
    )
    out = apply_developer_pipeline(img, state, is_preview=False)
    center_val = out[90, 50]
    # Green must be attenuated most (lowest value)
    assert center_val[1] < center_val[0] and center_val[1] < center_val[2], (
        f"Custom green failed in pipeline: R={center_val[0]}, G={center_val[1]}, B={center_val[2]}"
    )

    # Test cold_led preset (idx 2) through pipeline
    state_cold = DeveloperState(
        lp_val=50,
        lp_cx=0.5,
        lp_cy=0.9,
        lp_w=0.6,
        lp_h=0.45,
        lp_tint_idx=2,  # cold_led
        lp_tint_strength=100,
        lp_mode_idx=0,
        lp_legacy_1d=False
    )
    out_cold = apply_developer_pipeline(img, state_cold, is_preview=False)
    center_cold = out_cold[90, 50]
    # Blue must be attenuated most
    assert center_cold[2] < center_cold[0] and center_cold[2] < center_cold[1], (
        f"Cold LED failed in pipeline: R={center_cold[0]}, G={center_cold[1]}, B={center_cold[2]}"
    )

    # Test neutral preset (idx 3) through pipeline
    state_neut = DeveloperState(
        lp_val=50,
        lp_cx=0.5,
        lp_cy=0.9,
        lp_w=0.6,
        lp_h=0.45,
        lp_tint_idx=3,  # neutral
        lp_tint_strength=100,
        lp_mode_idx=0,
        lp_legacy_1d=False
    )
    out_neut = apply_developer_pipeline(img, state_neut, is_preview=False)
    center_neut = out_neut[90, 50]
    assert np.allclose(center_neut[0], center_neut[1], atol=1e-3)
    assert np.allclose(center_neut[1], center_neut[2], atol=1e-3), (
        f"Neutral failed in pipeline: R={center_neut[0]}, G={center_neut[1]}, B={center_neut[2]}"
    )

    print("[PASS] Pipeline tint mapping tests passed.")


def test_ui_panel_swatch_and_custom_tint():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)

    from gui.developer.panels.panel_light_pollution import LightPollutionPanel
    panel = LightPollutionPanel()

    # Initial swatch should be sodium amber (rgb(255, 173, 56))
    assert hasattr(panel, "btn_lp_swatch")
    style_init = panel.btn_lp_swatch.styleSheet()
    assert "255" in style_init and "173" in style_init

    # Set custom green tint
    panel.set_custom_tint(0.2, 1.0, 0.4)
    assert panel.lp_tint_type == "custom"
    assert np.allclose(panel.lp_custom_tint, (0.2, 1.0, 0.4))
    assert panel.combo_lp_tint.currentData() == "custom"
    style_custom = panel.btn_lp_swatch.styleSheet()
    assert "255" in style_custom  # Green channel is 1.0 -> 255
    assert "51" in style_custom   # Red channel is 0.2 -> 51

    # Round trip state
    st = panel.get_state()
    assert st["lp_tint_idx"] == 4
    assert np.allclose(st["lp_custom_tint"], (0.2, 1.0, 0.4))

    # Reset gradients
    panel.reset_gradients()
    assert panel.lp_tint_type == "sodium"
    assert panel.combo_lp_tint.currentIndex() == 0
    style_reset = panel.btn_lp_swatch.styleSheet()
    assert "173" in style_reset

    # Restore custom state
    panel.set_state(st)
    assert panel.lp_tint_type == "custom"
    assert np.allclose(panel.lp_custom_tint, (0.2, 1.0, 0.4))
    style_restored = panel.btn_lp_swatch.styleSheet()
    assert "51" in style_restored

    print("[PASS] LightPollutionPanel swatch and custom tint tests passed.")


def test_eyedropper_integration_with_developer_tab(qapp=None):
    from PySide6.QtWidgets import QApplication
    app = qapp or QApplication.instance() or QApplication([])
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget
    tab = DeveloperTab()
    try:
        tab._on_toggle_lp_color_pipette(True)
        assert tab._eyedropper_target == 'lp_color'
        tab.canvas.color_sampled.emit(0.2, 0.9, 0.3)
        assert tab.panel_lp.lp_tint_type == 'custom'
        expected_tint = (0.2 / 0.9, 1.0, 0.3 / 0.9)
        assert np.allclose(tab.panel_lp.lp_custom_tint, expected_tint)
        assert np.allclose(tab.lp_custom_tint, expected_tint)
        assert np.allclose(tab._capture_state()['lp_custom_tint'], expected_tint)
    finally:
        close_widget(tab, app)

    print("[PASS] DeveloperTab eyedropper integration test passed.")


def test_subtractive_soft_floor_and_star_preservation():
    """Sustracción física no recorta a negro en cielo lineal oscuro y preserva el flujo de estrellas."""
    h, w = 80, 80
    img = np.full((h, w, 3), 0.04, dtype=np.float32)
    # Estrella brillante justo en el foco de la cúpula
    img[70, 40] = (0.85, 0.85, 0.85)

    out_sub = apply_parametric_light_pollution(
        img, strength=0.80, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=LP_PRESET_TINTS["sodium"], tint_strength=1.0, mode="subtractive"
    )
    sky_px = out_sub[72, 42]
    star_px = out_sub[70, 40]
    # Sin recorte a negro en el fondo oscuro
    assert np.all(sky_px > 0.003), f"Cielo oscuro recortado a negro: {sky_px}"
    # Mantiene orden espectral sodio (R más reducido que B)
    assert sky_px[0] < sky_px[1] < sky_px[2]
    # La estrella conserva gran parte de su flujo (>70%)
    assert float(np.mean(star_px)) > 0.65, f"Estrella excesivamente atenuada en sustracción: {star_px}"

    # En modo attenuate, la protección de altas luces preserva mejor la estrella que el fondo
    out_att = apply_parametric_light_pollution(
        img, strength=0.80, center_x=0.5, center_y=0.9, width=0.6, height=0.45,
        tint_rgb=LP_PRESET_TINTS["neutral"], tint_strength=1.0, mode="attenuate"
    )
    sky_ratio = float(out_att[72, 42, 0] / 0.04)
    star_ratio = float(out_att[70, 40, 0] / 0.85)
    assert star_ratio > sky_ratio + 0.15


def test_estimate_light_pollution_center_near_horizon_and_edge():
    """Convolución normalizada detecta el foco real cerca del horizonte y borde sin sesgo del suelo."""
    h, w = 240, 360
    y, x = np.mgrid[:h, :w].astype(np.float32)
    yn, xn = y / (h - 1.0), x / (w - 1.0)
    sky_mask = (yn < 0.68).astype(np.float32)
    dome = np.exp(-0.5 * (((xn - 0.90) / 0.25) ** 2 + ((yn - 0.66) / 0.22) ** 2))
    img = np.repeat((0.04 + 0.20 * dome)[..., None], 3, axis=2).astype(np.float32)
    # Inyectar una estrella muy brillante en la esquina opuesta que no debe engañar al detector
    img[110:113, 30:33] = 1.0
    img[sky_mask < 0.5] = 0.01

    cx, cy = estimate_light_pollution_center(img, sky_mask=sky_mask)
    assert abs(cx - 0.90) < 0.08, f"Centro X sesgado: {cx:.3f}"
    assert abs(cy - 0.66) < 0.07, f"Centro Y arrastrado lejos del horizonte: {cy:.3f}"


def test_polynomial_background_preserves_lp_dome_fit_and_ground_silhouette():
    """Polinómico IRLS no recorta la cúpula de LP ni genera halo sobre el suelo."""
    from core.stretch import extract_background_polynomial

    h, w = 300, 450
    y, x = np.mgrid[:h, :w].astype(np.float32)
    yn, xn = y / h, x / w
    sky_mask = (yn < 0.70).astype(np.float32)
    dome = np.exp(-0.5 * (((xn - 0.30) / 0.35) ** 2 + ((yn - 0.72) / 0.28) ** 2))
    true_bg = np.stack([0.04 + 0.22 * dome, 0.04 + 0.14 * dome, 0.05 + 0.06 * dome], axis=-1).astype(np.float32)
    img = true_bg.copy()
    # Estrellas
    rng = np.random.default_rng(123)
    for _ in range(300):
        img[int(rng.integers(0, int(h * 0.7))), int(rng.integers(0, w))] = (0.9, 0.95, 1.0)
    img[sky_mask < 0.5] = 0.02

    corr = extract_background_polynomial(img, sky_mask=sky_mask, degree=2)
    sky = (sky_mask > 0.5) & (img[..., 0] < true_bg[..., 0] + 0.05)
    red_pct = (1.0 - float(np.std(corr[sky, 0])) / float(np.std(true_bg[sky, 0]))) * 100.0
    cast_orig = abs(float(np.median(true_bg[sky, 0] - true_bg[sky, 2])))
    cast_corr = abs(float(np.median(corr[sky, 0] - corr[sky, 2])))

    assert red_pct > 75.0, f"Polinómico grado 2 redujo poco la cúpula: {red_pct:.1f}%"
    assert cast_corr < cast_orig * 0.35, f"Dominante cromática residual alta: {cast_corr:.4f} vs {cast_orig:.4f}"
    # Suelo intacto sin halo del antiguo GaussianBlur(27px)
    np.testing.assert_allclose(corr[sky_mask < 0.5], img[sky_mask < 0.5], atol=1e-5)


def test_lp_center_persists_after_slider_change(qapp=None):
    """Tras Auto-Detectar o Pinchar Centro, mover Atenuar Cúpula no debe resetear (cx, cy) a (0.50, 0.90)."""
    from PySide6.QtWidgets import QApplication
    app = qapp or QApplication.instance() or QApplication([])
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    tab = DeveloperTab()
    try:
        tab._on_toggle_lp_center_pipette(True)
        tab.canvas.last_sampled_coords = (0.82, 0.64)
        tab.canvas.color_sampled.emit(0.1, 0.1, 0.1)
        assert abs(tab.lp_center_x - 0.82) < 1e-3
        assert abs(tab.panel_lp.lp_center_x - 0.82) < 1e-3

        # Mover el slider principal no debe machacar el centro detectado/pinchado
        tab.panel_lp.slider_lp.setValue(45)
        assert abs(tab.lp_center_x - 0.82) < 1e-3
        assert abs(tab.lp_center_y - 0.64) < 1e-3
    finally:
        close_widget(tab, app)


if __name__ == "__main__":
    test_parametric_light_pollution_spectral_neutralization()
    test_pipeline_tint_mapping()
    test_ui_panel_swatch_and_custom_tint()
    test_eyedropper_integration_with_developer_tab()
    print("ALL LIGHT POLLUTION TESTS COMPLETED SUCCESSFULLY!")
