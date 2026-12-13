"""Tests for parametric light pollution reduction, tint neutralization, and color swatch."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.light_pollution import (
    compute_light_pollution_dome,
    apply_parametric_light_pollution,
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


if __name__ == "__main__":
    test_parametric_light_pollution_spectral_neutralization()
    test_pipeline_tint_mapping()
    test_ui_panel_swatch_and_custom_tint()
    test_eyedropper_integration_with_developer_tab()
    print("ALL LIGHT POLLUTION TESTS COMPLETED SUCCESSFULLY!")
