# tests/test_audit_part5_1c.py
"""Tests de verificación de Parte 5.1c: contrato BaseDeveloperPanel, DustPanel y sincronización centralizada."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gui.developer.panels import (
    BaseDeveloperPanel,
    ColorWbPanel,
    CropToolbar,
    DeconvolutionPanel,
    DustPanel,
    EffectsPanel,
    GroundSkyPanel,
    HistoryPanel,
    LightPollutionPanel,
    PresetsPanel,
    SharpeningPanel,
    StarNetPanel,
    StretchingPanel,
)
from tests.conftest import close_widget


@pytest.mark.parametrize(
    "panel_cls,sample_state",
    [
        (StretchingPanel, {"stretch_mode": "ghs", "ghs_color_mode": "rgb", "mtf_val": 0.25, "contrast_val": 20}),
        (ColorWbPanel, {"temp_val": 120, "tint_val": -40, "sat_sky_val": 130, "scnr_green_val": 50}),
        (LightPollutionPanel, {"lp_val": 35, "lp_tint_strength": 65, "lp_legacy_1d": True}),
        (DeconvolutionPanel, {"deconv_iterations": 8, "deconv_fwhm": 25, "deconv_luma_only": False}),
        (SharpeningPanel, {"sharp_amount": 45, "sharp_radius": 14, "clarity_log_val": 20, "texture_log_val": -10}),
        (EffectsPanel, {"orton_strength": 30, "orton_radius": 50, "star_diff_strength": 25}),
        (StarNetPanel, {"stars_val": 75, "dehaze_val": 30, "banding_val": 20, "orton_strength": 15}),
        (GroundSkyPanel, {"gnd_ev_val": 40, "gnd_sh_val": 35, "gnd_bp_val": 15, "gnd_dn_val": 25}),
        (DustPanel, {"dust_sensitivity": 72, "dust_mode": "inpaint", "dust_visualize": True, "dust_visualize_threshold": 64}),
    ],
)
def test_parametric_panel_base_contract_and_signal_blocking(qapp, panel_cls, sample_state):
    """Todos los paneles paramétricos heredan BaseDeveloperPanel y respetan set_state sin emitir señales."""
    assert issubclass(panel_cls, BaseDeveloperPanel)
    panel = panel_cls()
    try:
        initial = panel.get_state()
        assert isinstance(initial, dict) and len(initial) > 0

        emitted = []
        panel.parameter_changed.connect(lambda: emitted.append("param"))
        panel.action_committed.connect(lambda: emitted.append("commit"))

        panel.set_state(sample_state)
        assert emitted == [], f"{panel_cls.__name__}.set_state() emitió señales espurias: {emitted}"

        after = panel.get_state()
        for k, expected in sample_state.items():
            if isinstance(expected, float):
                assert after[k] == pytest.approx(expected, abs=1e-4), f"{panel_cls.__name__}[{k}]"
            else:
                assert after[k] == expected, f"{panel_cls.__name__}[{k}]"
    finally:
        close_widget(panel, qapp)


def test_utility_panels_not_forced_into_base_developer_panel():
    for cls in (CropToolbar, HistoryPanel, PresetsPanel):
        assert not issubclass(cls, BaseDeveloperPanel)


def test_ui_developer_tab_param_panels_and_central_state_sync(qapp):
    """DeveloperTab registra _param_panels y mantiene developer_state + espejos sincronizados en _restore_state."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        assert len(tab._param_panels) == 8
        assert all(isinstance(p, BaseDeveloperPanel) for p in tab._param_panels)

        tab.image_32bit = np.full((64, 64, 3), 0.25, dtype=np.float32)
        tab._generate_preview_proxy()

        target_state = {
            "temp_val": 150,
            "contrast_val": 30,
            "gnd_bp_val": 20,
            "sharp_amount": 40,
            "dust_sensitivity": 75,
            "dust_mode": "clone",
            "curve_scope_idx": 2,
            "dust_spots": [{"x": 0.4, "y": 0.6, "radius": 0.02}],
        }
        tab._restore_state(target_state, render_preview=False)

        assert tab.developer_state.temp_val == 150
        assert tab.developer_state.contrast_val == 30
        assert tab.developer_state.gnd_bp_val == 20
        assert tab.developer_state.sharp_amount == 40
        assert tab.developer_state.dust_sensitivity == 75
        assert tab.developer_state.dust_mode == "clone"
        assert tab.developer_state.dust_spots == [{"x": 0.4, "y": 0.6, "radius": 0.02}]

        # Verificar espejos normalizados clave (incluido signo negativo de gnd_bp_val)
        assert tab.temp_val == pytest.approx(0.15)
        assert tab.contrast_val == pytest.approx(0.30)
        assert tab.gnd_bp_val == pytest.approx(-0.020)
        assert tab.sharp_amount == 40
        assert tab.combo_curve_scope.currentIndex() == 2

        captured = tab._capture_state(include_mask_layers=False)
        assert captured["dust_sensitivity"] == 75
        assert captured["dust_mode"] == "clone"
        assert captured["curve_scope_idx"] == 2
        assert captured["dust_spots"] == [{"x": 0.4, "y": 0.6, "radius": 0.02}]
    finally:
        close_widget(tab, qapp)


def test_reset_all_parameters_clears_dust_spots_and_mode_on_project_switch(qapp):
    """Cambiar de proyecto o cargar otra imagen debe limpiar marcas y modo de polvo en lienzo y panel."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        spots = [{"x": 0.3, "y": 0.4, "radius": 0.02}, {"x": 0.7, "y": 0.2, "radius": 0.015}]
        tab.canvas.set_dust_spots(spots)
        tab.canvas.set_dust_spot_mode(True)
        tab.panel_dust.set_state({
            "dust_sensitivity": 80,
            "dust_mode": "inpaint",
            "dust_visualize": True,
            "dust_visualize_threshold": 70,
        })
        tab.panel_dust.btn_manual_spot.setChecked(True)
        tab.panel_dust.update_spot_count(len(spots))
        tab.developer_state.dust_spots = list(spots)

        tab.reset_all_parameters()

        assert tab.canvas.get_dust_spots() == []
        assert tab.canvas.dust_spot_mode is False
        assert tab.panel_dust.btn_manual_spot.isChecked() is False
        assert tab.panel_dust.mode == "heal"
        assert tab.panel_dust.visualize is False
        assert tab.panel_dust.sensitivity == 50
        assert tab.developer_state.dust_spots == []
    finally:
        close_widget(tab, qapp)
