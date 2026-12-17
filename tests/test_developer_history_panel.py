"""Tests para el panel de historial, coalescencia consecutiva y salto multi-paso en el Revelador."""
from __future__ import annotations

import numpy as np

from tests.conftest import close_widget


def _setup_tab_with_image(tab, h: int = 64, w: int = 64) -> None:
    img = np.full((h, w, 3), 0.15, dtype=np.float32)
    tab.image_32bit = img
    tab._generate_preview_proxy()
    tab._generate_before_reference()
    tab.undo_stack.clear()
    tab.redo_stack.clear()
    tab._last_committed_state = tab._capture_state()
    tab._update_undo_redo_buttons()


def test_history_section_placement_and_default_collapsed(qapp):
    """La sección Historial debe estar cerrada por defecto y colocada encima del histograma."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        right_layout = tab.right_container.layout()
        idx_hist = right_layout.indexOf(tab.sec_history)
        idx_gram = right_layout.indexOf(tab.sec_histogram)
        assert idx_hist >= 0
        assert idx_gram >= 0
        assert idx_hist < idx_gram
        assert not tab.sec_history._is_expanded
    finally:
        close_widget(tab, qapp)


def test_consecutive_same_param_coalescing_and_roundtrip_cleanup(qapp):
    """Ajustar consecutivamente el mismo parámetro fusiona en 1 paso y limpia si vuelve al origen."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _setup_tab_with_image(tab)
        assert len(tab.undo_stack) == 0

        # Tres ajustes seguidos de Temperatura -> 1 único paso en undo_stack
        for val in (100, 150, 220):
            tab.panel_color_wb.set_state({"temp_val": val})
            tab._commit_action()

        assert len(tab.undo_stack) == 1
        assert "Temperatura" in tab.undo_stack[0]["_hist_label"]
        assert tab.undo_stack[0]["temp_val"] == 0

        # Un ajuste de otro parámetro distinto crea un segundo paso separado
        tab.panel_stretch.set_state({"contrast_val": 25})
        tab._commit_action()
        assert len(tab.undo_stack) == 2
        assert "Contraste" in tab.undo_stack[1]["_hist_label"]

        # Volver al valor previo de contraste (0) fusionando hacia atrás limpia el paso redundante
        tab.panel_stretch.set_state({"contrast_val": 0})
        tab._commit_action()
        assert len(tab.undo_stack) == 1
        assert tab._capture_state()["temp_val"] == 220
    finally:
        close_widget(tab, qapp)


def test_jump_to_history_multistep_parametric_and_mixed_special_ops(qapp):
    """Saltar N pasos atrás/adelante por el panel de historial restaura parámetros, máscaras y presets."""
    from core.developer_presets import DeveloperPreset
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _setup_tab_with_image(tab)

        # Paso 1: Temperatura
        tab.panel_color_wb.set_state({"temp_val": 120})
        tab._commit_action()

        # Paso 2: Contraste
        tab.panel_stretch.set_state({"contrast_val": 30})
        tab._commit_action()

        # Paso 3: Máscara (operación especial tipo swap)
        mask1 = np.zeros((64, 64), dtype=np.float32)
        mask1[:32, :] = 1.0
        tab.current_mask = mask1.copy()
        tab._record_mask_action(None, mask1, action_name="Horizonte IA")

        # Paso 4: Preset
        preset = DeveloperPreset(
            id="test_hist_preset",
            name="Vía Láctea Test",
            category="test",
            description="",
            params={"vibrance_val": 35},
        )
        tab.apply_preset(preset, intensity_pct=100.0, auto_horizon=False)

        # Paso 5: Saturación cielo
        tab.panel_color_wb.set_state({"sat_sky_val": 145})
        tab._commit_action()

        assert len(tab.undo_stack) == 5
        assert len(tab.redo_stack) == 0
        assert tab.panel_history.list_history.count() == 6  # Origen + 5 pasos

        # Seleccionar paso 1 ("Temperatura") y pulsar botón "Deshacer 4 pasos hasta aquí"
        tab.panel_history.list_history.setCurrentRow(1)
        assert tab.panel_history.btn_jump_to.isEnabled()
        assert "Deshacer 4 pasos" in tab.panel_history.btn_jump_to.text()
        tab.panel_history.btn_jump_to.click()

        assert len(tab.undo_stack) == 1
        assert len(tab.redo_stack) == 4
        assert tab.current_mask is None
        st = tab._capture_state()
        assert st["temp_val"] == 120
        assert st["contrast_val"] == 0
        assert st["vibrance_val"] == 0
        assert st["sat_sky_val"] == 100

        # Verificar que el botón está deshabilitado cuando se selecciona el estado actual
        tab.panel_history.list_history.setCurrentRow(1)
        assert not tab.panel_history.btn_jump_to.isEnabled()

        # Seleccionar paso 4 ("Preset") y pulsar botón "Rehacer 3 pasos hasta aquí"
        tab.panel_history.list_history.setCurrentRow(4)
        assert tab.panel_history.btn_jump_to.isEnabled()
        assert "Rehacer 3 pasos" in tab.panel_history.btn_jump_to.text()
        tab.panel_history.btn_jump_to.click()

        assert len(tab.undo_stack) == 4
        assert len(tab.redo_stack) == 1
        assert tab.current_mask is not None
        assert np.isclose(tab.current_mask[0, 0], 1.0)
        st_redo = tab._capture_state()
        assert st_redo["temp_val"] == 120
        assert st_redo["contrast_val"] == 30
        assert st_redo["vibrance_val"] == 35
        assert st_redo["sat_sky_val"] == 100

        # Si se realiza un cambio nuevo estando en medio del historial, se descarta redo_stack
        tab.panel_color_wb.set_state({"tint_val": -80})
        tab._commit_action()
        assert len(tab.redo_stack) == 0
        assert len(tab.undo_stack) == 5
        assert tab.panel_history.list_history.count() == 6
    finally:
        close_widget(tab, qapp)


def test_starless_autostretch_records_single_history_step_no_phantom_commit(qapp):
    """El estirado adaptativo Starless debe registrar exactamente 1 paso, sin paso fantasma tras debounce."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        raw = np.full((64, 64, 3), 0.02, dtype=np.float32)
        raw[16:48, 16:48] = 0.25
        _setup_tab_with_image(tab)
        tab.image_32bit = raw.copy()
        tab.image_starless = raw.copy()
        tab.image_stars = np.zeros((64, 64, 3), dtype=np.float32)
        tab.starless_is_stretched = False
        tab.slider_denoise.setValue(35)
        tab._last_committed_state = tab._capture_state()
        tab.undo_stack.clear()
        tab.redo_stack.clear()
        tab._update_undo_redo_buttons()

        tab.on_auto_stretch_starless_requested()
        # Simular el disparo del temporizador de debounce (500 ms) tras el renderizado
        tab._commit_action()

        assert len(tab.undo_stack) == 1
        assert tab.undo_stack[0]["type"] == "starless"
        assert "Estirado Starless" in tab.undo_stack[0]["_hist_label"]

        # Deshacer debe restaurar starless_is_stretched=False y denoise=35 sin generar otro paso fantasma
        tab.undo()
        tab._commit_action()
        assert len(tab.undo_stack) == 0
        assert len(tab.redo_stack) == 1
        assert tab.starless_is_stretched is False
        assert tab.slider_denoise.value() == 35
    finally:
        close_widget(tab, qapp)
