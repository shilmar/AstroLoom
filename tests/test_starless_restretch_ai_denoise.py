import numpy as np
from unittest.mock import patch
from PySide6.QtWidgets import QMessageBox

from gui.tab_developer import DeveloperTab
from tests.conftest import close_widget


def test_starless_restretch_cancels_when_dialog_rejected(qapp):
    tab = DeveloperTab()
    try:
        raw = np.full((64, 64, 3), 0.02, dtype=np.float32)
        raw[20:44, 20:44] = 0.40
        tab.image_32bit = raw.copy()
        tab.image_starless = (raw * 1.2).copy()
        tab.image_stars = np.zeros((64, 64, 3), dtype=np.float32)
        tab.raw_linear_starless = raw.copy()
        tab._cache_starless_ai = np.ones((64, 64, 3), dtype=np.float32) * 0.6
        tab.starless_ai_denoise_enabled = True
        tab.slider_denoise.setValue(70)

        with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as mock_q:
            tab.on_auto_stretch_starless_requested()
            mock_q.assert_called_once()

        assert tab._cache_starless_ai is not None
        assert tab.starless_ai_denoise_enabled is True
        assert tab.slider_denoise.value() == 70
    finally:
        close_widget(tab, qapp)


def test_starless_restretch_resets_and_undo_restores(qapp):
    tab = DeveloperTab()
    try:
        raw = np.full((64, 64, 3), 0.02, dtype=np.float32)
        raw[20:44, 20:44] = 0.40
        orig_starless = (raw * 1.2).copy()
        tab.image_32bit = raw.copy()
        tab.image_starless = orig_starless.copy()
        tab.image_stars = np.zeros((64, 64, 3), dtype=np.float32)
        tab.raw_linear_starless = raw.copy()
        cached_ai = np.ones((64, 64, 3), dtype=np.float32) * 0.5
        tab._cache_starless_ai = cached_ai
        tab.starless_ai_denoise_enabled = True
        tab.slider_denoise.setValue(70)
        tab.panel_starnet.set_ai_denoise_active(True)

        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as mock_q:
            tab.on_auto_stretch_starless_requested()
            mock_q.assert_called_once()

        assert tab._cache_starless_ai is None
        assert tab.starless_ai_denoise_enabled is False
        assert tab.slider_denoise.value() == 0
        assert tab.denoise_strength == 0.0
        assert tab.panel_starnet.btn_ai_denoise.isChecked() is False
        assert not np.allclose(tab.image_starless, orig_starless)

        tab.undo()
        assert tab._cache_starless_ai is not None
        assert np.allclose(tab._cache_starless_ai, cached_ai)
        assert tab.starless_ai_denoise_enabled is True
        assert tab.slider_denoise.value() == 70
        assert tab.panel_starnet.btn_ai_denoise.isChecked() is True
        assert np.allclose(tab.image_starless, orig_starless)

        tab.redo()
        assert tab._cache_starless_ai is None
        assert tab.starless_ai_denoise_enabled is False
        assert tab.slider_denoise.value() == 0
        assert tab.panel_starnet.btn_ai_denoise.isChecked() is False
    finally:
        close_widget(tab, qapp)
