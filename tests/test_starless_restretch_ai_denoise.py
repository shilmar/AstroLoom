import numpy as np
import pytest
from unittest.mock import patch
from PySide6.QtWidgets import QApplication, QMessageBox
from gui.tab_developer import DeveloperTab

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app

def test_starless_restretch_cancels_when_dialog_rejected(qapp):
    tab = DeveloperTab()
    tab.image_32bit = np.zeros((64, 64, 3), dtype=np.float32)
    tab.image_starless = np.zeros((64, 64, 3), dtype=np.float32)
    tab.image_stars = np.zeros((64, 64, 3), dtype=np.float32)
    tab.raw_linear_starless = np.zeros((64, 64, 3), dtype=np.float32)
    tab._cache_starless_ai = np.ones((64, 64, 3), dtype=np.float32)
    tab.starless_ai_denoise_enabled = True
    tab.slider_denoise.setValue(70)

    with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as mock_q:
        tab.on_auto_stretch_starless_requested()
        mock_q.assert_called_once()

    # Debería conservar el estado intacto
    assert tab._cache_starless_ai is not None
    assert tab.starless_ai_denoise_enabled is True
    assert tab.slider_denoise.value() == 70

def test_starless_restretch_resets_and_undo_restores(qapp):
    tab = DeveloperTab()
    tab.image_32bit = np.zeros((64, 64, 3), dtype=np.float32)
    tab.image_starless = np.zeros((64, 64, 3), dtype=np.float32)
    tab.image_stars = np.zeros((64, 64, 3), dtype=np.float32)
    tab.raw_linear_starless = np.zeros((64, 64, 3), dtype=np.float32)
    cached_ai = np.ones((64, 64, 3), dtype=np.float32) * 0.5
    tab._cache_starless_ai = cached_ai
    tab.starless_ai_denoise_enabled = True
    tab.slider_denoise.setValue(70)
    tab.panel_starnet.set_ai_denoise_active(True)

    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as mock_q:
        tab.on_auto_stretch_starless_requested()
        mock_q.assert_called_once()

    # Verifica reseteo limpio
    assert tab._cache_starless_ai is None
    assert tab.starless_ai_denoise_enabled is False
    assert tab.slider_denoise.value() == 0
    assert tab.denoise_strength == 0.0
    assert tab.panel_starnet.btn_ai_denoise.isChecked() is False

    # Probar Deshacer (Undo / Ctrl+Z)
    tab.undo()
    assert tab._cache_starless_ai is not None
    assert np.allclose(tab._cache_starless_ai, cached_ai)
    assert tab.starless_ai_denoise_enabled is True
    assert tab.slider_denoise.value() == 70
    assert tab.panel_starnet.btn_ai_denoise.isChecked() is True

    # Probar Rehacer (Redo / Ctrl+Y)
    tab.redo()
    assert tab._cache_starless_ai is None
    assert tab.starless_ai_denoise_enabled is False
    assert tab.slider_denoise.value() == 0
    assert tab.panel_starnet.btn_ai_denoise.isChecked() is False
