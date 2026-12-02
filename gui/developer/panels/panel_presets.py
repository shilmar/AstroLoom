# gui/developer/panels/panel_presets.py
"""
gui/developer/panels/panel_presets.py - Panel de Gestión de Presets y Estilos de Revelado.
Proporciona acceso directo a la Galería Visual y al guardado de ajustes actuales.
"""
from typing import Optional
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton
)
from PySide6.QtCore import Signal

from gui.widgets.collapsible_section import CollapsibleSection
from gui.icons import get_icon
from gui.theme import (
    ACCENT_COBALT, ON_PRIMARY, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, TEXT_SECONDARY
)


class PresetsPanel(QWidget):
    """
    Panel modular para Presets y Estilos de Revelado en DeveloperTab.
    """
    save_requested = Signal()
    manage_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.sec_presets = CollapsibleSection("Presets y Estilos de Revelado", is_expanded=False, icon_name="sliders")
        w_presets = QWidget()
        presets_layout = QHBoxLayout(w_presets)
        presets_layout.setContentsMargins(6, 6, 6, 6)
        presets_layout.setSpacing(6)

        # Botón 1: Galería Visual de Presets (Destacado)
        self.btn_manage_presets = QPushButton("Galería de Presets...")
        self.btn_manage_presets.setIcon(get_icon("sparkles", color=ACCENT_COBALT, hover_color=ON_PRIMARY, size=13))
        self.btn_manage_presets.setToolTip("Abre la galería visual con miniaturas en vivo sobre tu imagen, modulación de intensidad y previsualización en tiempo real")
        self.btn_manage_presets.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_manage_presets.clicked.connect(self.manage_requested.emit)
        presets_layout.addWidget(self.btn_manage_presets, stretch=3)

        # Botón 2: Guardar Ajustes Actuales
        self.btn_save_preset = QPushButton("Guardar...")
        self.btn_save_preset.setIcon(get_icon("save", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=12))
        self.btn_save_preset.setToolTip("Guarda los ajustes y deslizadores actuales como un nuevo preset reutilizable")
        self.btn_save_preset.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_preset.clicked.connect(self.save_requested.emit)
        presets_layout.addWidget(self.btn_save_preset, stretch=2)

        self.sec_presets.set_content_widget(w_presets)
        main_layout.addWidget(self.sec_presets)
