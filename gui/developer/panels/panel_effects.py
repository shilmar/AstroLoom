"""Orton Glow and Star Diffusion visual effects panels for AstroLoom Developer."""
from __future__ import annotations

from typing import Optional, Callable, Dict, Any
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QSlider, QComboBox
)
from PySide6.QtCore import Qt, Signal

from gui.developer.panels.base_panel import BaseDeveloperPanel
from gui.icons import get_icon
from gui.theme import (
    ACCENT_COBALT, BG_CARD, BG_INPUT, BORDER_BASE, BORDER_HOVER, ON_PRIMARY, TEXT_PRIMARY, TEXT_SECONDARY
)


class EffectsPanel(BaseDeveloperPanel):
    """Encapsulates Orton Glow and Star Diffusion (Star Mist) effects."""

    # Reactive signals specific to Effects
    orton_changed = Signal(int, int, int, str, str)       # strength, radius, threshold, tint_key, mode_key
    star_diff_changed = Signal(int, int, int, int, str)   # strength, radius, threshold, color, mode_key
    optical_fx_changed = Signal(int, int, int, int, int, int)  # bloom, halation, diffusion, radius, threshold, warmth

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        # Internal parameter values
        self._orton_strength: float = 0.0
        self._orton_radius: float = 40.0
        self._orton_threshold: float = 0.05
        self._orton_tint_type: str = "warm_gold"
        self._orton_mode: str = "soft_light"

        self._star_diff_strength: float = 0.0
        self._star_diff_radius: float = 20.0
        self._star_diff_threshold: float = 0.45
        self._star_diff_color_boost: float = 0.50
        self._star_diff_mode: str = "screen"

        self._bloom_strength: float = 0.0
        self._halation_strength: float = 0.0
        self._diffusion_strength: float = 0.0
        self._optical_fx_radius: float = 30.0
        self._optical_fx_threshold: float = 0.45
        self._halation_warmth: float = 0.65
        self._optical_fx_scope_idx: int = 0

        self._guard: bool = False
        self._setup_ui()

    @staticmethod
    def _make_resettable_label(lbl: QLabel, reset_action: Callable[[], None], default_desc: str = "") -> QLabel:
        """Assign double click behavior to reset associated control."""
        lbl.setCursor(Qt.PointingHandCursor)
        tt = f"Doble clic para restablecer a {default_desc}" if default_desc else "Doble clic para restablecer"
        lbl.setToolTip(tt)
        lbl.mouseDoubleClickEvent = lambda e: reset_action()
        return lbl

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # =====================================================================
        # 1. Efecto Orton y Resplandor de Polvo Galáctico
        # =====================================================================
        self.box_orton_tools = QGroupBox("Efecto Orton y Glow Galáctico")
        self.box_orton_tools.setStyleSheet(f"""
            QGroupBox {{
                border: 1px solid {BORDER_BASE};
                border-radius: 6px;
                margin-top: 4px;
                padding-top: 8px;
                background-color: {BG_CARD};
                font-weight: bold;
                color: {TEXT_PRIMARY};
            }}
        """)
        box_orton_layout = QVBoxLayout(self.box_orton_tools)
        box_orton_layout.setContentsMargins(6, 4, 6, 6)
        box_orton_layout.setSpacing(6)

        # Intensidad Orton
        row_ort_int = QHBoxLayout()
        row_ort_int.addWidget(self._make_resettable_label(QLabel("Intensidad Glow:"), lambda: self.slider_orton.setValue(0), "0%"))
        self.lbl_orton = QLabel("0%")
        self.lbl_orton.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_orton.setFixedWidth(34)
        row_ort_int.addWidget(self.lbl_orton)
        self.slider_orton = QSlider(Qt.Horizontal)
        self.slider_orton.setRange(0, 100)
        self.slider_orton.setValue(0)
        self.slider_orton.valueChanged.connect(self._on_orton_strength_changed)
        self.slider_orton.sliderPressed.connect(self.interaction_started.emit)
        self.slider_orton.sliderReleased.connect(self._on_slider_released)
        row_ort_int.addWidget(self.slider_orton, stretch=1)

        self.btn_orton_expand = QPushButton("")
        self.btn_orton_expand.setIcon(get_icon("settings", color=TEXT_SECONDARY, active_color=ACCENT_COBALT, size=13))
        self.btn_orton_expand.setCheckable(True)
        self.btn_orton_expand.setChecked(False)
        self.btn_orton_expand.setToolTip("Despliega los controles avanzados de radio, umbral de polvo, tinte cromático y modo de fusión.")
        self.btn_orton_expand.setStyleSheet(
            f"QPushButton {{ font-size: 12px; padding: 2px 6px; font-weight: bold; border-radius: 4px; background: {BG_INPUT}; color: {TEXT_SECONDARY}; border: 1px solid {BORDER_BASE}; }}"
            f"QPushButton:hover {{ background: {BORDER_HOVER}; color: {ON_PRIMARY}; }}"
            f"QPushButton:checked {{ background: rgba(47, 129, 247, 0.15); color: {ACCENT_COBALT}; border: 1px solid {ACCENT_COBALT}; }}"
        )
        self.btn_orton_expand.toggled.connect(self._on_toggle_orton_expand)
        row_ort_int.addWidget(self.btn_orton_expand)
        box_orton_layout.addLayout(row_ort_int)

        # Parámetros avanzados colapsables Orton
        self.w_orton_advanced = QWidget()
        self.w_orton_advanced.setVisible(False)
        w_ort_layout = QVBoxLayout(self.w_orton_advanced)
        w_ort_layout.setContentsMargins(0, 2, 0, 0)
        w_ort_layout.setSpacing(6)

        # Fila Radio y Umbral Orton
        row_ort_ru = QHBoxLayout()
        row_ort_ru.setSpacing(10)

        col_rad = QVBoxLayout()
        col_rad.setSpacing(2)
        row_rad_lbl = QHBoxLayout()
        row_rad_lbl.addWidget(self._make_resettable_label(QLabel("Radio (Difusión):"), lambda: self.slider_orton_radius.setValue(40), "40 px"))
        self.lbl_orton_radius = QLabel("40 px")
        self.lbl_orton_radius.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_rad_lbl.addWidget(self.lbl_orton_radius)
        col_rad.addLayout(row_rad_lbl)
        self.slider_orton_radius = QSlider(Qt.Horizontal)
        self.slider_orton_radius.setRange(10, 150)
        self.slider_orton_radius.setValue(40)
        self.slider_orton_radius.valueChanged.connect(self._on_orton_radius_changed)
        self.slider_orton_radius.sliderPressed.connect(self.interaction_started.emit)
        self.slider_orton_radius.sliderReleased.connect(self._on_slider_released)
        col_rad.addWidget(self.slider_orton_radius)
        row_ort_ru.addLayout(col_rad)

        col_thr = QVBoxLayout()
        col_thr.setSpacing(2)
        row_thr_lbl = QHBoxLayout()
        row_thr_lbl.addWidget(self._make_resettable_label(QLabel("Umbral Polvo:"), lambda: self.slider_orton_threshold.setValue(5), "0.05"))
        self.lbl_orton_threshold = QLabel("0.05")
        self.lbl_orton_threshold.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_thr_lbl.addWidget(self.lbl_orton_threshold)
        col_thr.addLayout(row_thr_lbl)
        self.slider_orton_threshold = QSlider(Qt.Horizontal)
        self.slider_orton_threshold.setRange(0, 50)
        self.slider_orton_threshold.setValue(5)
        self.slider_orton_threshold.valueChanged.connect(self._on_orton_threshold_changed)
        self.slider_orton_threshold.sliderPressed.connect(self.interaction_started.emit)
        self.slider_orton_threshold.sliderReleased.connect(self._on_slider_released)
        col_thr.addWidget(self.slider_orton_threshold)
        row_ort_ru.addLayout(col_thr)
        w_ort_layout.addLayout(row_ort_ru)

        # Fila Tinte y Fusión Orton
        row_ort_tf = QHBoxLayout()
        row_ort_tf.setSpacing(8)

        col_tint = QVBoxLayout()
        col_tint.setSpacing(2)
        col_tint.addWidget(QLabel("Tinte:"))
        self.combo_orton_tint = QComboBox()
        self.combo_orton_tint.addItem("Dorado Cálido (Núcleo)", "warm_gold")
        self.combo_orton_tint.addItem("Luminancia Neutra", "neutral")
        self.combo_orton_tint.addItem("Azul Frío (Reflexión)", "cool_blue")
        self.combo_orton_tint.addItem("H-Alfa (Rubí Cósmico)", "halpha")
        self.combo_orton_tint.currentIndexChanged.connect(self._on_orton_tint_changed)
        col_tint.addWidget(self.combo_orton_tint)
        row_ort_tf.addLayout(col_tint, stretch=1)

        col_mode = QVBoxLayout()
        col_mode.setSpacing(2)
        col_mode.addWidget(QLabel("Fusión:"))
        self.combo_orton_mode = QComboBox()
        self.combo_orton_mode.addItem("Luz Suave (Profundidad)", "soft_light")
        self.combo_orton_mode.addItem("Trama (Velo Etéreo)", "screen")
        self.combo_orton_mode.addItem("Aditivo (Luminoso)", "additive")
        self.combo_orton_mode.currentIndexChanged.connect(self._on_orton_mode_changed)
        col_mode.addWidget(self.combo_orton_mode)
        row_ort_tf.addLayout(col_mode, stretch=1)

        w_ort_layout.addLayout(row_ort_tf)
        box_orton_layout.addWidget(self.w_orton_advanced)
        layout.addWidget(self.box_orton_tools)

        # =====================================================================
        # 2. Filtro Difusor y Realce de Constelaciones (Star Mist)
        # =====================================================================
        self.box_star_diff_tools = QGroupBox("Filtro Difusor y Realce de Constelaciones")
        self.box_star_diff_tools.setStyleSheet(f"""
            QGroupBox {{
                border: 1px solid {BORDER_BASE};
                border-radius: 6px;
                margin-top: 4px;
                padding-top: 8px;
                background-color: {BG_CARD};
                font-weight: bold;
                color: {TEXT_PRIMARY};
            }}
        """)
        box_sd_layout = QVBoxLayout(self.box_star_diff_tools)
        box_sd_layout.setContentsMargins(6, 4, 6, 6)
        box_sd_layout.setSpacing(6)

        # Intensidad Difusor
        row_sd_int = QHBoxLayout()
        row_sd_int.addWidget(self._make_resettable_label(QLabel("Intensidad Difusor:"), lambda: self.slider_star_diff.setValue(0), "0%"))
        self.lbl_star_diff = QLabel("0%")
        self.lbl_star_diff.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_star_diff.setFixedWidth(34)
        row_sd_int.addWidget(self.lbl_star_diff)
        self.slider_star_diff = QSlider(Qt.Horizontal)
        self.slider_star_diff.setRange(0, 100)
        self.slider_star_diff.setValue(0)
        self.slider_star_diff.valueChanged.connect(self._on_star_diff_strength_changed)
        self.slider_star_diff.sliderPressed.connect(self.interaction_started.emit)
        self.slider_star_diff.sliderReleased.connect(self._on_slider_released)
        row_sd_int.addWidget(self.slider_star_diff, stretch=1)

        self.btn_star_diff_expand = QPushButton("")
        self.btn_star_diff_expand.setIcon(get_icon("settings", color=TEXT_SECONDARY, active_color=ACCENT_COBALT, size=13))
        self.btn_star_diff_expand.setCheckable(True)
        self.btn_star_diff_expand.setChecked(False)
        self.btn_star_diff_expand.setToolTip("Despliega controles avanzados de radio de halo, umbral de magnitud, saturación espectral y modo de fusión.")
        self.btn_star_diff_expand.setStyleSheet(
            f"QPushButton {{ font-size: 12px; padding: 2px 6px; font-weight: bold; border-radius: 4px; background: {BG_INPUT}; color: {TEXT_SECONDARY}; border: 1px solid {BORDER_BASE}; }}"
            f"QPushButton:hover {{ background: {BORDER_HOVER}; color: {ON_PRIMARY}; }}"
            f"QPushButton:checked {{ background: rgba(47, 129, 247, 0.15); color: {ACCENT_COBALT}; border: 1px solid {ACCENT_COBALT}; }}"
        )
        self.btn_star_diff_expand.toggled.connect(self._on_toggle_star_diff_expand)
        row_sd_int.addWidget(self.btn_star_diff_expand)
        box_sd_layout.addLayout(row_sd_int)

        # Opciones avanzadas colapsables Difusor
        self.w_star_diff_advanced = QWidget()
        self.w_star_diff_advanced.setVisible(False)
        w_sd_layout = QVBoxLayout(self.w_star_diff_advanced)
        w_sd_layout.setContentsMargins(0, 2, 0, 0)
        w_sd_layout.setSpacing(6)

        # Fila Radio y Umbral Difusor
        row_sd_ru = QHBoxLayout()
        row_sd_ru.setSpacing(10)

        col_sd_rad = QVBoxLayout()
        col_sd_rad.setSpacing(2)
        row_sd_rad_lbl = QHBoxLayout()
        row_sd_rad_lbl.addWidget(self._make_resettable_label(QLabel("Radio (Halo):"), lambda: self.slider_star_diff_radius.setValue(20), "20 px"))
        self.lbl_star_diff_radius = QLabel("20 px")
        self.lbl_star_diff_radius.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_sd_rad_lbl.addWidget(self.lbl_star_diff_radius)
        col_sd_rad.addLayout(row_sd_rad_lbl)
        self.slider_star_diff_radius = QSlider(Qt.Horizontal)
        self.slider_star_diff_radius.setRange(5, 60)
        self.slider_star_diff_radius.setValue(20)
        self.slider_star_diff_radius.valueChanged.connect(self._on_star_diff_radius_changed)
        self.slider_star_diff_radius.sliderPressed.connect(self.interaction_started.emit)
        self.slider_star_diff_radius.sliderReleased.connect(self._on_slider_released)
        col_sd_rad.addWidget(self.slider_star_diff_radius)
        row_sd_ru.addLayout(col_sd_rad)

        col_sd_thr = QVBoxLayout()
        col_sd_thr.setSpacing(2)
        row_sd_thr_lbl = QHBoxLayout()
        row_sd_thr_lbl.addWidget(self._make_resettable_label(QLabel("Umbral Magnitud:"), lambda: self.slider_star_diff_threshold.setValue(45), "0.45"))
        self.lbl_star_diff_threshold = QLabel("0.45")
        self.lbl_star_diff_threshold.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_sd_thr_lbl.addWidget(self.lbl_star_diff_threshold)
        col_sd_thr.addLayout(row_sd_thr_lbl)
        self.slider_star_diff_threshold = QSlider(Qt.Horizontal)
        self.slider_star_diff_threshold.setRange(15, 85)
        self.slider_star_diff_threshold.setValue(45)
        self.slider_star_diff_threshold.valueChanged.connect(self._on_star_diff_threshold_changed)
        self.slider_star_diff_threshold.sliderPressed.connect(self.interaction_started.emit)
        self.slider_star_diff_threshold.sliderReleased.connect(self._on_slider_released)
        col_sd_thr.addWidget(self.slider_star_diff_threshold)
        row_sd_ru.addLayout(col_sd_thr)
        w_sd_layout.addLayout(row_sd_ru)

        # Fila Color Espectral y Modo Difusor
        row_sd_cm = QHBoxLayout()
        row_sd_cm.setSpacing(10)

        col_sd_col = QVBoxLayout()
        col_sd_col.setSpacing(2)
        row_sd_col_lbl = QHBoxLayout()
        row_sd_col_lbl.addWidget(self._make_resettable_label(QLabel("Color Espectral:"), lambda: self.slider_star_diff_color.setValue(50), "50%"))
        self.lbl_star_diff_color = QLabel("50%")
        self.lbl_star_diff_color.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_sd_col_lbl.addWidget(self.lbl_star_diff_color)
        col_sd_col.addLayout(row_sd_col_lbl)
        self.slider_star_diff_color = QSlider(Qt.Horizontal)
        self.slider_star_diff_color.setRange(0, 100)
        self.slider_star_diff_color.setValue(50)
        self.slider_star_diff_color.valueChanged.connect(self._on_star_diff_color_changed)
        self.slider_star_diff_color.sliderPressed.connect(self.interaction_started.emit)
        self.slider_star_diff_color.sliderReleased.connect(self._on_slider_released)
        col_sd_col.addWidget(self.slider_star_diff_color)
        row_sd_cm.addLayout(col_sd_col)

        col_sd_mode = QVBoxLayout()
        col_sd_mode.setSpacing(2)
        col_sd_mode.addWidget(QLabel("Fusión:"))
        self.combo_star_diff_mode = QComboBox()
        self.combo_star_diff_mode.addItem("Trama (Velo Etéreo)", "screen")
        self.combo_star_diff_mode.addItem("Luz Suave (Aterciopelado)", "soft_light")
        self.combo_star_diff_mode.addItem("Aditivo (Luminoso)", "additive")
        self.combo_star_diff_mode.currentIndexChanged.connect(self._on_star_diff_mode_changed)
        col_sd_mode.addWidget(self.combo_star_diff_mode)
        row_sd_cm.addLayout(col_sd_mode)
        w_sd_layout.addLayout(row_sd_cm)

        box_sd_layout.addWidget(self.w_star_diff_advanced)
        layout.addWidget(self.box_star_diff_tools)

        # =====================================================================
        # 3. Óptica Física (Resplandor / Halación / Difusión en luz lineal)
        # =====================================================================
        self.box_optical_fx_tools = QWidget()
        box_opt_layout = QVBoxLayout(self.box_optical_fx_tools)
        box_opt_layout.setContentsMargins(6, 4, 6, 6)
        box_opt_layout.setSpacing(6)

        # Selector de ámbito (Estrellas / Fondo Starless / Solo Cielo / Imagen Completa)
        row_opt_scope = QHBoxLayout()
        row_opt_scope.setSpacing(6)
        lbl_opt_scope = QLabel("Ámbito:")
        lbl_opt_scope.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        row_opt_scope.addWidget(lbl_opt_scope)
        self.combo_optical_fx_scope = QComboBox()
        self.combo_optical_fx_scope.addItem("Solo Estrellas", "stars")
        self.combo_optical_fx_scope.addItem("Fondo sin Estrellas (Starless)", "starless")
        self.combo_optical_fx_scope.addItem("Solo Cielo (sin suelo)", "sky")
        self.combo_optical_fx_scope.addItem("Imagen Completa", "global")
        self.combo_optical_fx_scope.setToolTip(
            "Limita dónde actúan Resplandor, Halación y Difusión:\n"
            "• Solo Estrellas: aplica únicamente a la capa de estrellas (evita halos en contaminación lumínica y horizonte).\n"
            "• Fondo sin Estrellas: aplica solo a nebulosas y Vía Láctea respetando el suelo.\n"
            "• Solo Cielo: estrellas + cielo protegiendo el primer plano terrestre.\n"
            "• Imagen Completa: toda la imagen (incluyendo luces terrestres)."
        )
        self.combo_optical_fx_scope.currentIndexChanged.connect(self._on_optical_fx_scope_changed)
        row_opt_scope.addWidget(self.combo_optical_fx_scope, stretch=1)
        box_opt_layout.addLayout(row_opt_scope)

        # Resplandor físico (Bloom)
        row_bloom = QHBoxLayout()
        row_bloom.addWidget(self._make_resettable_label(QLabel("Resplandor:"), lambda: self.slider_bloom.setValue(0), "0%"))
        self.lbl_bloom = QLabel("0%")
        self.lbl_bloom.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_bloom.setFixedWidth(34)
        row_bloom.addWidget(self.lbl_bloom)
        self.slider_bloom = QSlider(Qt.Horizontal)
        self.slider_bloom.setRange(0, 100)
        self.slider_bloom.setValue(0)
        self.slider_bloom.setToolTip("Resplandor óptico (Bloom) multi-octava en luz lineal alrededor de altas luces y estrellas brillantes.")
        self.slider_bloom.valueChanged.connect(self._on_bloom_changed)
        self.slider_bloom.sliderPressed.connect(self.interaction_started.emit)
        self.slider_bloom.sliderReleased.connect(self._on_slider_released)
        row_bloom.addWidget(self.slider_bloom, stretch=1)

        self.btn_optical_fx_expand = QPushButton("")
        self.btn_optical_fx_expand.setIcon(get_icon("settings", color=TEXT_SECONDARY, active_color=ACCENT_COBALT, size=13))
        self.btn_optical_fx_expand.setCheckable(True)
        self.btn_optical_fx_expand.setChecked(False)
        self.btn_optical_fx_expand.setToolTip("Despliega controles avanzados de radio óptico, umbral de altas luces y calidez de halación.")
        self.btn_optical_fx_expand.setStyleSheet(
            f"QPushButton {{ font-size: 12px; padding: 2px 6px; font-weight: bold; border-radius: 4px; background: {BG_INPUT}; color: {TEXT_SECONDARY}; border: 1px solid {BORDER_BASE}; }}"
            f"QPushButton:hover {{ background: {BORDER_HOVER}; color: {ON_PRIMARY}; }}"
            f"QPushButton:checked {{ background: rgba(47, 129, 247, 0.15); color: {ACCENT_COBALT}; border: 1px solid {ACCENT_COBALT}; }}"
        )
        self.btn_optical_fx_expand.toggled.connect(self._on_toggle_optical_fx_expand)
        row_bloom.addWidget(self.btn_optical_fx_expand)
        box_opt_layout.addLayout(row_bloom)

        # Halación física (Halation)
        row_hal = QHBoxLayout()
        row_hal.addWidget(self._make_resettable_label(QLabel("Halación:"), lambda: self.slider_halation.setValue(0), "0%"))
        self.lbl_halation = QLabel("0%")
        self.lbl_halation.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_halation.setFixedWidth(34)
        row_hal.addWidget(self.lbl_halation)
        self.slider_halation = QSlider(Qt.Horizontal)
        self.slider_halation.setRange(0, 100)
        self.slider_halation.setValue(0)
        self.slider_halation.setToolTip("Halación (Halation): halo cálido/rojizo tipo emulsión analógica alrededor de focos intensos y estrellas.")
        self.slider_halation.valueChanged.connect(self._on_halation_changed)
        self.slider_halation.sliderPressed.connect(self.interaction_started.emit)
        self.slider_halation.sliderReleased.connect(self._on_slider_released)
        row_hal.addWidget(self.slider_halation, stretch=1)
        box_opt_layout.addLayout(row_hal)

        # Difusión física (Niebla / Pro-Mist)
        row_diff = QHBoxLayout()
        row_diff.addWidget(self._make_resettable_label(QLabel("Difusión (Niebla):"), lambda: self.slider_diffusion.setValue(0), "0%"))
        self.lbl_diffusion = QLabel("0%")
        self.lbl_diffusion.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_diffusion.setFixedWidth(34)
        row_diff.addWidget(self.lbl_diffusion)
        self.slider_diffusion = QSlider(Qt.Horizontal)
        self.slider_diffusion.setRange(0, 100)
        self.slider_diffusion.setValue(0)
        self.slider_diffusion.setToolTip("Difusión óptica conservadora de energía (efecto filtro de niebla Pro-Mist / Softon en luz lineal).")
        self.slider_diffusion.valueChanged.connect(self._on_diffusion_changed)
        self.slider_diffusion.sliderPressed.connect(self.interaction_started.emit)
        self.slider_diffusion.sliderReleased.connect(self._on_slider_released)
        row_diff.addWidget(self.slider_diffusion, stretch=1)
        box_opt_layout.addLayout(row_diff)

        # Parámetros avanzados colapsables Óptica Física
        self.w_optical_fx_advanced = QWidget()
        self.w_optical_fx_advanced.setVisible(False)
        w_opt_layout = QVBoxLayout(self.w_optical_fx_advanced)
        w_opt_layout.setContentsMargins(0, 2, 0, 0)
        w_opt_layout.setSpacing(6)

        row_opt_rt = QHBoxLayout()
        row_opt_rt.setSpacing(10)

        col_opt_rad = QVBoxLayout()
        col_opt_rad.setSpacing(2)
        row_opt_rad_lbl = QHBoxLayout()
        row_opt_rad_lbl.addWidget(self._make_resettable_label(QLabel("Radio Óptico:"), lambda: self.slider_optical_fx_radius.setValue(30), "30"))
        self.lbl_optical_fx_radius = QLabel("30")
        self.lbl_optical_fx_radius.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_opt_rad_lbl.addWidget(self.lbl_optical_fx_radius)
        col_opt_rad.addLayout(row_opt_rad_lbl)
        self.slider_optical_fx_radius = QSlider(Qt.Horizontal)
        self.slider_optical_fx_radius.setRange(5, 100)
        self.slider_optical_fx_radius.setValue(30)
        self.slider_optical_fx_radius.valueChanged.connect(self._on_optical_fx_radius_changed)
        self.slider_optical_fx_radius.sliderPressed.connect(self.interaction_started.emit)
        self.slider_optical_fx_radius.sliderReleased.connect(self._on_slider_released)
        col_opt_rad.addWidget(self.slider_optical_fx_radius)
        row_opt_rt.addLayout(col_opt_rad)

        col_opt_thr = QVBoxLayout()
        col_opt_thr.setSpacing(2)
        row_opt_thr_lbl = QHBoxLayout()
        row_opt_thr_lbl.addWidget(self._make_resettable_label(QLabel("Umbral Luces:"), lambda: self.slider_optical_fx_threshold.setValue(45), "0.45"))
        self.lbl_optical_fx_threshold = QLabel("0.45")
        self.lbl_optical_fx_threshold.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        row_opt_thr_lbl.addWidget(self.lbl_optical_fx_threshold)
        col_opt_thr.addLayout(row_opt_thr_lbl)
        self.slider_optical_fx_threshold = QSlider(Qt.Horizontal)
        self.slider_optical_fx_threshold.setRange(10, 95)
        self.slider_optical_fx_threshold.setValue(45)
        self.slider_optical_fx_threshold.valueChanged.connect(self._on_optical_fx_threshold_changed)
        self.slider_optical_fx_threshold.sliderPressed.connect(self.interaction_started.emit)
        self.slider_optical_fx_threshold.sliderReleased.connect(self._on_slider_released)
        col_opt_thr.addWidget(self.slider_optical_fx_threshold)
        row_opt_rt.addLayout(col_opt_thr)
        w_opt_layout.addLayout(row_opt_rt)

        row_opt_warm = QHBoxLayout()
        row_opt_warm.addWidget(self._make_resettable_label(QLabel("Calidez Halación:"), lambda: self.slider_halation_warmth.setValue(65), "65%"))
        self.lbl_halation_warmth = QLabel("65%")
        self.lbl_halation_warmth.setStyleSheet(f"color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_halation_warmth.setFixedWidth(34)
        row_opt_warm.addWidget(self.lbl_halation_warmth)
        self.slider_halation_warmth = QSlider(Qt.Horizontal)
        self.slider_halation_warmth.setRange(0, 100)
        self.slider_halation_warmth.setValue(65)
        self.slider_halation_warmth.valueChanged.connect(self._on_halation_warmth_changed)
        self.slider_halation_warmth.sliderPressed.connect(self.interaction_started.emit)
        self.slider_halation_warmth.sliderReleased.connect(self._on_slider_released)
        row_opt_warm.addWidget(self.slider_halation_warmth, stretch=1)
        w_opt_layout.addLayout(row_opt_warm)

        box_opt_layout.addWidget(self.w_optical_fx_advanced)
        layout.addWidget(self.box_optical_fx_tools)

    # =========================================================================
    # Properties
    # =========================================================================
    @property
    def orton_strength(self) -> float:
        return self._orton_strength

    @orton_strength.setter
    def orton_strength(self, val: float):
        self._orton_strength = float(val)

    @property
    def orton_radius(self) -> float:
        return self._orton_radius

    @orton_radius.setter
    def orton_radius(self, val: float):
        self._orton_radius = float(val)

    @property
    def orton_threshold(self) -> float:
        return self._orton_threshold

    @orton_threshold.setter
    def orton_threshold(self, val: float):
        self._orton_threshold = float(val)

    @property
    def orton_tint_type(self) -> str:
        return self._orton_tint_type

    @orton_tint_type.setter
    def orton_tint_type(self, val: str):
        self._orton_tint_type = str(val)

    @property
    def orton_mode(self) -> str:
        return self._orton_mode

    @orton_mode.setter
    def orton_mode(self, val: str):
        self._orton_mode = str(val)

    @property
    def star_diff_strength(self) -> float:
        return self._star_diff_strength

    @star_diff_strength.setter
    def star_diff_strength(self, val: float):
        self._star_diff_strength = float(val)

    @property
    def star_diff_radius(self) -> float:
        return self._star_diff_radius

    @star_diff_radius.setter
    def star_diff_radius(self, val: float):
        self._star_diff_radius = float(val)

    @property
    def star_diff_threshold(self) -> float:
        return self._star_diff_threshold

    @star_diff_threshold.setter
    def star_diff_threshold(self, val: float):
        self._star_diff_threshold = float(val)

    @property
    def star_diff_color_boost(self) -> float:
        return self._star_diff_color_boost

    @star_diff_color_boost.setter
    def star_diff_color_boost(self, val: float):
        self._star_diff_color_boost = float(val)

    @property
    def star_diff_mode(self) -> str:
        return self._star_diff_mode

    @star_diff_mode.setter
    def star_diff_mode(self, val: str):
        self._star_diff_mode = str(val)

    # =========================================================================
    # Internal Slots / Event Handlers
    # =========================================================================
    def _on_toggle_orton_expand(self, checked: bool) -> None:
        self.w_orton_advanced.setVisible(checked)

    def _on_orton_strength_changed(self, val: int) -> None:
        self._orton_strength = val / 100.0
        self.lbl_orton.setText(f"{val}%")
        if not self._guard:
            self._emit_orton_changed()

    def _on_orton_radius_changed(self, val: int) -> None:
        self._orton_radius = float(val)
        self.lbl_orton_radius.setText(f"{val} px")
        if not self._guard:
            self._emit_orton_changed()

    def _on_orton_threshold_changed(self, val: int) -> None:
        self._orton_threshold = val / 100.0
        self.lbl_orton_threshold.setText(f"{self._orton_threshold:.2f}")
        if not self._guard:
            self._emit_orton_changed()

    def _on_orton_tint_changed(self, idx: int) -> None:
        self._orton_tint_type = self.combo_orton_tint.currentData() or "warm_gold"
        if not self._guard:
            self._emit_orton_changed()
            self.action_committed.emit()

    def _on_orton_mode_changed(self, idx: int) -> None:
        self._orton_mode = self.combo_orton_mode.currentData() or "soft_light"
        if not self._guard:
            self._emit_orton_changed()
            self.action_committed.emit()

    def _on_slider_released(self) -> None:
        self.interaction_finished.emit()
        self.action_committed.emit()

    def _emit_orton_changed(self) -> None:
        self.orton_changed.emit(
            self.slider_orton.value(),
            self.slider_orton_radius.value(),
            self.slider_orton_threshold.value(),
            self._orton_tint_type,
            self._orton_mode
        )
        self.parameter_changed.emit()

    def _on_toggle_star_diff_expand(self, checked: bool) -> None:
        self.w_star_diff_advanced.setVisible(checked)

    def _on_star_diff_strength_changed(self, val: int) -> None:
        self._star_diff_strength = val / 100.0
        self.lbl_star_diff.setText(f"{val}%")
        if not self._guard:
            self._emit_star_diff_changed()

    def _on_star_diff_radius_changed(self, val: int) -> None:
        self._star_diff_radius = float(val)
        self.lbl_star_diff_radius.setText(f"{val} px")
        if not self._guard:
            self._emit_star_diff_changed()

    def _on_star_diff_threshold_changed(self, val: int) -> None:
        self._star_diff_threshold = val / 100.0
        self.lbl_star_diff_threshold.setText(f"{val / 100.0:.2f}")
        if not self._guard:
            self._emit_star_diff_changed()

    def _on_star_diff_color_changed(self, val: int) -> None:
        self._star_diff_color_boost = val / 100.0
        self.lbl_star_diff_color.setText(f"{val}%")
        if not self._guard:
            self._emit_star_diff_changed()

    def _on_star_diff_mode_changed(self, idx: int) -> None:
        modes = ["screen", "soft_light", "additive"]
        self._star_diff_mode = modes[idx] if 0 <= idx < len(modes) else "screen"
        if not self._guard:
            self._emit_star_diff_changed()
            self.action_committed.emit()

    def _emit_star_diff_changed(self) -> None:
        self.star_diff_changed.emit(
            self.slider_star_diff.value(),
            self.slider_star_diff_radius.value(),
            self.slider_star_diff_threshold.value(),
            self.slider_star_diff_color.value(),
            self._star_diff_mode
        )
        self.parameter_changed.emit()

    def _on_toggle_optical_fx_expand(self, checked: bool) -> None:
        self.w_optical_fx_advanced.setVisible(checked)

    def _on_bloom_changed(self, val: int) -> None:
        self._bloom_strength = val / 100.0
        self.lbl_bloom.setText(f"{val}%")
        if not self._guard:
            self._emit_optical_fx_changed()

    def _on_halation_changed(self, val: int) -> None:
        self._halation_strength = val / 100.0
        self.lbl_halation.setText(f"{val}%")
        if not self._guard:
            self._emit_optical_fx_changed()

    def _on_diffusion_changed(self, val: int) -> None:
        self._diffusion_strength = val / 100.0
        self.lbl_diffusion.setText(f"{val}%")
        if not self._guard:
            self._emit_optical_fx_changed()

    def _on_optical_fx_radius_changed(self, val: int) -> None:
        self._optical_fx_radius = float(val)
        self.lbl_optical_fx_radius.setText(f"{val}")
        if not self._guard:
            self._emit_optical_fx_changed()

    def _on_optical_fx_threshold_changed(self, val: int) -> None:
        self._optical_fx_threshold = val / 100.0
        self.lbl_optical_fx_threshold.setText(f"{self._optical_fx_threshold:.2f}")
        if not self._guard:
            self._emit_optical_fx_changed()

    def _on_halation_warmth_changed(self, val: int) -> None:
        self._halation_warmth = val / 100.0
        self.lbl_halation_warmth.setText(f"{val}%")
        if not self._guard:
            self._emit_optical_fx_changed()

    def _on_optical_fx_scope_changed(self, idx: int) -> None:
        self._optical_fx_scope_idx = int(idx)
        if not self._guard:
            self._emit_optical_fx_changed()
            self.action_committed.emit()

    def _emit_optical_fx_changed(self) -> None:
        self.optical_fx_changed.emit(
            self.slider_bloom.value(),
            self.slider_halation.value(),
            self.slider_diffusion.value(),
            self.slider_optical_fx_radius.value(),
            self.slider_optical_fx_threshold.value(),
            self.slider_halation_warmth.value(),
        )
        self.parameter_changed.emit()

    # =========================================================================
    # Public Control API
    # =========================================================================
    def set_orton_values(self, strength: int, radius: int, threshold: int, tint: str | int = 0, mode: str | int = 0) -> None:
        """Batch set Orton values without duplicate signal emissions."""
        self._guard = True
        try:
            self.slider_orton.setValue(strength)
            self._orton_strength = strength / 100.0
            self.lbl_orton.setText(f"{strength}%")

            self.slider_orton_radius.setValue(radius)
            self._orton_radius = float(radius)
            self.lbl_orton_radius.setText(f"{radius} px")

            self.slider_orton_threshold.setValue(threshold)
            self._orton_threshold = threshold / 100.0
            self.lbl_orton_threshold.setText(f"{self._orton_threshold:.2f}")

            if isinstance(tint, int):
                self.combo_orton_tint.setCurrentIndex(tint)
            else:
                idx = self.combo_orton_tint.findData(tint)
                if idx >= 0:
                    self.combo_orton_tint.setCurrentIndex(idx)
            self._orton_tint_type = self.combo_orton_tint.currentData() or "warm_gold"

            if isinstance(mode, int):
                self.combo_orton_mode.setCurrentIndex(mode)
            else:
                idx = self.combo_orton_mode.findData(mode)
                if idx >= 0:
                    self.combo_orton_mode.setCurrentIndex(idx)
            self._orton_mode = self.combo_orton_mode.currentData() or "soft_light"
        finally:
            self._guard = False

    def reset_orton(self) -> None:
        """Reset Orton effect to defaults."""
        self.set_orton_values(0, 40, 5, 0, 0)
        self._emit_orton_changed()

    def set_star_diff_values(self, strength: int, radius: int, threshold: int, color: int, mode: str | int = 0) -> None:
        """Batch set Star Diffusion values without duplicate signal emissions."""
        self._guard = True
        try:
            self.slider_star_diff.setValue(strength)
            self._star_diff_strength = strength / 100.0
            self.lbl_star_diff.setText(f"{strength}%")

            self.slider_star_diff_radius.setValue(radius)
            self._star_diff_radius = float(radius)
            self.lbl_star_diff_radius.setText(f"{radius} px")

            self.slider_star_diff_threshold.setValue(threshold)
            self._star_diff_threshold = threshold / 100.0
            self.lbl_star_diff_threshold.setText(f"{threshold / 100.0:.2f}")

            self.slider_star_diff_color.setValue(color)
            self._star_diff_color_boost = color / 100.0
            self.lbl_star_diff_color.setText(f"{color}%")

            if isinstance(mode, int):
                self.combo_star_diff_mode.setCurrentIndex(mode)
            else:
                idx = self.combo_star_diff_mode.findData(mode)
                if idx >= 0:
                    self.combo_star_diff_mode.setCurrentIndex(idx)
            modes = ["screen", "soft_light", "additive"]
            idx = self.combo_star_diff_mode.currentIndex()
            self._star_diff_mode = modes[idx] if 0 <= idx < len(modes) else "screen"
        finally:
            self._guard = False

    def reset_star_diff(self) -> None:
        """Reset Star Diffusion effect to defaults."""
        self.set_star_diff_values(0, 20, 45, 50, 0)
        self._emit_star_diff_changed()

    def reset_optical_fx(self) -> None:
        """Reset physical Bloom / Halation / Diffusion controls to defaults."""
        self._guard = True
        try:
            self.slider_bloom.setValue(0)
            self._bloom_strength = 0.0
            self.lbl_bloom.setText("0%")
            self.slider_halation.setValue(0)
            self._halation_strength = 0.0
            self.lbl_halation.setText("0%")
            self.slider_diffusion.setValue(0)
            self._diffusion_strength = 0.0
            self.lbl_diffusion.setText("0%")
            self.slider_optical_fx_radius.setValue(30)
            self._optical_fx_radius = 30.0
            self.lbl_optical_fx_radius.setText("30")
            self.slider_optical_fx_threshold.setValue(45)
            self._optical_fx_threshold = 0.45
            self.lbl_optical_fx_threshold.setText("0.45")
            self.slider_halation_warmth.setValue(65)
            self._halation_warmth = 0.65
            self.lbl_halation_warmth.setText("65%")
            self.combo_optical_fx_scope.setCurrentIndex(0)
            self._optical_fx_scope_idx = 0
        finally:
            self._guard = False
        self._emit_optical_fx_changed()

    def get_state(self) -> Dict[str, Any]:
        """Captura el estado paramétrico de los efectos Orton, Difusión de estrellas y Óptica Física."""
        return {
            "orton_strength": self.slider_orton.value(),
            "orton_radius": self.slider_orton_radius.value(),
            "orton_threshold": self.slider_orton_threshold.value(),
            "orton_tint_idx": self.combo_orton_tint.currentIndex(),
            "orton_mode_idx": self.combo_orton_mode.currentIndex(),
            "star_diff_strength": self.slider_star_diff.value(),
            "star_diff_radius": self.slider_star_diff_radius.value(),
            "star_diff_threshold": self.slider_star_diff_threshold.value(),
            "star_diff_color": self.slider_star_diff_color.value(),
            "star_diff_mode_idx": self.combo_star_diff_mode.currentIndex(),
            "bloom_strength": self.slider_bloom.value(),
            "halation_strength": self.slider_halation.value(),
            "diffusion_strength": self.slider_diffusion.value(),
            "optical_fx_radius": self.slider_optical_fx_radius.value(),
            "optical_fx_threshold": self.slider_optical_fx_threshold.value(),
            "halation_warmth": self.slider_halation_warmth.value(),
            "optical_fx_scope_idx": self.combo_optical_fx_scope.currentIndex(),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restaura los controles de efectos visuales sin disparar eventos redundantes."""
        self.block_signals(True)
        try:
            if "orton_strength" in state:
                val = state["orton_strength"]
                self.slider_orton.setValue(val)
                self._orton_strength = val / 100.0
                self.lbl_orton.setText(f"{val}%")
            if "orton_radius" in state:
                val = state["orton_radius"]
                self.slider_orton_radius.setValue(val)
                self._orton_radius = float(val)
                self.lbl_orton_radius.setText(f"{val} px")
            if "orton_threshold" in state:
                val = state["orton_threshold"]
                self.slider_orton_threshold.setValue(val)
                self._orton_threshold = val / 100.0
                self.lbl_orton_threshold.setText(f"{self._orton_threshold:.2f}")
            if "orton_tint_idx" in state:
                idx = state["orton_tint_idx"]
                self.combo_orton_tint.setCurrentIndex(idx)
                self._orton_tint_type = self.combo_orton_tint.currentData() or "warm_gold"
            if "orton_mode_idx" in state:
                idx = state["orton_mode_idx"]
                self.combo_orton_mode.setCurrentIndex(idx)
                self._orton_mode = self.combo_orton_mode.currentData() or "soft_light"

            if "star_diff_strength" in state:
                val = state["star_diff_strength"]
                self.slider_star_diff.setValue(val)
                self._star_diff_strength = val / 100.0
                self.lbl_star_diff.setText(f"{val}%")
            if "star_diff_radius" in state:
                val = state["star_diff_radius"]
                self.slider_star_diff_radius.setValue(val)
                self._star_diff_radius = float(val)
                self.lbl_star_diff_radius.setText(f"{val} px")
            if "star_diff_threshold" in state:
                val = state["star_diff_threshold"]
                self.slider_star_diff_threshold.setValue(val)
                self._star_diff_threshold = val / 100.0
                self.lbl_star_diff_threshold.setText(f"{self._star_diff_threshold:.2f}")
            if "star_diff_color" in state:
                val = state["star_diff_color"]
                self.slider_star_diff_color.setValue(val)
                self._star_diff_color_boost = val / 100.0
                self.lbl_star_diff_color.setText(f"{val}%")
            if "star_diff_mode_idx" in state:
                idx = state["star_diff_mode_idx"]
                self.combo_star_diff_mode.setCurrentIndex(idx)
                modes = ["screen", "soft_light", "additive"]
                self._star_diff_mode = modes[idx] if 0 <= idx < len(modes) else "screen"
            if "bloom_strength" in state:
                val = int(state["bloom_strength"])
                self.slider_bloom.setValue(val)
                self._bloom_strength = val / 100.0
                self.lbl_bloom.setText(f"{val}%")
            if "halation_strength" in state:
                val = int(state["halation_strength"])
                self.slider_halation.setValue(val)
                self._halation_strength = val / 100.0
                self.lbl_halation.setText(f"{val}%")
            if "diffusion_strength" in state:
                val = int(state["diffusion_strength"])
                self.slider_diffusion.setValue(val)
                self._diffusion_strength = val / 100.0
                self.lbl_diffusion.setText(f"{val}%")
            if "optical_fx_radius" in state:
                val = int(state["optical_fx_radius"])
                self.slider_optical_fx_radius.setValue(val)
                self._optical_fx_radius = float(val)
                self.lbl_optical_fx_radius.setText(f"{val}")
            if "optical_fx_threshold" in state:
                val = int(state["optical_fx_threshold"])
                self.slider_optical_fx_threshold.setValue(val)
                self._optical_fx_threshold = val / 100.0
                self.lbl_optical_fx_threshold.setText(f"{self._optical_fx_threshold:.2f}")
            if "halation_warmth" in state:
                val = int(state["halation_warmth"])
                self.slider_halation_warmth.setValue(val)
                self._halation_warmth = val / 100.0
                self.lbl_halation_warmth.setText(f"{val}%")
            if "optical_fx_scope_idx" in state:
                idx = int(state["optical_fx_scope_idx"])
                if 0 <= idx < self.combo_optical_fx_scope.count():
                    self.combo_optical_fx_scope.setCurrentIndex(idx)
                    self._optical_fx_scope_idx = idx
        finally:
            self.block_signals(False)

    def block_signals(self, blocked: bool) -> None:
        """Bloquea las señales de los widgets y la emisión reactiva interna."""
        self._guard = blocked
        for w in (
            self.slider_orton, self.slider_orton_radius, self.slider_orton_threshold,
            self.combo_orton_tint, self.combo_orton_mode,
            self.slider_star_diff, self.slider_star_diff_radius,
            self.slider_star_diff_threshold, self.slider_star_diff_color,
            self.combo_star_diff_mode,
            self.slider_bloom, self.slider_halation, self.slider_diffusion,
            self.slider_optical_fx_radius, self.slider_optical_fx_threshold,
            self.slider_halation_warmth, self.combo_optical_fx_scope,
        ):
            if w is not None:
                w.blockSignals(blocked)

