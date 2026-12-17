# gui/tab_stacker.py
import os
import cv2
import numpy as np
import time
from typing import Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QTabWidget, QListWidget, QListWidgetItem, QProgressBar,
    QMessageBox, QGroupBox, QRadioButton, QButtonGroup, QSlider, QDoubleSpinBox,
    QComboBox, QSplitter, QSizePolicy, QCheckBox, QSpinBox,
    QScrollArea, QProgressDialog, QFrame
)
from PySide6.QtCore import Qt, Signal, QCoreApplication
from PySide6.QtGui import QCursor, QShortcut, QKeySequence

from core.log_hub import log_hub

from core.project_manager import ProjectManager
from core.masking import refine_mask_guided, apply_direct_brush_to_mask
from core.stacking import load_image_as_float32, scan_raw_batch_metadata
from gui.canvas import MaskCanvas
from gui.widgets.viewer_toolbar import (
    ViewerToolbar, CanvasFooterBar,
    bind_collapsible_left_panel, toggle_collapsible_left_panel
)
from gui.widgets.series_table_widget import SeriesFilesTableWidget
from gui.worker import StackingWorker, SubstackingWorker, QualityCullingWorker, AIHorizonWorker, ModelDownloadWorker
from core.gpu_backend import is_gpu_enabled
from core.config_manager import load_config
from gui.theme import (
    ACCENT_COBALT, ACCENT_RED, BG_CANVAS, BG_CARD, BG_CARD_ALT, BG_INPUT, BG_PANEL, BORDER_BASE, BORDER_HOVER, ON_PRIMARY, OVERLAY_WARN, STATUS_ERROR, STATUS_SUCCESS, STYLE_RUN_ACTIVE, STYLE_RUN_CANCELLING, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, TEXT_PRIMARY, TEXT_SECONDARY
)
from gui.icons import get_icon, ICON_COLOR_DEFAULT, ICON_COLOR_ACTIVE, ICON_COLOR_MUTED
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.lens_profile_widget import LensProfileWidget
from gui.widgets.precision_slider import PrecisionSliderRow




class StackerSettingsUiMixin:
    """Secciones de Integración, Antipolución y Máscara del Apilador."""

    def _setup_integration_and_mask_sections(self, left_layout):
        # SECCIÓN 3: Parámetros de Integración / Salida
        self.grp_settings = CollapsibleSection("3. Parámetros de Integración / Salida", icon_name="sliders")
        set_layout = self.grp_settings.content_layout
        set_layout.setContentsMargins(10, 8, 10, 10)
        set_layout.setSpacing(8)

        # Ancho base unificado para alineación en cuadrícula de 2 columnas (Labels / Controles)
        lbl_w = 150
        slider_lbl_w = lbl_w - 4  # 146 px para alinear milimétricamente el slider con los comboboxes

        # Selector de Tipo de Salida: Imagen Fija vs Vídeo Time-Lapse
        row_out_type = QHBoxLayout()
        row_out_type.setSpacing(10)
        self.rb_out_single = QRadioButton("Imagen Fija")
        self.rb_out_single.setChecked(True)
        self.rb_out_single.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: bold;")
        self.rb_out_video = QRadioButton("Vídeo Time-Lapse (Sub-stacking)")
        self.rb_out_video.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: bold;")
        self.rb_out_single.toggled.connect(self._on_stack_type_toggled)
        row_out_type.addWidget(self.rb_out_single)
        row_out_type.addWidget(self.rb_out_video)
        set_layout.addLayout(row_out_type)

        # Modo de Captura (Imagen Fija)
        self.row_mode_widget = QWidget()
        row_mode = QHBoxLayout(self.row_mode_widget)
        row_mode.setContentsMargins(0, 0, 0, 0)
        row_mode.setSpacing(6)
        lbl_mode = QLabel("Modo de Captura:")
        lbl_mode.setFixedWidth(lbl_w)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Trípode Fijo (Suelo Estático)", "Star Tracker (Seguimiento)"])
        self.combo_mode.currentIndexChanged.connect(self._on_capture_mode_changed)
        row_mode.addWidget(lbl_mode)
        row_mode.addWidget(self.combo_mode, stretch=1)
        set_layout.addWidget(self.row_mode_widget)

        # Tratamiento del Suelo (Imagen Fija)
        self.row_ground_widget = QWidget()
        row_ground = QHBoxLayout(self.row_ground_widget)
        row_ground.setContentsMargins(0, 0, 0, 0)
        row_ground.setSpacing(6)
        lbl_ground = QLabel("Tratamiento del Suelo:")
        lbl_ground.setFixedWidth(lbl_w)
        self.combo_ground = QComboBox()
        self.combo_ground.addItems([
            "Apilar Suelo Completo (Dual)",
            "Suelo de Referencia (Sin apilar)",
            "Usar Toma de Pestaña Suelo",
            "Focus Stack de Suelo (Pestaña Suelo)",
        ])
        self.combo_ground.setToolTip(
            "Tratamiento de la capa de suelo en modo Trípode Fijo:\n"
            "• Apilar Suelo Completo (Dual): Integra los Lights por debajo del horizonte.\n"
            "• Suelo de Referencia: Toma el suelo de una única toma de referencia.\n"
            "• Usar Toma de Pestaña Suelo: Usa una toma externa seleccionada en la pestaña Suelo.\n"
            "• Focus Stack de Suelo: Fusiona por nitidez (Pirámide Laplaciana en 1 - sky_mask) las tomas activas de la pestaña Suelo."
        )
        row_ground.addWidget(lbl_ground)
        row_ground.addWidget(self.combo_ground, stretch=1)
        set_layout.addWidget(self.row_ground_widget)

        # Selector de Algoritmo de Suelo (Dual)
        self.row_ground_algo_widget = QWidget()
        row_ground_algo = QHBoxLayout(self.row_ground_algo_widget)
        row_ground_algo.setContentsMargins(0, 0, 0, 0)
        row_ground_algo.setSpacing(6)
        lbl_ground_algo = QLabel("Algoritmo de Suelo:")
        lbl_ground_algo.setFixedWidth(lbl_w)
        self.combo_ground_algo = QComboBox()
        self.combo_ground_algo.addItem("Promedio Kappa-Sigma (Dual)", "kappa_sigma")
        self.combo_ground_algo.addItem("Mediana Estricta (Robusto)", "median")
        self.combo_ground_algo.addItem("Fusión Mínima (Min-Stack / Anti-Tráfico)", "min")
        self.combo_ground_algo.setToolTip(
            "Algoritmo de integración para la ráfaga de suelo estático en trípode fijo:\n"
            "• Kappa-Sigma: Máxima relación señal/ruido para paisajes nocturnos limpios.\n"
            "• Mediana Estricta: Rechazo robusto de objetos en movimiento o nubes bajas.\n"
            "• Fusión Mínima (Min-Stack): Elimina automáticamente faros de coches, estelas de tráfico, linternas y luces parásitas."
        )
        row_ground_algo.addWidget(lbl_ground_algo)
        row_ground_algo.addWidget(self.combo_ground_algo, stretch=1)
        set_layout.addWidget(self.row_ground_algo_widget)
        self.combo_ground.currentIndexChanged.connect(self._on_ground_treatment_changed)

        # Contenedor de Configuración para Vídeo Time-Lapse (Sub-stacking)
        self.box_substack_settings = QWidget()
        sub_layout = QVBoxLayout(self.box_substack_settings)
        sub_layout.setContentsMargins(0, 4, 0, 4)
        sub_layout.setSpacing(6)

        # 1. Ventana Deslizante (W) con PrecisionSliderRow
        self.slider_sub_w = PrecisionSliderRow(
            label="Ventana Deslizante (W):",
            min_val=3,
            max_val=15,
            default_val=5,
            step=2,
            unit=" tomas",
            label_width=slider_lbl_w
        )
        self.lbl_sub_w_val = QLabel("5 tomas (+2.2x SNR, +1.2 EV)")
        self.lbl_sub_w_val.setStyleSheet(f"color: {OVERLAY_WARN}; font-weight: bold; font-size: 12px; margin-left: 4px;")
        self.slider_sub_w.valueChanged.connect(self._on_sub_w_slider_changed)
        sub_layout.addWidget(self.slider_sub_w)
        sub_layout.addWidget(self.lbl_sub_w_val)

        # 2. Paso Temporal (Stride) & Ponderación
        row_sp = QHBoxLayout()
        row_sp.setSpacing(6)
        lbl_stride = QLabel("Paso:")
        lbl_stride.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_stride.setFixedWidth(lbl_w)
        self.combo_sub_stride = QComboBox()
        self.combo_sub_stride.addItem("1 toma (Vídeo fluido 24/30 fps)", 1)
        self.combo_sub_stride.addItem("W tomas (Bloques acelerados)", 0)
        self.combo_sub_stride.setToolTip("1 toma genera un cuadro por cada foto disparada; W tomas divide la secuencia en bloques no solapados.")
        row_sp.addWidget(lbl_stride)
        row_sp.addWidget(self.combo_sub_stride, stretch=1)
        sub_layout.addLayout(row_sp)

        row_wmode = QHBoxLayout()
        row_wmode.setSpacing(6)
        lbl_wmode = QLabel("Ponderación:")
        lbl_wmode.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_wmode.setFixedWidth(lbl_w)
        self.combo_sub_weight = QComboBox()
        self.combo_sub_weight.addItem("Gaussiana (Máxima Nitidez Temporal)", "gaussian")
        self.combo_sub_weight.addItem("Uniforme (Media Aritmética)", "uniform")
        self.combo_sub_weight.addItem("Triangular (Decaimiento Lineal)", "triangular")
        self.combo_sub_weight.setToolTip("Gaussiana pondera con mayor fuerza el fotograma central para preservar estrellas fugaces y nitidez fina.")
        row_wmode.addWidget(lbl_wmode)
        row_wmode.addWidget(self.combo_sub_weight, stretch=1)
        sub_layout.addLayout(row_wmode)

        # 3. Tratamiento de Suelo en Vídeo
        row_s_gnd = QHBoxLayout()
        row_s_gnd.setSpacing(6)
        lbl_s_gnd = QLabel("Suelo en Vídeo:")
        lbl_s_gnd.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_s_gnd.setFixedWidth(lbl_w)
        self.combo_sub_ground = QComboBox()
        self.combo_sub_ground.addItem("Suelo Limpio Apilado (Trípode fijo)", "temporal_average")
        self.combo_sub_ground.addItem("Suelo Toma Central (Slider / Movimiento)", "static_anchor")
        self.combo_sub_ground.setToolTip("En trípode fijo, el promedio temporal del suelo reduce radicalmente el ruido en las sombras del paisaje sin mover el horizonte.")
        row_s_gnd.addWidget(lbl_s_gnd)
        row_s_gnd.addWidget(self.combo_sub_ground, stretch=1)
        sub_layout.addLayout(row_s_gnd)

        # 4. Formato de Vídeo (Resolución & FPS)
        row_vid = QHBoxLayout()
        row_vid.setSpacing(6)
        lbl_res = QLabel("Resolución:")
        lbl_res.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_res.setFixedWidth(lbl_w)
        self.combo_sub_res = QComboBox()
        self.combo_sub_res.addItem("1080p Full HD", "1080p")
        self.combo_sub_res.addItem("4K UHD", "4k")
        self.combo_sub_res.addItem("Original", "original")

        lbl_fps = QLabel("FPS:")
        lbl_fps.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.combo_sub_fps = QComboBox()
        self.combo_sub_fps.addItems(["24", "25", "30", "60"])
        self.combo_sub_fps.setCurrentText("24")

        row_vid.addWidget(lbl_res)
        row_vid.addWidget(self.combo_sub_res, stretch=1)
        row_vid.addWidget(lbl_fps)
        row_vid.addWidget(self.combo_sub_fps)
        sub_layout.addLayout(row_vid)

        # 5. Casilla de exportación de cuadros
        self.chk_sub_save_frames = QCheckBox("Guardar también secuencia de imágenes (JPEG)")
        self.chk_sub_save_frames.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.chk_sub_save_frames.setChecked(False)
        sub_layout.addWidget(self.chk_sub_save_frames)

        self.box_substack_settings.setVisible(False)
        set_layout.addWidget(self.box_substack_settings)

        # Sub-bloque Anti-Ghosting de Árboles en Horizonte (Min-Horizon) - Compartido
        self.box_anti_ghosting = QWidget()
        ag_layout = QVBoxLayout(self.box_anti_ghosting)
        ag_layout.setContentsMargins(0, 4, 0, 4)
        ag_layout.setSpacing(4)

        self.chk_anti_ghosting = QCheckBox("Anti-Ghosting de Árboles (Min-Horizon)")
        self.chk_anti_ghosting.setChecked(True)
        self.chk_anti_ghosting.setToolTip(
            "Erradica ramas fantasma y sangrado estelar en vegetación y horizontes complejos\n"
            "usando proyección Min-Horizon y transición continua por transformada de distancias."
        )
        ag_layout.addWidget(self.chk_anti_ghosting)

        row_ag_params = QHBoxLayout()
        row_ag_params.setContentsMargins(0, 0, 0, 0)
        row_ag_params.setSpacing(6)

        # Columna 1: Radio frontera (ancho uniforme lbl_w)
        col1_ag = QWidget()
        col1_ag.setFixedWidth(lbl_w)
        row_col1 = QHBoxLayout(col1_ag)
        row_col1.setContentsMargins(0, 0, 0, 0)
        row_col1.setSpacing(4)

        lbl_ag_rad = QLabel("Radio Frontera:")
        lbl_ag_rad.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        self.spin_ag_radius = QSpinBox()
        self.spin_ag_radius.setRange(5, 60)
        self.spin_ag_radius.setValue(25)
        self.spin_ag_radius.setSuffix(" px")
        self.spin_ag_radius.setFixedWidth(56)
        self.spin_ag_radius.setToolTip("Ancho de la banda perimétrica de seguridad alrededor del contorno del suelo")
        row_col1.addWidget(lbl_ag_rad)
        row_col1.addWidget(self.spin_ag_radius)
        row_col1.addStretch()

        # Columna 2: Follaje (alineado con los dropdowns superiores)
        lbl_ag_sens = QLabel("Follaje:")
        lbl_ag_sens.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        self.combo_ag_sens = QComboBox()
        self.combo_ag_sens.addItem("Equilibrada (Recomendada)", 0.5)
        self.combo_ag_sens.addItem("Fino / Con Viento (Alta opacidad)", 0.8)
        self.combo_ag_sens.addItem("Bordes Gruesos / Roca", 0.3)
        self.combo_ag_sens.setToolTip("Sensibilidad de opacidad para ramas finas y hojas")

        row_ag_params.addWidget(col1_ag)
        row_ag_params.addWidget(lbl_ag_sens)
        row_ag_params.addWidget(self.combo_ag_sens, stretch=1)
        ag_layout.addLayout(row_ag_params)

        self.chk_anti_ghosting.toggled.connect(
            lambda checked: self.spin_ag_radius.setEnabled(checked) and self.combo_ag_sens.setEnabled(checked)
        )
        set_layout.addWidget(self.box_anti_ghosting)

        # Factor Kappa (Imagen Fija)
        self.row_kappa_widget = QWidget()
        row_kappa = QHBoxLayout(self.row_kappa_widget)
        row_kappa.setContentsMargins(0, 0, 0, 0)
        row_kappa.setSpacing(6)
        lbl_kappa = QLabel("Factor Kappa (MAD Rejection):")
        self.spin_kappa = QDoubleSpinBox()
        self.spin_kappa.setRange(0.5, 5.0)
        self.spin_kappa.setValue(2.2)
        self.spin_kappa.setSingleStep(0.1)
        self.spin_kappa.setFixedWidth(75)
        row_kappa.addWidget(lbl_kappa)
        row_kappa.addStretch(1)
        row_kappa.addWidget(self.spin_kappa)
        set_layout.addWidget(self.row_kappa_widget)

        self.chk_linear_fit = QCheckBox("Normalización Fotométrica Lineal (Linear Fit)")
        self.chk_linear_fit.setChecked(True)
        self.chk_linear_fit.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600; font-size: 12px;")
        self.chk_linear_fit.setToolTip(
            "Normaliza linealmente la mediana y dispersión del cielo de cada toma (I' = a·I + b) "
            "con respecto a la referencia antes del apilado Kappa-Sigma.\n"
            "Evita artefactos por variaciones del fondo, nubes finas o gradientes atmosféricos."
        )
        set_layout.addWidget(self.chk_linear_fit)

        self.chk_weighted_stack = QCheckBox("Ponderación por Calidad Estelar (Weighted Stacking)")
        self.chk_weighted_stack.setChecked(True)
        self.chk_weighted_stack.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 600; font-size: 12px;")
        self.chk_weighted_stack.setToolTip(
            "Pondera cada fotograma en el apilado Kappa-Sigma según su nitidez (FWHM) y puntuación de calidad estelar.\n"
            "Las tomas más nítidas aportan mayor peso estadístico; las tomas con viento o peor foco aportan menos sin degradar el detalle."
        )
        set_layout.addWidget(self.chk_weighted_stack)

        left_layout.addWidget(self.grp_settings)

        # SECCIÓN 4: Antipolución en Apilado
        self.grp_stack_lp = CollapsibleSection("4. Reducción de Polución Lumínica", icon_name="sparkles")
        layout_stack_lp = self.grp_stack_lp.content_layout
        layout_stack_lp.setContentsMargins(10, 8, 10, 10)
        layout_stack_lp.setSpacing(8)

        row_lp_algo = QHBoxLayout()
        row_lp_algo.setContentsMargins(0, 0, 0, 0)
        row_lp_algo.setSpacing(6)
        lbl_lp_algo = QLabel("Algoritmo:")
        lbl_lp_algo.setFixedWidth(lbl_w)
        self.combo_lp_algo = QComboBox()
        self.combo_lp_algo.addItems([
            "Estándar (Sin filtro)",
            "Sustracción de Domo",
            "Rechazo Asimétrico (Min-Sigma)",
            "Normalización Local"
        ])
        row_lp_algo.addWidget(lbl_lp_algo)
        row_lp_algo.addWidget(self.combo_lp_algo, stretch=1)
        layout_stack_lp.addLayout(row_lp_algo)

        # Precision Slider para fuerza antipolución
        self.slider_stack_lp = PrecisionSliderRow(
            label="Fuerza Antipolución:",
            min_val=0,
            max_val=100,
            default_val=50,
            step=1,
            unit="%",
            label_width=slider_lbl_w
        )
        self.slider_stack_lp.valueChanged.connect(self._on_stack_lp_changed)
        layout_stack_lp.addWidget(self.slider_stack_lp)
        self.lbl_lp_str = QLabel("50%")
        self.lbl_lp_str.setVisible(False)

        left_layout.addWidget(self.grp_stack_lp)

        # SECCIÓN 5: Máscara Cielo / Suelo
        self.grp_mask = CollapsibleSection("5. Segmentación Cielo / Suelo (Máscara)", icon_name="layers")
        mask_layout = self.grp_mask.content_layout
        mask_layout.setContentsMargins(10, 8, 10, 10)
        mask_layout.setSpacing(8)

        row_mask_toggles = QHBoxLayout()
        self.chk_show_mask = QCheckBox("Mostrar Máscara")
        self.chk_show_mask.setChecked(True)
        self.chk_show_mask.toggled.connect(self.canvas.set_mask_visible)
        row_mask_toggles.addWidget(self.chk_show_mask)

        self.chk_show_strokes = QCheckBox("Mostrar Trazos")
        self.chk_show_strokes.setChecked(True)
        self.chk_show_strokes.toggled.connect(self.canvas.set_scribbles_visible)
        row_mask_toggles.addWidget(self.chk_show_strokes)
        mask_layout.addLayout(row_mask_toggles)

        # Sub-bloque 3.ª región: Reflejos de estrellas en agua (solo Trípode Fijo)
        self.box_reflection_controls = QWidget()
        refl_vbox = QVBoxLayout(self.box_reflection_controls)
        refl_vbox.setContentsMargins(0, 2, 0, 2)
        refl_vbox.setSpacing(4)

        self.chk_enable_reflection = QCheckBox("Alinear reflejos en agua (3.ª región)")
        self.chk_enable_reflection.setChecked(False)
        self.chk_enable_reflection.setToolTip(
            "Alinea y apila por separado los reflejos de estrellas sobre lagos/mar usando homografía + TPS local,\n"
            "evitando que el agua salga movida y protegiendo rocas u orillas estáticas."
        )
        self.chk_enable_reflection.toggled.connect(self._on_reflection_toggled)
        refl_vbox.addWidget(self.chk_enable_reflection)

        self.box_reflection_target = QWidget()
        refl_t_layout = QVBoxLayout(self.box_reflection_target)
        refl_t_layout.setContentsMargins(0, 0, 0, 0)
        refl_t_layout.setSpacing(4)

        row_target_seg = QHBoxLayout()
        row_target_seg.setContentsMargins(0, 0, 0, 0)
        row_target_seg.setSpacing(0)

        self.bg_mask_edit_target = QButtonGroup(self)
        self.bg_mask_edit_target.setExclusive(True)

        self.rb_target_horizon = QPushButton("Editar Horizonte")
        self.rb_target_horizon.setCheckable(True)
        self.rb_target_horizon.setChecked(True)
        self.rb_target_horizon.setFixedHeight(24)
        self.rb_target_horizon.setCursor(Qt.PointingHandCursor)
        self.rb_target_horizon.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_PANEL}; color: {TEXT_SECONDARY};
                border: 1px solid {BORDER_BASE}; border-right: none;
                border-top-left-radius: 4px; border-bottom-left-radius: 4px;
                font-size: 11px; font-weight: 600; padding: 2px 8px;
            }}
            QPushButton:hover {{ background-color: {BG_CARD_ALT}; color: {TEXT_PRIMARY}; }}
            QPushButton:checked {{
                background-color: {BG_CARD}; color: {TEXT_PRIMARY}; border: 1px solid {ACCENT_COBALT};
            }}
        """)

        self.rb_target_reflection = QPushButton("Editar Reflejo Agua (Cian)")
        self.rb_target_reflection.setCheckable(True)
        self.rb_target_reflection.setFixedHeight(24)
        self.rb_target_reflection.setCursor(Qt.PointingHandCursor)
        self.rb_target_reflection.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_PANEL}; color: {TEXT_SECONDARY};
                border: 1px solid {BORDER_BASE};
                border-top-right-radius: 4px; border-bottom-right-radius: 4px;
                font-size: 11px; font-weight: 600; padding: 2px 8px;
            }}
            QPushButton:hover {{ background-color: {BG_CARD_ALT}; color: {TEXT_PRIMARY}; }}
            QPushButton:checked {{
                background-color: #123642; color: #67E8F9; border: 1px solid #22D3EE;
            }}
        """)

        self.bg_mask_edit_target.addButton(self.rb_target_horizon)
        self.bg_mask_edit_target.addButton(self.rb_target_reflection)
        self.rb_target_horizon.toggled.connect(self._on_mask_edit_target_changed)

        row_target_seg.addWidget(self.rb_target_horizon, 1)
        row_target_seg.addWidget(self.rb_target_reflection, 1)
        refl_t_layout.addLayout(row_target_seg)

        self.lbl_refl_hint = QLabel("En modo Reflejo: Cian = Agua con estrellas | Magenta = Orilla / Rocas (excluir).")
        self.lbl_refl_hint.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.lbl_refl_hint.setWordWrap(True)
        self.lbl_refl_hint.setVisible(False)
        refl_t_layout.addWidget(self.lbl_refl_hint)

        self.box_reflection_target.setVisible(False)
        refl_vbox.addWidget(self.box_reflection_target)
        mask_layout.addWidget(self.box_reflection_controls)

        row_brush_seg = QHBoxLayout()
        row_brush_seg.setContentsMargins(0, 0, 0, 0)
        row_brush_seg.setSpacing(0)

        self.bg_brush_target = QButtonGroup(self)
        self.bg_brush_target.setExclusive(True)

        self.rb_sky = QPushButton("Cielo (Verde)")
        self.rb_sky.setCheckable(True)
        self.rb_sky.setChecked(True)
        self.rb_sky.setFixedHeight(26)
        self.rb_sky.setCursor(Qt.PointingHandCursor)
        self.rb_sky.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_PANEL}; color: {TEXT_SECONDARY};
                border: 1px solid {BORDER_BASE}; border-right: none;
                border-top-left-radius: 4px; border-bottom-left-radius: 4px;
                border-top-right-radius: 0px; border-bottom-right-radius: 0px;
                font-size: 12px; font-weight: 600; padding: 2px 8px;
            }}
            QPushButton:hover {{ background-color: {BG_CARD_ALT}; color: {TEXT_PRIMARY}; }}
            QPushButton:checked {{
                background-color: #1B3B28; color: {STATUS_SUCCESS}; border: 1px solid #4CAF50;
            }}
        """)

        self.rb_ground = QPushButton("Suelo (Rojo)")
        self.rb_ground.setCheckable(True)
        self.rb_ground.setFixedHeight(26)
        self.rb_ground.setCursor(Qt.PointingHandCursor)
        self.rb_ground.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_PANEL}; color: {TEXT_SECONDARY};
                border: 1px solid {BORDER_BASE};
                border-top-left-radius: 0px; border-bottom-left-radius: 0px;
                border-top-right-radius: 4px; border-bottom-right-radius: 4px;
                font-size: 12px; font-weight: 600; padding: 2px 8px;
            }}
            QPushButton:hover {{ background-color: {BG_CARD_ALT}; color: {TEXT_PRIMARY}; }}
            QPushButton:checked {{
                background-color: #3D1E22; color: #ef9a9a; border: 1px solid #E57373;
            }}
        """)

        self.bg_brush_target.addButton(self.rb_sky)
        self.bg_brush_target.addButton(self.rb_ground)
        self.rb_sky.toggled.connect(self.update_brush_mode)

        row_brush_seg.addWidget(self.rb_sky, 1)
        row_brush_seg.addWidget(self.rb_ground, 1)
        mask_layout.addLayout(row_brush_seg)

        # Precision Slider para tamaño de pincel
        self.slider_brush = PrecisionSliderRow(
            label="Radio de Cursor:",
            min_val=5,
            max_val=120,
            default_val=20,
            step=1,
            unit=" px"
        )
        self.slider_brush.valueChanged.connect(self.update_brush_slider)
        mask_layout.addWidget(self.slider_brush)
        self.lbl_brush = QLabel("40 px")
        self.lbl_brush.setVisible(False)

        # Controles de Refinamiento
        row_params = QHBoxLayout()
        row_params.addWidget(QLabel("Suavizado Borde:"))
        self.spin_feather = QSpinBox()
        self.spin_feather.setRange(1, 31)
        self.spin_feather.setSingleStep(2)
        self.spin_feather.setValue(7)
        self.spin_feather.setFixedWidth(55)
        row_params.addWidget(self.spin_feather)

        row_params.addWidget(QLabel("Pasos:"))
        self.spin_iter = QSpinBox()
        self.spin_iter.setRange(1, 8)
        self.spin_iter.setValue(3)
        self.spin_iter.setFixedWidth(50)
        row_params.addWidget(self.spin_iter)
        mask_layout.addLayout(row_params)

        # Botón principal 1-Click IA
        self.btn_auto_ai_mask = QPushButton("Auto-Detectar Suelo (IA 1-Click)")
        self.btn_auto_ai_mask.setIcon(get_icon("sparkles", size=15, color=ACCENT_COBALT))
        self.btn_auto_ai_mask.setFixedHeight(34)
        self.btn_auto_ai_mask.setCursor(Qt.PointingHandCursor)
        self.btn_auto_ai_mask.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_auto_ai_mask.setToolTip("Segmentación semántica profunda instantánea: detecta y separa el suelo del cielo sin necesidad de dibujar trazos manuales.")
        self.btn_auto_ai_mask.clicked.connect(self.start_auto_ai_mask)
        mask_layout.addWidget(self.btn_auto_ai_mask)

        # Acciones de trazos y refinado manual
        btn_mask_actions = QHBoxLayout()
        btn_mask_actions.setSpacing(6)
        self.btn_refine = QPushButton("Refinar con GrabCut")
        self.btn_refine.setIcon(get_icon("brush", size=13, color=TEXT_SECONDARY))
        self.btn_refine.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_refine.setToolTip("Refina la máscara usando GrabCut y los trazos verde (cielo) y rojo (suelo) sobre la foto base.")
        self.btn_refine.clicked.connect(self.refine_mask)

        self.btn_direct_brush = QPushButton("Pintar en Máscara")
        self.btn_direct_brush.setIcon(get_icon("sparkles", size=13, color=TEXT_SECONDARY))
        self.btn_direct_brush.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_direct_brush.setToolTip("Aplica los trazos dibujados directamente sobre la máscara actual (aditivo/sustractivo) al instante sin esperar.")
        self.btn_direct_brush.clicked.connect(self.apply_direct_brush)

        self.btn_clear_m = QPushButton("Limpiar")
        self.btn_clear_m.setIcon(get_icon("trash", size=13, color=TEXT_SECONDARY))
        self.btn_clear_m.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_m.setToolTip("Elimina la máscara actual y los trazos de pincel para empezar de cero.")
        self.btn_clear_m.clicked.connect(self.clear_mask)

        btn_mask_actions.addWidget(self.btn_refine)
        btn_mask_actions.addWidget(self.btn_direct_brush)
        btn_mask_actions.addWidget(self.btn_clear_m)
        mask_layout.addLayout(btn_mask_actions)

        # Ajuste fino perimétrico de silueta (Expandir / Contraer)
        row_expand = QHBoxLayout()
        row_expand.setSpacing(6)
        self.btn_expand_gnd = QPushButton("Expandir Suelo (+2px)")
        self.btn_expand_gnd.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_expand_gnd.setToolTip("Dilata la silueta del suelo 2 píxeles hacia el cielo para asegurar que las ramas finas queden cubiertas.")
        self.btn_expand_gnd.clicked.connect(lambda: self.expand_ground(2))

        self.btn_shrink_gnd = QPushButton("Contraer (-2px)")
        self.btn_shrink_gnd.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_shrink_gnd.setToolTip("Contrae la silueta del suelo 2 píxeles hacia adentro.")
        self.btn_shrink_gnd.clicked.connect(lambda: self.expand_ground(-2))

        row_expand.addWidget(self.btn_expand_gnd)
        row_expand.addWidget(self.btn_shrink_gnd)
        mask_layout.addLayout(row_expand)

        btn_mask_io = QHBoxLayout()
        btn_mask_io.setSpacing(6)
        self.btn_load_m = QPushButton("Cargar PNG")
        self.btn_load_m.setIcon(get_icon("folder", size=13, color=TEXT_SECONDARY))
        self.btn_load_m.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_m.clicked.connect(self.load_mask)
        self.btn_save_m = QPushButton("Exportar PNG")
        self.btn_save_m.setIcon(get_icon("save", size=13, color=TEXT_SECONDARY))
        self.btn_save_m.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_m.clicked.connect(self.save_mask)
        btn_mask_io.addWidget(self.btn_load_m)
        btn_mask_io.addWidget(self.btn_save_m)
        mask_layout.addLayout(btn_mask_io)

        left_layout.addWidget(self.grp_mask)
