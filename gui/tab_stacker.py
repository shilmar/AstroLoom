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


class StackerTab(QWidget):
    stacking_finished = Signal(str, object)
    session_title_changed = Signal(str)
    new_session_requested = Signal()

    @property
    def lights_list(self) -> list:
        if hasattr(self, 'table_widget_lights'):
            return self.table_widget_lights.files_list
        return self._lights_list

    @lights_list.setter
    def lights_list(self, val: list):
        if hasattr(self, 'table_widget_lights'):
            self.table_widget_lights.files_list = val
        self._lights_list = val

    @property
    def darks_list(self) -> list:
        if hasattr(self, 'table_widget_darks'):
            return self.table_widget_darks.files_list
        return self._darks_list

    @darks_list.setter
    def darks_list(self, val: list):
        if hasattr(self, 'table_widget_darks'):
            self.table_widget_darks.files_list = val
        self._darks_list = val

    @property
    def flats_list(self) -> list:
        if hasattr(self, 'table_widget_flats'):
            return self.table_widget_flats.files_list
        return self._flats_list

    @flats_list.setter
    def flats_list(self, val: list):
        if hasattr(self, 'table_widget_flats'):
            self.table_widget_flats.files_list = val
        self._flats_list = val

    @property
    def bias_list(self) -> list:
        if hasattr(self, 'table_widget_bias'):
            return self.table_widget_bias.files_list
        return self._bias_list

    @bias_list.setter
    def bias_list(self, val: list):
        if hasattr(self, 'table_widget_bias'):
            self.table_widget_bias.files_list = val
        self._bias_list = val

    @property
    def ground_list(self) -> list:
        if hasattr(self, 'table_widget_ground'):
            return self.table_widget_ground.files_list
        return self._ground_list

    @ground_list.setter
    def ground_list(self, val: list):
        if hasattr(self, 'table_widget_ground'):
            self.table_widget_ground.files_list = val
        self._ground_list = val

    @property
    def excluded_lights(self) -> set:
        if hasattr(self, 'table_widget_lights'):
            return self.table_widget_lights.excluded_files
        return getattr(self, '_excluded_lights', set())

    @excluded_lights.setter
    def excluded_lights(self, val: set):
        new_set = set(val)
        if hasattr(self, 'table_widget_lights'):
            self.table_widget_lights.set_excluded_files(new_set)
        self._excluded_lights = new_set

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project_mgr = ProjectManager()
        self._lights_list = []
        self._darks_list = []
        self._flats_list = []
        self._bias_list = []
        self._ground_list = []
        self._excluded_lights = set()
        self.culling_results = {}          # Diccionario filepath -> FrameQualityResult
        self.culling_worker = None         # Hilo secundario para análisis en lote
        self.computed_mask = None
        self.last_stacked_output_path = None
        self.current_ref_path = None
        self.worker = None

        self._setup_ui()
        self._apply_styles()

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(True)
        self.splitter = splitter

        # 1. Lienzo Interactivo con soporte de arrastrar y soltar
        self.canvas = MaskCanvas(self, enable_masking=True)
        self.canvas.brush_size_changed.connect(self.on_canvas_brush_changed)
        self.canvas.files_dropped.connect(self._on_canvas_files_dropped)

        # 2. Panel lateral (Scrollable con Log y Ejecución Fijos Abajo)
        left_panel = QWidget()
        left_panel.setMinimumWidth(340)
        self.left_panel = left_panel
        left_panel_layout = QVBoxLayout(left_panel)
        left_panel_layout.setContentsMargins(4, 4, 4, 4)
        left_panel_layout.setSpacing(6)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.NoFrame)
        scroll_area.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        panel_content = QWidget()
        left_layout = QVBoxLayout(panel_content)
        left_layout.setContentsMargins(4, 4, 10, 4)
        left_layout.setSpacing(4)

        # SECCIÓN 1: Gestión de Sesión / Proyecto
        self.grp_project = CollapsibleSection("1. Sesión y Proyecto (.stackloom)", icon_name="save")
        proj_layout = self.grp_project.content_layout
        proj_layout.setContentsMargins(10, 8, 10, 10)
        proj_layout.setSpacing(8)
        
        self.lbl_session = QLabel("Sesión: Sin guardar")
        self.lbl_session.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: bold;")
        proj_layout.addWidget(self.lbl_session)

        btn_proj_row = QHBoxLayout()
        btn_proj_row.setSpacing(6)
        
        self.btn_new_sess = QPushButton("Nueva")
        self.btn_new_sess.setIcon(get_icon("plus", size=13, color=TEXT_SECONDARY))
        self.btn_new_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_new_sess.setToolTip("Reiniciar proyecto completo, vaciar tomas, máscaras y revelador")
        self.btn_new_sess.clicked.connect(self.on_new_session_clicked)
        btn_proj_row.addWidget(self.btn_new_sess)

        self.btn_open_sess = QPushButton("Cargar")
        self.btn_open_sess.setIcon(get_icon("folder", size=13, color=TEXT_SECONDARY))
        self.btn_open_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_open_sess.clicked.connect(self.open_project)

        self.btn_save_sess = QPushButton("Guardar")
        self.btn_save_sess.setIcon(get_icon("save", size=13, color=TEXT_SECONDARY))
        self.btn_save_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_sess.clicked.connect(self.save_project)

        self.btn_save_as_sess = QPushButton("Guardar Como...")
        self.btn_save_as_sess.setIcon(get_icon("copy", size=13, color=TEXT_SECONDARY))
        self.btn_save_as_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_as_sess.clicked.connect(self.save_project_as)

        btn_proj_row.addWidget(self.btn_open_sess)
        btn_proj_row.addWidget(self.btn_save_sess)
        btn_proj_row.addWidget(self.btn_save_as_sess)
        proj_layout.addLayout(btn_proj_row)
        left_layout.addWidget(self.grp_project)

        # SECCIÓN 2: Pestañas de Archivos (Lights / Darks / Flats / Suelo)
        self.grp_files = CollapsibleSection("2. Calibración y Tomas", icon_name="camera")
        files_layout = self.grp_files.content_layout
        files_layout.setContentsMargins(10, 8, 10, 10)
        files_layout.setSpacing(8)

        btn_box = QHBoxLayout()
        btn_box.setSpacing(6)
        self.btn_add_files = QPushButton("Añadir Tomas...")
        self.btn_add_files.setIcon(get_icon("plus", size=13, color=TEXT_SECONDARY))
        self.btn_add_files.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_add_files.clicked.connect(self.add_current_tab_files)
        self.btn_clear_files = QPushButton("Limpiar Pestaña")
        self.btn_clear_files.setIcon(get_icon("trash", size=13, color=TEXT_SECONDARY))
        self.btn_clear_files.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_files.clicked.connect(self.clear_current_tab_files)
        btn_box.addWidget(self.btn_add_files)
        btn_box.addWidget(self.btn_clear_files)
        files_layout.addLayout(btn_box)

        self.tabs_files = QTabWidget()
        self.tabs_files.setMinimumHeight(160)
        self.tabs_files.setDocumentMode(True)
        self.tabs_files.setUsesScrollButtons(False)
        self.tabs_files.tabBar().setExpanding(True)
        self.tabs_files.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 1px solid {BORDER_BASE};
                background-color: {BG_CANVAS};
                border-radius: 4px;
                top: -1px;
            }}
            QTabBar::tab {{
                background-color: {BG_PANEL};
                color: {TEXT_SECONDARY};
                padding: 6px 10px;
                border: 1px solid {BORDER_BASE};
                border-bottom: 2px solid transparent;
                font-weight: 600;
                font-size: 12px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }}
            QTabBar::tab:selected {{
                background-color: {BG_CARD};
                color: {TEXT_PRIMARY};
                border-color: {BORDER_BASE};
                border-bottom: 2px solid {ACCENT_COBALT};
            }}
            QTabBar::tab:hover:!selected {{
                background-color: {BG_INPUT};
                color: {TEXT_PRIMARY};
            }}
        """)
        
        self.table_widget_lights = SeriesFilesTableWidget(mode="lights", show_quality=True, allow_delete=True)
        self.table_widget_lights.setMinimumHeight(150)
        self.table_widget_lights.files_changed.connect(self._on_lights_files_changed)
        self.table_widget_lights.selection_changed.connect(self._on_lights_selection_changed)
        self.table_widget_lights.file_double_clicked.connect(self._on_light_file_double_clicked)
        self.table_widget_lights.reference_changed.connect(self._on_reference_changed)
        self.table_widget_lights.file_removed.connect(self._on_light_file_removed)
        self.table_widget_lights.files_dropped.connect(lambda paths: self.add_files_to_tab("Lights", paths))
        self.list_lights = self.table_widget_lights.table
        self.tabs_files.addTab(self.table_widget_lights, get_icon("star", size=14, color=TEXT_SECONDARY), "Lights")

        self.table_widget_darks = SeriesFilesTableWidget(mode="darks", allow_delete=True)
        self.table_widget_darks.setMinimumHeight(150)
        self.table_widget_darks.files_dropped.connect(lambda paths: self.add_files_to_tab("Darks", paths))
        self.table_widget_darks.file_removed.connect(lambda p: self.log_message(f"Eliminado Dark: {os.path.basename(p)}"))
        self.list_darks = self.table_widget_darks.table
        self.tabs_files.addTab(self.table_widget_darks, get_icon("moon", size=14, color=TEXT_SECONDARY), "Darks")

        self.table_widget_flats = SeriesFilesTableWidget(mode="flats", allow_delete=True)
        self.table_widget_flats.setMinimumHeight(150)
        self.table_widget_flats.files_dropped.connect(lambda paths: self.add_files_to_tab("Flats", paths))
        self.table_widget_flats.file_removed.connect(lambda p: self.log_message(f"Eliminado Flat: {os.path.basename(p)}"))
        self.list_flats = self.table_widget_flats.table
        self.tabs_files.addTab(self.table_widget_flats, get_icon("sun", size=14, color=TEXT_SECONDARY), "Flats")

        self.table_widget_bias = SeriesFilesTableWidget(mode="bias", allow_delete=True)
        self.table_widget_bias.setMinimumHeight(150)
        self.table_widget_bias.files_dropped.connect(lambda paths: self.add_files_to_tab("Bias", paths))
        self.table_widget_bias.file_removed.connect(lambda p: self.log_message(f"Eliminado Bias: {os.path.basename(p)}"))
        self.list_bias = self.table_widget_bias.table
        self.tabs_files.addTab(self.table_widget_bias, get_icon("zap", size=14, color=TEXT_SECONDARY), "Bias")

        self.table_widget_ground = SeriesFilesTableWidget(mode="ground", allow_delete=True)
        self.table_widget_ground.setMinimumHeight(150)
        self.table_widget_ground.file_double_clicked.connect(self._on_ground_file_double_clicked)
        self.table_widget_ground.files_dropped.connect(lambda paths: self.add_files_to_tab("Suelo", paths))
        self.table_widget_ground.file_removed.connect(lambda p: self.log_message(f"Eliminado Suelo: {os.path.basename(p)}"))
        self.list_ground = self.table_widget_ground.table
        self.tabs_files.addTab(self.table_widget_ground, get_icon("mountain", size=14, color=TEXT_SECONDARY), "Suelo")
        
        files_layout.addWidget(self.tabs_files)

        # Barra de Control de Calidad y Cribado (Frame Culling) para Lights
        self.culling_bar = QFrame()
        self.culling_bar.setObjectName("cullingBar")
        self.culling_bar.setStyleSheet(f"""
            QFrame#cullingBar {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_BASE};
                border-radius: 6px;
            }}
        """)
        culling_vbox = QVBoxLayout(self.culling_bar)
        culling_vbox.setContentsMargins(6, 6, 6, 6)
        culling_vbox.setSpacing(6)

        # Fila 1: Botones de Acción de Cribado
        row_cull_btns = QHBoxLayout()
        row_cull_btns.setContentsMargins(0, 0, 0, 0)
        row_cull_btns.setSpacing(6)

        self.btn_cull_analyze = QPushButton("Analizar Calidad")
        self.btn_cull_analyze.setIcon(get_icon("search", size=13, color=ACCENT_COBALT))
        self.btn_cull_analyze.setCursor(Qt.PointingHandCursor)
        self.btn_cull_analyze.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_cull_analyze.setToolTip("Analiza FWHM, redondez de estrellas (viento/deriva) y presencia de nubes en todo el lote")
        self.btn_cull_analyze.clicked.connect(self.start_culling_analysis)
        row_cull_btns.addWidget(self.btn_cull_analyze)

        self.btn_cull_discard = QPushButton("Auto-Descartar")
        self.btn_cull_discard.setIcon(get_icon("zap", size=13, color=TEXT_SECONDARY))
        self.btn_cull_discard.setCursor(Qt.PointingHandCursor)
        self.btn_cull_discard.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_cull_discard.setToolTip("Desmarca automáticamente las tomas clasificadas como defectuosas o con estrellas movidas")
        self.btn_cull_discard.clicked.connect(self.auto_discard_defective_frames)
        row_cull_btns.addWidget(self.btn_cull_discard)

        self.btn_cull_best_ref = QPushButton("Fijar Mejor Ref.")
        self.btn_cull_best_ref.setIcon(get_icon("target", size=13, color=TEXT_SECONDARY))
        self.btn_cull_best_ref.setCursor(Qt.PointingHandCursor)
        self.btn_cull_best_ref.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_cull_best_ref.setToolTip("Selecciona y fija automáticamente como base de alineación la toma con mejor FWHM y mayor calidad estelar")
        self.btn_cull_best_ref.clicked.connect(self.auto_select_best_reference)
        row_cull_btns.addWidget(self.btn_cull_best_ref)

        self.btn_blink = QPushButton("Visor Blink")
        self.btn_blink.setIcon(get_icon("eye", size=13, color=TEXT_SECONDARY))
        self.btn_blink.setCursor(Qt.PointingHandCursor)
        self.btn_blink.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_blink.setToolTip("Abre el visor interactivo Blink para revisar tomas en bucle, estirar al vuelo y descartar con teclado (X/P)")
        self.btn_blink.clicked.connect(self.open_blink_viewer)
        row_cull_btns.addWidget(self.btn_blink)

        culling_vbox.addLayout(row_cull_btns)

        # Fila 2: Criterio óptico y balance de tomas aptas
        row_cull_opts = QHBoxLayout()
        row_cull_opts.setContentsMargins(0, 0, 0, 0)
        row_cull_opts.setSpacing(6)

        lbl_cull_profile = QLabel("Perfil Óptico:")
        lbl_cull_profile.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 600;")
        lbl_cull_profile.setToolTip(
            "Criterio óptico para evaluar la redondez y calidad estelar:\n"
            "• Gran Angular: Ignora la coma/aberración natural de las esquinas y mide trepidación en el centro.\n"
            "• Equilibrado: Recomendado para focales medias (35mm-85mm).\n"
            "• Exigente: Para telescopios y monturas ecuatoriales (estricto en todo el campo)."
        )
        row_cull_opts.addWidget(lbl_cull_profile)

        self.combo_cull_profile = QComboBox()
        self.combo_cull_profile.addItem("Gran Angular (Tolerante)", "wide_angle")
        self.combo_cull_profile.addItem("Equilibrado (Estándar)", "balanced")
        self.combo_cull_profile.addItem("Exigente (Tracker/Telescopio)", "strict")
        self.combo_cull_profile.setToolTip(lbl_cull_profile.toolTip())
        row_cull_opts.addWidget(self.combo_cull_profile)
        row_cull_opts.addStretch(1)

        self.lbl_cull_summary = QLabel("")
        self.lbl_cull_summary.setStyleSheet(f"font-size: 12px; color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_cull_summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row_cull_opts.addWidget(self.lbl_cull_summary)

        culling_vbox.addLayout(row_cull_opts)

        files_layout.addWidget(self.culling_bar)
        self.tabs_files.currentChanged.connect(self._on_files_tab_changed)

        left_layout.addWidget(self.grp_files)

        # SECCIÓN 2b: Corrección Óptica de Lente (.lcp)
        self.grp_lens = CollapsibleSection("Corrección Óptica de Lente (.lcp)", is_expanded=False, icon_name="camera")
        self.lens_widget = LensProfileWidget(show_preview_button=True)
        self.lens_widget.preview_toggled.connect(self._on_lens_preview_toggled)
        self.grp_lens.content_layout.setContentsMargins(10, 8, 10, 10)
        self.grp_lens.content_layout.addWidget(self.lens_widget)
        left_layout.addWidget(self.grp_lens)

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
            "Usar Toma de Pestaña Suelo"
        ])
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
            "Sustracción de Domo (Sequator)",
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

        # Cierre del scroll_area
        scroll_area.setWidget(panel_content)
        left_panel_layout.addWidget(scroll_area, stretch=1)

        # SECCIÓN INFERIOR FIJA: Botones de Ejecución y Transferencia (progreso integrado en CanvasFooterBar)
        run_row = QHBoxLayout()
        run_row.setSpacing(8)

        self.btn_run = QPushButton("INICIAR APILADO")
        self.btn_run.setIcon(get_icon("play", size=16, color=ON_PRIMARY))
        self.btn_run.setFixedHeight(44)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_run.clicked.connect(self._on_btn_run_clicked)
        run_row.addWidget(self.btn_run, 1)

        self.btn_send_to_dev = QPushButton("Enviar al Revelador")
        self.btn_send_to_dev.setIcon(get_icon("sliders", size=14, color=ON_PRIMARY))
        self.btn_send_to_dev.setFixedHeight(44)
        self.btn_send_to_dev.setCursor(Qt.PointingHandCursor)
        self.btn_send_to_dev.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_send_to_dev.setToolTip("Transfiere la imagen apilada y su máscara directamente al Revelador / Editor.")
        self.btn_send_to_dev.setEnabled(False)
        self.btn_send_to_dev.clicked.connect(self._on_send_to_developer_clicked)
        run_row.addWidget(self.btn_send_to_dev, 1)

        left_panel_layout.addLayout(run_row)

        splitter.addWidget(left_panel)

        # Contenedor derecho: Barra superior + Lienzo interactivo + Barra de pie
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.toolbar = ViewerToolbar(self, show_left_toggle=True, show_zoom=True)
        self.toolbar.left_panel_toggled.connect(self.toggle_left_panel)
        self.toolbar.connect_canvas(self.canvas)
        bind_collapsible_left_panel(self.splitter, self.left_panel, self.toolbar)
        self._setup_stacker_mask_toolbar()
        right_layout.addWidget(self.toolbar)

        right_layout.addWidget(self.canvas, 1)
        self.canvas_footer = CanvasFooterBar(self)
        self.progress_bar = self.canvas_footer.progress_bar
        right_layout.addWidget(self.canvas_footer)

        self.canvas.zoom_toggled.connect(
            lambda is_z, *_: self.canvas_footer.set_zoom_text("Zoom: 100% (1:1)" if is_z else "Zoom: Ajustar (Fit)")
        )

        splitter.addWidget(right_container)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 10)
        splitter.setSizes([520, 1400])
        layout.addWidget(splitter)

        self.shortcut_f7 = QShortcut(QKeySequence(Qt.Key_F7), self)
        self.shortcut_f7.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_f7.activated.connect(lambda: self.toggle_left_panel())

        self.shortcut_bracket = QShortcut(QKeySequence(Qt.Key_BracketLeft), self)
        self.shortcut_bracket.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_bracket.activated.connect(lambda: self.toggle_left_panel())

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral izquierdo del apilador (Atajo: F7 o [)."""
        if not hasattr(self, 'left_panel'):
            return
        toggle_collapsible_left_panel(
            self, self.left_panel, getattr(self, 'splitter', None), getattr(self, 'toolbar', None), visible, 520
        )

    def _setup_stacker_mask_toolbar(self) -> None:
        """Inserta los controles de máscara en la barra superior tras los botones de zoom."""
        self.toolbar.add_separator_before_stretch()

        self.btn_tb_brush_sky = QPushButton("● Cielo")
        self.btn_tb_brush_sky.setCheckable(True)
        self.btn_tb_brush_sky.setChecked(True)
        self.btn_tb_brush_sky.setCursor(Qt.PointingHandCursor)
        self.btn_tb_brush_sky.setStyleSheet(f"""
            QPushButton {{ background-color: #1a2e22; color: {STATUS_SUCCESS}; border: 1px solid #2e7d32; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}
            QPushButton:checked {{ background-color: #2e7d32; color: {ON_PRIMARY}; border-color: {STATUS_SUCCESS}; }}
        """)
        self.btn_tb_brush_sky.setToolTip("Pinta semillas de CIELO (trazo verde)")
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_brush_sky)

        self.btn_tb_brush_gnd = QPushButton("● Suelo")
        self.btn_tb_brush_gnd.setCheckable(True)
        self.btn_tb_brush_gnd.setCursor(Qt.PointingHandCursor)
        self.btn_tb_brush_gnd.setStyleSheet(f"""
            QPushButton {{ background-color: #2e1a1a; color: #ef9a9a; border: 1px solid {ACCENT_RED}; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}
            QPushButton:checked {{ background-color: {ACCENT_RED}; color: {ON_PRIMARY}; border-color: {STATUS_ERROR}; }}
        """)
        self.btn_tb_brush_gnd.setToolTip("Pinta semillas de SUELO (trazo rojo)")
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_brush_gnd)

        self.tb_brush_group = QButtonGroup(self)
        self.tb_brush_group.setExclusive(True)
        self.tb_brush_group.addButton(self.btn_tb_brush_sky, 2)
        self.tb_brush_group.addButton(self.btn_tb_brush_gnd, 1)
        self.btn_tb_brush_sky.toggled.connect(lambda chk: self.rb_sky.setChecked(chk) if chk != self.rb_sky.isChecked() else None)
        self.btn_tb_brush_gnd.toggled.connect(lambda chk: self.rb_ground.setChecked(chk) if chk != self.rb_ground.isChecked() else None)
        self.rb_sky.toggled.connect(lambda chk: self.btn_tb_brush_sky.setChecked(chk) if chk != self.btn_tb_brush_sky.isChecked() else None)
        self.rb_ground.toggled.connect(lambda chk: self.btn_tb_brush_gnd.setChecked(chk) if chk != self.btn_tb_brush_gnd.isChecked() else None)

        self.toolbar.add_separator_before_stretch()

        lbl_r = QLabel("Pincel:")
        lbl_r.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.toolbar.insert_custom_widget_before_stretch(lbl_r)

        self.slider_tb_brush = QSlider(Qt.Horizontal)
        self.slider_tb_brush.setRange(5, 120)
        self.slider_tb_brush.setValue(self.slider_brush.value())
        self.slider_tb_brush.setFixedWidth(80)
        self.slider_tb_brush.setToolTip("Tamaño del pincel en píxeles (o rueda del ratón)")
        self.slider_tb_brush.valueChanged.connect(self.slider_brush.setValue)
        self.toolbar.insert_custom_widget_before_stretch(self.slider_tb_brush)

        self.lbl_tb_brush_val = QLabel(f"{self.slider_brush.value()} px")
        self.lbl_tb_brush_val.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: bold; min-width: 38px;")
        self.toolbar.insert_custom_widget_before_stretch(self.lbl_tb_brush_val)

        self.toolbar.add_separator_before_stretch()

        lbl_f = QLabel("Borde:")
        lbl_f.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.toolbar.insert_custom_widget_before_stretch(lbl_f)

        self.spin_tb_feather = QSpinBox()
        self.spin_tb_feather.setRange(1, 31)
        self.spin_tb_feather.setSingleStep(2)
        self.spin_tb_feather.setValue(self.spin_feather.value())
        self.spin_tb_feather.setSuffix(" px")
        self.spin_tb_feather.setFixedWidth(66)
        self.spin_tb_feather.setToolTip("Suavizado gaussiano en el borde del horizonte")
        self.spin_tb_feather.valueChanged.connect(self.spin_feather.setValue)
        self.spin_feather.valueChanged.connect(self.spin_tb_feather.setValue)
        self.toolbar.insert_custom_widget_before_stretch(self.spin_tb_feather)

        lbl_it = QLabel("Pasos:")
        lbl_it.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.toolbar.insert_custom_widget_before_stretch(lbl_it)

        self.spin_tb_iter = QSpinBox()
        self.spin_tb_iter.setRange(1, 8)
        self.spin_tb_iter.setValue(self.spin_iter.value())
        self.spin_tb_iter.setFixedWidth(46)
        self.spin_tb_iter.setToolTip("Iteraciones de segmentación GrabCut")
        self.spin_tb_iter.valueChanged.connect(self.spin_iter.setValue)
        self.spin_iter.valueChanged.connect(self.spin_tb_iter.setValue)
        self.toolbar.insert_custom_widget_before_stretch(self.spin_tb_iter)

        self.toolbar.add_separator_before_stretch()

        self.btn_tb_ai_mask = QPushButton("Máscara IA")
        self.btn_tb_ai_mask.setIcon(get_icon("sparkles", color=ACCENT_COBALT, hover_color=ON_PRIMARY, size=13))
        self.btn_tb_ai_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_ai_mask.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_tb_ai_mask.setToolTip("Detecta automáticamente el horizonte y suelo mediante IA con 1 solo clic")
        self.btn_tb_ai_mask.clicked.connect(self.start_auto_ai_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_ai_mask)

        self.btn_tb_generate_mask = QPushButton("Generar")
        self.btn_tb_generate_mask.setIcon(get_icon("check", color=ON_PRIMARY, size=13))
        self.btn_tb_generate_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_generate_mask.setToolTip("Refina la máscara usando GrabCut y los trazos dibujados")
        self.btn_tb_generate_mask.clicked.connect(self.refine_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_generate_mask)

        self.btn_tb_load_mask = QPushButton("Cargar...")
        self.btn_tb_load_mask.setIcon(get_icon("folder", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=13))
        self.btn_tb_load_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_load_mask.setToolTip("Carga una máscara desde archivo PNG")
        self.btn_tb_load_mask.clicked.connect(self.load_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_load_mask)

        self.btn_tb_mask_overlay = QPushButton("Ver")
        self.btn_tb_mask_overlay.setIcon(get_icon("eye", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_SUCCESS, size=13))
        self.btn_tb_mask_overlay.setCheckable(True)
        self.btn_tb_mask_overlay.setChecked(self.chk_show_mask.isChecked())
        self.btn_tb_mask_overlay.setCursor(Qt.PointingHandCursor)
        self.btn_tb_mask_overlay.setToolTip("Muestra u oculta la superposición de la máscara")
        self.btn_tb_mask_overlay.toggled.connect(self.chk_show_mask.setChecked)
        self.chk_show_mask.toggled.connect(self.btn_tb_mask_overlay.setChecked)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_mask_overlay)

        self.btn_tb_clear_scribbles = QPushButton("Trazos")
        self.btn_tb_clear_scribbles.setIcon(get_icon("trash", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=13))
        self.btn_tb_clear_scribbles.setCursor(Qt.PointingHandCursor)
        self.btn_tb_clear_scribbles.setToolTip("Borra los trazos dibujados sin eliminar la máscara calculada")
        self.btn_tb_clear_scribbles.clicked.connect(self.canvas.clear_scribbles)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_clear_scribbles)

        self.btn_tb_delete_mask = QPushButton("Quitar")
        self.btn_tb_delete_mask.setIcon(get_icon("x", color=STATUS_ERROR, size=13))
        self.btn_tb_delete_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_delete_mask.setToolTip("Elimina la máscara activa y los trazos")
        self.btn_tb_delete_mask.clicked.connect(self.clear_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_delete_mask)

    def _apply_styles(self) -> None:
        """Los estilos base provienen de gui.theme (Cosmic Dark Pro)."""
        pass

    def log_message(self, text: str):
        log_hub.log("Apilador", text)

    def _on_capture_mode_changed(self, idx: int):
        """Si es star tracker, inhabilita el modo de apilar suelo de ráfaga y anti-ghosting."""
        is_fixed = (idx == 0)
        self.combo_ground.setEnabled(is_fixed)
        if hasattr(self, 'row_ground_algo_widget'):
            self.row_ground_algo_widget.setEnabled(is_fixed)
        if hasattr(self, 'box_anti_ghosting'):
            self.box_anti_ghosting.setEnabled(is_fixed)
        if not is_fixed:
            self.log_message("[MODO] Star Tracker activado: apilado restringido al cielo en movimiento.")

    def _on_ground_treatment_changed(self, idx: int):
        """Muestra el selector de algoritmo de suelo únicamente cuando se apila ráfaga completa (Dual)."""
        is_dual = (idx == 0) and not self.rb_out_video.isChecked()
        if hasattr(self, 'row_ground_algo_widget'):
            self.row_ground_algo_widget.setVisible(is_dual)

    def _on_sub_w_slider_changed(self, val: int):
        if val % 2 == 0:
            val += 1
            self.slider_sub_w.setValue(val)
        snr = np.sqrt(val)
        ev = np.log2(snr)
        self.lbl_sub_w_val.setText(f"{val} tomas (+{snr:.1f}x SNR, +{ev:.1f} EV)")

    def _on_stack_type_toggled(self, checked: bool):
        is_video = self.rb_out_video.isChecked()
        self.box_substack_settings.setVisible(is_video)
        if hasattr(self, 'row_kappa_widget'):
            self.row_kappa_widget.setVisible(not is_video)
        if hasattr(self, 'chk_linear_fit'):
            self.chk_linear_fit.setVisible(not is_video)
        if hasattr(self, 'chk_weighted_stack'):
            self.chk_weighted_stack.setVisible(not is_video)
        if hasattr(self, 'row_ground_widget'):
            self.row_ground_widget.setVisible(not is_video)
        if hasattr(self, 'row_ground_algo_widget'):
            self.row_ground_algo_widget.setVisible(not is_video and self.combo_ground.currentIndex() == 0)
        if hasattr(self, 'row_mode_widget'):
            self.row_mode_widget.setVisible(not is_video)

        if is_video:
            self.btn_run.setText("GENERAR VÍDEO TIME-LAPSE (SUB-STACKING)")
            self.btn_run.setIcon(get_icon("video", size=16, color=ON_PRIMARY))
            self.log_message("[MODO] Activado Apilado de Ventana Deslizante (Vídeo Time-Lapse).")
        else:
            self.btn_run.setText("INICIAR APILADO")
            self.btn_run.setIcon(get_icon("play", size=16, color=ON_PRIMARY))
            self.log_message("[MODO] Activado Apilado Estático (1 Imagen Compuesta).")

    def _on_files_tab_changed(self, idx: int):
        """Muestra la barra de análisis de calidad únicamente en la pestaña de Lights."""
        if hasattr(self, 'culling_bar'):
            self.culling_bar.setVisible(idx == 0)

    # --- Reconstrucción y sincronización de listas ---
    def _refresh_list_view(self, tab_name: str):
        if tab_name == "Lights":
            if hasattr(self, 'table_widget_lights'):
                if self.table_widget_lights.files_list is not self._lights_list and self._lights_list:
                    self.table_widget_lights.files_list = self._lights_list
                self.table_widget_lights._refresh_all_rows()
                if self.culling_results:
                    self.table_widget_lights.set_quality_results(self.culling_results)
            self._update_culling_summary_label()
        elif tab_name == "Darks":
            if hasattr(self, 'table_widget_darks'):
                if self.table_widget_darks.files_list is not self._darks_list and self._darks_list:
                    self.table_widget_darks.files_list = self._darks_list
                self.table_widget_darks._refresh_all_rows()
        elif tab_name == "Flats":
            if hasattr(self, 'table_widget_flats'):
                if self.table_widget_flats.files_list is not self._flats_list and self._flats_list:
                    self.table_widget_flats.files_list = self._flats_list
                self.table_widget_flats._refresh_all_rows()
        elif tab_name == "Bias":
            if hasattr(self, 'table_widget_bias'):
                if self.table_widget_bias.files_list is not self._bias_list and self._bias_list:
                    self.table_widget_bias.files_list = self._bias_list
                self.table_widget_bias._refresh_all_rows()
        else:
            if hasattr(self, 'table_widget_ground'):
                if self.table_widget_ground.files_list is not self._ground_list and self._ground_list:
                    self.table_widget_ground.files_list = self._ground_list
                self.table_widget_ground._refresh_all_rows()

    def delete_single_file(self, tab_name: str, filepath: str):
        if tab_name == "Lights":
            self.table_widget_lights.remove_file(filepath)
        elif tab_name == "Darks":
            self.table_widget_darks.remove_file(filepath)
        elif tab_name == "Flats":
            self.table_widget_flats.remove_file(filepath)
        elif tab_name == "Bias":
            self.table_widget_bias.remove_file(filepath)
        else:
            self.table_widget_ground.remove_file(filepath)

    def add_current_tab_files(self):
        idx = self.tabs_files.currentIndex()
        tab_names = ["Lights", "Darks", "Flats", "Bias", "Suelo"]
        tab_name = tab_names[idx]

        paths, _ = QFileDialog.getOpenFileNames(
            self, f"Seleccionar {tab_name}", "",
            "Astro Images (*.nef *.cr2 *.cr3 *.arw *.dng *.tif *.tiff *.fits *.jpg *.png)"
        )
        if not paths: 
            return

        self.add_files_to_tab(tab_name, paths)

    def _on_canvas_files_dropped(self, paths: list) -> None:
        """Añade los archivos arrastrados sobre el lienzo directamente a la pestaña de calibración activa."""
        if not paths:
            return
        devloom_files = [p for p in paths if p.lower().endswith((".devloom", ".loom"))]
        if devloom_files:
            win = self.window()
            if win is not None and hasattr(win, "open_developer_project"):
                win.open_developer_project(devloom_files[0])
                return
        idx = self.tabs_files.currentIndex() if hasattr(self, 'tabs_files') else 0
        tab_names = ["Lights", "Darks", "Flats", "Bias", "Suelo"]
        target_name = tab_names[idx] if 0 <= idx < len(tab_names) else "Lights"
        self.add_files_to_tab(target_name, paths)

    def add_files_to_tab(self, tab_name: str, paths: list):
        """Añade tomas a la pestaña indicada, deduplicando y actualizando vista previa si procede."""
        if not paths:
            return

        # Verificación concurrente multihilo de cabeceras en Rust (Fase 17)
        import time
        t0 = time.perf_counter()
        meta_batch = scan_raw_batch_metadata(paths)
        elapsed = time.perf_counter() - t0
        if meta_batch:
            first_meta = next(iter(meta_batch.values()), {})
            if first_meta.get("is_valid"):
                cam = f"{first_meta.get('make', '')} {first_meta.get('model', '')}".strip()
                res_str = f"{first_meta.get('raw_width', 0)}x{first_meta.get('raw_height', 0)}"
                cam_info = f" [{cam}, {res_str}]" if cam or res_str != "0x0" else ""
                self.log_message(f"✓ [INGESTA] {len(paths)} tomas verificadas en {elapsed:.3f}s{cam_info}")

        if tab_name == "Lights":
            first_add = (len(self.lights_list) == 0) or (not getattr(self, "current_ref_path", None))
            new_paths = [p for p in paths if p not in self.lights_list]
            if new_paths:
                self.table_widget_lights.add_files(new_paths, meta_batch=meta_batch)
            if first_add and self.lights_list:
                self.current_ref_path = self.lights_list[0]
                self.table_widget_lights.set_reference_index(0)
                self.load_frame_to_canvas(self.lights_list[0])
                if hasattr(self, "lens_widget"):
                    self.lens_widget.detect_from_image(self.lights_list[0])
            self.tabs_files.setCurrentIndex(0)
            self._update_culling_summary_label()
            added_cnt = len(new_paths) if new_paths else len(paths)
            self.log_message(f"Añadidos {added_cnt} Lights (Total: {len(self.lights_list)})")

        elif tab_name == "Darks":
            new_paths = [p for p in paths if p not in self.darks_list]
            self.table_widget_darks.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(1)
            self.log_message(f"Añadidos {len(new_paths)} Darks (Total: {len(self.darks_list)})")

        elif tab_name == "Flats":
            new_paths = [p for p in paths if p not in self.flats_list]
            self.table_widget_flats.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(2)
            if hasattr(self, "lens_widget"):
                self.lens_widget.set_has_master_flat(bool(self.flats_list))
            self.log_message(f"Añadidos {len(new_paths)} Flats (Total: {len(self.flats_list)})")

        elif tab_name == "Bias":
            new_paths = [p for p in paths if p not in self.bias_list]
            self.table_widget_bias.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(3)
            self.log_message(f"Añadidos {len(new_paths)} Bias (Total: {len(self.bias_list)})")

        else:
            new_paths = [p for p in paths if p not in self.ground_list]
            self.table_widget_ground.add_files(new_paths, meta_batch=meta_batch)
            self.tabs_files.setCurrentIndex(4)
            self.combo_ground.setCurrentIndex(2)
            self.log_message(f"Añadida(s) {len(new_paths)} toma(s) de Suelo. Modo suelo actualizado a 'Usar Toma de Pestaña Suelo'.")

    def clear_current_tab_files(self):
        idx = self.tabs_files.currentIndex()
        if idx == 0:
            self.table_widget_lights.clear_files()
            self.culling_results.clear()
            if hasattr(self, 'lbl_cull_summary'):
                self.lbl_cull_summary.setText("")
            self.current_ref_path = None
            self.clear_mask()
            self.canvas.clear_image()
            self._last_stack_geometry_corrected = False
            self._last_stack_lens_profile_name = ""
            self._pending_ai_lens_sig = None
            if hasattr(self, "lens_widget"):
                self.lens_widget.reset()
            self.log_message("Lista de Lights vaciada y máscara reiniciada.")
        elif idx == 1:
            self.table_widget_darks.clear_files()
            self.log_message("Lista de Darks vaciada.")
        elif idx == 2:
            self.table_widget_flats.clear_files()
            if hasattr(self, "lens_widget"):
                self.lens_widget.set_has_master_flat(False)
            self.log_message("Lista de Flats vaciada.")
        elif idx == 3:
            self.table_widget_bias.clear_files()
            self.log_message("Lista de Bias vaciada.")
        else:
            self.table_widget_ground.clear_files()
            self.log_message("Lista de Suelo vaciada.")

    def on_file_include_toggled(self, tab_name: str, filepath: str, is_included: bool):
        """Gestiona la inclusión/exclusión de tomas para el apilado (retrocompatibilidad)."""
        if tab_name == "Lights":
            if is_included:
                self.excluded_lights.discard(filepath)
            else:
                self.excluded_lights.add(filepath)
            self.table_widget_lights.set_excluded_files(self.excluded_lights)
            self._update_culling_summary_label()

    def _on_lights_files_changed(self, files: list):
        self._update_culling_summary_label()

    def _on_lights_selection_changed(self, excluded: set):
        self._update_culling_summary_label()

    def _on_reference_changed(self, idx: int):
        if 0 <= idx < len(self.lights_list):
            new_ref = self.lights_list[idx]
            if new_ref != self.current_ref_path:
                self.current_ref_path = new_ref
                self.load_frame_to_canvas(new_ref)
                self.log_message(f"[REFERENCIA] Base de alineación fijada: {os.path.basename(new_ref)}")

    def _on_light_file_removed(self, filepath: str):
        self.culling_results.pop(filepath, None)
        self.log_message(f"Eliminada toma de Lights: {os.path.basename(filepath)}")
        if filepath == self.current_ref_path:
            if self.lights_list:
                new_ref = self.lights_list[0]
                self.current_ref_path = new_ref
                self.table_widget_lights.set_reference_index(0)
                self.load_frame_to_canvas(new_ref)
            else:
                self.current_ref_path = None
                self.clear_mask()
                self.canvas.clear_image()
        elif not self.lights_list:
            self.current_ref_path = None
            self.clear_mask()
            self.canvas.clear_image()
            self._last_stack_geometry_corrected = False
            self._last_stack_lens_profile_name = ""
            self._pending_ai_lens_sig = None
            if hasattr(self, "lens_widget"):
                self.lens_widget.reset()
        self._update_culling_summary_label()

    def _on_light_file_double_clicked(self, row: int, filepath: str):
        self.load_frame_to_canvas(filepath)
        self.open_blink_viewer()

    def _on_ground_file_double_clicked(self, row: int, filepath: str):
        self.load_frame_to_canvas(filepath)
        self.log_message(f"[SUELO] Vista previa de suelo: {os.path.basename(filepath)}")

    def _update_culling_summary_label(self):
        """Actualiza la etiqueta de balance de calidad en la barra de cribado."""
        if not hasattr(self, 'lbl_cull_summary'):
            return
        total = len(self.lights_list)
        if total == 0:
            self.lbl_cull_summary.setText("")
            return
        active = total - len(self.excluded_lights)
        pct = (active / total) * 100.0 if total > 0 else 0
        self.lbl_cull_summary.setText(f"Aptas: {active}/{total} ({pct:.0f}%)")

    def start_culling_analysis(self):
        """Lanza el análisis paralelo de calidad estelar sobre las tomas de Lights."""
        if not self.lights_list:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Añade primero tomas de Lights para analizar.")
            return

        self.btn_cull_analyze.setEnabled(False)
        self.btn_cull_discard.setEnabled(False)
        self.btn_cull_best_ref.setEnabled(False)
        self.lbl_cull_summary.setText("Analizando calidad...")
        self.log_message(f"=== INICIANDO ANÁLISIS DE CALIDAD ESTELAR ({len(self.lights_list)} tomas) ===")

        profile = self.combo_cull_profile.currentData() or "wide_angle"
        self.culling_worker = QualityCullingWorker(
            file_paths=list(self.lights_list),
            sky_mask=self.computed_mask,
            profile_mode=profile,
            parent=self
        )
        self.culling_worker.progress_changed.connect(self._on_culling_progress)
        self.culling_worker.all_finished.connect(self._on_culling_finished)
        self.culling_worker.error_occurred.connect(self._on_culling_error)
        self.culling_worker.start()

    def _on_culling_progress(self, current: int, total: int, filename: str):
        pct = int((current / max(1, total)) * 100)
        self.lbl_cull_summary.setText(f"Analizando: {current}/{total} ({pct}%)")

    def _on_culling_finished(self, results: list):
        self.btn_cull_analyze.setEnabled(True)
        self.btn_cull_discard.setEnabled(True)

        self.btn_cull_best_ref.setEnabled(True)
        defective_count = 0
        for r in results:
            self.culling_results[r.filepath] = r
            if not r.is_recommended:
                defective_count += 1

        self.table_widget_lights.set_quality_results(self.culling_results)
        self._update_culling_summary_label()
        total = len(results)
        aptas = total - defective_count
        self.log_message(f"✓ [CRIBADO] Análisis completado: {aptas}/{total} tomas excelentes/aceptables, {defective_count} con anomalías.")

        from core.frame_culling import diagnose_session_optics
        session_optics = diagnose_session_optics(results)
        if session_optics.get("has_systematic_defect"):
            self.log_message(f"ℹ [DIAGNÓSTICO ÓPTICO] {session_optics['summary']}")

        if defective_count > 0:
            self.log_message(f"-> Pulsa 'Auto-Descartar' para excluir automáticamente las {defective_count} tomas defectuosas.")

        self.auto_select_best_reference(silent=True)

    def _on_culling_error(self, err_msg: str):
        self.btn_cull_analyze.setEnabled(True)
        self.btn_cull_discard.setEnabled(True)
        self.btn_cull_best_ref.setEnabled(True)
        self.lbl_cull_summary.setText("Error en análisis")
        self.log_message(f"[ERROR CRIBADO] {err_msg}")

    def auto_discard_defective_frames(self):
        """Desmarca automáticamente las tomas clasificadas como defectuosas."""
        if not self.culling_results:
            self.start_culling_analysis()
            return

        discarded_now = 0
        for path, res in self.culling_results.items():
            if not res.is_recommended:
                self.excluded_lights.add(path)
                discarded_now += 1

        self.table_widget_lights.set_excluded_files(self.excluded_lights)
        self._update_culling_summary_label()
        self.log_message(f"[CRIBADO] Auto-descartadas {discarded_now} tomas defectuosas (viento/nubes/foco).")

    def auto_select_best_reference(self, *args, silent: bool = False):
        """Selecciona y fija automáticamente la toma con mejor calidad estelar y menor FWHM como referencia."""
        if not self.culling_results:
            self.start_culling_analysis()
            return

        is_silent = silent or (len(args) > 0 and isinstance(args[0], bool) and args[0] is True)
        from core.frame_culling import pick_best_reference_frame
        best = pick_best_reference_frame(list(self.culling_results.values()), excluded_paths=self.excluded_lights)
        if best is None and self.culling_results:
            best = pick_best_reference_frame(list(self.culling_results.values()), excluded_paths=None)

        if not best or not best.filepath:
            if not is_silent:
                self.log_message("[REFERENCIA] No se pudo determinar una toma óptima.")
            return

        best_path = best.filepath
        if best_path in self.lights_list:
            self.current_ref_path = best_path
            self.table_widget_lights.set_reference_file(best_path)
            self.load_frame_to_canvas(best_path)
            fwhm_str = f"{best.fwhm:.2f} px" if (best.fwhm and best.fwhm > 0) else "N/D"
            score_str = f"{best.score:.1f}" if (best.score is not None and not np.isnan(best.score)) else "N/D"
            self.log_message(
                f"✓ [REFERENCIA ÓPTIMA] Base fijada: {os.path.basename(best_path)} "
                f"(Score: {score_str}, FWHM: {fwhm_str}, Estrellas: {best.star_count})"
            )

    def on_light_double_clicked(self, *args):
        selected_path = None
        if args and hasattr(args[0], 'row'):
            row = self.table_widget_lights.table.row(args[0])
            if 0 <= row < len(self.lights_list):
                selected_path = self.lights_list[row]
        if not selected_path:
            selected_path = self.table_widget_lights.selected_file() or (self.lights_list[0] if self.lights_list else None)
        if selected_path:
            self.load_frame_to_canvas(selected_path)
            self.open_blink_viewer()

    def open_blink_viewer(self):
        """Abre el visor interactivo Blink para revisar tomas a alta velocidad y cribar con teclado."""
        lights = self.lights_list
        if not lights:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay tomas cargadas para inspeccionar en Visor Blink.")
            return

        from gui.dialog_blink import BlinkDialog
        curr_idx = 0
        sel_row = self.table_widget_lights.selected_row()
        if 0 <= sel_row < len(lights):
            curr_idx = sel_row
        elif self.current_ref_path and self.current_ref_path in lights:
            curr_idx = lights.index(self.current_ref_path)

        meta_cache = getattr(self.table_widget_lights, "_metadata_cache", None)
        dlg = BlinkDialog(
            file_list=lights,
            excluded_files=self.excluded_lights,
            culling_results=self.culling_results,
            current_index=curr_idx,
            metadata_cache=meta_cache,
            parent=self
        )
        dlg.exclusion_changed.connect(self._on_blink_exclusion_changed)
        dlg.selection_applied.connect(self._on_blink_selection_applied)
        dlg.order_changed.connect(self._on_blink_order_changed)
        dlg.exec()
        if dlg.file_list != self.table_widget_lights.files_list:
            self._on_blink_order_changed(dlg.file_list)
        elif hasattr(self.table_widget_lights, "_refresh_all_rows"):
            self.table_widget_lights._refresh_all_rows()

    def _on_blink_order_changed(self, new_order: list):
        self.table_widget_lights.files_list = list(new_order)
        self.table_widget_lights._user_sorted = True
        self.table_widget_lights._refresh_all_rows()
        self.table_widget_lights.files_changed.emit(self.table_widget_lights.files_list)

    def _on_blink_exclusion_changed(self, filepath: str, is_included: bool):
        if is_included:
            self.excluded_lights.discard(filepath)
        else:
            self.excluded_lights.add(filepath)
        self.table_widget_lights.set_excluded_files(self.excluded_lights)
        self._update_culling_summary_label()

    def _on_blink_selection_applied(self, excluded_set: set):
        self.excluded_lights = set(excluded_set)
        self.table_widget_lights.set_excluded_files(self.excluded_lights)
        self._update_culling_summary_label()

    def _sync_row_inclusion_checkbox(self, filepath: str, is_included: bool):
        self.table_widget_lights.set_excluded_files(self.excluded_lights)

    def load_frame_to_canvas(self, path: str):
        self.current_ref_path = path
        self.log_message(f"Cargando toma de referencia: {os.path.basename(path)}...")
        self.setCursor(Qt.WaitCursor)
        QCoreApplication.processEvents()
        try:
            img = load_image_as_float32(path)
            self._ref_canvas_raw = img
            self.canvas.load_image(img)
            if hasattr(self, 'canvas_footer') and img is not None:
                h_img, w_img = img.shape[:2]
                self.canvas_footer.set_image_info(w_img, h_img, "32-bit Float", "RGB")
            self.log_message(f"Vista previa activa: {os.path.basename(path)}")
        except Exception as e:
            self.log_message(f"[ERROR] Al cargar {os.path.basename(path)}: {e}")
            QMessageBox.critical(self, "Error al cargar imagen", f"No se pudo cargar {path}:\n{e}")
        finally:
            self.unsetCursor()

    def _on_lens_preview_toggled(self, enabled: bool):
        raw_ref = getattr(self, "_ref_canvas_raw", None)
        if raw_ref is None:
            return
        if not enabled:
            self.canvas.load_image(raw_ref)
            return
        cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        if not cfg:
            return
        from core.lens_profiles import apply_lens_correction_to_frame
        self.setCursor(Qt.WaitCursor)
        try:
            preview = apply_lens_correction_to_frame(raw_ref, cfg)
            if (preview < 0.0).any():
                preview = np.where(preview < 0.0, 0.0, preview)
            self.canvas.load_image(preview)
        finally:
            self.unsetCursor()

    # --- Métodos de Máscara ---
    def update_brush_mode(self):
        self.canvas.brush_mode = 2 if self.rb_sky.isChecked() else 1

    def update_brush_slider(self, val):
        self.canvas.set_brush_radius(val)
        self.lbl_brush.setText(f"{val * 2} px")
        if hasattr(self, 'lbl_tb_brush_val'):
            self.lbl_tb_brush_val.setText(f"{val} px")
        if hasattr(self, 'slider_tb_brush') and self.slider_tb_brush.value() != val:
            self.slider_tb_brush.blockSignals(True)
            self.slider_tb_brush.setValue(val)
            self.slider_tb_brush.blockSignals(False)

    def on_canvas_brush_changed(self, radius):
        self.slider_brush.blockSignals(True)
        self.slider_brush.setValue(radius)
        self.slider_brush.blockSignals(False)
        self.lbl_brush.setText(f"{radius * 2} px")
        if hasattr(self, 'slider_tb_brush'):
            self.slider_tb_brush.blockSignals(True)
            self.slider_tb_brush.setValue(radius)
            self.slider_tb_brush.blockSignals(False)
            self.lbl_tb_brush_val.setText(f"{radius} px")

    def start_auto_ai_mask(self):
        """Lanza la detección automática de cielo/suelo mediante IA Ligera o fallback."""
        if self.canvas.orig_rgb is None:
            if self.lights_list:
                ref_path = self.current_ref_path or self.lights_list[0]
                self.load_frame_to_canvas(ref_path)
            else:
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice("Añade primero tomas de Lights para detectar el suelo.")
                return

        if self.canvas.orig_rgb is None:
            QMessageBox.warning(self, "Aviso", "No se pudo cargar la imagen de referencia para el análisis.")
            return

        from core.ai_horizon import is_ai_model_available
        if not is_ai_model_available():
            msg = QMessageBox(self)
            msg.setWindowTitle("Modelo de IA no encontrado")
            msg.setText(
                "El modelo de IA para detección semántica precisa de suelo (skyseg.onnx, ~167 MB) no se encuentra en la carpeta 'models/'.\n\n"
                "¿Deseas descargarlo ahora automáticamente o prefieres usar el método algorítmico rápido?"
            )
            btn_download = msg.addButton("Descargar IA (~167 MB)", QMessageBox.AcceptRole)
            btn_algo = msg.addButton("Usar Algorítmico", QMessageBox.ActionRole)
            btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_download)
            msg.exec()

            clicked = msg.clickedButton()
            if clicked == btn_download:
                self._start_model_download_stacker()
                return
            elif clicked == btn_algo:
                self._run_horizon_worker(force_algorithmic=True)
                return
            else:
                return

        self._run_horizon_worker(force_algorithmic=False)

    def _start_model_download_stacker(self):
        """Descarga asistida del modelo ONNX con diálogo de progreso."""
        progress = QProgressDialog("Conectando con el servidor de modelos...", "Cancelar", 0, 100, self)
        progress.setWindowTitle("Descarga de Modelo IA (AstroLoom)")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        self.download_worker = ModelDownloadWorker(parent=self)

        def on_prog(pct, d_mb, t_mb):
            progress.setValue(pct)
            progress.setLabelText(f"Descargando modelo de IA (skyseg.onnx)...\n{d_mb:.1f} MB de {t_mb:.1f} MB ({pct}%)")

        def on_finished(path):
            progress.close()
            self.log_message(f"✓ [IA HORIZONTE] Modelo descargado e instalado en: {os.path.basename(path)}")
            self._run_horizon_worker(force_algorithmic=False)

        def on_error(err):
            progress.close()
            self.log_message(f"[ERROR DESCARGA] {err}")
            QMessageBox.warning(self, "Error en Descarga", f"No se pudo descargar el modelo:\n{err}\n\nSe usará el método algorítmico.")
            self._run_horizon_worker(force_algorithmic=True)

        def on_cancel():
            self.download_worker.cancel()
            self.log_message("[IA HORIZONTE] Descarga cancelada por el usuario.")

        self.download_worker.progress_changed.connect(on_prog)
        self.download_worker.finished_success.connect(on_finished)
        self.download_worker.error_occurred.connect(on_error)
        progress.canceled.connect(on_cancel)

        self.download_worker.start()

    def _run_horizon_worker(self, force_algorithmic: bool = False):
        self.btn_auto_ai_mask.setEnabled(False)
        if hasattr(self, 'btn_tb_ai_mask'):
            self.btn_tb_ai_mask.setEnabled(False)
        self.btn_auto_ai_mask.setText("Detectando suelo...")
        self.btn_auto_ai_mask.setIcon(get_icon("refresh", size=15, color=ACCENT_COBALT))
        self.log_message("[IA HORIZONTE] Ejecutando segmentación de cielo y suelo...")
        self.setCursor(Qt.WaitCursor)

        feather = self.spin_feather.value()
        img_for_ai = getattr(self, "_ref_canvas_raw", None)
        if img_for_ai is None:
            img_for_ai = self.canvas.orig_rgb

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        if lens_cfg is not None and img_for_ai is not None:
            from core.lens_profiles import apply_lens_correction_to_frame, lens_config_signature

            self.log_message("[Óptica] Rectificando referencia antes de detectar horizonte por IA...")
            rectified = apply_lens_correction_to_frame(img_for_ai, lens_cfg)
            if (rectified < 0.0).any():
                rectified = np.where(rectified < 0.0, 0.0, rectified)
            img_for_ai = rectified
            self.canvas.load_image(img_for_ai)
            self._pending_ai_lens_sig = lens_config_signature(lens_cfg)
        else:
            self._pending_ai_lens_sig = None

        self.ai_worker = AIHorizonWorker(
            image_rgb=img_for_ai,
            feather_radius=feather,
            parent=self
        )
        self.ai_worker.finished_success.connect(self._on_ai_mask_finished)
        self.ai_worker.error_occurred.connect(self._on_ai_mask_error)
        self.ai_worker.start()

    def _on_ai_mask_finished(self, mask: np.ndarray, method_name: str):
        self.btn_auto_ai_mask.setEnabled(True)
        if hasattr(self, 'btn_tb_ai_mask'):
            self.btn_tb_ai_mask.setEnabled(True)
        self.btn_auto_ai_mask.setText("Auto-Detectar Suelo (IA 1-Click)")
        self.btn_auto_ai_mask.setIcon(get_icon("sparkles", size=15, color=ACCENT_COBALT))
        self.unsetCursor()

        self.computed_mask = mask
        self._mask_lens_signature = getattr(self, "_pending_ai_lens_sig", None)
        self.canvas.set_refined_mask(self.computed_mask)
        self.log_message(f"✓ [IA HORIZONTE] Suelo y cielo detectados con éxito usando {method_name}.")

    def _on_ai_mask_error(self, err_msg: str):
        self.btn_auto_ai_mask.setEnabled(True)
        if hasattr(self, 'btn_tb_ai_mask'):
            self.btn_tb_ai_mask.setEnabled(True)
        self.btn_auto_ai_mask.setText("Auto-Detectar Suelo (IA 1-Click)")
        self.btn_auto_ai_mask.setIcon(get_icon("sparkles", size=15, color=ACCENT_COBALT))
        self.unsetCursor()
        self.log_message(f"[ERROR IA HORIZONTE] {err_msg}")
        QMessageBox.warning(self, "Error en Detección IA", f"No se pudo completar la segmentación automática:\n{err_msg}")

    def refine_mask(self):
        if self.canvas.orig_rgb is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Abre primero una toma base.")
            return
        
        scribbles = self.canvas.get_scribbles_matrix()
        has_any_stroke = scribbles is not None and (np.any(scribbles == 1) or np.any(scribbles == 2))
        if not has_any_stroke:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Pinta primero al menos un trazo en el visor (Verde = Cielo, Rojo = Suelo).")
            return

        if self.computed_mask is None and not (np.any(scribbles == 1) and np.any(scribbles == 2)):
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Pinta al menos un trazo verde (cielo) y uno rojo (suelo).")
            return

        self.log_message("[MÁSCARA] Iniciando refinamiento con GrabCut asistido...")
        self.setCursor(Qt.WaitCursor)
        QCoreApplication.processEvents()

        feather = self.spin_feather.value()
        iters = self.spin_iter.value()
        t_start = time.perf_counter()

        try:
            self.computed_mask = refine_mask_guided(
                self.canvas.orig_rgb, 
                scribbles,
                feather_radius=feather,
                iterations=iters,
                base_mask=self.computed_mask
            )
            self.canvas.set_refined_mask(self.computed_mask)
            elapsed = time.perf_counter() - t_start
            self.log_message(f"✓ [MÁSCARA FINALIZADA] Refinamiento completado con éxito en {elapsed:.2f} s (Borde: {feather}px, Pasos: {iters}).")
        except Exception as e:
            self.log_message(f"[ERROR MÁSCARA] Falló el refinado: {e}")
            QMessageBox.critical(self, "Error", f"Fallo al refinar la máscara:\n{e}")
        finally:
            self.unsetCursor()

    def apply_direct_brush(self):
        """Aplica los trazos dibujados directamente sobre la máscara actual (aditivo/sustractivo)."""
        if self.canvas.orig_rgb is None or self.computed_mask is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Genera o carga primero una máscara (ej. con IA 1-Click).")
            return
        scribbles = self.canvas.get_scribbles_matrix()
        if scribbles is None or not (np.any(scribbles == 1) or np.any(scribbles == 2)):
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Pinta primero trazos en el visor (Verde = Cielo, Rojo = Suelo).")
            return
        feather = self.spin_feather.value()
        self.computed_mask = apply_direct_brush_to_mask(self.computed_mask, scribbles, feather_radius=max(1, feather // 2))
        self.canvas.set_refined_mask(self.computed_mask)
        # Limpiar trazos tras aplicar para dejar el visor limpio
        if hasattr(self.canvas, 'scribble_pixmap') and self.canvas.scribble_pixmap:
            self.canvas.scribble_pixmap.fill(Qt.transparent)
            self.canvas.update()
        self.log_message("✓ Trazos de pincel integrados directamente en la máscara.")

    def expand_ground(self, pixels: int = 2):
        """Expande o contrae la silueta del suelo para asegurar cobertura en follaje fino."""
        if self.computed_mask is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Genera o carga primero una máscara de horizonte.")
            return
        k_size = 2 * abs(pixels) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        if pixels > 0:
            # Expandir suelo = erosionar cielo (1.0 = cielo, 0.0 = suelo)
            self.computed_mask = cv2.erode(self.computed_mask, kernel)
            self.log_message(f"✓ Silueta de suelo expandida +{pixels}px sobre las ramas.")
        else:
            # Contraer suelo = dilatar cielo
            self.computed_mask = cv2.dilate(self.computed_mask, kernel)
            self.log_message(f"✓ Silueta de suelo contraída {abs(pixels)}px.")
        self.canvas.set_refined_mask(self.computed_mask)

    def clear_mask(self):
        """Elimina todos los trazos y la máscara calculada para empezar de cero."""
        self.computed_mask = None
        self._mask_lens_signature = None
        if hasattr(self.canvas, 'clear_all_masking'):
            self.canvas.clear_all_masking()
        if hasattr(self.canvas, 'set_refined_mask'):
            self.canvas.set_refined_mask(None)
        elif self.canvas.scribble_pixmap:
            self.canvas.scribble_pixmap.fill(Qt.transparent)
        self.canvas.update()
        self.log_message("Máscara y trazos eliminados por completo.")

    def save_mask(self):
        if self.computed_mask is None:
            return
        cfg = load_config()
        default_dir = cfg.get("masks_dir", os.getcwd())
        default_path = os.path.join(default_dir, "mascara_cielo.png")
        
        p, _ = QFileDialog.getSaveFileName(self, "Exportar Máscara PNG", default_path, "PNG (*.png)")
        if p:
            cv2.imwrite(p, (self.computed_mask * 65535.0).astype(np.uint16))
            self.log_message(f"Máscara exportada en: {os.path.basename(p)}")

    def load_mask(self):
        if self.canvas.orig_rgb is None:
            return
        cfg = load_config()
        default_dir = cfg.get("masks_dir", os.getcwd())
        
        p, _ = QFileDialog.getOpenFileName(self, "Cargar Máscara PNG", default_dir, "Imágenes (*.png *.tif *.tiff)")
        if not p:
            return
        raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if raw.ndim == 3:
            raw = raw[..., 0]
        h, w = self.canvas.orig_rgb.shape[:2]
        if raw.shape != (h, w):
            raw = cv2.resize(raw, (w, h))
        max_v = 65535.0 if raw.dtype == np.uint16 else 255.0
        self.computed_mask = np.clip(raw.astype(np.float32) / max_v, 0.0, 1.0)
        self.canvas.set_refined_mask(self.computed_mask)
        self.log_message(f"Máscara cargada desde: {os.path.basename(p)}")

    # --- Sesiones ---
    def save_project(self):
        if self.project_mgr.project_path:
            self._do_save(self.project_mgr.project_path)
        else:
            self.save_project_as()

    def save_project_as(self):
        cfg = load_config()
        default_dir = cfg.get("sessions_dir", os.getcwd())
        default_file = os.path.join(default_dir, "mi_sesion.stackloom")

        p, _ = QFileDialog.getSaveFileName(
            self, "Guardar Sesión de Apilado", default_file,
            "Astro Session (*.stackloom *.mwstack *.json)"
        )
        if not p:
            return
        self._do_save(p)

    def open_project(self):
        cfg = load_config()
        default_dir = cfg.get("sessions_dir", os.getcwd())

        p, _ = QFileDialog.getOpenFileName(
            self, "Cargar Sesión de Apilado", default_dir,
            "Astro Session (*.stackloom *.mwstack *.json)"
        )
        if not p:
            return

        try:
            data, loaded_mask = self.project_mgr.load(p)

            self.clear_mask()
            self.canvas.clear_image()
            self._last_stack_geometry_corrected = False
            self._last_stack_lens_profile_name = ""
            self._pending_ai_lens_sig = None
            if hasattr(self, "lens_widget"):
                self.lens_widget.reset()

            valid_lights = [fpath for fpath in data.get("light_frames", []) if os.path.exists(fpath)]
            valid_darks = [fpath for fpath in data.get("dark_frames", []) if os.path.exists(fpath)]
            valid_flats = [fpath for fpath in data.get("flat_frames", []) if os.path.exists(fpath)]
            valid_bias = [fpath for fpath in data.get("bias_frames", []) if os.path.exists(fpath)]
            valid_ground = [fpath for fpath in data.get("ground_frames", []) if os.path.exists(fpath)]

            cached_meta = data.get("metadata_cache", {})
            if cached_meta:
                self.table_widget_lights.set_metadata_cache(cached_meta)
                self.table_widget_darks.set_metadata_cache(cached_meta)
                self.table_widget_flats.set_metadata_cache(cached_meta)
                self.table_widget_bias.set_metadata_cache(cached_meta)
                self.table_widget_ground.set_metadata_cache(cached_meta)

            self.table_widget_lights.set_files(valid_lights, meta_batch=cached_meta)
            self.table_widget_darks.set_files(valid_darks, meta_batch=cached_meta)
            self.table_widget_flats.set_files(valid_flats, meta_batch=cached_meta)
            self.table_widget_bias.set_files(valid_bias, meta_batch=cached_meta)
            self.table_widget_ground.set_files(valid_ground, meta_batch=cached_meta)

            if "excluded_lights" in data:
                self.excluded_lights = set(data["excluded_lights"])
                self.table_widget_lights.set_excluded_files(self.excluded_lights)

            raw_cull = data.get("culling_results", {})
            if raw_cull:
                from core.frame_culling import FrameQualityResult
                restored_cull = {}
                for fpath, cd in raw_cull.items():
                    if fpath in valid_lights:
                        restored_cull[fpath] = FrameQualityResult(
                            filepath=cd.get("filepath", fpath),
                            filename=cd.get("filename", os.path.basename(fpath)),
                            fwhm=float(cd.get("fwhm", 0.0)),
                            eccentricity=float(cd.get("eccentricity", 0.0)),
                            star_count=int(cd.get("star_count", 0)),
                            score=float(cd.get("score", 0.0)),
                            status=str(cd.get("status", "ACCEPTABLE")),
                            status_label=str(cd.get("status_label", "")),
                            defect_reason=str(cd.get("defect_reason", "")),
                            is_recommended=bool(cd.get("is_recommended", True)),
                            center_ecc=float(cd.get("center_ecc", 0.0)),
                            corner_ecc=float(cd.get("corner_ecc", 0.0)),
                            optical_diagnosis_msg=str(cd.get("optical_diagnosis_msg", ""))
                        )
                self.culling_results = restored_cull
                self.table_widget_lights.set_quality_results(self.culling_results)

            mode = data.get("mode", "fixed_tripod")
            self.combo_mode.setCurrentIndex(0 if mode == "fixed_tripod" else 1)
            self.combo_ground.setCurrentIndex(data.get("ground_mode_idx", 0))
            if hasattr(self, 'combo_ground_algo'):
                self.combo_ground_algo.setCurrentIndex(data.get("ground_algo_idx", 0))
            
            params = data.get("parameters", {})
            self.spin_kappa.setValue(params.get("kappa", 2.2))
            if hasattr(self, 'chk_linear_fit'):
                self.chk_linear_fit.setChecked(params.get("linear_fit", True))
            if hasattr(self, 'chk_weighted_stack'):
                self.chk_weighted_stack.setChecked(params.get("weighted_stacking", True))
            self.combo_lp_algo.setCurrentIndex(params.get("lp_method_idx", 0))
            self.slider_stack_lp.setValue(params.get("lp_strength", 50))

            saved_ref = data.get("current_ref_path")
            if saved_ref and saved_ref in self.lights_list:
                self.current_ref_path = saved_ref
                self.table_widget_lights.set_reference_file(saved_ref)
                self.load_frame_to_canvas(saved_ref)
            elif self.lights_list:
                self.current_ref_path = self.lights_list[0]
                self.table_widget_lights.set_reference_index(0)
                self.load_frame_to_canvas(self.lights_list[0])

            self._last_stack_geometry_corrected = bool(params.get("geometry_corrected", False))
            self._last_stack_lens_profile_name = str(params.get("lens_profile_name", "") or "")
            if hasattr(self, "lens_widget"):
                self.lens_widget.set_state(params.get("lens_state"))

            self._update_culling_summary_label()

            if loaded_mask is not None:
                self.computed_mask = loaded_mask
                self.canvas.set_refined_mask(self.computed_mask)
                self.chk_show_mask.setChecked(True)
                self.log_message("[PROYECTO] Máscara restaurada.")

            name = os.path.basename(p)
            self.lbl_session.setText(f"Sesión: {name}")
            self.session_title_changed.emit(name)
            self.log_message(
                f"[PROYECTO] Cargada: {len(self.lights_list)} Lights, "
                f"{len(self.darks_list)} Darks, {len(self.flats_list)} Flats, "
                f"{len(self.bias_list)} Bias, {len(self.ground_list)} Suelo."
            )

        except Exception as e:
            self.log_message(f"[ERROR] Al abrir sesión: {e}")
            QMessageBox.critical(self, "Error al abrir sesión", str(e))

    def _do_save(self, filepath: str):
        self.project_mgr.data["light_frames"] = self.lights_list
        self.project_mgr.data["dark_frames"] = self.darks_list
        self.project_mgr.data["flat_frames"] = self.flats_list
        self.project_mgr.data["bias_frames"] = self.bias_list
        self.project_mgr.data["ground_frames"] = self.ground_list
        self.project_mgr.data["excluded_lights"] = list(self.excluded_lights)
        self.project_mgr.data["current_ref_path"] = self.current_ref_path

        # Guardar caché de metadatos fotográficos (Hora, Exp, ISO, f/)
        meta_cache = {}
        for tw in [self.table_widget_lights, self.table_widget_darks, self.table_widget_flats, self.table_widget_bias, self.table_widget_ground]:
            meta_cache.update(tw._metadata_cache)
        self.project_mgr.data["metadata_cache"] = meta_cache

        # Guardar resultados del cribado óptico de calidad
        cull_data = {}
        for path, res in self.culling_results.items():
            cull_data[path] = {
                "filepath": getattr(res, "filepath", path),
                "filename": getattr(res, "filename", os.path.basename(path)),
                "fwhm": getattr(res, "fwhm", 0.0),
                "eccentricity": getattr(res, "eccentricity", 0.0),
                "star_count": getattr(res, "star_count", 0),
                "score": getattr(res, "score", 0.0),
                "status": getattr(res, "status", "ACCEPTABLE"),
                "status_label": getattr(res, "status_label", ""),
                "defect_reason": getattr(res, "defect_reason", ""),
                "is_recommended": getattr(res, "is_recommended", True),
                "optical_diagnosis_msg": getattr(res, "optical_diagnosis_msg", ""),
                "center_ecc": getattr(res, "center_ecc", 0.0),
                "corner_ecc": getattr(res, "corner_ecc", 0.0),
            }
        self.project_mgr.data["culling_results"] = cull_data

        self.project_mgr.data["mode"] = "fixed_tripod" if self.combo_mode.currentIndex() == 0 else "star_tracker"
        self.project_mgr.data["ground_mode_idx"] = self.combo_ground.currentIndex()
        self.project_mgr.data["ground_algo_idx"] = self.combo_ground_algo.currentIndex() if hasattr(self, 'combo_ground_algo') else 0
        self.project_mgr.data["parameters"] = {
            "kappa": self.spin_kappa.value(),
            "linear_fit": self.chk_linear_fit.isChecked() if hasattr(self, 'chk_linear_fit') else True,
            "weighted_stacking": self.chk_weighted_stack.isChecked() if hasattr(self, 'chk_weighted_stack') else True,
            "lp_method_idx": self.combo_lp_algo.currentIndex(),
            "lp_strength": self.slider_stack_lp.value(),
            "geometry_corrected": bool(getattr(self, "_last_stack_geometry_corrected", False)),
            "lens_profile_name": str(getattr(self, "_last_stack_lens_profile_name", "") or ""),
            "lens_state": self.lens_widget.get_state() if hasattr(self, "lens_widget") else None,
        }

        self.project_mgr.save(filepath, mask_array=self.computed_mask)
        name = os.path.basename(filepath)
        self.lbl_session.setText(f"Sesión: {name}")
        self.session_title_changed.emit(name)
        self.log_message(f"[PROYECTO] Sesión guardada en: {name}")
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(100, f"Sesión guardada: {name}")

    def reset_session(self):
        self.table_widget_lights.clear_files()
        self.table_widget_darks.clear_files()
        self.table_widget_flats.clear_files()
        self.table_widget_bias.clear_files()
        self.table_widget_ground.clear_files()
        self.culling_results.clear()
        self._update_culling_summary_label()
        self.current_ref_path = None
        self.last_stacked_output_path = None
        if hasattr(self, "btn_send_to_dev"):
            self.btn_send_to_dev.setEnabled(False)

        self.project_mgr = ProjectManager()
        self.lbl_session.setText("Sesión: Sin guardar")
        self.session_title_changed.emit("")

        self.clear_mask()
        self.canvas.clear_image()
        self._last_stack_geometry_corrected = False
        self._last_stack_lens_profile_name = ""
        self._pending_ai_lens_sig = None
        if hasattr(self, "lens_widget"):
            self.lens_widget.reset()

        self.combo_mode.setCurrentIndex(0)
        self.combo_ground.setCurrentIndex(0)
        if hasattr(self, 'combo_ground_algo'):
            self.combo_ground_algo.setCurrentIndex(0)
        self.spin_kappa.setValue(2.2)
        if hasattr(self, 'chk_linear_fit'):
            self.chk_linear_fit.setChecked(True)
        if hasattr(self, 'chk_weighted_stack'):
            self.chk_weighted_stack.setChecked(True)
        self.combo_lp_algo.setCurrentIndex(0)
        self.slider_stack_lp.setValue(50)
        self.spin_feather.setValue(7)
        self.spin_iter.setValue(3)
        self.chk_anti_ghosting.setChecked(True)
        self.spin_ag_radius.setValue(12)
        self.combo_ag_sens.setCurrentIndex(0)
        if hasattr(self, 'rb_out_single'):
            self.rb_out_single.setChecked(True)

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        log_hub.log("Apilador", "--- Restablecido para nuevo proceso de apilado ---")

    def start_stacking(self):
        active_lights = [p for p in self.lights_list if p not in self.excluded_lights]
        if self.current_ref_path and self.current_ref_path in active_lights:
            if active_lights[0] != self.current_ref_path:
                active_lights.remove(self.current_ref_path)
                active_lights.insert(0, self.current_ref_path)
        if len(active_lights) < 2:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice(f"Añade al menos 2 tomas Lights activas para apilar ({len(active_lights)}/{len(self.lights_list)}).")
            return

        app_cfg = load_config()
        default_stacked_dir = app_cfg.get("stacked_dir", os.getcwd())
        default_file = os.path.join(default_stacked_dir, "resultado_dual_32bit.tiff")

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Resultado 32-bit", default_file, "TIFF (*.tiff *.tif)"
        )
        if not out_path: 
            return

        self._stack_start_time = time.perf_counter()
        self.last_stacked_output_path = None

        self._set_ui_busy(True)
        self.btn_run.setEnabled(True)
        self.btn_run.setText("CANCELAR APILADO")
        self.btn_run.setIcon(get_icon("stop", size=16, color=ON_PRIMARY))
        self.btn_run.setStyleSheet(STYLE_RUN_ACTIVE)

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Iniciando...")

        lp_mode_idx = self.combo_lp_algo.currentIndex()
        lp_methods = ["standard", "sequator_subtraction", "min_rejection", "local_norm"]
        selected_lp_method = lp_methods[lp_mode_idx]
        selected_lp_strength = self.slider_stack_lp.value() / 100.0

        cpu_workers = int(app_cfg.get("cpu_workers", max(1, (os.cpu_count() or 4) - 1)))

        try:
            saved_storage = self.window().tab_settings.combo_storage.currentData()
        except Exception:
            saved_storage = "auto"
            
        ground_modes = ["dual", "reference", "external"]
        selected_ground_mode = ground_modes[self.combo_ground.currentIndex()]

        external_path = None
        if selected_ground_mode == "external":
            if not self.ground_list:
                self._set_ui_busy(False)
                self._reset_run_button()
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice("La pestaña Suelo está vacía; añade una toma o cambia de modo.")
                return
            external_path = self.ground_list[0]

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_sig = getattr(self, "_mask_lens_signature", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))
        else:
            mask_already_corrected = False

        cfg = {
            "lights": active_lights,
            "reference_frame": self.current_ref_path or active_lights[0],
            "darks": self.darks_list,
            "flats": self.flats_list,
            "mask": self.computed_mask,
            "bias": self.bias_list,
            "mode": "fixed_tripod" if self.combo_mode.currentIndex() == 0 else "star_tracker",
            "ground_mode": selected_ground_mode,
            "ground_algorithm": self.combo_ground_algo.currentData() if hasattr(self, 'combo_ground_algo') else "kappa_sigma",
            "external_ground_path": external_path,
            "kappa": self.spin_kappa.value(),
            "linear_fit": self.chk_linear_fit.isChecked() if hasattr(self, 'chk_linear_fit') else True,
            "weighted_stacking": self.chk_weighted_stack.isChecked() if hasattr(self, 'chk_weighted_stack') else True,
            "culling_results": self.culling_results,
            "output_path": out_path,
            "lp_method": selected_lp_method,
            "lp_strength": selected_lp_strength,
            "anti_ghosting": self.chk_anti_ghosting.isChecked(),
            "anti_ghosting_radius": self.spin_ag_radius.value(),
            "anti_ghosting_sensitivity": self.combo_ag_sens.currentData() or 0.5,
            "use_gpu": is_gpu_enabled(),
            "storage_strategy": saved_storage,
            "cpu_workers": cpu_workers,
            "icc_profile": app_cfg.get("icc_profile", "srgb"),
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": mask_already_corrected,
        }

        self._last_stack_geometry_corrected = bool(lens_cfg)
        self._last_stack_lens_profile_name = str(lens_cfg.get("lens_name", "")) if lens_cfg else ""

        self.worker = StackingWorker(cfg)
        self.worker.progress_changed.connect(self.on_progress_changed)
        self.worker.status_changed.connect(self.log_message)
        self.worker.finished_success.connect(self.on_stack_success)
        self.worker.error_occurred.connect(self.on_stack_error)
        self.worker.cancelled.connect(self.on_stack_cancelled)
        self.worker.start()

    def on_stack_success(self, path):
        self._reset_run_button()
        self.last_stacked_output_path = path
        if hasattr(self, "btn_send_to_dev"):
            self.btn_send_to_dev.setEnabled(bool(path and os.path.exists(path)))
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(100, "Apilado completado")

        if hasattr(self, '_stack_start_time') and self._stack_start_time is not None:
            elapsed = time.perf_counter() - self._stack_start_time
            mins = int(elapsed // 60)
            secs = elapsed % 60
            time_str = f"{mins}m {secs:.1f}s" if mins > 0 else f"{secs:.2f}s"
            self.log_message(f"[COMPLETADO] Tiempo total de apilado: {time_str}")
            self._stack_start_time = None

        self.log_message(f"[COMPLETADO] Imagen guardada en: {path}")

    def _on_send_to_developer_clicked(self):
        """Transfiere manualmente el último resultado apilado y su máscara al Revelador."""
        path = self.last_stacked_output_path
        if not path or not os.path.exists(path):
            if hasattr(self, "btn_send_to_dev"):
                self.btn_send_to_dev.setEnabled(False)
            return
        self.log_message(f"[TRANSFERENCIA] Enviando apilado al Revelador: {os.path.basename(path)}")
        self.stacking_finished.emit(path, self.computed_mask)

    def on_stack_error(self, err_msg):
        self.last_stacked_output_path = None
        self._reset_run_button()
        self._stack_start_time = None
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.log_message(f"[ERROR CRÍTICO] {err_msg}")
        QMessageBox.critical(self, "Error durante el apilado", f"Ocurrió un error:\n{err_msg}")

    def on_stack_cancelled(self):
        """Maneja la finalización tras una interrupción manual."""
        self.last_stacked_output_path = None
        self._reset_run_button()
        self._stack_start_time = None
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.log_message("[INFO] Proceso detenido con éxito. Recursos y memoria liberados.")  

    def _on_stack_lp_changed(self, val: int):
        self.lbl_lp_str.setText(f"{val}%")
        
    def on_progress_changed(self, value: int):
        if hasattr(self, "_stack_start_time") and value > 3:
            elapsed = time.perf_counter() - self._stack_start_time
            total_est = (elapsed / value) * 100.0
            remaining = max(0.0, total_est - elapsed)
            
            rem_m, rem_s = divmod(int(remaining), 60)
            if rem_m > 0:
                eta_str = f"ETA: ~{rem_m}m {rem_s:02d}s"
            else:
                eta_str = f"ETA: ~{rem_s}s"
                
            fmt_str = f"{value}%  ({eta_str})"
        else:
            fmt_str = f"{value}%"

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(value, f"Apilando... {fmt_str}")

    def on_new_session_clicked(self):
        """Pide confirmación y resetea la sesión en todo el software."""
        if self.worker is not None and self.worker.isRunning():
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No puedes reiniciar la sesión mientras el apilado está en ejecución.")
            return

        resp = QMessageBox.question(
            self, "Nueva Sesión",
            "¿Deseas reiniciar toda la sesión actual?\n\n"
            "Se vaciarán las listas de Lights/Darks, la máscara dibujada "
            "y se restablecerá el revelador a su estado inicial.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if resp != QMessageBox.Yes:
            return

        self.reset_session()
        self.new_session_requested.emit()
        self.log_message("[SESIÓN] Nueva sesión iniciada. Entorno restablecido.")
        
    def _set_ui_busy(self, busy: bool):
        """Bloquea o desbloquea controles secundarios durante el procesamiento."""
        self.grp_project.setEnabled(not busy)
        self.tabs_files.setEnabled(not busy)
        if hasattr(self, "grp_files"):
            self.grp_files.setEnabled(not busy)
        self.btn_add_files.setEnabled(not busy)
        self.btn_clear_files.setEnabled(not busy)
        self.grp_settings.setEnabled(not busy)        
        self.grp_stack_lp.setEnabled(not busy)
        self.grp_mask.setEnabled(not busy)
        if hasattr(self, "btn_send_to_dev"):
            has_output = bool(self.last_stacked_output_path and os.path.exists(self.last_stacked_output_path))
            self.btn_send_to_dev.setEnabled((not busy) and has_output)

    def _on_btn_run_clicked(self):
        """Alterna entre iniciar el apilado/time-lapse o cancelarlo según el estado del worker."""
        if self.worker is not None and self.worker.isRunning():
            self.cancel_stacking()
        else:
            if hasattr(self, 'rb_out_video') and self.rb_out_video.isChecked():
                self.start_substacking()
            else:
                self.start_stacking()

    def start_substacking(self):
        active_lights = [p for p in self.lights_list if p not in self.excluded_lights]
        if self.current_ref_path and self.current_ref_path in active_lights:
            if active_lights[0] != self.current_ref_path:
                active_lights.remove(self.current_ref_path)
                active_lights.insert(0, self.current_ref_path)
        if len(active_lights) < 2:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice(f"Añade al menos 2 tomas Lights activas para el vídeo ({len(active_lights)}/{len(self.lights_list)}).")
            return

        w_val = self.slider_sub_w.value()
        if w_val % 2 == 0:
            w_val += 1

        app_cfg = load_config()
        first_dir = os.path.dirname(active_lights[0]) if active_lights else os.getcwd()
        default_video_dir = app_cfg.get("timelapse_dir", first_dir)
        default_video_file = os.path.join(default_video_dir, "timelapse_substack.mp4")

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar Vídeo Time-Lapse Sub-Stacking", default_video_file, "Vídeo MP4 (*.mp4)"
        )
        if not out_path:
            return

        self._stack_start_time = time.perf_counter()

        self._set_ui_busy(True)
        self.btn_run.setEnabled(True)
        self.btn_run.setText("CANCELAR TIME-LAPSE")
        self.btn_run.setIcon(get_icon("stop", size=16, color=ON_PRIMARY))
        self.btn_run.setStyleSheet(STYLE_RUN_ACTIVE)

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Iniciando Sub-Stacking...")

        stride_choice = self.combo_sub_stride.currentData()
        stride = 1 if stride_choice == 1 else w_val

        save_frames = self.chk_sub_save_frames.isChecked()
        frames_dir = os.path.splitext(out_path)[0] + "_frames" if save_frames else None

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_sig = getattr(self, "_mask_lens_signature", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))
        else:
            mask_already_corrected = False

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_already_corrected = False
        mask_sig = getattr(self, "_pending_ai_lens_sig", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))

        cfg = {
            "files": active_lights,
            "output_video_path": out_path,
            "window_size": w_val,
            "stride": stride,
            "weighting": self.combo_sub_weight.currentData() or "gaussian",
            "ground_mode": self.combo_sub_ground.currentData() or "temporal_average",
            "mask": self.computed_mask,
            "use_anti_ghosting": self.chk_anti_ghosting.isChecked(),
            "ag_radius": self.spin_ag_radius.value(),
            "ag_sensitivity": self.combo_ag_sens.currentData() or 0.5,
            "darks": self.darks_list,
            "flats": self.flats_list,
            "bias": self.bias_list,
            "video_fps": float(self.combo_sub_fps.currentText()),
            "video_resolution": self.combo_sub_res.currentData() or "1080p",
            "save_frames": save_frames,
            "frames_dir": frames_dir,
            "cpu_workers": int(app_cfg.get("cpu_workers", max(1, (os.cpu_count() or 4) - 1))),
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": mask_already_corrected,
        }

        self.worker = SubstackingWorker(cfg)
        self.worker.progress_changed.connect(self.on_progress_changed)
        self.worker.status_changed.connect(self.log_message)
        self.worker.frame_rendered.connect(self._on_sub_frame_rendered)
        self.worker.finished_success.connect(self.on_substack_success)
        self.worker.error_occurred.connect(self.on_stack_error)
        self.worker.cancelled.connect(self.on_stack_cancelled)
        self.worker.start()

    def _on_sub_frame_rendered(self, idx: int, frame_rgb: np.ndarray):
        """Actualiza la vista previa del canvas en tiempo real mientras se genera el vídeo."""
        try:
            self.canvas.set_image(frame_rgb)
        except Exception:
            pass

    def on_substack_success(self, video_path: str, stats: dict):
        self._reset_run_button()
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(100, "Vídeo completado")
            self.canvas_footer.hide_progress()

        if hasattr(self, '_stack_start_time') and self._stack_start_time is not None:
            elapsed = time.perf_counter() - self._stack_start_time
            mins = int(elapsed // 60)
            secs = elapsed % 60
            time_str = f"{mins}m {secs:.1f}s" if mins > 0 else f"{secs:.2f}s"
            self.log_message(f"[COMPLETADO] Tiempo total de generación de vídeo: {time_str}")
            self._stack_start_time = None

        total_frames = stats.get("total_frames", 0)
        res = stats.get("resolution", "")
        fps = stats.get("fps", 24)

        self.log_message(f"[COMPLETADO] Vídeo Time-Lapse exportado: {video_path}")
        self.log_message(f"             Total fotogramas: {total_frames} | Res: {res} | FPS: {fps}")

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Vídeo Time-Lapse Generado")
        msg_box.setText(
            f"¡Vídeo Time-Lapse completado con éxito!\n\n"
            f"• Archivo: {os.path.basename(video_path)}\n"
            f"• Fotogramas: {total_frames}\n"
            f"• Resolución: {res} @ {fps} fps\n\n"
            f"Guardado en:\n{video_path}"
        )
        btn_open_folder = msg_box.addButton("Abrir Carpeta", QMessageBox.ActionRole)
        msg_box.addButton(QMessageBox.Ok)
        msg_box.exec()

        if msg_box.clickedButton() == btn_open_folder:
            import subprocess
            if os.name == 'nt':
                subprocess.Popen(['explorer', '/select,', os.path.normpath(video_path)])
            else:
                folder = os.path.dirname(os.path.abspath(video_path))
                subprocess.Popen(['xdg-open', folder])

    def cancel_stacking(self):
        """Solicita la detención inmediata del proceso."""
        if self.worker is not None and self.worker.isRunning():
            self.btn_run.setEnabled(False)
            self.btn_run.setText("CANCELANDO PROCESOS...")
            self.btn_run.setIcon(get_icon("stop", size=16, color=ON_PRIMARY))
            self.btn_run.setStyleSheet(STYLE_RUN_CANCELLING)
            if hasattr(self, 'canvas_footer'):
                self.canvas_footer.set_progress(self.canvas_footer.progress_bar.value(), "Deteniendo...")
            self.log_message("[AVISO] Solicitando parada de tareas y liberación de memoria...")
            self.worker.cancel()

    def _reset_run_button(self):
        """Devuelve el botón a su apariencia y comportamiento normal según el modo activo."""
        self.btn_run.setEnabled(True)
        if hasattr(self, 'rb_out_video') and self.rb_out_video.isChecked():
            self.btn_run.setText("GENERAR VÍDEO TIME-LAPSE (SUB-STACKING)")
            self.btn_run.setIcon(get_icon("video", size=16, color=ON_PRIMARY))
        else:
            self.btn_run.setText("INICIAR APILADO")
            self.btn_run.setIcon(get_icon("play", size=16, color=ON_PRIMARY))
        self.btn_run.setStyleSheet(STYLE_RUN_IDLE)
        self._set_ui_busy(False)
        
    def on_ground_double_clicked(self, *args):
        selected_path = None
        if args and hasattr(args[0], 'row'):
            row = self.table_widget_ground.table.row(args[0])
            if 0 <= row < len(self.ground_list):
                selected_path = self.ground_list[row]
        if not selected_path:
            selected_path = self.table_widget_ground.selected_file() or (self.ground_list[0] if self.ground_list else None)
        if selected_path:
            self.load_frame_to_canvas(selected_path)
            self.log_message(f"[SUELO] Vista previa de suelo: {os.path.basename(selected_path)}")