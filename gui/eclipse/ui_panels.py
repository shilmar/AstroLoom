# gui/tab_eclipse.py
"""
gui/tab_eclipse.py - Pestaña dedicada al procesado avanzado de eclipses solares y lunares.

Permite:
1. Selección de modalidad: Solar (corona y protuberancias) vs. Lunar (umbra y penumbra).
2. Carga y gestión de series de bracketing de exposición (RAW, TIFF, FIT).
3. Detección automática del limbo solar/lunar POR CADA IMAGEN individual con escáner radial
   subpíxel inmune a protuberancias y perlas de Baily.
4. Botón de refinado subpíxel y control fino de centro/radio (paso de 0.5 px).
5. Cálculo de derivas (ΔX, ΔY) respecto a la toma de referencia.
6. Alineación afín Lanczos4 y Fusión HDR con estirado Asinh para levantar la corona externa.
7. Filtro NRGF con compuerta radial (Radial Gate) y alcance configurable para suprimir al 100%
   el ruido de fondo en el cielo exterior.
8. Realce de filamentos finos mediante filtro tangencial / bilateral enmascarado.
9. Transferencia directa de la imagen 32-bit al Revelador / Editor.
"""
import os
import tempfile
from typing import Tuple, List, Optional
import numpy as np
import cv2
import tifffile

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView,
    QProgressBar, QMessageBox, QGroupBox, QRadioButton, QSlider,
    QDoubleSpinBox, QSpinBox, QSplitter, QScrollArea, QCheckBox,
    QSizePolicy, QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog,
    QLineEdit, QTextEdit, QPlainTextEdit
)
from PySide6.QtCore import Qt, Signal, QThread, QPoint, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QPixmap, QImage, QCursor, QFont, QBrush, QKeySequence, QShortcut

from core.log_hub import log_hub
from core.i18n import translate_text

from gui.dialog_coronal_stack import CoronalStackDialog
from gui.widgets.viewer_toolbar import ViewerToolbar, CanvasFooterBar
from gui.widgets.split_view_helper import SplitViewHelper

from core.eclipse import (
    extract_exposure_info,
    detect_eclipse_disk,
    refine_disk_subpixel,
    register_frame_to_center,
    crop_frame_roi,
    align_eclipse_bracketing,
    fuse_hdr_bracketing,
    apply_asinh_stretch,
    apply_nrgf,
    apply_mgn,
    apply_coronal_highpass,
    display_detail_rings,
    apply_steerable_g2,
    apply_larson_sekanina,
    apply_swap_filter,
    compute_red_excess_mask,
    apply_nafe,
    apply_wow_edge_aware,
    apply_fnrgf,
    apply_dark_structure_enhancement,
    export_coronal_layers_psd
)
from core.stacking import load_image_as_float32
from core.icc_manager import save_tiff_with_icc
from core.config_manager import get_config_val
from concurrent.futures import ThreadPoolExecutor, as_completed
from gui.widgets.drop_widgets import DropTableWidget, collect_image_files_from_mime
from gui.theme import (
    ACCENT_COBALT, BG_CARD, BG_HOVER, BG_INPUT, BG_PANEL, BORDER_BASE, BORDER_HOVER, ON_PRIMARY, OVERLAY_WARN, STATUS_INFO, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, STYLE_TRANSFER_BTN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, apply_compact_table_style
)
from gui.icons import get_icon, get_svg_pixmap, ICON_COLOR_DEFAULT, ICON_COLOR_ACTIVE, ICON_COLOR_ACCENT
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.precision_slider import PrecisionSliderRow
from gui.widgets.export_button import ExportSplitButton



from gui.eclipse.canvas import EclipseCanvas, EclipseModeToggle
from gui.eclipse.ui_coronal_panel import EclipseCoronalExportUiMixin


class EclipseUiBuilderMixin(EclipseCoronalExportUiMixin):
    """Construcción de interfaz principal y visor para EclipseTab."""

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(True)

        # -------------------------------------------------------------
        # 1. PANEL DE CONTROL IZQUIERDO (Scrollable con Log Fijo Abajo)
        # -------------------------------------------------------------
        left_panel = QWidget()
        left_panel.setMinimumWidth(340)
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

        # MODALIDAD DE ECLIPSE: Selector Compacto Boolean Toggle (Sol / Luna)
        self.mode_toggle = EclipseModeToggle(self, is_solar=True)
        self.rb_solar = self.mode_toggle  # Compatibilidad directa con llamadas a rb_solar.isChecked()
        self.mode_toggle.mode_changed.connect(self._on_mode_changed)
        left_layout.addWidget(self.mode_toggle)

        # SECCIÓN 1: Serie de Bracketing y Alineación
        self.sec_brack = CollapsibleSection("1. Serie de Bracketing", is_expanded=True, icon_name="camera")
        brack_layout = self.sec_brack.content_layout

        btn_row_files = QHBoxLayout()
        self.btn_load_brack = QPushButton("Cargar Bracketing...")
        self.btn_load_brack.setIcon(get_icon("folder"))
        self.btn_load_brack.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_brack.clicked.connect(self._on_load_bracketing_clicked)
        self.btn_clear_brack = QPushButton("Limpiar")
        self.btn_clear_brack.setIcon(get_icon("trash"))
        self.btn_clear_brack.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_brack.clicked.connect(self._on_clear_bracketing_clicked)
        self.btn_blink = QPushButton("Visor Blink")
        self.btn_blink.setIcon(get_icon("eye"))
        self.btn_blink.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_blink.setToolTip("Abre el visor interactivo Blink para revisar tomas de bracketing y cribar con teclado (X/P)")
        self.btn_blink.clicked.connect(self.open_blink_viewer)
        btn_row_files.addWidget(self.btn_load_brack)
        btn_row_files.addWidget(self.btn_clear_brack)
        btn_row_files.addWidget(self.btn_blink)
        brack_layout.addLayout(btn_row_files)

        self.table_brack = DropTableWidget(0, 7)
        self.table_brack.setHorizontalHeaderLabels([
            "REF", "Archivo", "Exp", "ISO", "Centro (X,Y)", "ΔX,ΔY (px)", "Usar"
        ])
        self.table_brack.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table_brack.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table_brack.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table_brack.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table_brack.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table_brack.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table_brack.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.table_brack.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_brack.setMinimumHeight(160)
        apply_compact_table_style(self.table_brack)
        self.table_brack.itemChanged.connect(self._on_table_brack_item_changed)
        self.table_brack.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.table_brack.cellDoubleClicked.connect(self._on_table_cell_double_clicked)
        self.table_brack.files_dropped.connect(self.add_bracketing_paths)
        brack_layout.addWidget(self.table_brack)

        btn_align_row = QHBoxLayout()
        self.btn_detect_all = QPushButton("Detectar Limbo en Lote")
        self.btn_detect_all.setIcon(get_icon("target"))
        self.btn_detect_all.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_detect_all.setToolTip("Analiza el limbo con escáner radial subpíxel en cada imagen")
        self.btn_detect_all.clicked.connect(self._on_detect_all_clicked)

        self.btn_set_ref = QPushButton("Marcar REF")
        self.btn_set_ref.setIcon(get_icon("pin"))
        self.btn_set_ref.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_set_ref.setToolTip("Establece la toma seleccionada como centro de referencia de alineación")
        self.btn_set_ref.clicked.connect(self._on_set_ref_clicked)

        btn_align_row.addWidget(self.btn_detect_all)
        btn_align_row.addWidget(self.btn_set_ref)
        brack_layout.addLayout(btn_align_row)

        self.chk_limb_autostretch = QCheckBox("Auto-estirado vista limbo (solo visual)")
        self.chk_limb_autostretch.setChecked(False)
        self.chk_limb_autostretch.setToolTip(
            "Aplica un estirado temporal en el visor para inspeccionar el limbo en tomas muy oscuras (< 1/250s) sin alterar los datos lineales."
        )
        self.chk_limb_autostretch.toggled.connect(self._on_limb_autostretch_toggled)
        brack_layout.addWidget(self.chk_limb_autostretch)

        left_layout.addWidget(self.sec_brack)

        # SECCIÓN 2: Geometría del Disco (Limbo de la Toma Seleccionada)
        self.sec_geom = CollapsibleSection("2. Geometría del Disco (Limbo)", is_expanded=True, icon_name="crosshair")
        geom_layout = self.sec_geom.content_layout

        btn_auto_row = QHBoxLayout()
        self.btn_detect_disk = QPushButton("Auto-detectar")
        self.btn_detect_disk.setIcon(get_icon("target"))
        self.btn_detect_disk.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_detect_disk.setToolTip("Detección global del disco lunar/solar")
        self.btn_detect_disk.clicked.connect(self._on_auto_detect_clicked)

        self.btn_refine_subpixel = QPushButton("Ajuste Fino Subpíxel")
        self.btn_refine_subpixel.setIcon(get_icon("search"))
        self.btn_refine_subpixel.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_refine_subpixel.setToolTip("Ajusta el círculo exactamente al borde del limbo ignorando protuberancias")
        self.btn_refine_subpixel.clicked.connect(self._on_refine_subpixel_clicked)

        self.btn_pick_center = QPushButton("Clic Canvas")
        self.btn_pick_center.setIcon(get_icon("crosshair"))
        self.btn_pick_center.setCheckable(True)
        self.btn_pick_center.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_INPUT};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_BASE};
                border-radius: 4px;
                padding: 4px 10px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {BG_HOVER};
                border-color: {BORDER_HOVER};
            }}
            QPushButton:checked {{
                background-color: rgba(47, 129, 247, 0.15);
                border-color: {ACCENT_COBALT};
                color: {ACCENT_COBALT};
            }}
        """)
        self.btn_pick_center.setToolTip("Haz clic en el canvas para situar el centro")
        self.btn_pick_center.toggled.connect(self._on_pick_center_toggled)

        btn_auto_row.addWidget(self.btn_detect_disk)
        btn_auto_row.addWidget(self.btn_refine_subpixel)
        btn_auto_row.addWidget(self.btn_pick_center)
        geom_layout.addLayout(btn_auto_row)

        row_coords = QHBoxLayout()
        row_coords.addWidget(QLabel("Centro X:"))
        self.spin_cx = QDoubleSpinBox()
        self.spin_cx.setRange(0, 50000)
        self.spin_cx.setDecimals(1)
        self.spin_cx.setSingleStep(0.5)
        self.spin_cx.valueChanged.connect(self._on_geom_spin_changed)
        row_coords.addWidget(self.spin_cx)

        row_coords.addWidget(QLabel("Centro Y:"))
        self.spin_cy = QDoubleSpinBox()
        self.spin_cy.setRange(0, 50000)
        self.spin_cy.setDecimals(1)
        self.spin_cy.setSingleStep(0.5)
        self.spin_cy.valueChanged.connect(self._on_geom_spin_changed)
        row_coords.addWidget(self.spin_cy)
        geom_layout.addLayout(row_coords)

        row_radius = QHBoxLayout()
        row_radius.addWidget(QLabel("Radio (px):"))
        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setRange(1, 50000)
        self.spin_radius.setDecimals(1)
        self.spin_radius.setSingleStep(0.5)
        self.spin_radius.setValue(100.0)
        self.spin_radius.valueChanged.connect(self._on_geom_spin_changed)
        row_radius.addWidget(self.spin_radius)

        self.chk_show_guide = QCheckBox("Mostrar Guía")
        self.chk_show_guide.setChecked(True)
        self.chk_show_guide.toggled.connect(self._update_canvas_guide)
        row_radius.addWidget(self.chk_show_guide)
        geom_layout.addLayout(row_radius)

        # Control de Máscara Lunar Interna (Doble Radio)
        row_mask = QHBoxLayout()
        row_mask.addWidget(QLabel("Offset Máscara:"))
        self.spin_mask_offset = QDoubleSpinBox()
        self.spin_mask_offset.setRange(-100.0, 50.0)
        self.spin_mask_offset.setDecimals(1)
        self.spin_mask_offset.setSingleStep(0.5)
        self.spin_mask_offset.setValue(-2.5)
        self.spin_mask_offset.setSuffix(" px")
        self.spin_mask_offset.setToolTip("Desplazamiento radial de la máscara negra interna respecto al limbo lunar físico (por defecto -2.5 px).")
        self.spin_mask_offset.valueChanged.connect(self._on_mask_offset_changed)
        row_mask.addWidget(self.spin_mask_offset)

        self.lbl_mask_r_disp = QLabel("R_mask: 97.5 px")
        self.lbl_mask_r_disp.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: bold;")
        row_mask.addWidget(self.lbl_mask_r_disp)
        geom_layout.addLayout(row_mask)

        left_layout.addWidget(self.sec_geom)

        # SECCIÓN 3: Fusión HDR (Bracketing y Estirado Asinh)
        self.grp_hdr = CollapsibleSection("3. Fusión HDR (Lineal 32-bit)", is_expanded=True, icon_name="zap")
        hdr_layout = self.grp_hdr.content_layout

        self.chk_auto_align = QCheckBox("Alinear tomas por limbo antes de fusionar")
        self.chk_auto_align.setChecked(True)
        hdr_layout.addWidget(self.chk_auto_align)

        self.chk_sub_sky = QCheckBox("Sustracción de pedestal / cielo por toma")
        self.chk_sub_sky.setChecked(True)
        self.chk_sub_sky.setToolTip("Anivela el fondo de cielo y luz difusa en cada fotograma antes de fusionar para erradicar anillos o escalones concéntricos en las transiciones de saturación.")
        hdr_layout.addWidget(self.chk_sub_sky)

        self.chk_twilight_gradient = QCheckBox("Ecualizar gradiente de cielo crepuscular (R >= 6 R)")
        self.chk_twilight_gradient.setChecked(False)
        self.chk_twilight_gradient.setToolTip(
            "Modela y sustrae en espacio lineal la inclinación lumínica del horizonte o crepúsculo "
            "en la corona lejana (R >= 6 R), eliminando fondos descompensados sin tocar la corona interior."
        )
        hdr_layout.addWidget(self.chk_twilight_gradient)

        self.chk_auto_wb = QCheckBox("Balance de blancos coronal neutro (anillo medio)")
        self.chk_auto_wb.setChecked(True)
        self.chk_auto_wb.setToolTip("Neutraliza la dominante cálida/crepuscular en el anillo medio de la corona (1.2 - 1.8 R), manteniendo intactas las protuberancias H-alfa.")
        hdr_layout.addWidget(self.chk_auto_wb)

        # Controles térmicos duales (Corona vs Fondo de Cielo)
        self.slider_corona_warmth = PrecisionSliderRow(
            title="Calidez Corona",
            min_val=-100,
            max_val=100,
            default_val=0,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_corona_warmth.setToolTip("Modula la calidez cromática de la corona interior/media (dispersión de Thomson). + = tono dorado/nacarado; - = tono frío.")
        hdr_layout.addWidget(self.slider_corona_warmth)

        self.slider_sky_temp = PrecisionSliderRow(
            title="Tono Cielo Ext.",
            min_val=-100,
            max_val=100,
            default_val=0,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_sky_temp.setToolTip("Modula la temperatura cromática del cielo periférico. - = azul marino frío crepuscular; + = tono cálido.")
        hdr_layout.addWidget(self.slider_sky_temp)

        row_roi = QHBoxLayout()
        self.chk_crop_roi = QCheckBox("Recorte ROI centrado en limbo")
        self.chk_crop_roi.setChecked(False)
        self.chk_crop_roi.setToolTip("Recorta automáticamente un recuadro optimizado alrededor del limbo detectado en cada toma (reduciendo de 24MP a ~9MP). Ahorra 65% de RAM y triplica la velocidad de procesado.")
        row_roi.addWidget(self.chk_crop_roi)

        self.combo_crop_size = QComboBox()
        self.combo_crop_size.addItem("3000 x 3000 px", 3000)
        self.combo_crop_size.addItem("2400 x 2400 px", 2400)
        self.combo_crop_size.addItem("3600 x 3600 px", 3600)
        row_roi.addWidget(self.combo_crop_size)
        hdr_layout.addLayout(row_roi)

        self.slider_sat = PrecisionSliderRow(
            title="Corte Saturación",
            min_val=70,
            max_val=98,
            default_val=92,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.lbl_sat_val = self.slider_sat.spin  # compatibilidad
        hdr_layout.addWidget(self.slider_sat)

        self.slider_asinh = PrecisionSliderRow(
            title="Compresión Asinh",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="x",
            decimals=0,
            label_width=135
        )
        self.lbl_asinh_val = self.slider_asinh.spin  # compatibilidad
        self.slider_asinh.valueChanged.connect(self._on_asinh_slider_changed)
        hdr_layout.addWidget(self.slider_asinh)

        self.slider_highlight_shoulder = PrecisionSliderRow(
            title="Protección Llamaradas",
            min_val=0,
            max_val=100,
            default_val=45,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_highlight_shoulder.setToolTip(
            "Comprime suavemente los picos extremos (> 1.0) de protuberancias y llamaradas sin empastar los filamentos coronales."
        )
        self.slider_highlight_shoulder.valueChanged.connect(self._on_asinh_slider_changed)
        hdr_layout.addWidget(self.slider_highlight_shoulder)

        self.chk_gradual_handover = QCheckBox("Traspaso gradual de exposición (anti-anillos HDR)")
        self.chk_gradual_handover.setChecked(True)
        self.chk_gradual_handover.setToolTip(
            "Atenúa la caída abrupta de varianza distribuyendo el peso con la exposición más corta, "
            "eliminando discontinuidades y falsos anillos en las isófotas de transición."
        )
        self.chk_gradual_handover.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        hdr_layout.addWidget(self.chk_gradual_handover)

        self.chk_match_frames = QCheckBox("Igualación fotométrica entre exposiciones (anti-costuras)")
        self.chk_match_frames.setChecked(True)
        self.chk_match_frames.setToolTip(
            "Mide y normaliza discrepancias reales de obturador/transparencia en celdas de 16 px (AEL 1.6.0) "
            "para evitar microescalones en los filtros coronales."
        )
        self.chk_match_frames.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        hdr_layout.addWidget(self.chk_match_frames)

        self.chk_reject_hot_pixels = QCheckBox("Rechazar píxeles calientes y rayos cósmicos (anti-puntos)")
        self.chk_reject_hot_pixels.setChecked(True)
        self.chk_reject_hot_pixels.setToolTip(
            "Descarta en la fusión HDR picos aislados presentes en una sola toma (píxeles calientes por calor del sensor) "
            "para evitar constelaciones de puntos tras alinear la deriva, preservando estrellas reales y protuberancias."
        )
        self.chk_reject_hot_pixels.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        hdr_layout.addWidget(self.chk_reject_hot_pixels)

        self.btn_fuse_hdr = QPushButton("FUSIONAR BRACKETING HDR")
        self.btn_fuse_hdr.setIcon(get_icon("zap", color=ON_PRIMARY))
        self.btn_fuse_hdr.setFixedHeight(40)
        self.btn_fuse_hdr.setCursor(Qt.PointingHandCursor)
        self.btn_fuse_hdr.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_fuse_hdr.clicked.connect(self._on_fuse_hdr_clicked)
        hdr_layout.addWidget(self.btn_fuse_hdr)
        left_layout.addWidget(self.grp_hdr)

        self._setup_coronal_and_export_sections(left_layout, left_panel_layout, scroll_area, panel_content, splitter, left_panel)

        # -------------------------------------------------------------
        # 2. PANEL DERECHO: Toolbar Unificada + Canvas Interactivo
        # -------------------------------------------------------------
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.toolbar = ViewerToolbar(
            self,
            show_left_toggle=True,
            show_right_toggle=False,
            show_view_mode=False,
            show_composite_btn=False,
            show_clipping=False,
            show_zoom=True,
            show_magnifier=False,
        )
        self.toolbar.left_panel_toggled.connect(self.toggle_left_panel)
        from gui.widgets.viewer_toolbar import bind_collapsible_left_panel
        bind_collapsible_left_panel(self.splitter, self.left_panel, self.toolbar)

        # Botón Centrar Eclipse (Clic Canvas) en la barra
        self.btn_pick_center_tb = QPushButton("Clic Canvas")
        self.btn_pick_center_tb.setIcon(get_icon("crosshair", color=OVERLAY_WARN))
        self.btn_pick_center_tb.setCheckable(True)
        self.btn_pick_center_tb.setCursor(Qt.PointingHandCursor)
        self.btn_pick_center_tb.setToolTip("Haz clic en el canvas para situar el centro geométrico del eclipse")
        self.btn_pick_center_tb.toggled.connect(self._on_pick_center_tb_toggled)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_pick_center_tb)

        # Botón Guía Disco en la barra
        self.btn_toggle_guide_tb = QPushButton("Guía Disco")
        self.btn_toggle_guide_tb.setIcon(get_icon("target", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13))
        self.btn_toggle_guide_tb.setCheckable(True)
        self.btn_toggle_guide_tb.setChecked(True)
        self.btn_toggle_guide_tb.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_guide_tb.setToolTip("Muestra u oculta la circunferencia de referencia del limbo lunar/solar")
        self.btn_toggle_guide_tb.toggled.connect(self._on_toggle_guide_tb)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_toggle_guide_tb)

        # Botón Comparar A/B (Bypass Filtros Coronales)
        self.btn_bypass_tb = QPushButton("Comparar A/B")
        self.btn_bypass_tb.setIcon(get_icon("eye", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13))
        self.btn_bypass_tb.setCheckable(True)
        self.btn_bypass_tb.setChecked(False)
        self.btn_bypass_tb.setEnabled(False)
        self.btn_bypass_tb.setCursor(Qt.PointingHandCursor)
        self.btn_bypass_tb.setToolTip("Alterna instantáneamente entre el HDR Base (A) y la imagen con Filtros Coronales (B).\nAtajo: [Espacio] o [\\]")
        self.btn_bypass_tb.toggled.connect(self._on_bypass_tb_toggled)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_bypass_tb)

        # Botón Cortina Divisoria (Split-View Antes/Después)
        self.btn_split_view = QPushButton("Cortina")
        self.btn_split_view.setIcon(get_icon("split", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13))
        self.btn_split_view.setCheckable(True)
        self.btn_split_view.setChecked(False)
        self.btn_split_view.setEnabled(False)
        self.btn_split_view.setCursor(Qt.PointingHandCursor)
        self.btn_split_view.setToolTip(
            "Activa la cortina divisoria interactiva para comparar la Base HDR con los Filtros Coronales.\n"
            "Arrastra la línea divisoria con el ratón o haz doble clic para centrarla.\n"
            "Atajo: Y"
        )
        self.btn_split_view.toggled.connect(self._on_split_view_toggled)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_split_view)

        # Botón Orientación Cortina (Vertical / Horizontal)
        self.btn_split_orientation = QPushButton("Vertical")
        self.btn_split_orientation.setIcon(get_icon("sliders", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13))
        self.btn_split_orientation.setCursor(Qt.PointingHandCursor)
        self.btn_split_orientation.setEnabled(False)
        self.btn_split_orientation.setToolTip(
            "Alterna la orientación de la cortina divisoria:\n"
            "• Vertical: Izquierda ('Base HDR') / Derecha ('Filtros')\n"
            "• Horizontal: Arriba ('Base HDR') / Abajo ('Filtros')\n"
            "Atajo: Shift+Y"
        )
        self.btn_split_orientation.clicked.connect(self._on_toggle_split_orientation)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_split_orientation)

        self.toolbar.add_separator_before_stretch()

        # Badge de modo y estado a la derecha
        self.lbl_mode_badge = QLabel("● Modo: Solar (HDR)")
        self.lbl_mode_badge.setStyleSheet(
            f"background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 4px; padding: 2px 8px; color: {ACCENT_COBALT}; font-weight: bold; font-size: 12px;"
        )
        self.toolbar.add_widget(self.lbl_mode_badge)

        self.lbl_canvas_status = QLabel("Listo.")
        self.lbl_canvas_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.toolbar.add_widget(self.lbl_canvas_status)

        right_layout.addWidget(self.toolbar)

        self.canvas = EclipseCanvas(self)
        self.canvas.center_clicked.connect(self._on_center_picked)
        self.canvas.files_dropped.connect(self.add_bracketing_paths)
        self.toolbar.connect_canvas(self.canvas)
        right_layout.addWidget(self.canvas, 1)

        self.canvas_footer = CanvasFooterBar(self)
        self.progress_bar = self.canvas_footer.progress_bar
        right_layout.addWidget(self.canvas_footer)

        # Sincronizar botones de barra con los del panel
        self.btn_pick_center.toggled.connect(self._sync_pick_center_to_tb)
        self.chk_show_guide.toggled.connect(self._sync_guide_to_tb)

        splitter.addWidget(right_container)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 10)
        splitter.setSizes([520, 1400])

        main_layout.addWidget(splitter)

        # Atajos de teclado locales para el visor
        self.shortcut_f7 = QShortcut(QKeySequence(Qt.Key_F7), self)
        self.shortcut_f7.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_f7.activated.connect(lambda: self.toggle_left_panel())

        self.shortcut_bracket = QShortcut(QKeySequence(Qt.Key_BracketLeft), self)
        self.shortcut_bracket.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_bracket.activated.connect(lambda: self.toggle_left_panel())

        # Atajos de comparación A/B (Bypass rápido)
        self.shortcut_space = QShortcut(QKeySequence(Qt.Key_Space), self)
        self.shortcut_space.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_space.activated.connect(self._toggle_bypass_shortcut)

        self.shortcut_backslash = QShortcut(QKeySequence(Qt.Key_Backslash), self)
        self.shortcut_backslash.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_backslash.activated.connect(self._toggle_bypass_shortcut)

        # Atajos de Cortina Split-View
        self.shortcut_split = QShortcut(QKeySequence(Qt.Key_Y), self)
        self.shortcut_split.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_split.activated.connect(self._toggle_split_shortcut)

        self.shortcut_split_orientation = QShortcut(QKeySequence("Shift+Y"), self)
        self.shortcut_split_orientation.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_split_orientation.activated.connect(self._toggle_split_orientation_shortcut)
