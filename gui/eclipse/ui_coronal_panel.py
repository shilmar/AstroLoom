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



from gui.eclipse_worker import EclipseWorker, _dispatch_coronal_filter


class EclipseCoronalExportUiMixin:
    """Construcción de secciones de Filtros Coronales y Exportación para EclipseTab."""

    def _setup_coronal_and_export_sections(self, left_layout, left_panel_layout, scroll_area, panel_content, splitter, left_panel):
        # SECCIÓN 4: Filtros de Corona Solar
        self.grp_nrgf = CollapsibleSection("4. Filtros de Corona Solar", is_expanded=True, icon_name="sparkles")
        nrgf_layout = self.grp_nrgf.content_layout

        lbl_algo = QLabel("Algoritmo de Corona Solar:")
        lbl_algo.setStyleSheet(f"font-weight: bold; color: {TEXT_PRIMARY}; font-size: 12px;")
        nrgf_layout.addWidget(lbl_algo)

        self.combo_filter_algo = QComboBox()
        self.combo_filter_algo.addItems([
            "Steerable G2 (Freeman & Adelson) — Recomendado 2026",
            "MGN Multiescala (Morgan & Druckmüller)",
            "Gradiente Rotacional (Larson-Sekanina)",
            "Filtro SWAP (Misión PROBA2 / Seaton et al.)",
            "Polar Radial NRGF",
            "NAFE Difuso (Miloslav Druckmüller 2013)",
            "WOW Guiado Bilateral (Edge-Aware / Auchère et al.)",
            "FNRGF Azimutal de Fourier (Morgan & Druckmüller)"
        ])
        nrgf_layout.addWidget(self.combo_filter_algo)

        self.chk_detail_rings = QCheckBox("Normalización de detalle por anillos (anti-quemado en limbo)")
        self.chk_detail_rings.setChecked(True)
        self.chk_detail_rings.setToolTip(
            "Normaliza el detalle coronal anillo por anillo con mediana y MAD radiales continuas, "
            "evitando la saturación a blanco/negro puro cerca del limbo solar."
        )
        self.chk_detail_rings.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        nrgf_layout.addWidget(self.chk_detail_rings)

        self.chk_inner_limit = QCheckBox("Límite interno automático (proteger limbo, protuberancias y perlas)")
        self.chk_inner_limit.setChecked(True)
        self.chk_inner_limit.setToolTip(
            "Detecta desde los datos el borde blanco del limbo, protuberancias y perlas de Baily (AEL 1.5.0), "
            "limpia la neblina H-alfa del soporte de los filtros y preserva la base original sin halos."
        )
        self.chk_inner_limit.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        nrgf_layout.addWidget(self.chk_inner_limit)

        # 1. Contenedor Steerable G2
        self.container_steerable = QWidget()
        g2_box_layout = QVBoxLayout(self.container_steerable)
        g2_box_layout.setContentsMargins(0, 2, 0, 2)
        g2_box_layout.setSpacing(6)

        self.slider_blend_g2 = PrecisionSliderRow(
            title="Fuerza Steerable G2",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_blend_g2.setToolTip("Ponderación de la segunda derivada orientada analítica a lo largo del tensor de estructura coronal.")
        g2_box_layout.addWidget(self.slider_blend_g2)

        self.slider_reach_g2 = PrecisionSliderRow(
            title="Alcance Corona",
            min_val=12,
            max_val=50,
            default_val=35,
            scale=10.0,
            unit="x",
            decimals=1,
            label_width=135
        )
        g2_box_layout.addWidget(self.slider_reach_g2)
        nrgf_layout.addWidget(self.container_steerable)

        # 2. Contenedor MGN
        self.container_mgn = QWidget()
        mgn_box_layout = QVBoxLayout(self.container_mgn)
        mgn_box_layout.setContentsMargins(0, 2, 0, 2)
        mgn_box_layout.setSpacing(6)

        self.slider_blend = PrecisionSliderRow(
            title="Fuerza Detalle",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.lbl_blend_val = self.slider_blend.spin
        mgn_box_layout.addWidget(self.slider_blend)

        self.slider_mgn_k = PrecisionSliderRow(
            title="Contraste Local k",
            min_val=10,
            max_val=150,
            default_val=70,
            scale=100.0,
            unit="",
            decimals=2,
            label_width=135
        )
        mgn_box_layout.addWidget(self.slider_mgn_k)

        self.slider_mgn_gamma = PrecisionSliderRow(
            title="Compresión Gamma",
            min_val=15,
            max_val=40,
            default_val=28,
            scale=10.0,
            unit="",
            decimals=1,
            label_width=135
        )
        mgn_box_layout.addWidget(self.slider_mgn_gamma)

        self.slider_mgn_noise_floor = PrecisionSliderRow(
            title="Piso de Ruido (Fondo)",
            min_val=1,
            max_val=60,
            default_val=3,
            scale=1000.0,
            unit="",
            decimals=3,
            label_width=135
        )
        self.slider_mgn_noise_floor.setToolTip("Piso mínimo de dispersión en MGN. Un valor bajo preserva filamentos lejanos; un valor alto atenúa el grano del sensor.")
        mgn_box_layout.addWidget(self.slider_mgn_noise_floor)

        self.slider_mgn_chroma_denoise = PrecisionSliderRow(
            title="Denoise Croma (Color)",
            min_val=0,
            max_val=40,
            default_val=16,
            unit="px",
            decimals=0,
            label_width=135
        )
        self.slider_mgn_chroma_denoise.setToolTip("Suavizado espacial de crominancia. Elimina el grano de ruido coloreado del fondo sin afectar la nitidez de los filamentos.")
        mgn_box_layout.addWidget(self.slider_mgn_chroma_denoise)

        self.chk_mgn_unbiased = QCheckBox("Ajuste polinómico local orden 2 en bordes (anti-halos MGN)")
        self.chk_mgn_unbiased.setChecked(True)
        self.chk_mgn_unbiased.setToolTip(
            "Usa ajuste local cuadrático (AEL 1.5.0) en las escalas gaussianas junto a la máscara lunar/protuberancias "
            "para eliminar halos oscuros junto al limbo."
        )
        self.chk_mgn_unbiased.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        mgn_box_layout.addWidget(self.chk_mgn_unbiased)

        nrgf_layout.addWidget(self.container_mgn)
        self.container_mgn.setVisible(False)

        # 3. Contenedor Larson-Sekanina
        self.container_ls = QWidget()
        ls_box_layout = QVBoxLayout(self.container_ls)
        ls_box_layout.setContentsMargins(0, 2, 0, 2)
        ls_box_layout.setSpacing(6)

        row_ls_dtheta = QHBoxLayout()
        row_ls_dtheta.addWidget(QLabel("Ángulo Δθ:"))
        self.spin_ls_dtheta = QDoubleSpinBox()
        self.spin_ls_dtheta.setRange(0.2, 10.0)
        self.spin_ls_dtheta.setValue(1.0)
        self.spin_ls_dtheta.setSingleStep(0.2)
        self.spin_ls_dtheta.setSuffix("°")
        self.spin_ls_dtheta.setToolTip("Paso angular para el gradiente rotacional con interpolador de Keys (a = -0.5).")
        row_ls_dtheta.addWidget(self.spin_ls_dtheta)
        ls_box_layout.addLayout(row_ls_dtheta)

        self.chk_ls_prominences = QCheckBox("Proteger protuberancias H-alfa (anti-fantasmas)")
        self.chk_ls_prominences.setChecked(True)
        self.chk_ls_prominences.setToolTip("Enmascara el exceso cromático R/G en el limbo para evitar que protuberancias intensas creen réplicas oscuras.")
        self.chk_ls_prominences.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        ls_box_layout.addWidget(self.chk_ls_prominences)

        self.slider_blend_ls = PrecisionSliderRow(
            title="Fuerza Larson-Sek.",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=135
        )
        ls_box_layout.addWidget(self.slider_blend_ls)

        self.slider_reach_ls = PrecisionSliderRow(
            title="Alcance Corona",
            min_val=12,
            max_val=50,
            default_val=35,
            scale=10.0,
            unit="x",
            decimals=1,
            label_width=135
        )
        ls_box_layout.addWidget(self.slider_reach_ls)
        nrgf_layout.addWidget(self.container_ls)
        self.container_ls.setVisible(False)

        # 4. Contenedor SWAP
        self.container_swap = QWidget()
        swap_box_layout = QVBoxLayout(self.container_swap)
        swap_box_layout.setContentsMargins(0, 2, 0, 2)
        swap_box_layout.setSpacing(6)

        row_swap_win = QHBoxLayout()
        row_swap_win.addWidget(QLabel("Ventana angular ±:"))
        self.spin_swap_window = QDoubleSpinBox()
        self.spin_swap_window.setRange(3.0, 60.0)
        self.spin_swap_window.setValue(15.0)
        self.spin_swap_window.setSingleStep(1.0)
        self.spin_swap_window.setSuffix("°")
        self.spin_swap_window.setToolTip("Ventana angular para la mediana móvil a lo largo de cada círculo concéntrico polar (Seaton et al. 2023).")
        row_swap_win.addWidget(self.spin_swap_window)
        swap_box_layout.addLayout(row_swap_win)

        row_swap_c0 = QHBoxLayout()
        row_swap_c0.addWidget(QLabel("Compresión radial c0:"))
        self.spin_swap_c0 = QDoubleSpinBox()
        self.spin_swap_c0.setRange(0.1, 1.5)
        self.spin_swap_c0.setValue(0.75)
        self.spin_swap_c0.setSingleStep(0.05)
        self.spin_swap_c0.setToolTip("Factor de potencia radial reducida c0 (estándar PROBA2 = 0.75).")
        row_swap_c0.addWidget(self.spin_swap_c0)
        swap_box_layout.addLayout(row_swap_c0)

        self.slider_blend_swap = PrecisionSliderRow(
            title="Mezcla con Original",
            min_val=0,
            max_val=100,
            default_val=100,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_blend_swap.setToolTip("100% = Representación completa autónoma SWAP (visión satelital); valores inferiores fusionan con la imagen base.")
        swap_box_layout.addWidget(self.slider_blend_swap)
        nrgf_layout.addWidget(self.container_swap)
        self.container_swap.setVisible(False)

        # 5. Contenedor NRGF
        self.container_nrgf = QWidget()
        nrgf_box_layout = QVBoxLayout(self.container_nrgf)
        nrgf_box_layout.setContentsMargins(0, 2, 0, 2)
        nrgf_box_layout.setSpacing(6)

        row_bin = QHBoxLayout()
        row_bin.addWidget(QLabel("Ancho anillo radial:"))
        self.spin_bin_px = QDoubleSpinBox()
        self.spin_bin_px.setRange(0.5, 20.0)
        self.spin_bin_px.setValue(2.0)
        self.spin_bin_px.setSingleStep(0.5)
        self.spin_bin_px.setSuffix(" px")
        row_bin.addWidget(self.spin_bin_px)
        nrgf_box_layout.addLayout(row_bin)

        row_nrgf_mode = QHBoxLayout()
        self.rb_robust = QRadioButton("Mediana (MAD)")
        self.rb_robust.setChecked(True)
        self.rb_mean = QRadioButton("Media Gauss")
        row_nrgf_mode.addWidget(self.rb_robust)
        row_nrgf_mode.addWidget(self.rb_mean)
        nrgf_box_layout.addLayout(row_nrgf_mode)

        self.slider_reach = PrecisionSliderRow(
            title="Alcance Corona",
            min_val=12,
            max_val=50,
            default_val=35,
            scale=10.0,
            unit="x",
            decimals=1,
            label_width=135
        )
        self.lbl_reach_val = self.slider_reach.spin
        nrgf_box_layout.addWidget(self.slider_reach)

        self.slider_blend_nrgf = PrecisionSliderRow(
            title="Fuerza NRGF",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=135
        )
        nrgf_box_layout.addWidget(self.slider_blend_nrgf)

        self.chk_nrgf_chain = QCheckBox("Encadenamiento angular (anti-halos en bordes)")
        self.chk_nrgf_chain.setChecked(True)
        self.chk_nrgf_chain.setToolTip("Encadena perfiles radiales sobre sectores angulares comunes, eliminando saltos cuando el sensor o la Luna recortan el campo.")
        nrgf_box_layout.addWidget(self.chk_nrgf_chain)

        nrgf_layout.addWidget(self.container_nrgf)
        self.container_nrgf.setVisible(False)

        # 6. Contenedor NAFE (Druckmüller 2013)
        self.container_nafe = QWidget()
        nafe_box_layout = QVBoxLayout(self.container_nafe)
        nafe_box_layout.setContentsMargins(0, 2, 0, 2)
        nafe_box_layout.setSpacing(6)

        row_nafe_sigma = QHBoxLayout()
        row_nafe_sigma.addWidget(QLabel("Compuerta de Ruido σ:"))
        self.spin_nafe_sigma = QDoubleSpinBox()
        self.spin_nafe_sigma.setRange(0.001, 0.5)
        self.spin_nafe_sigma.setValue(0.035)
        self.spin_nafe_sigma.setSingleStep(0.005)
        self.spin_nafe_sigma.setDecimals(4)
        self.spin_nafe_sigma.setToolTip("Dispersión gaussiana σ sobre el eje de intensidad (12x ruido medido en corona exterior).")
        row_nafe_sigma.addWidget(self.spin_nafe_sigma)
        nafe_box_layout.addLayout(row_nafe_sigma)

        self.chk_nafe_overlay = QCheckBox("Modo de fusión Overlay (capa estándar 09 NAFE)")
        self.chk_nafe_overlay.setChecked(True)
        self.chk_nafe_overlay.setToolTip("Aplica la ecualización difusa E en modo de fusión Overlay fotométrico.")
        nafe_box_layout.addWidget(self.chk_nafe_overlay)

        self.slider_blend_nafe = PrecisionSliderRow(
            title="Opacidad NAFE",
            min_val=0,
            max_val=100,
            default_val=79,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_blend_nafe.setToolTip("Opacidad de capa (79% por defecto en modo Overlay).")
        nafe_box_layout.addWidget(self.slider_blend_nafe)
        nrgf_layout.addWidget(self.container_nafe)
        self.container_nafe.setVisible(False)

        # 7. Contenedor WOW Bilateral Guiado
        self.container_wow = QWidget()
        wow_box_layout = QVBoxLayout(self.container_wow)
        wow_box_layout.setContentsMargins(0, 2, 0, 2)
        wow_box_layout.setSpacing(6)

        row_wow_scales = QHBoxLayout()
        row_wow_scales.addWidget(QLabel("Escalas à-trous B3:"))
        self.spin_wow_scales = QSpinBox()
        self.spin_wow_scales.setRange(3, 8)
        self.spin_wow_scales.setValue(7)
        self.spin_wow_scales.setToolTip("Número de escalas de descomposición wavelet B3 (estándar = 7).")
        row_wow_scales.addWidget(self.spin_wow_scales)
        wow_box_layout.addLayout(row_wow_scales)

        self.chk_wow_guided = QCheckBox("Ponderación guiada (previene inversión de signo, Issue #4)")
        self.chk_wow_guided.setChecked(True)
        self.chk_wow_guided.setToolTip("Calcula los pesos bilaterales a partir de la guía desacoplada, preservando la polaridad de las ondas finas.")
        wow_box_layout.addWidget(self.chk_wow_guided)

        self.slider_blend_wow = PrecisionSliderRow(
            title="Mezcla WOW",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_blend_wow.setToolTip("Porcentaje de mezcla en modo Overlay sobre la corona base.")
        wow_box_layout.addWidget(self.slider_blend_wow)
        nrgf_layout.addWidget(self.container_wow)
        self.container_wow.setVisible(False)

        # 8. Contenedor FNRGF (Morgan, Habbal & Woo 2006)
        self.container_fnrgf = QWidget()
        fnrgf_box_layout = QVBoxLayout(self.container_fnrgf)
        fnrgf_box_layout.setContentsMargins(0, 2, 0, 2)
        fnrgf_box_layout.setSpacing(6)

        row_fnrgf_order = QHBoxLayout()
        row_fnrgf_order.addWidget(QLabel("Orden armónicos Fourier (N):"))
        self.spin_fnrgf_order = QSpinBox()
        self.spin_fnrgf_order.setRange(1, 8)
        self.spin_fnrgf_order.setValue(4)
        self.spin_fnrgf_order.setToolTip("Número de armónicos azimutales N (default 4: modela componente dipolar, cuadrupolar y sextupolar de streamers).")
        row_fnrgf_order.addWidget(self.spin_fnrgf_order)
        fnrgf_box_layout.addLayout(row_fnrgf_order)

        self.slider_blend_fnrgf = PrecisionSliderRow(
            title="Fuerza FNRGF",
            min_val=0,
            max_val=100,
            default_val=55,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_blend_fnrgf.setToolTip("Mezcla con la imagen base (55% = estándar de microcontraste armónico).")
        fnrgf_box_layout.addWidget(self.slider_blend_fnrgf)

        self.slider_reach_fnrgf = PrecisionSliderRow(
            title="Alcance Corona",
            min_val=12,
            max_val=50,
            default_val=35,
            scale=10.0,
            unit="x",
            decimals=1,
            label_width=135
        )
        fnrgf_box_layout.addWidget(self.slider_reach_fnrgf)
        nrgf_layout.addWidget(self.container_fnrgf)
        self.container_fnrgf.setVisible(False)

        self.combo_filter_algo.currentIndexChanged.connect(self._on_filter_algo_changed)

        self.chk_highpass = QCheckBox("Realce de hilos finos (filtro bilateral tangencial)")
        self.chk_highpass.setChecked(False)
        self.chk_highpass.setToolTip("Realce tangencial complementario (recomendado principalmente para NRGF; en MGN es opcional ya que MGN extrae filamentos nativamente).")
        nrgf_layout.addWidget(self.chk_highpass)

        self.slider_hp = PrecisionSliderRow(
            title="Nitidez Hilos",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.lbl_hp_val = self.slider_hp.spin  # compatibilidad
        nrgf_layout.addWidget(self.slider_hp)

        self.chk_dark_structure = QCheckBox("Realce de estructuras oscuras (cavidades y canales)")
        self.chk_dark_structure.setChecked(False)
        self.chk_dark_structure.setToolTip("Aísla y profundiza cavidades coronales, canales de filamentos y valles de absorción inter-streamer mediante descomposición multiescala B3 y transferencia racional MTF.")
        nrgf_layout.addWidget(self.chk_dark_structure)

        self.slider_dark_amount = PrecisionSliderRow(
            title="Fuerza Cavidades",
            min_val=0,
            max_val=100,
            default_val=40,
            unit="%",
            decimals=0,
            label_width=135
        )
        self.slider_dark_amount.setToolTip("Intensidad de realce y oscurecimiento selectivo de cavidades y valles coronales.")
        nrgf_layout.addWidget(self.slider_dark_amount)

        self.chk_dark_protect_prom = QCheckBox("Proteger protuberancias en cavidades")
        self.chk_dark_protect_prom.setChecked(True)
        self.chk_dark_protect_prom.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.chk_dark_protect_prom.setToolTip("Evita que las protuberancias de hidrógeno alfa sean atenuadas por el realce de estructuras oscuras.")
        nrgf_layout.addWidget(self.chk_dark_protect_prom)

        self.chk_proxy_preview = QCheckBox("Previsualización rápida Proxy 50% (4x más veloz)")
        self.chk_proxy_preview.setChecked(True)
        self.chk_proxy_preview.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.chk_proxy_preview.setToolTip(
            "Ejecuta los filtros coronales sobre una matriz proxy al 50% para previsualizar y calibrar "
            "deslizadores con máxima fluidez. Pulsa 'RENDER FINAL 1:1' para procesar la resolución nativa completa."
        )
        self.chk_proxy_preview.toggled.connect(self._on_proxy_preview_toggled)
        nrgf_layout.addWidget(self.chk_proxy_preview)

        self.btn_apply_filters = QPushButton("APLICAR FILTROS (VISTA PREVIA 50%)")
        self.btn_apply_filters.setIcon(get_icon("sparkles"))
        self.btn_apply_filters.setFixedHeight(34)
        self.btn_apply_filters.setCursor(Qt.PointingHandCursor)
        self.btn_apply_filters.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_apply_filters.clicked.connect(self._on_apply_filters_btn_clicked)
        nrgf_layout.addWidget(self.btn_apply_filters)

        self.btn_render_full = QPushButton("RENDER FINAL 1:1 (RESOLUCIÓN COMPLETA)")
        self.btn_render_full.setIcon(get_icon("zap"))
        self.btn_render_full.setFixedHeight(34)
        self.btn_render_full.setCursor(Qt.PointingHandCursor)
        self.btn_render_full.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_render_full.setToolTip("Aplica los filtros coronales a resolución completa 1:1 sobre la matriz nativa de 32 bits.")
        self.btn_render_full.clicked.connect(self._on_render_full_clicked)
        nrgf_layout.addWidget(self.btn_render_full)

        lbl_credits = QLabel(
            "✦ Algoritmos de corona inspirados en las investigaciones de M. Druckmüller y "
            "la librería Agentic-Eclipse-Library de Pere Guerra (PeterWar)."
        )
        lbl_credits.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; font-style: italic; padding: 4px 2px;")
        lbl_credits.setWordWrap(True)
        lbl_credits.setToolTip(
            "Multi-scale Gaussian Normalization (MGN), balance de blancos coronal y "
            "denoise cromático basados en Agentic-Eclipse-Library (https://github.com/PeterWar/Agentic-Eclipse-Library)."
        )
        nrgf_layout.addWidget(lbl_credits)

        left_layout.addWidget(self.grp_nrgf)

        # SECCIÓN 5: Exportación y Acabado
        self.sec_export = CollapsibleSection("5. Exportación y Acabado", is_expanded=True, icon_name="save")
        export_layout = self.sec_export.content_layout

        btn_row_exp = QHBoxLayout()
        btn_row_exp.setSpacing(6)

        self.btn_save_image = ExportSplitButton(
            text="Guardar...",
            on_master_export=self._on_save_image_clicked,
            on_web_export=self._on_export_web_clicked,
            style="secondary",
            parent=self
        )
        self.btn_save_image.setup_standard_menu(
            on_format_export=lambda fmt: self._on_save_image_clicked(force_format=fmt),
            psd_label="Guardar Multicapa (PSD)..."
        )
        self.btn_save_image.setFixedHeight(36)
        self.btn_save_image.setToolTip(
            "Guarda la imagen procesada en disco.\n"
            "• Clic principal: Formatos maestros (TIFF 16/32-bit, PSD multicapa coronal, PNG, JPEG directo).\n"
            "• Desplegable (▼) o Ctrl+Alt+W: Acceso directo a formatos y Exportar para Web / Redes Sociales (sRGB 8-bit, Lanczos, WebP/JPEG/PNG)."
        )

        # Aliases para compatibilidad interna
        self.btn_save_tiff = self.btn_save_image
        self.btn_save_tiff_16 = self.btn_save_image
        self.btn_save_tiff_32 = self.btn_save_image
        self.btn_export_psd = self.btn_save_image

        # Enlace directo al Revelador (Multicapa Coronal / Base) en línea junto a Guardar
        self.btn_send_coronal_stack_to_dev = QPushButton("Enviar al Revelador")
        self.btn_send_coronal_stack_to_dev.setIcon(get_icon("sliders", size=13, color=ACCENT_COBALT))
        self.btn_send_coronal_stack_to_dev.setFixedHeight(36)
        self.btn_send_coronal_stack_to_dev.setCursor(Qt.PointingHandCursor)
        self.btn_send_coronal_stack_to_dev.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_send_coronal_stack_to_dev.setToolTip(
            "Transfiere la imagen base HDR junto con los filtros coronales seleccionados "
            "(MGN, WOW, NAFE, NRGF, etc.) como capas ráster independientes con modos de fusión al Revelador "
            "(o la imagen base directamente si no se eligen capas adicionales)."
        )
        self.btn_send_coronal_stack_to_dev.clicked.connect(self._on_send_coronal_stack_clicked)

        # Alias para compatibilidad hacia atrás
        self.btn_send_to_dev = self.btn_send_coronal_stack_to_dev

        btn_row_exp.addWidget(self.btn_save_image, 1)
        btn_row_exp.addWidget(self.btn_send_coronal_stack_to_dev, 1)
        export_layout.addLayout(btn_row_exp)

        left_layout.addWidget(self.sec_export)

        scroll_area.setWidget(panel_content)
        left_panel_layout.addWidget(scroll_area, stretch=1)

        self.splitter = splitter
        self.left_panel = left_panel
        splitter.addWidget(left_panel)
