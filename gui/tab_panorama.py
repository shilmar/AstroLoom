# gui/tab_panorama.py
"""
gui/tab_panorama.py - Pestaña dedicada a la Composición Panorámica y Mosaicos Nocturnos (Nightscape Stitcher).

Integra:
1. Ingesta de paneles con tabla interactiva Drag & Drop, extracción EXIF de focal y marcas temporales.
2. Soporte nativo multifila (multi-row 2D) con auto-detección por grafo o cuadrícula asistida M x N.
3. Proyecciones cartográficas: Cilíndrica, Esférica y Plana.
4. Ajustes astro (pre-realce CLAHE para cielo/tierra, compensación de ganancia, corrección de horizonte).
5. Fusión multibanda laplaciana y auto-recorte por rectángulo máximo inscrito.
6. Lienzo interactivo acelerado con zoom por rueda centrado en puntero, paneo por arrastre y conmutador de recorte.
7. Exportación en TIFF 16-bit / 32-bit float y enlace directo con el Revelador / Editor.
"""

import os
import time
import tempfile
from typing import Optional, List, Tuple, Dict, Any

import cv2
import numpy as np
import tifffile
from PySide6.QtCore import Qt, QThread, Signal, QPointF, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QBrush, QCursor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QFileDialog, QMessageBox, QSlider, QComboBox,
    QCheckBox, QSpinBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QProgressBar, QScrollArea, QSplitter, QFrame, QSizePolicy,
    QApplication, QLineEdit, QTextEdit, QPlainTextEdit
)

from core.panorama import (
    PanoramaSettings,
    resolve_max_canvas_limits,
    PanoramaResult,
    PanoramaPanelMetadata,
    extract_panel_metadata,
    stitch_nightscape_panorama,
    stack_and_stitch_nightscape_panorama,
    group_panel_paths,
    estimate_series_vignetting,
    save_panorama_session,
    load_panorama_session
)
from core.icc_manager import save_tiff_with_icc
from core.log_hub import log_hub
from gui.widgets.viewer_toolbar import ViewerToolbar, CanvasFooterBar
from gui.widgets.lens_profile_widget import LensProfileWidget
from gui.widgets.drop_widgets import DropTableWidget, collect_image_files_from_mime, SUPPORTED_IMAGE_EXTENSIONS
from gui.theme import (
    ACCENT_COBALT, BG_CANVAS, BG_CARD, BG_HOVER, BORDER_BASE, CHART_GREEN, ON_PRIMARY, OVERLAY_GUIDE, STATUS_INFO, STYLE_CANCEL_ACTIVE, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, STYLE_TRANSFER_BTN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, apply_compact_table_style
)
from gui.icons import get_icon, get_svg_pixmap, ICON_COLOR_DEFAULT, ICON_COLOR_ACTIVE, ICON_COLOR_ACCENT
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.precision_slider import PrecisionSliderRow
from gui.widgets.export_button import ExportSplitButton


class MetadataExtractWorker(QThread):
    """Hilo de trabajo en segundo plano para leer metadatos EXIF sin congelar la UI."""
    panel_ready = Signal(int, object)   # (index, PanoramaPanelMetadata)
    all_finished = Signal()

    def __init__(self, filepaths: List[str]):
        super().__init__()
        self.filepaths = filepaths

    def run(self):
        for idx, p in enumerate(self.filepaths):
            try:
                meta = extract_panel_metadata(p, idx)
                self.panel_ready.emit(idx, meta)
            except Exception:
                pass
        self.all_finished.emit()


from gui.base_worker import BaseCancelableWorker, stop_qthreads_on


class PanoramaStitchWorker(BaseCancelableWorker):
    """Hilo de procesamiento en segundo plano para el apilado y cosido de panorámica."""
    progress = Signal(int, str)
    task_finished = Signal(object)
    cancelled = Signal()
    error = Signal(str)

    def __init__(
        self,
        panel_paths: List[str],
        settings: PanoramaSettings,
        grouped_panels: Optional[List[List[str]]] = None
    ):
        super().__init__()
        self.panel_paths = panel_paths
        self.settings = settings
        self.grouped_panels = grouped_panels

    def run(self):
        try:
            if self.settings.burst_stacking and self.grouped_panels and len(self.grouped_panels) >= 2:
                result = stack_and_stitch_nightscape_panorama(
                    self.grouped_panels,
                    self.settings,
                    progress_callback=self.progress.emit,
                    abort_flag=lambda: self._is_cancelled
                )
            else:
                result = stitch_nightscape_panorama(
                    self.panel_paths,
                    self.settings,
                    progress_callback=self.progress.emit,
                    abort_flag=lambda: self._is_cancelled
                )
            if self._is_cancelled:
                self.cancelled.emit()
            else:
                self.task_finished.emit(result)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:
            if self._is_cancelled:
                self.cancelled.emit()
            else:
                self.error.emit(str(e))


class PanoramaInteractiveCanvas(QWidget):
    """
    Lienzo interactivo acelerado para previsualizar panorámicas con zoom 1:1,
    paneo dinámico por arrastre y alternancia entre vista completa y vista auto-recortada.
    """
    zoom_changed = Signal(float)
    files_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(f"background: {BG_CANVAS}; border: 1px solid {BORDER_BASE}; border-radius: 4px;")

        self._pixmap_full: Optional[QPixmap] = None
        self._pixmap_cropped: Optional[QPixmap] = None
        self._show_cropped: bool = True
        self._crop_rect: Optional[Tuple[int, int, int, int]] = None

        self._zoom: float = 1.0
        self._pan_offset: QPointF = QPointF(0, 0)
        self._is_panning: bool = False
        self._drag_start: QPointF = QPointF(0, 0)
        self._fit_to_view: bool = True
        self.placeholder_text: str = (
            "Arrastra las tomas de tu serie panorámica aquí\n"
            "o pulsa 'Añadir Archivos' en el panel izquierdo."
        )

    def set_image(
        self,
        full_rgb: Optional[np.ndarray],
        crop_rect: Optional[Tuple[int, int, int, int]] = None
    ):
        if full_rgb is None:
            self._pixmap_full = None
            self._pixmap_cropped = None
            self._crop_rect = None
            self.update()
            return

        # Generar QPixmap para imagen completa
        u8_full = np.ascontiguousarray((np.clip(full_rgb, 0.0, 1.0) * 255.0).astype(np.uint8))
        hf, wf = u8_full.shape[:2]
        qimg_full = QImage(u8_full.data, wf, hf, 3 * wf, QImage.Format_RGB888)
        self._pixmap_full = QPixmap.fromImage(qimg_full)
        self._crop_rect = crop_rect

        # Generar QPixmap para imagen recortada si existe
        if crop_rect is not None:
            rx, ry, rw, rh = crop_rect
            rx = max(0, min(wf - 1, int(rx)))
            ry = max(0, min(hf - 1, int(ry)))
            rw = max(1, min(wf - rx, int(rw)))
            rh = max(1, min(hf - ry, int(rh)))
            u8_crop = np.ascontiguousarray(u8_full[ry:ry+rh, rx:rx+rw])
            qimg_crop = QImage(u8_crop.data, rw, rh, 3 * rw, QImage.Format_RGB888)
            self._pixmap_cropped = QPixmap.fromImage(qimg_crop)
        else:
            self._pixmap_cropped = None

        if self._fit_to_view:
            self.fit_view()
        else:
            self.update()

    def set_placeholder(self, text: str):
        self.placeholder_text = text
        self._pixmap_full = None
        self._pixmap_cropped = None
        self.update()

    def set_show_cropped(self, show_cropped: bool):
        self._show_cropped = show_cropped
        if self._fit_to_view:
            self.fit_view()
        else:
            self.update()

    def _active_pixmap(self) -> Optional[QPixmap]:
        if self._show_cropped and self._pixmap_cropped is not None:
            return self._pixmap_cropped
        return self._pixmap_full

    def fit_view(self):
        self._fit_to_view = True
        pm = self._active_pixmap()
        if pm is None or pm.isNull():
            self._zoom = 1.0
            self._pan_offset = QPointF(0, 0)
            self.update()
            self.zoom_changed.emit(self._zoom)
            return

        vw = max(50, self.width() - 30)
        vh = max(50, self.height() - 30)
        pw = pm.width()
        ph = pm.height()

        scale_w = vw / float(pw)
        scale_h = vh / float(ph)
        self._zoom = min(scale_w, scale_h, 1.5)
        rendered_w = pw * self._zoom
        rendered_h = ph * self._zoom
        self._pan_offset = QPointF((self.width() - rendered_w) / 2.0, (self.height() - rendered_h) / 2.0)
        self.update()
        self.zoom_changed.emit(self._zoom)

    def set_zoom_100(self):
        self._fit_to_view = False
        self._zoom = 1.0
        pm = self._active_pixmap()
        if pm:
            cx = (self.width() - pm.width()) / 2.0
            cy = (self.height() - pm.height()) / 2.0
            self._pan_offset = QPointF(cx, cy)
        self.update()
        self.zoom_changed.emit(self._zoom)

    def zoom_by(self, factor: float):
        self._fit_to_view = False
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        self._zoom_at(factor, center)

    def _zoom_at(self, factor: float, center_pos: QPointF):
        old_zoom = self._zoom
        new_zoom = np.clip(old_zoom * factor, 0.02, 16.0)
        if abs(new_zoom - old_zoom) < 1e-4:
            return

        # Ajuste de desplazamiento para mantener el centro del puntero
        self._pan_offset = center_pos - (center_pos - self._pan_offset) * (new_zoom / old_zoom)
        self._zoom = new_zoom
        self.update()
        self.zoom_changed.emit(self._zoom)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.25 if delta > 0 else (1.0 / 1.25)
        self._fit_to_view = False
        self._zoom_at(factor, event.position())

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._is_panning = True
            self._drag_start = event.position() - self._pan_offset
            self.setCursor(QCursor(Qt.ClosedHandCursor))

    def mouseMoveEvent(self, event):
        if self._is_panning:
            self._fit_to_view = False
            self._pan_offset = event.position() - self._drag_start
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._is_panning = False
            self.setCursor(QCursor(Qt.ArrowCursor))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_to_view:
            self.fit_view()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = collect_image_files_from_mime(event.mimeData())
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        pm = self._active_pixmap()
        if pm is None or pm.isNull():
            painter.setPen(QColor(TEXT_MUTED))
            font = QFont()
            font.setPointSize(12)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, self.placeholder_text)
            return

        rw = pm.width() * self._zoom
        rh = pm.height() * self._zoom
        target_rect = QRectF(self._pan_offset.x(), self._pan_offset.y(), rw, rh)

        painter.drawPixmap(target_rect.toRect(), pm)

        # Si mostramos la imagen completa y hay un rectángulo de recorte, dibujar la guía
        if not self._show_cropped and self._crop_rect is not None and self._pixmap_full is not None:
            rx, ry, cw, ch = self._crop_rect
            crop_screen_x = self._pan_offset.x() + rx * self._zoom
            crop_screen_y = self._pan_offset.y() + ry * self._zoom
            crop_screen_w = cw * self._zoom
            crop_screen_h = ch * self._zoom

            pen = QPen(QColor(CHART_GREEN), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(QRectF(crop_screen_x, crop_screen_y, crop_screen_w, crop_screen_h))


class PanoramaTab(QWidget):
    """
    Pestaña Principal del Módulo de Panorámicas y Mosaicos Nocturnos.
    """
    export_to_developer = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.panels_metadata: List[PanoramaPanelMetadata] = []
        self.current_result: Optional[PanoramaResult] = None
        self._stitch_worker: Optional[PanoramaStitchWorker] = None
        self._meta_worker: Optional[MetadataExtractWorker] = None
        self._last_progress_msg: str = ""
        self._is_draft_active: bool = False

        self._setup_ui()

    def log(self, message: str) -> None:
        """Registra un evento del módulo de Panorámicas en el Registro de Actividad."""
        log_hub.log("Panorámicas", message)

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(True)

        # =========================================================
        # PANEL IZQUIERDO: CONTROLES EN ÁREA DE DESPLAZAMIENTO
        # =========================================================
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(340)
        scroll_area.setFrameShape(QFrame.NoFrame)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(4, 4, 8, 4)
        left_layout.setSpacing(4)

        # --- SECCIÓN 1: INGESTA DE PANELES ---
        self.sec_ingest = CollapsibleSection("1. Ingesta de Paneles / Teselas", is_expanded=True, icon_name="camera")
        ingest_layout = self.sec_ingest.content_layout
        ingest_layout.setSpacing(6)

        sess_bar = QHBoxLayout()
        self.btn_save_sess = QPushButton("Guardar Sesión")
        self.btn_save_sess.setIcon(get_icon("save", color=TEXT_SECONDARY))
        self.btn_save_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_sess = QPushButton("Cargar Sesión")
        self.btn_load_sess.setIcon(get_icon("folder", color=TEXT_SECONDARY))
        self.btn_load_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        sess_bar.addWidget(self.btn_save_sess)
        sess_bar.addWidget(self.btn_load_sess)
        ingest_layout.addLayout(sess_bar)

        btn_bar = QHBoxLayout()
        self.btn_add_files = QPushButton("Añadir Tomas")
        self.btn_add_files.setIcon(get_icon("plus", color=TEXT_SECONDARY))
        self.btn_add_files.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_add_dir = QPushButton("Carpeta")
        self.btn_add_dir.setIcon(get_icon("folder", color=TEXT_SECONDARY))
        self.btn_add_dir.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_remove = QPushButton("Quitar")
        self.btn_remove.setIcon(get_icon("x", color=TEXT_SECONDARY))
        self.btn_remove.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear = QPushButton("Limpiar")
        self.btn_clear.setIcon(get_icon("trash", color=TEXT_SECONDARY))
        self.btn_clear.setStyleSheet(STYLE_SECONDARY_BTN)
        btn_bar.addWidget(self.btn_add_files)
        btn_bar.addWidget(self.btn_add_dir)
        btn_bar.addWidget(self.btn_remove)
        btn_bar.addWidget(self.btn_clear)
        ingest_layout.addLayout(btn_bar)

        # Tabla de paneles con Drag & Drop
        self.table_panels = DropTableWidget()
        self.table_panels.setColumnCount(6)
        self.table_panels.setHorizontalHeaderLabels(["Usar", "#", "Archivo", "Hora", "Focal", "Resolución"])
        self.table_panels.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table_panels.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_panels.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table_panels.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table_panels.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table_panels.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table_panels.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_panels.setAlternatingRowColors(True)
        self.table_panels.setMinimumHeight(180)
        apply_compact_table_style(self.table_panels)
        ingest_layout.addWidget(self.table_panels)

        # Botones de ordenación
        order_bar = QHBoxLayout()
        self.btn_up = QPushButton("Subir")
        self.btn_up.setIcon(get_icon("chevron_up", color=TEXT_SECONDARY))
        self.btn_up.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_down = QPushButton("Bajar")
        self.btn_down.setIcon(get_icon("chevron_down", color=TEXT_SECONDARY))
        self.btn_down.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_sort_time = QPushButton("Ordenar por Hora")
        self.btn_sort_time.setIcon(get_icon("refresh", color=TEXT_SECONDARY))
        self.btn_sort_time.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_blink = QPushButton("Visor Blink")
        self.btn_blink.setIcon(get_icon("eye", color=TEXT_SECONDARY))
        self.btn_blink.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_blink.setToolTip("Abre el visor interactivo Blink para revisar paneles y cribar con teclado (X/P)")
        order_bar.addWidget(self.btn_up)
        order_bar.addWidget(self.btn_down)
        order_bar.addWidget(self.btn_sort_time)
        order_bar.addWidget(self.btn_blink)
        ingest_layout.addLayout(order_bar)

        self.lbl_ingest_summary = QLabel("0 paneles cargados.")
        self.lbl_ingest_summary.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        ingest_layout.addWidget(self.lbl_ingest_summary)

        # Controles de Modo Ráfaga / Apilar por tesela
        self.box_burst = QGroupBox("Modo Ráfaga / Apilado Previo por Tesela")
        self.box_burst.setCheckable(True)
        self.box_burst.setChecked(False)
        self.box_burst.setStyleSheet(
            f"QGroupBox {{ font-weight: bold; color: {TEXT_PRIMARY}; margin-top: 8px; padding-top: 8px; background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 6px; }}"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 1px 6px; }"
        )

        burst_layout = QVBoxLayout(self.box_burst)
        burst_layout.setContentsMargins(6, 6, 6, 4)
        burst_layout.setSpacing(4)

        row_burst_cfg = QHBoxLayout()
        row_burst_cfg.addWidget(QLabel("Tomas/tesela:"))
        self.combo_burst_count = QComboBox()
        self.combo_burst_count.addItem("2 tomas", 2)
        self.combo_burst_count.addItem("3 tomas", 3)
        self.combo_burst_count.addItem("4 tomas", 4)
        self.combo_burst_count.addItem("5 tomas", 5)
        self.combo_burst_count.addItem("6 tomas", 6)
        self.combo_burst_count.addItem("8 tomas", 8)
        self.combo_burst_count.addItem("9 tomas", 9)
        self.combo_burst_count.addItem("10 tomas", 10)
        self.combo_burst_count.addItem("Auto (Por tiempo)", 0)
        row_burst_cfg.addWidget(self.combo_burst_count)

        row_burst_cfg.addWidget(QLabel("Montura:"))
        self.combo_mount_mode = QComboBox()
        self.combo_mount_mode.addItem("Trípode Fijo", "tripod")
        self.combo_mount_mode.addItem("Star Tracker", "tracker")
        row_burst_cfg.addWidget(self.combo_mount_mode)
        burst_layout.addLayout(row_burst_cfg)

        self.chk_auto_mask = QCheckBox("Separar Cielo/Suelo (Auto-Máscara IA)")
        self.chk_auto_mask.setChecked(False)
        self.chk_auto_mask.setToolTip("Aísla el horizonte automáticamente para congelar el suelo y evitar trazas o ramas fantasma.")
        burst_layout.addWidget(self.chk_auto_mask)

        ingest_layout.addWidget(self.box_burst)

        left_layout.addWidget(self.sec_ingest)

        # --- SECCIÓN 2: DISPOSICIÓN Y GEOMETRÍA ---
        self.sec_geo = CollapsibleSection("2. Disposición y Geometría", is_expanded=True, icon_name="compass")
        geo_layout = self.sec_geo.content_layout
        geo_layout.setSpacing(6)

        # Modo de solapamiento
        geo_layout.addWidget(QLabel("Modo de Disposición / Cuadrícula:"))
        self.combo_layout_mode = QComboBox()
        self.combo_layout_mode.addItem("Auto 2D (Grafo de Conectividad Multifila - Recomendado)", "auto")
        self.combo_layout_mode.addItem("Matriz Regular M x N (Asistente de Cuadrícula)", "grid")
        geo_layout.addWidget(self.combo_layout_mode)

        # Configuración de matriz M x N (oculta/visible según modo)
        self.box_matrix = QWidget()
        matrix_layout = QHBoxLayout(self.box_matrix)
        matrix_layout.setContentsMargins(0, 0, 0, 0)
        matrix_layout.addWidget(QLabel("Filas (M):"))
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(1, 20)
        self.spin_rows.setValue(1)
        matrix_layout.addWidget(self.spin_rows)

        matrix_layout.addWidget(QLabel("Columnas (N):"))
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 50)
        self.spin_cols.setValue(3)
        matrix_layout.addWidget(self.spin_cols)
        self.box_matrix.setVisible(False)
        geo_layout.addWidget(self.box_matrix)

        # Proyección cartográfica
        geo_layout.addWidget(QLabel("Proyección Cartográfica:"))
        self.combo_projection = QComboBox()
        self.combo_projection.addItem("Esférica (Paisajes nocturnos, gran angular y Vía Láctea - Recomendado)", "spherical")
        self.combo_projection.addItem("Estereográfica (Arco Vía Láctea natural, estrellas redondas)", "stereographic")
        self.combo_projection.addItem("Mercator (Horizonte y árboles verticales rectos)", "mercator")
        self.combo_projection.addItem("Panini (Gran angular natural sin aplastar bordes)", "paniniA2B1")
        self.combo_projection.addItem("Cilíndrica (Panoramas horizontales estándar)", "cylindrical")
        self.combo_projection.addItem("Plana / Rectilínea (Mosaicos pequeños y teleobjetivo)", "plane")
        geo_layout.addWidget(self.combo_projection)

        # Focal
        focal_bar = QHBoxLayout()
        self.chk_focal_auto = QCheckBox("Focal Auto (EXIF):")
        self.chk_focal_auto.setChecked(True)
        self.spin_focal = QSpinBox()
        self.spin_focal.setRange(8, 1000)
        self.spin_focal.setValue(24)
        self.spin_focal.setSuffix(" mm")
        self.spin_focal.setEnabled(False)
        focal_bar.addWidget(self.chk_focal_auto)
        focal_bar.addWidget(self.spin_focal)
        geo_layout.addLayout(focal_bar)

        self.chk_wave_correction = QCheckBox("Corrección de Onda / Nivelación de Horizonte")
        self.chk_wave_correction.setChecked(True)
        geo_layout.addWidget(self.chk_wave_correction)

        # Orientación 3D de la esfera de proyección
        self.slider_pitch = PrecisionSliderRow(
            title="Inclinación 3D (Pitch)",
            min_val=-45.0,
            max_val=45.0,
            default_val=0.0,
            unit="°",
            decimals=1,
            label_width=140,
        )
        self.slider_pitch.setToolTip(
            "Inclina la esfera de proyección antes del warp.\n"
            "Ajusta la curvatura del horizonte y la altura del arco de la Vía Láctea sin pérdida de nitidez."
        )
        geo_layout.addWidget(self.slider_pitch)

        self.slider_roll = PrecisionSliderRow(
            title="Nivelación 3D (Roll)",
            min_val=-20.0,
            max_val=20.0,
            default_val=0.0,
            unit="°",
            decimals=1,
            label_width=140,
        )
        self.slider_roll.setToolTip("Rota la esfera panorámica para nivelar un horizonte inclinado.")
        geo_layout.addWidget(self.slider_roll)

        self.slider_yaw = PrecisionSliderRow(
            title="Centrado 3D (Yaw)",
            min_val=-60.0,
            max_val=60.0,
            default_val=0.0,
            unit="°",
            decimals=1,
            label_width=140,
        )
        self.slider_yaw.setToolTip("Desplaza horizontalmente el punto central de la panorámica sobre la esfera.")
        geo_layout.addWidget(self.slider_yaw)

        arch_bar = QHBoxLayout()
        arch_bar.addWidget(QLabel("Deformación de Arco / Curvatura:"))
        self.slider_arch = QSlider(Qt.Horizontal)
        self.slider_arch.setRange(-25, 25)
        self.slider_arch.setValue(0)
        self.lbl_arch_val = QLabel("0%")
        self.lbl_arch_val.setFixedWidth(36)
        self.slider_arch.valueChanged.connect(lambda v: self.lbl_arch_val.setText(f"{v}%"))
        self.slider_arch.setToolTip(
            "Permite arquear la Vía Láctea y aplanar el suelo (como en Autopano Giga).\n"
            "Valores negativos (-5% a -15%) elevan el centro, eliminando el efecto cuenco\n"
            "y formando el arco majestuoso de la Vía Láctea."
        )
        arch_bar.addWidget(self.slider_arch)
        arch_bar.addWidget(self.lbl_arch_val)
        geo_layout.addLayout(arch_bar)

        # Perfil Óptico de Lente (.lcp) en Disposición y Geometría
        self.lens_group = QGroupBox("Corrección Óptica de Lente (.lcp)")
        lens_box_layout = QVBoxLayout(self.lens_group)
        lens_box_layout.setContentsMargins(8, 8, 8, 8)
        self.lens_widget = LensProfileWidget()
        self.lens_widget.config_changed.connect(self._on_pano_lens_changed)
        lens_box_layout.addWidget(self.lens_widget)
        geo_layout.addWidget(self.lens_group)

        left_layout.addWidget(self.sec_geo)

        # --- SECCIÓN 3: ALGORITMOS ASTRO Y FUSIÓN ---
        self.sec_fusion = CollapsibleSection("3. Algoritmos Astro y Fusión", is_expanded=True, icon_name="sparkles")
        fusion_layout = self.sec_fusion.content_layout
        fusion_layout.setSpacing(6)

        self.chk_astro_mode = QCheckBox("Pre-realce Astro (CLAHE + sombras profundas)")
        self.chk_astro_mode.setChecked(True)
        self.chk_astro_mode.setToolTip(
            "Mejora enormemente la detección de estrellas débiles y relieve terrestre en penumbra."
        )
        fusion_layout.addWidget(self.chk_astro_mode)

        self.chk_star_matching = QCheckBox("Alineación por Identificación Estelar (Asterismos)")
        self.chk_star_matching.setChecked(True)
        self.chk_star_matching.setToolTip(
            "Identifica las estrellas más brillantes y empareja constelaciones con precisión subpíxel para coser el cielo nocturno."
        )
        fusion_layout.addWidget(self.chk_star_matching)

        self.chk_plate_solving = QCheckBox("Plate Solving Astrométrico (Catálogo Offline)")
        try:
            from core.plate_solver import get_best_available_catalog
            has_cat = get_best_available_catalog("lite") is not None
        except Exception:
            has_cat = False
        self.chk_plate_solving.setChecked(has_cat)
        self.chk_plate_solving.setToolTip(
            "Resuelve el campo estelar contra el catálogo offline (Hipparcos/Tycho-2/Gaia) para calibrar focal exacta,\n"
            "generar anclajes estelares (StarAnchor) y alinear cielo puro o tomas con star tracker."
            + ("" if has_cat else "\n(Catálogo no encontrado en models/catalogs/; usará fallback clásico.)")
        )
        fusion_layout.addWidget(self.chk_plate_solving)

        cat_bar = QHBoxLayout()
        cat_bar.addWidget(QLabel("Catálogo Astrométrico:"))
        self.combo_plate_catalog = QComboBox()
        self.combo_plate_catalog.addItem("Auto (según focal EXIF)", "auto")
        self.combo_plate_catalog.addItem("Lite · Hipparcos (14–24 mm, rápido)", "lite")
        self.combo_plate_catalog.addItem("Standard · mag ≤ 11.5 (20–50 mm)", "standard")
        self.combo_plate_catalog.addItem("Deep · Gaia DR3 mag ≤ 13.5 (50–135+ mm)", "deep")
        self.combo_plate_catalog.setEnabled(self.chk_plate_solving.isChecked())
        self.chk_plate_solving.toggled.connect(self.combo_plate_catalog.setEnabled)
        cat_bar.addWidget(self.combo_plate_catalog, 1)

        self.btn_download_catalog = QPushButton("Descargar")
        self.btn_download_catalog.setToolTip("Descarga desde GitHub Releases el catálogo astrométrico seleccionado si no está instalado.")
        self.btn_download_catalog.clicked.connect(self._on_download_plate_catalog)
        self.combo_plate_catalog.currentIndexChanged.connect(self._update_catalog_download_btn)
        self.chk_plate_solving.toggled.connect(self._update_catalog_download_btn)
        cat_bar.addWidget(self.btn_download_catalog)
        self._update_catalog_download_btn()
        fusion_layout.addLayout(cat_bar)

        self.chk_annotate_constellations = QCheckBox("Anotar Constelaciones y Estrellas (Capa en Revelador)")
        self.chk_annotate_constellations.setChecked(False)
        self.chk_annotate_constellations.setEnabled(self.chk_plate_solving.isChecked())
        self.chk_plate_solving.toggled.connect(self.chk_annotate_constellations.setEnabled)
        self.chk_annotate_constellations.setToolTip(
            "Proyecta las constelaciones y estrellas principales sobre la panorámica y las transfiere como capa opcional al Revelador."
        )
        fusion_layout.addWidget(self.chk_annotate_constellations)

        self.chk_auto_mask_pano = QCheckBox("Desacoplar Cielo / Suelo (Auto-Máscara IA)")
        self.chk_auto_mask_pano.setChecked(True)
        self.chk_auto_mask_pano.setToolTip(
            "Aísla el horizonte con IA para calibrar las estrellas con subpíxel y proteger las ramas y árboles del suelo sin duplicidades ni cortes."
        )
        fusion_layout.addWidget(self.chk_auto_mask_pano)

        # Precision sliders
        self.spin_min_inliers = PrecisionSliderRow(
            title="Coincidencias mínimas",
            min_val=4,
            max_val=100,
            default_val=6,
            decimals=0,
            label_width=140
        )
        fusion_layout.addWidget(self.spin_min_inliers)

        vig_header = QHBoxLayout()
        self.chk_exposure_comp = QCheckBox("Compensación de Viñeteo")
        self.chk_exposure_comp.setChecked(True)
        self.chk_vignette_auto = QCheckBox("Auto (Medir)")
        self.chk_vignette_auto.setChecked(True)
        self.chk_vignette_auto.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        self.chk_vignette_auto.setToolTip("Mide la caída real de luz del cielo a través de los paneles de la serie.")
        vig_header.addWidget(self.chk_exposure_comp)
        vig_header.addWidget(self.chk_vignette_auto)
        vig_header.addStretch()
        fusion_layout.addLayout(vig_header)

        self.slider_vignette = PrecisionSliderRow(
            title="Fuerza Viñeteo",
            min_val=0,
            max_val=100,
            default_val=50,
            unit="%",
            decimals=0,
            label_width=140
        )
        fusion_layout.addWidget(self.slider_vignette)

        # Fusión
        fusion_layout.addWidget(QLabel("Tipo de Fusión:"))
        self.combo_blend = QComboBox()
        self.combo_blend.addItem("Multibanda Laplaciana (Recomendada con Máscara IA)", "multiband")
        self.combo_blend.addItem("Degradado Suave por Distancia (Feathering)", "feather")
        self.combo_blend.setToolTip(
            "Fusión multibanda de alta fidelidad que elimina saltos de luz y gradientes sin emborronar ni duplicar las estrellas."
        )
        fusion_layout.addWidget(self.combo_blend)

        self.spin_bands = PrecisionSliderRow(
            title="Niveles de Pirámide",
            min_val=1,
            max_val=6,
            default_val=5,
            decimals=0,
            label_width=140
        )
        fusion_layout.addWidget(self.spin_bands)

        self.chk_auto_crop = QCheckBox("Auto-Recorte de Bordes (Rectángulo Máximo)")
        self.chk_auto_crop.setChecked(True)
        self.chk_auto_crop.setToolTip(
            "Calcula el rectángulo de máxima superficie completamente relleno dentro del cosido."
        )
        fusion_layout.addWidget(self.chk_auto_crop)

        max_mp_bar = QHBoxLayout()
        max_mp_bar.addWidget(QLabel("Límite de Resolución:"))
        auto_px, _ = resolve_max_canvas_limits(0)
        auto_mp = auto_px // 1_000_000
        self.combo_max_mp = QComboBox()
        self.combo_max_mp.addItem(f"Auto según RAM (~{auto_mp} MP)", 0)
        self.combo_max_mp.addItem("65 MP (Seguro · 8 GB RAM)", 65)
        self.combo_max_mp.addItem("150 MP (16 GB RAM)", 150)
        self.combo_max_mp.addItem("300 MP (32 GB+ RAM)", 300)
        self.combo_max_mp.addItem("Sin límite (Experimental)", -1)
        self.combo_max_mp.setToolTip(
            "Limita los megapíxeles máximos del lienzo cosido para evitar agotar la RAM.\n"
            "'Auto' ajusta el tope automáticamente según la memoria del equipo (~75 MB/MP pico)."
        )
        max_mp_bar.addWidget(self.combo_max_mp, 1)
        fusion_layout.addLayout(max_mp_bar)

        left_layout.addWidget(self.sec_fusion)

        # --- SECCIÓN 4: PROCESAMIENTO Y ENLACE ---
        self.sec_proc = CollapsibleSection("4. Procesamiento y Exportación", is_expanded=True, icon_name="play")
        proc_layout = self.sec_proc.content_layout
        proc_layout.setSpacing(8)

        btn_action_layout = QHBoxLayout()
        btn_action_layout.setSpacing(6)

        self.btn_preview = QPushButton("Borrador (25%)")
        self.btn_preview.setIcon(get_icon("eye", color=ON_PRIMARY))
        self.btn_preview.setFixedHeight(40)
        self.btn_preview.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_preview.setToolTip("Genera una vista previa rápida al 25% de resolución (~2-3s) para validar costuras, proyección y curvatura.")

        self.btn_stitch = QPushButton("Coser Alta Resolución")
        self.btn_stitch.setIcon(get_icon("play", color=ON_PRIMARY))
        self.btn_stitch.setFixedHeight(40)
        self.btn_stitch.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_stitch.setToolTip("Ejecuta el cosido final completo a resolución nativa con fusión multibanda.")

        btn_action_layout.addWidget(self.btn_preview, stretch=1)
        btn_action_layout.addWidget(self.btn_stitch, stretch=1)
        proc_layout.addLayout(btn_action_layout)

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setIcon(get_icon("stop", color=ON_PRIMARY))
        self.btn_cancel.setFixedHeight(40)
        self.btn_cancel.setStyleSheet(STYLE_CANCEL_ACTIVE)
        self.btn_cancel.setVisible(False)

        proc_layout.addWidget(self.btn_cancel)

        self.lbl_status = QLabel("Listo para componer.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        proc_layout.addWidget(self.lbl_status)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet(f"color: {BG_HOVER};")
        proc_layout.addWidget(line)

        btn_row_exp = QHBoxLayout()
        btn_row_exp.setSpacing(6)

        self.btn_save_tiff = ExportSplitButton(
            text="Guardar...",
            on_master_export=self._on_save_tiff,
            on_web_export=self._on_export_web_clicked,
            style="secondary",
            parent=self
        )
        self.btn_save_tiff.setup_standard_menu(
            on_format_export=lambda fmt: self._on_save_tiff(force_format=fmt),
            psd_label="Guardar *.PSD..."
        )
        self.btn_save_tiff.setFixedHeight(36)
        self.btn_save_tiff.setEnabled(False)
        self.btn_save_tiff.setToolTip(
            "Guarda la panorámica cosida en disco.\n"
            "• Clic principal: Formatos maestros (TIFF 16/32-bit, PSD, PNG, JPEG directo).\n"
            "• Desplegable (▼) o Ctrl+Alt+W: Acceso directo a formatos y Exportar para Web / Redes Sociales (sRGB 8-bit, Lanczos, WebP/JPEG/PNG)."
        )

        self.btn_to_developer = QPushButton("Enviar al Revelador")
        self.btn_to_developer.setIcon(get_icon("sliders", size=13, color=ACCENT_COBALT))
        self.btn_to_developer.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_to_developer.setFixedHeight(36)
        self.btn_to_developer.setEnabled(False)
        self.btn_to_developer.setToolTip("Transfiere la panorámica cosida directamente al Revelador / Editor.")

        btn_row_exp.addWidget(self.btn_save_tiff, 1)
        btn_row_exp.addWidget(self.btn_to_developer, 1)
        proc_layout.addLayout(btn_row_exp)

        left_layout.addWidget(self.sec_proc)
        left_layout.addStretch()

        scroll_area.setWidget(left_container)
        splitter.addWidget(scroll_area)

        # =========================================================
        # PANEL DERECHO: BARRA SUPERIOR UNIFICADA + LIENZO INTERACTIVO
        # =========================================================
        self.splitter = splitter
        self.scroll_area = scroll_area

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # Barra de herramientas superior unificada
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
        bind_collapsible_left_panel(self.splitter, self.scroll_area, self.toolbar)
        self.btn_zoom_100 = self.toolbar.btn_zoom_100
        self.btn_zoom_fit = self.toolbar.btn_zoom_fit

        # Botones de aumento gradual (+ / -)
        self.btn_zoom_out = QPushButton()
        self.btn_zoom_out.setIcon(get_icon("zoom_out", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=13))
        self.btn_zoom_out.setToolTip("Reducir zoom (-)")
        self.btn_zoom_out.setFixedSize(28, 26)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_zoom_out)

        self.btn_zoom_in = QPushButton()
        self.btn_zoom_in.setIcon(get_icon("zoom_in", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=13))
        self.btn_zoom_in.setToolTip("Aumentar zoom (+)")
        self.btn_zoom_in.setFixedSize(28, 26)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_zoom_in)

        self.toolbar.add_separator_before_stretch()

        # Botón Ver Recorte
        self.btn_toggle_crop = QPushButton("Ver Recorte")
        self.btn_toggle_crop.setIcon(get_icon("crop", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13))
        self.btn_toggle_crop.setCheckable(True)
        self.btn_toggle_crop.setChecked(True)
        self.btn_toggle_crop.setToolTip("Alterna entre la panorámica recortada al rectángulo válido y la vista completa con bordes.")
        self.toolbar.insert_custom_widget_before_stretch(self.btn_toggle_crop)

        # Estadísticas y resolución a la derecha
        self.lbl_stats = QLabel("Sin panorámica generada")
        self.lbl_stats.setStyleSheet(f"color: {ACCENT_COBALT}; font-size: 12px; font-weight: bold;")
        self.toolbar.add_widget(self.lbl_stats)

        right_layout.addWidget(self.toolbar)

        # Lienzo interactivo con Barra de Pie (CanvasFooterBar)
        self.canvas = PanoramaInteractiveCanvas()
        right_layout.addWidget(self.canvas, stretch=1)
        self.canvas_footer = CanvasFooterBar(self)
        self.progress_bar = self.canvas_footer.progress_bar
        right_layout.addWidget(self.canvas_footer)

        splitter.addWidget(right_container)
        splitter.setSizes([450, 910])

        main_layout.addWidget(splitter)

        # Atajos de teclado locales
        self.shortcut_f7 = QShortcut(QKeySequence(Qt.Key_F7), self)
        self.shortcut_f7.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_f7.activated.connect(lambda: self.toggle_left_panel())

        self.shortcut_bracket = QShortcut(QKeySequence(Qt.Key_BracketLeft), self)
        self.shortcut_bracket.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_bracket.activated.connect(lambda: self.toggle_left_panel())

        # Conexiones
        self._connect_signals()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = collect_image_files_from_mime(event.mimeData())
        if paths:
            self.load_filepaths(paths)
            event.acceptProposedAction()
        else:
            event.ignore()

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral izquierdo de controles de panorámica (Atajo: F7 o [)."""
        if not hasattr(self, 'scroll_area'):
            return
        from gui.widgets.viewer_toolbar import toggle_collapsible_left_panel
        toggle_collapsible_left_panel(
            self, self.scroll_area, getattr(self, 'splitter', None), getattr(self, 'toolbar', None), visible, 450
        )

    def keyPressEvent(self, event):
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key_F7, Qt.Key_BracketLeft):
            self.toggle_left_panel()
            event.accept()
            return
        super().keyPressEvent(event)

    def _connect_signals(self):
        # Ingesta
        self.btn_add_files.clicked.connect(self._on_add_files)
        self.btn_add_dir.clicked.connect(self._on_add_dir)
        self.btn_remove.clicked.connect(self._on_remove_selected)
        self.btn_clear.clicked.connect(self._on_clear_panels)
        self.btn_up.clicked.connect(lambda: self._move_row(-1))
        self.btn_down.clicked.connect(lambda: self._move_row(1))
        self.btn_sort_time.clicked.connect(self._sort_panels_by_time)
        self.btn_blink.clicked.connect(self.open_blink_viewer)

        self.table_panels.itemChanged.connect(self._on_table_item_changed)
        self.table_panels.files_dropped.connect(self.load_filepaths)
        self.canvas.files_dropped.connect(self.load_filepaths)

        # Ráfaga / Apilado previo
        self.box_burst.toggled.connect(self._on_burst_mode_toggled)
        self.combo_burst_count.currentIndexChanged.connect(lambda: self._refresh_table())

        # Configuración UI
        self.combo_layout_mode.currentIndexChanged.connect(self._on_layout_mode_changed)
        self.chk_focal_auto.toggled.connect(lambda c: self.spin_focal.setEnabled(not c))
        self.chk_exposure_comp.toggled.connect(self._on_vignette_comp_toggled)
        self.chk_vignette_auto.toggled.connect(self._on_vignette_auto_toggled)

        # Procesamiento
        self.btn_preview.clicked.connect(lambda: self._start_stitching(is_preview=True))
        self.btn_stitch.clicked.connect(lambda: self._start_stitching(is_preview=False))
        self.btn_cancel.clicked.connect(self._cancel_stitching)

        # Exportación
        self.btn_to_developer.clicked.connect(self._on_export_to_developer)
        self.btn_save_sess.clicked.connect(self._on_save_session)
        self.btn_load_sess.clicked.connect(self._on_load_session)

        # Toolbar lienzo
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1.0 / 1.25))
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.25))
        self.btn_zoom_100.clicked.connect(self.canvas.set_zoom_100)
        self.btn_zoom_fit.clicked.connect(self.canvas.fit_view)
        self.btn_toggle_crop.toggled.connect(self.canvas.set_show_cropped)

    def _on_vignette_comp_toggled(self, checked: bool):
        self.chk_vignette_auto.setEnabled(checked)
        self.slider_vignette.setEnabled(checked and not self.chk_vignette_auto.isChecked())

    def _on_pano_lens_changed(self):
        cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        if cfg and cfg.get("apply_vignette"):
            self.chk_vignette_auto.setEnabled(False)
            self.slider_vignette.setEnabled(False)
        else:
            self._on_vignette_comp_toggled(self.chk_exposure_comp.isChecked())

    def _on_vignette_auto_toggled(self, checked: bool):
        self.slider_vignette.setEnabled(not checked if self.chk_exposure_comp.isChecked() else False)
        if checked:
            self._auto_estimate_vignetting()

    def _auto_estimate_vignetting(self):
        paths = [m.filepath for m in self.panels_metadata if m.is_included]
        if paths and hasattr(self, 'chk_vignette_auto') and self.chk_vignette_auto.isChecked():
            try:
                est = estimate_series_vignetting(paths)
                val_pct = int(round(est * 100))
                self.slider_vignette.setValue(val_pct)
                self.chk_vignette_auto.setText(f"Auto ({val_pct}%)")
                self.log(f"Estimación de viñeteo óptico: compensación radial fijada en {val_pct}%.")
            except Exception as e:
                self.log(f"Aviso: Falló la estimación automática de viñeteo: {e}")

    def _on_burst_mode_toggled(self, checked: bool):
        self.btn_stitch.setText("Apilar y Coser en Alta Res." if checked else "Coser Alta Resolución")
        self.btn_preview.setText("Borrador (25%)")
        self._refresh_table()

    def _on_layout_mode_changed(self):
        is_grid = self.combo_layout_mode.currentData() == "grid"
        self.box_matrix.setVisible(is_grid)

    def _on_add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleccionar Paneles de la Panorámica",
            "",
            "Archivos de Imagen (*.nef *.cr2 *.cr3 *.arw *.dng *.raw *.raf *.orf *.rw2 *.tif *.tiff *.fits *.fit *.fts *.jpg *.jpeg *.png);;Todos (*.*)"
        )
        if paths:
            self.load_filepaths(paths)

    def _on_add_dir(self):
        directory = QFileDialog.getExistingDirectory(self, "Seleccionar Carpeta con Tomas Panorámicas")
        if directory:
            files = []
            for root, _, filenames in os.walk(directory):
                for f in sorted(filenames):
                    ext = os.path.splitext(f)[1].lower()
                    if ext in SUPPORTED_IMAGE_EXTENSIONS:
                        files.append(os.path.join(root, f))
            if files:
                self.load_filepaths(files)

    def load_filepaths(self, paths: List[str]):
        """Carga y agrega una lista de rutas de paneles a la tabla."""
        existing_paths = {m.filepath for m in self.panels_metadata}
        new_paths = [p for p in paths if p not in existing_paths]
        if not new_paths:
            return

        start_idx = len(self.panels_metadata)
        for i, p in enumerate(new_paths):
            meta = PanoramaPanelMetadata(
                filepath=p,
                filename=os.path.basename(p),
                index=start_idx + i
            )
            self.panels_metadata.append(meta)

        if start_idx == 0 and self.panels_metadata and hasattr(self, "lens_widget"):
            self.lens_widget.detect_from_image(self.panels_metadata[0].filepath)

        self._refresh_table()
        self.log(f"Añadidos {len(new_paths)} paneles a la lista (total: {len(self.panels_metadata)} tomas).")

        # Iniciar extracción de metadatos en segundo plano
        self._meta_worker = MetadataExtractWorker(new_paths)
        self._meta_worker.panel_ready.connect(self._on_panel_metadata_ready)
        self._meta_worker.all_finished.connect(self._on_all_metadata_ready)
        self._meta_worker.start()

    def _on_panel_metadata_ready(self, local_idx: int, meta: PanoramaPanelMetadata):
        # Encontrar y actualizar metadatos en la lista preservando el estado de inclusión
        for idx, m in enumerate(self.panels_metadata):
            if m.filepath == meta.filepath:
                meta.is_included = m.is_included
                self.panels_metadata[idx] = meta
                self._update_table_row(idx, meta)
                break

    def _on_all_metadata_ready(self):
        focals = [m.focal_length_mm for m in self.panels_metadata if m.focal_length_mm is not None and m.focal_length_mm > 0]
        # Actualizar focal estimada solo si está en modo Auto
        if self.chk_focal_auto.isChecked():
            if focals:
                med_focal = float(np.median(focals))
                self.spin_focal.setValue(int(round(med_focal)))
                self.chk_focal_auto.setText(f"Focal Auto ({med_focal:.0f} mm):")
        self._update_ingest_summary()
        if focals:
            med_focal = float(np.median(focals))
            self.log(f"Metadatos EXIF leídos ({len(self.panels_metadata)} paneles). Distancia focal estimada: {med_focal:.1f} mm.")
        else:
            self.log(f"Metadatos EXIF leídos ({len(self.panels_metadata)} paneles). Sin datos EXIF de distancia focal.")

        if self.chk_vignette_auto.isChecked():
            self._auto_estimate_vignetting()

    def _update_table_row(self, row: int, meta: PanoramaPanelMetadata):
        if row < 0 or row >= self.table_panels.rowCount():
            return
        self.table_panels.item(row, 3).setText(meta.time_str)
        focal_str = f"{meta.focal_length_mm:.0f} mm" if meta.focal_length_mm else "--"
        self.table_panels.item(row, 4).setText(focal_str)
        res_str = f"{meta.width}x{meta.height}" if meta.width > 0 else "--"
        self.table_panels.item(row, 5).setText(res_str)

    def _refresh_table(self):
        self.table_panels.blockSignals(True)
        self.table_panels.setRowCount(len(self.panels_metadata))

        is_burst = getattr(self, "box_burst", None) is not None and self.box_burst.isChecked()
        shots_n = self.combo_burst_count.currentData() if is_burst else 0

        panel_tags = []
        if is_burst and len(self.panels_metadata) > 0:
            paths = [m.filepath for m in self.panels_metadata]
            grouped = group_panel_paths(paths, shots_per_panel=shots_n)
            path_to_tag = {}
            for g_idx, grp in enumerate(grouped):
                for s_idx, p in enumerate(grp):
                    path_to_tag[p] = f"P{g_idx + 1} ({s_idx + 1}/{len(grp)})"
            panel_tags = [path_to_tag.get(m.filepath, str(i + 1)) for i, m in enumerate(self.panels_metadata)]

        for row, meta in enumerate(self.panels_metadata):
            # 0. Usar (Checkbox)
            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk_item.setCheckState(Qt.Checked if meta.is_included else Qt.Unchecked)
            self.table_panels.setItem(row, 0, chk_item)

            # 1. Índice / Grupo de Tesela
            idx_str = panel_tags[row] if (is_burst and row < len(panel_tags)) else str(row + 1)
            idx_item = QTableWidgetItem(idx_str)
            idx_item.setTextAlignment(Qt.AlignCenter)
            if is_burst:
                idx_item.setForeground(QColor(OVERLAY_GUIDE))
            self.table_panels.setItem(row, 1, idx_item)

            # 2. Archivo
            file_item = QTableWidgetItem(meta.filename)
            file_item.setToolTip(meta.filepath)
            self.table_panels.setItem(row, 2, file_item)

            # 3. Hora
            time_item = QTableWidgetItem(meta.time_str)
            time_item.setTextAlignment(Qt.AlignCenter)
            self.table_panels.setItem(row, 3, time_item)

            # 4. Focal
            focal_str = f"{meta.focal_length_mm:.0f} mm" if meta.focal_length_mm else "--"
            focal_item = QTableWidgetItem(focal_str)
            focal_item.setTextAlignment(Qt.AlignCenter)
            self.table_panels.setItem(row, 4, focal_item)

            # 5. Resolución
            res_str = f"{meta.width}x{meta.height}" if meta.width > 0 else "--"
            res_item = QTableWidgetItem(res_str)
            res_item.setTextAlignment(Qt.AlignCenter)
            self.table_panels.setItem(row, 5, res_item)

        self.table_panels.blockSignals(False)
        self._update_ingest_summary()

    def _update_ingest_summary(self):
        total = len(self.panels_metadata)
        included = sum(1 for row in range(self.table_panels.rowCount())
                       if self.table_panels.item(row, 0) and self.table_panels.item(row, 0).checkState() == Qt.Checked)
        is_burst = getattr(self, "box_burst", None) is not None and self.box_burst.isChecked()
        if is_burst and included > 0:
            paths = self._get_selected_panel_paths()
            shots_n = self.combo_burst_count.currentData()
            grouped = group_panel_paths(paths, shots_per_panel=shots_n)
            has_singles = any(len(g) == 1 for g in grouped)
            if has_singles and shots_n == 0:
                self.lbl_ingest_summary.setText(
                    f"{total} tomas ({included} sel. -> {len(grouped)} paneles). "
                    "⚠ Hay paneles con 1 toma; selecciona '2 tomas' si tu serie es fija."
                )
            else:
                self.lbl_ingest_summary.setText(f"{total} tomas ({included} seleccionadas -> {len(grouped)} paneles a apilar).")
        else:
            self.lbl_ingest_summary.setText(f"{total} paneles ({included} seleccionados).")

    def _on_remove_selected(self):
        selected_rows = sorted(set(idx.row() for idx in self.table_panels.selectedIndexes()), reverse=True)
        if not selected_rows:
            return
        for r in selected_rows:
            if 0 <= r < len(self.panels_metadata):
                del self.panels_metadata[r]
        self._refresh_table()
        self.log(f"Eliminados {len(selected_rows)} paneles seleccionados (restantes: {len(self.panels_metadata)}).")

    def _on_clear_panels(self):
        self.panels_metadata.clear()
        self._refresh_table()
        self.canvas.set_image(None)
        self.lbl_stats.setText("Sin panorámica generada")
        self.btn_save_tiff.setEnabled(False)
        self.btn_to_developer.setEnabled(False)
        self.log("--- Lista de paneles vaciada. Sesión restablecida ---")

    def _move_row(self, delta: int):
        selected_rows = sorted(set(idx.row() for idx in self.table_panels.selectedIndexes()))
        if not selected_rows:
            return
        r = selected_rows[0]
        new_r = r + delta
        if 0 <= new_r < len(self.panels_metadata):
            self.panels_metadata[r], self.panels_metadata[new_r] = self.panels_metadata[new_r], self.panels_metadata[r]
            self._refresh_table()
            self.table_panels.selectRow(new_r)

    def _sort_panels_by_time(self):
        self.panels_metadata.sort(key=lambda m: (m.timestamp, m.filename))
        self._refresh_table()
        self.log("Paneles ordenados cronológicamente según marcas temporales EXIF.")

    def _on_table_item_changed(self, item: QTableWidgetItem):
        if item.column() == 0:
            row = item.row()
            if 0 <= row < len(self.panels_metadata):
                self.panels_metadata[row].is_included = (item.checkState() == Qt.Checked)
                self._update_ingest_summary()

    def open_blink_viewer(self):
        """Abre el visor interactivo Blink para revisar tomas de la panorámica."""
        if not self.panels_metadata:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay paneles cargados para inspeccionar en Visor Blink.")
            return

        from gui.dialog_blink import BlinkDialog

        file_list = [m.filepath for m in self.panels_metadata]
        excluded = {m.filepath for m in self.panels_metadata if not m.is_included}

        selected_rows = [idx.row() for idx in self.table_panels.selectedIndexes()]
        curr_idx = selected_rows[0] if selected_rows else 0

        dlg = BlinkDialog(
            file_list=file_list,
            excluded_files=excluded,
            current_index=curr_idx,
            parent=self
        )
        dlg.exclusion_changed.connect(self._on_blink_exclusion_changed)
        dlg.selection_applied.connect(self._on_blink_selection_applied)
        dlg.exec()

    def _on_blink_exclusion_changed(self, filepath: str, is_included: bool):
        for row, m in enumerate(self.panels_metadata):
            if m.filepath == filepath:
                m.is_included = is_included
                item = self.table_panels.item(row, 0)
                if item:
                    self.table_panels.blockSignals(True)
                    item.setCheckState(Qt.Checked if is_included else Qt.Unchecked)
                    self.table_panels.blockSignals(False)
                break
        self._update_ingest_summary()

    def _on_blink_selection_applied(self, excluded_set: set):
        self.table_panels.blockSignals(True)
        for row, m in enumerate(self.panels_metadata):
            m.is_included = (m.filepath not in excluded_set)
            item = self.table_panels.item(row, 0)
            if item:
                item.setCheckState(Qt.Checked if m.is_included else Qt.Unchecked)
        self.table_panels.blockSignals(False)
        self._update_ingest_summary()

    def _get_selected_panel_paths(self) -> List[str]:
        paths = []
        for r in range(self.table_panels.rowCount()):
            chk = self.table_panels.item(r, 0)
            if chk and chk.checkState() == Qt.Checked:
                paths.append(self.panels_metadata[r].filepath)
        return paths

    def _start_stitching(self, is_preview: bool = False):
        paths = self._get_selected_panel_paths()
        is_burst = self.box_burst.isChecked()
        grouped = None

        if is_burst:
            shots_n = self.combo_burst_count.currentData()
            grouped = group_panel_paths(paths, shots_per_panel=shots_n)
            if len(grouped) < 2:
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice("Se requieren al menos 2 paneles distintos para componer la panorámica.")
                return
        else:
            if len(paths) < 2:
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.show_notice("Selecciona al menos 2 paneles activados para componer la panorámica.")
                return

        self._is_draft_active = is_preview
        scale = 0.25 if is_preview else 1.0

        settings = PanoramaSettings(
            projection=self.combo_projection.currentData(),
            astro_mode=self.chk_astro_mode.isChecked(),
            star_matching=self.chk_star_matching.isChecked(),
            use_plate_solving=self.chk_plate_solving.isChecked(),
            plate_catalog_profile=self.combo_plate_catalog.currentData(),
            min_inliers=int(self.spin_min_inliers.value()),
            exposure_comp=self.chk_exposure_comp.isChecked(),
            blend_mode=self.combo_blend.currentData(),
            blend_bands=int(self.spin_bands.value()),
            auto_crop=self.chk_auto_crop.isChecked(),
            wave_correction=self.chk_wave_correction.isChecked(),
            layout_mode=self.combo_layout_mode.currentData(),
            grid_rows=self.spin_rows.value(),
            grid_cols=self.spin_cols.value(),
            focal_length_override=None if self.chk_focal_auto.isChecked() else float(self.spin_focal.value()),
            lens_config=self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None,
            burst_stacking=is_burst,
            shots_per_panel=self.combo_burst_count.currentData() if is_burst else 0,
            mount_mode=self.combo_mount_mode.currentData() if is_burst else "tripod",
            use_auto_mask=self.chk_auto_mask_pano.isChecked(),
            burst_use_mask=self.chk_auto_mask.isChecked(),
            vignette_amount=(self.slider_vignette.value() / 100.0) if self.chk_exposure_comp.isChecked() else 0.0,
            vignette_auto=self.chk_vignette_auto.isChecked() if self.chk_exposure_comp.isChecked() else False,
            view_pitch_deg=float(self.slider_pitch.value()),
            view_roll_deg=float(self.slider_roll.value()),
            view_yaw_deg=float(self.slider_yaw.value()),
            arch_curvature=(self.slider_arch.value() / 100.0),
            preview_scale=scale,
            max_canvas_mp=int(self.combo_max_mp.currentData()),
            annotate_constellations=self.chk_annotate_constellations.isChecked() and self.chk_plate_solving.isChecked(),
        )

        self._last_pano_geometry_corrected = bool(settings.lens_config)
        self._last_pano_lens_profile_name = str(settings.lens_config.get("lens_name", "")) if settings.lens_config else ""

        self._last_progress_msg = ""
        self._set_processing_ui(True)
        self.progress_bar.setValue(0)
        if is_preview:
            self.lbl_status.setText("Generando borrador rápido (preview 25%)...")
            self.log(f"=== INICIANDO BORRADOR RÁPIDO (PREVIEW 25%) ({len(paths)} paneles seleccionados) ===")
        else:
            self.lbl_status.setText("Iniciando apilado y cosido panorámico..." if is_burst else "Iniciando cosido panorámico nocturno...")
            self.log(f"=== INICIANDO {'APILADO Y ' if is_burst else ''}COSIDO EN ALTA RESOLUCIÓN ({len(paths)} paneles seleccionados) ===")

        # Registro detallado de inicio y parámetros en log_hub
        proj_name = self.combo_projection.currentText()
        layout_name = self.combo_layout_mode.currentText()
        blend_name = self.combo_blend.currentText()
        focal_str = f"{settings.focal_length_override:.1f} mm" if settings.focal_length_override else "Auto EXIF"
        self.log(f"Configuración: Proyección={proj_name} | Disposición={layout_name} | Fusión={blend_name} ({settings.blend_bands} bandas) | Focal={focal_str}")
        self.log(f"Ajustes Astro: Modo Astro={'Sí' if settings.astro_mode else 'No'}, Alineación estelar={'Sí' if settings.star_matching else 'No'} (mín inliers: {settings.min_inliers}), Viñeteo: {settings.vignette_amount*100:.0f}%, Curvatura arco: {settings.arch_curvature*100:.0f}%")
        if is_burst:
            self.log(f"Modo Ráfaga: {len(grouped)} teselas x {self.combo_burst_count.currentData()} tomas (Montura: {settings.mount_mode}, Máscara cielo: {'Sí' if settings.burst_use_mask else 'No'}).")

        self._stitch_worker = PanoramaStitchWorker(paths, settings, grouped_panels=grouped)
        self._stitch_worker.progress.connect(self._on_stitch_progress)
        self._stitch_worker.task_finished.connect(self._on_stitch_finished)
        self._stitch_worker.cancelled.connect(self._on_stitch_cancelled)
        self._stitch_worker.error.connect(self._on_stitch_error)
        self._stitch_worker.start()

    def _cancel_stitching(self):
        if self._stitch_worker:
            self.lbl_status.setText("Cancelando procesamiento...")
            self.log("Solicitando cancelación del proceso de cosido...")
            self._stitch_worker.cancel()

    def _on_stitch_progress(self, pct: int, msg: str):
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(msg)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(pct, msg)
        if msg and msg != self._last_progress_msg:
            self._last_progress_msg = msg
            self.log(f"[{pct}%] {msg}")

    def _on_stitch_finished(self, result: PanoramaResult):
        self._set_processing_ui(False)
        prev_result = getattr(self, "current_result", None)
        if prev_result is not None and prev_result is not result and hasattr(prev_result, "cleanup_panel_layers"):
            prev_result.cleanup_panel_layers()
        self.current_result = result

        w, h = result.resolution
        mp = (w * h) / 1_000_000.0
        badge = " [Borrador 25%]" if (getattr(self, '_is_draft_active', False) or "Borrador" in result.message) else ""
        self.lbl_stats.setText(
            f"Resolución: {w} x {h} px ({mp:.1f} MP){badge} | "
            f"Paneles: {result.panels_stitched}/{result.total_panels} | "
            f"Proyección: {result.projection.capitalize()}"
        )
        self.lbl_status.setText(f"● {result.message}")

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_image_info(w, h, "16-bit (Borrador)" if badge else "16-bit", "sRGB")
            self.canvas_footer.hide_progress()

        # Enviar al lienzo
        self.canvas.set_image(result.image, crop_rect=result.crop_rect)
        self.canvas.set_show_cropped(self.btn_toggle_crop.isChecked())

        self.btn_save_tiff.setEnabled(True)
        self.btn_to_developer.setEnabled(True)

        self.log(f"✓ {result.message}")
        self.log(f"Resultado final: {w}x{h} px ({mp:.1f} MP){badge} | {result.panels_stitched} de {result.total_panels} paneles integrados.")
        if result.crop_rect:
            cx, cy, cw, ch = result.crop_rect
            cmp = (cw * ch) / 1_000_000.0
            self.log(f"Recorte máximo inscrito (auto-crop): {cw}x{ch} px ({cmp:.1f} MP) [x={cx}, y={cy}].")

    def _on_stitch_cancelled(self):
        self._set_processing_ui(False)
        self.lbl_status.setText("Proceso cancelado por el usuario.")
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.log("⚠ Cosido panorámico cancelado por el usuario.")

    def _on_stitch_error(self, err_msg: str):
        self._set_processing_ui(False)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.lbl_status.setText(f"Error: {err_msg}")
        self.log(f"❌ [ERROR COSIDO] {err_msg}")
        QMessageBox.critical(self, "Error en Cosido Panorámico", f"Ocurrió un error al componer la panorámica:\n\n{err_msg}")

    def _set_processing_ui(self, is_processing: bool):
        self.btn_preview.setVisible(not is_processing)
        self.btn_stitch.setVisible(not is_processing)
        self.btn_cancel.setVisible(is_processing)
        self.progress_bar.setVisible(is_processing)
        self.btn_add_files.setEnabled(not is_processing)
        self.btn_add_dir.setEnabled(not is_processing)
        self.btn_remove.setEnabled(not is_processing)
        self.btn_clear.setEnabled(not is_processing)

    def _on_save_tiff(self, force_format: Optional[str] = None):
        if self.current_result is None:
            return

        is_cropped = self.btn_toggle_crop.isChecked() and self.current_result.cropped_image is not None
        img_to_save = (
            self.current_result.cropped_image
            if is_cropped
            else self.current_result.image
        )

        from gui.export_utils import ask_export_path, run_async_export, save_flat_image
        chosen = ask_export_path(
            self,
            "Guardar Panorámica",
            default_base="panoramica_nocturna",
            force_format=force_format,
            default_format="tiff16",
        )
        if not chosen:
            return
        path, fmt = chosen
        h, w = img_to_save.shape[:2]
        mode_crop = "recortada" if is_cropped else "completa"

        res_ref = self.current_result

        def _save() -> str:
            if fmt == "psd":
                from core.psd_export import export_panorama_layered_psd
                ok, desc_or_err, _ = export_panorama_layered_psd(path, res_ref, cropped=is_cropped, depth=16)
                if not ok:
                    raise RuntimeError(desc_or_err)
                return desc_or_err
            return save_flat_image(path, img_to_save, fmt)

        def _on_ok(desc: str) -> None:
            self.log(f"Panorámica guardada exitosamente ({desc}, {mode_crop}, {w}x{h} px): {path}")
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.set_progress(100, f"Panorámica guardada: {os.path.basename(path)}")

        def _on_err(err: str) -> None:
            self.log(f"❌ [ERROR GUARDADO] No se pudo guardar la imagen: {err}")
            QMessageBox.critical(self, "Error al Guardar", f"No se pudo guardar la imagen:\n{err}")

        run_async_export(
            self,
            _save,
            _on_ok,
            _on_err,
            status_msg=f"Guardando {os.path.basename(path)}...",
        )

    def _on_export_web_clicked(self):
        """Abre el diálogo modal de exportación optimizada para Web y Redes Sociales."""
        if self.current_result is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay panorámica procesada para exportar.")
            return

        is_cropped = self.btn_toggle_crop.isChecked() and self.current_result.cropped_image is not None
        img = (
            self.current_result.cropped_image
            if is_cropped
            else self.current_result.image
        )

        from gui.dialog_web_export import WebExportDialog, extract_exif_bytes
        first_panel = self.panels_metadata[0].filepath if getattr(self, 'panels_metadata', None) and len(self.panels_metadata) > 0 else None
        exif_bytes = extract_exif_bytes(first_panel) if first_panel else None
        base_name = "panoramica_nocturna"

        compare_variants = None
        ann_rgba = getattr(self.current_result, "annotation_rgba", None)
        if ann_rgba is not None:
            if is_cropped and self.current_result.crop_rect is not None:
                rx, ry, rw, rh = self.current_result.crop_rect
                ann_slice = ann_rgba[ry:ry + rh, rx:rx + rw]
            else:
                ann_slice = ann_rgba
            if ann_slice.shape[:2] == img.shape[:2]:
                def _render_pano_annot():
                    alpha = (ann_slice[..., 3:4].astype(np.float32) / 255.0) * 0.90
                    rgb = ann_slice[..., :3].astype(np.float32) / 255.0
                    base_f = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else np.clip(img, 0.0, 1.0)
                    return np.clip(base_f * (1.0 - alpha) + rgb * alpha, 0.0, 1.0)

                compare_variants = {
                    "sky_annotations": {
                        "label": "Foto limpia vs Anotaciones (Plate Solver)",
                        "before": None,
                        "after": _render_pano_annot,
                        "suffixes": ("_1_limpia", "_2_anotada"),
                    }
                }

        dlg = WebExportDialog(
            image_buffer=img,
            default_filename=base_name,
            exif_bytes=exif_bytes,
            source_colorspace="srgb",
            compare_variants=compare_variants,
            parent=self,
        )
        dlg.exec()

    def _update_catalog_download_btn(self):
        if not hasattr(self, "btn_download_catalog"):
            return
        prof = self.combo_plate_catalog.currentData()
        if prof == "auto":
            prof = "lite"
        try:
            from core.plate_solver import get_catalog_path
            installed = get_catalog_path(prof) is not None
        except Exception:
            installed = False
        self.btn_download_catalog.setVisible(not installed)
        self.btn_download_catalog.setEnabled(self.chk_plate_solving.isChecked() and not installed)

    def _on_download_plate_catalog(self):
        prof = self.combo_plate_catalog.currentData()
        if prof == "auto":
            prof = "lite"
        from PySide6.QtWidgets import QProgressDialog
        from PySide6.QtCore import QThread, Signal
        from core.plate_solver import download_catalog

        dlg = QProgressDialog(f"Descargando catálogo '{prof}' desde GitHub Releases...", "Cancelar", 0, 100, self)
        dlg.setWindowTitle("Catálogo Astrométrico")
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        cancelled = {"flag": False}

        class _CatDlWorker(QThread):
            prog = Signal(int, float, float)
            done = Signal(str)
            err = Signal(str)

            def run(self):
                try:
                    path = download_catalog(
                        prof,
                        progress_callback=lambda pct, dl, tot: self.prog.emit(pct, dl, tot),
                        cancel_check=lambda: cancelled["flag"],
                    )
                    self.done.emit(path)
                except Exception as exc:
                    self.err.emit(str(exc))

        worker = _CatDlWorker(self)
        dlg.canceled.connect(lambda: cancelled.__setitem__("flag", True))
        worker.prog.connect(lambda pct, dl, tot: (dlg.setValue(pct), dlg.setLabelText(f"Descargando '{prof}': {dl:.1f} / {tot:.1f} MB ({pct}%)")))
        worker.done.connect(lambda p: (dlg.close(), self._update_catalog_download_btn(), self.chk_plate_solving.setChecked(True), self.log(f"Catálogo '{prof}' instalado: {p}")))
        worker.err.connect(lambda e: (dlg.close(), QMessageBox.warning(self, "Descarga de Catálogo", e)))
        self._cat_dl_worker = worker
        worker.start()

    def _on_export_to_developer(self):
        if self.current_result is None:
            return

        win = self.window()
        if hasattr(win, "confirm_developer_replace") and not win.confirm_developer_replace():
            return

        is_cropped = self.btn_toggle_crop.isChecked() and self.current_result.cropped_image is not None
        img_to_export = (
            self.current_result.cropped_image
            if is_cropped
            else self.current_result.image
        )

        try:
            self._pending_developer_layers = None
            ann_rgba = getattr(self.current_result, "annotation_rgba", None)
            if ann_rgba is not None:
                if is_cropped and self.current_result.crop_rect is not None:
                    rx, ry, rw, rh = self.current_result.crop_rect
                    ann_slice = ann_rgba[ry:ry + rh, rx:rx + rw]
                else:
                    ann_slice = ann_rgba
                if ann_slice.shape[:2] == img_to_export.shape[:2]:
                    rgb_f32 = np.ascontiguousarray(ann_slice[..., :3].astype(np.float32) * (1.0 / 255.0))
                    alpha_f32 = np.ascontiguousarray(ann_slice[..., 3].astype(np.float32) * (1.0 / 255.0))
                    self._pending_developer_layers = [{
                        "name": "Constelaciones y Estrellas",
                        "image_data": rgb_f32,
                        "brush_mask": alpha_f32,
                        "blend_mode": "normal",
                        "opacity": 0.90,
                    }]

            temp_path = os.path.join(tempfile.gettempdir(), f"astroloom_panorama_{int(time.time())}.tif")
            save_tiff_with_icc(temp_path, img_to_export, compression='zlib', photometric='rgb')
            self.export_to_developer.emit(temp_path)
            h, w = img_to_export.shape[:2]
            mode_crop = "recortada" if is_cropped else "completa"
            self.log(f"Panorámica ({mode_crop}, {w}x{h} px) exportada exitosamente al Revelador: {temp_path}")
        except Exception as e:
            if hasattr(win, "cancel_developer_replace"):
                win.cancel_developer_replace()
            self.log(f"❌ [ERROR TRANSFERENCIA REVELADOR] {e}")
            QMessageBox.critical(self, "Error de Transferencia", f"No se pudo transferir la panorámica al Revelador:\n{e}")

    def _on_save_session(self):
        if not self.panels_metadata:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay paneles cargados para guardar.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Sesión de Panorámica",
            "sesion_panoramica.panoloom",
            "Sesión Panorámica (*.panoloom)"
        )
        if not path:
            return

        session_data = {
            "panels": [
                {
                    "filepath": m.filepath,
                    "filename": m.filename,
                    "is_included": m.is_included,
                    "focal": m.focal_length_mm,
                    "time": m.time_str
                } for m in self.panels_metadata
            ],
            # Ráfaga / Apilado previo por tesela
            "burst_stacking": self.box_burst.isChecked(),
            "burst_count": self.combo_burst_count.currentData(),
            "mount_mode": self.combo_mount_mode.currentData(),
            "burst_use_mask": self.chk_auto_mask.isChecked(),
            # Disposición y Geometría
            "layout_mode": self.combo_layout_mode.currentData(),
            "grid_rows": self.spin_rows.value(),
            "grid_cols": self.spin_cols.value(),
            "projection": self.combo_projection.currentData(),
            "focal_auto": self.chk_focal_auto.isChecked(),
            "focal_override": self.spin_focal.value(),
            "wave_correction": self.chk_wave_correction.isChecked(),
            "arch_curvature": self.slider_arch.value(),
            # Algoritmos Astro y Fusión
            "astro_mode": self.chk_astro_mode.isChecked(),
            "star_matching": self.chk_star_matching.isChecked(),
            "min_inliers": self.spin_min_inliers.value(),
            "exposure_comp": self.chk_exposure_comp.isChecked(),
            "vignette_auto": self.chk_vignette_auto.isChecked(),
            "vignette_amount": self.slider_vignette.value(),
            "use_auto_mask": self.chk_auto_mask_pano.isChecked(),
            "blend_mode": self.combo_blend.currentData(),
            "blend_bands": self.spin_bands.value(),
            "auto_crop": self.chk_auto_crop.isChecked(),
            "max_canvas_mp": self.combo_max_mp.currentData(),
            "geometry_corrected": bool(getattr(self, "_last_pano_geometry_corrected", False)),
            "lens_profile_name": str(getattr(self, "_last_pano_lens_profile_name", "") or ""),
            "lens_state": self.lens_widget.get_state() if hasattr(self, "lens_widget") else None,
        }

        if save_panorama_session(path, session_data):
            self.log(f"Sesión de panorámica guardada ({len(self.panels_metadata)} paneles): {path}")
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.set_progress(100, f"Sesión guardada: {os.path.basename(path)}")
        else:
            self.log(f"❌ [ERROR SESIÓN] No se pudo guardar la sesión en: {path}")
            QMessageBox.critical(self, "Error", "No se pudo guardar el archivo de sesión.")

    def _on_load_session(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Cargar Sesión de Panorámica",
            "",
            "Sesión Panorámica (*.panoloom *.panosess)"
        )
        if not path:
            return

        data = load_panorama_session(path)
        if not data:
            self.log(f"❌ [ERROR SESIÓN] No se pudo leer el archivo de sesión: {path}")
            QMessageBox.critical(self, "Error", "No se pudo cargar o interpretar el archivo de sesión.")
            return

        # Restaurar paneles y su estado de inclusión
        panel_infos = data.get("panels", [])
        paths = [p["filepath"] for p in panel_infos if os.path.exists(p.get("filepath", ""))]
        if paths:
            self.panels_metadata.clear()
            self.load_filepaths(paths)
            inc_map = {p["filepath"]: p.get("is_included", True) for p in panel_infos}
            for row in range(self.table_panels.rowCount()):
                item = self.table_panels.item(row, 0)
                if row < len(self.panels_metadata):
                    fp = self.panels_metadata[row].filepath
                    is_inc = inc_map.get(fp, True)
                    self.panels_metadata[row].is_included = is_inc
                    if item:
                        item.setCheckState(Qt.Checked if is_inc else Qt.Unchecked)

        # Restaurar Ráfaga / Apilado previo
        self.box_burst.setChecked(data.get("burst_stacking", False))
        burst_c = data.get("burst_count", 2)
        idx_bc = self.combo_burst_count.findData(burst_c)
        if idx_bc >= 0:
            self.combo_burst_count.setCurrentIndex(idx_bc)

        mount = data.get("mount_mode", "tripod")
        idx_mm = self.combo_mount_mode.findData(mount)
        if idx_mm >= 0:
            self.combo_mount_mode.setCurrentIndex(idx_mm)

        self.chk_auto_mask.setChecked(data.get("burst_use_mask", data.get("use_auto_mask", False)))

        # Restaurar Disposición y Geometría
        layout = data.get("layout_mode", "auto")
        idx_l = self.combo_layout_mode.findData(layout)
        if idx_l >= 0:
            self.combo_layout_mode.setCurrentIndex(idx_l)

        self.spin_rows.setValue(data.get("grid_rows", 1))
        self.spin_cols.setValue(data.get("grid_cols", 1))

        proj = data.get("projection", "spherical")
        idx_p = self.combo_projection.findData(proj)
        if idx_p >= 0:
            self.combo_projection.setCurrentIndex(idx_p)

        self.chk_focal_auto.setChecked(data.get("focal_auto", True))
        self.spin_focal.setValue(data.get("focal_override", 24))
        self.chk_wave_correction.setChecked(data.get("wave_correction", True))
        self.slider_arch.setValue(data.get("arch_curvature", 0))

        # Restaurar Algoritmos Astro y Fusión
        self.chk_astro_mode.setChecked(data.get("astro_mode", True))
        self.chk_star_matching.setChecked(data.get("star_matching", True))
        self.spin_min_inliers.setValue(data.get("min_inliers", 6))
        self.chk_exposure_comp.setChecked(data.get("exposure_comp", True))
        self.chk_vignette_auto.setChecked(data.get("vignette_auto", True))
        self.slider_vignette.setValue(data.get("vignette_amount", 50))
        self.chk_auto_mask_pano.setChecked(data.get("use_auto_mask", True))

        blend = data.get("blend_mode", "multiband")
        idx_b = self.combo_blend.findData(blend)
        if idx_b >= 0:
            self.combo_blend.setCurrentIndex(idx_b)

        self.spin_bands.setValue(data.get("blend_bands", 5))
        self.chk_auto_crop.setChecked(data.get("auto_crop", True))
        idx_mp = self.combo_max_mp.findData(data.get("max_canvas_mp", 0))
        if idx_mp >= 0:
            self.combo_max_mp.setCurrentIndex(idx_mp)

        self._last_pano_geometry_corrected = bool(data.get("geometry_corrected", False))
        self._last_pano_lens_profile_name = str(data.get("lens_profile_name", "") or "")
        if hasattr(self, "lens_widget"):
            self.lens_widget.set_state(data.get("lens_state"))

        self._update_ingest_summary()
        self.log(f"Sesión de panorámica cargada exitosamente: {path} ({len(paths)} paneles restaurados).")
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.set_progress(100, f"Sesión cargada: {os.path.basename(path)}")

    def shutdown(self) -> None:
        stop_qthreads_on(self, ("_stitch_worker", "_meta_worker", "_cat_dl_worker", "_export_worker"))
        if getattr(self, "current_result", None) is not None and hasattr(self.current_result, "cleanup_panel_layers"):
            self.current_result.cleanup_panel_layers()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
