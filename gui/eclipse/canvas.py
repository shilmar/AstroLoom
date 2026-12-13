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



class EclipseModeToggle(QWidget):
    """
    Selector de modalidad Sol / Luna en formato sub-pestañas integradas.
    Diseño armónico con las pestañas de navegación principales de AstroLoom.
    """
    mode_changed = Signal(str)  # "solar" o "lunar"

    def __init__(self, parent=None, is_solar: bool = True):
        super().__init__(parent)
        self._is_solar = is_solar

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.setSpacing(2)

        self.btn_solar = QPushButton(" Eclipse Solar")
        self.btn_solar.setCheckable(True)
        self.btn_solar.setCursor(Qt.PointingHandCursor)

        self.btn_lunar = QPushButton(" Eclipse Lunar")
        self.btn_lunar.setCheckable(True)
        self.btn_lunar.setCursor(Qt.PointingHandCursor)

        tab_style = f"""
            QPushButton {{
                font-size: 12px;
                font-weight: bold;
                padding: 7px 12px;
                background-color: {BG_PANEL};
                color: {TEXT_SECONDARY};
                border: 1px solid {BORDER_BASE};
                border-bottom: 2px solid transparent;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                border-bottom-left-radius: 0px;
                border-bottom-right-radius: 0px;
            }}
            QPushButton:hover:!checked {{
                background-color: {BG_CARD};
                color: {TEXT_PRIMARY};
            }}
            QPushButton:checked {{
                background-color: {BG_CARD};
                color: {ON_PRIMARY};
                border-color: {BORDER_BASE};
                border-bottom: 2px solid {ACCENT_COBALT};
            }}
        """
        self.btn_solar.setStyleSheet(tab_style)
        self.btn_lunar.setStyleSheet(tab_style)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.group.addButton(self.btn_solar)
        self.group.addButton(self.btn_lunar)

        self.btn_solar.clicked.connect(lambda: self.set_solar(True))
        self.btn_lunar.clicked.connect(lambda: self.set_solar(False))

        layout.addWidget(self.btn_solar, 1)
        layout.addWidget(self.btn_lunar, 1)

        self._update_state(is_solar)

    def _update_state(self, solar: bool):
        self._is_solar = solar
        if solar:
            self.btn_solar.setChecked(True)
            self.btn_solar.setIcon(get_icon("sun", color=ACCENT_COBALT))
            self.btn_lunar.setIcon(get_icon("moon", color=TEXT_MUTED))
        else:
            self.btn_lunar.setChecked(True)
            self.btn_solar.setIcon(get_icon("sun", color=TEXT_MUTED))
            self.btn_lunar.setIcon(get_icon("moon", color=ACCENT_COBALT))

    def is_solar(self) -> bool:
        return self._is_solar

    def isChecked(self) -> bool:
        return self._is_solar

    def set_solar(self, solar: bool):
        if self._is_solar != solar:
            self._update_state(solar)
            self.mode_changed.emit("solar" if solar else "lunar")



class EclipseCanvas(QWidget):
    """
    Lienzo interactivo optimizado para eclipses.
    Permite zoom con rueda, paneo con arrastre, visualización del disco/limbo
    y selección interactiva del centro haciendo clic.
    """
    center_clicked = Signal(float, float)
    files_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._drag_hover: bool = False
        self.orig_f32: np.ndarray = None
        self.base_pixmap: QPixmap = None

        # Transformación de vista
        self.zoom_level: float = 1.0
        self.pan_offset = QPoint(0, 0)
        self.last_mouse_pos = QPoint(0, 0)
        self.is_panning: bool = False

        # Guía geométrica del eclipse
        self.show_guide: bool = True
        self.center_x: float = 0.0
        self.center_y: float = 0.0
        self.radius: float = 0.0
        self.mask_offset: float = -2.5
        self.pick_center_mode: bool = False

        # Comparador interactivo de cortina (Split-View)
        self.split_helper = SplitViewHelper()

    @property
    def image(self) -> Optional[np.ndarray]:
        return self.orig_f32

    def set_image(self, img_f32: np.ndarray):
        """Asigna y renderiza una imagen float32 en rango [0, 1]."""
        self.orig_f32 = img_f32
        h, w = img_f32.shape[:2]

        if hasattr(self.parent(), 'canvas_footer') and img_f32 is not None:
            self.parent().canvas_footer.set_image_info(w, h, "32-bit Float", "sRGB")

        img_u8 = np.clip(img_f32 * 255.0, 0, 255).astype(np.uint8)
        if img_u8.ndim == 2:
            img_u8 = np.stack([img_u8] * 3, axis=-1)

        bytes_per_line = 3 * w
        qimg = QImage(img_u8.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.base_pixmap = QPixmap.fromImage(qimg)

        self.reset_view()
        self.update()

    def reset_view(self):
        """Ajusta el zoom para que la imagen quepa completa en el lienzo."""
        if self.base_pixmap is None:
            return
        vw, vh = self.width(), self.height()
        iw, ih = self.base_pixmap.width(), self.base_pixmap.height()
        if iw > 0 and ih > 0:
            scale_w = vw / iw
            scale_h = vh / ih
            self.zoom_level = min(scale_w, scale_h) * 0.95
            self.pan_offset = QPoint(
                int((vw - iw * self.zoom_level) / 2),
                int((vh - ih * self.zoom_level) / 2)
            )

    def set_zoom_100(self, active: bool = True):
        """Ajusta el nivel de aumento al 100% nativo centrado en el visor."""
        if self.base_pixmap is None:
            return
        if active:
            self.zoom_level = 1.0
            vw, vh = self.width(), self.height()
            iw, ih = self.base_pixmap.width(), self.base_pixmap.height()
            self.pan_offset = QPoint(
                int((vw - iw) / 2),
                int((vh - ih) / 2)
            )
        else:
            self.reset_view()
        self.update()

    def fit_view(self):
        """Ajusta la imagen completa a la ventana."""
        self.reset_view()
        self.update()

    def set_guide_params(self, cx: float, cy: float, r: float, show: bool = True, mask_offset: float = -2.5):
        """Actualiza las coordenadas de la guía circular de limbo y máscara interna."""
        self.center_x = cx
        self.center_y = cy
        self.radius = r
        self.show_guide = show
        self.mask_offset = mask_offset
        self.update()

    def set_split_view_enabled(self, enabled: bool) -> None:
        """Activa o desactiva la cortina comparadora interactiva."""
        if self.split_helper.set_enabled(enabled):
            self.update()

    def set_split_orientation(self, orientation: str) -> None:
        """Establece la orientación de la cortina ('vertical' u 'horizontal')."""
        if self.split_helper.set_orientation(orientation):
            self.update()

    def toggle_split_orientation(self) -> str:
        """Alterna entre orientación vertical y horizontal."""
        new_ori = self.split_helper.toggle_orientation()
        self.update()
        return new_ori

    def set_before_image(self, img_f32: Optional[np.ndarray]) -> None:
        """Asigna la imagen de referencia previa ('Antes') a partir de un array float32/uint8."""
        self.split_helper.set_before_image(img_f32)
        if self.split_helper.enabled:
            self.update()

    def set_before_pixmap(self, pixmap: Optional[QPixmap]) -> None:
        """Asigna la imagen de referencia previa ('Antes') directamente como QPixmap."""
        self.split_helper.set_before_pixmap(pixmap)
        if self.split_helper.enabled:
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(18, 18, 22))

        if self.base_pixmap is None:
            painter.setPen(QColor(150, 150, 160))
            painter.drawText(self.rect(), Qt.AlignCenter, translate_text("Carga una serie de bracketing para comenzar."))
            if self._drag_hover:
                self._draw_drag_feedback(painter)
            return

        # Dibujar imagen con zoom y pan (o cortina interactiva Antes / Después)
        iw = self.base_pixmap.width() * self.zoom_level
        ih = self.base_pixmap.height() * self.zoom_level
        target_rect = QRectF(self.pan_offset.x(), self.pan_offset.y(), iw, ih)

        if self.split_helper.enabled and self.split_helper.before_pixmap and not self.split_helper.before_pixmap.isNull():
            self.split_helper.draw(
                painter, target_rect,
                self.split_helper.before_pixmap,
                self.base_pixmap,
                badge_before="BASE HDR",
                badge_after="FILTRADA"
            )
        else:
            painter.drawPixmap(target_rect.toRect(), self.base_pixmap)

        # Realimentación visual al arrastrar archivos sobre el visor
        if self._drag_hover:
            self._draw_drag_feedback(painter)

        # Dibujar guía geométrica del limbo y máscara interna si está habilitada
        if self.show_guide and self.radius > 5:
            scx = self.pan_offset.x() + self.center_x * self.zoom_level
            scy = self.pan_offset.y() + self.center_y * self.zoom_level
            sr = self.radius * self.zoom_level
            mask_r = max(2.0, self.radius + self.mask_offset)
            smr = mask_r * self.zoom_level

            # 1. Guía de limbo físico (Cian discontinuo)
            pen_bg = QPen(QColor(0, 0, 0, 220), 3, Qt.DashLine)
            pen_fg = QPen(QColor(0, 240, 255, 240), 1.5, Qt.DashLine)

            painter.setBrush(Qt.NoBrush)
            painter.setPen(pen_bg)
            painter.drawEllipse(QPoint(int(scx), int(scy)), int(sr), int(sr))
            painter.setPen(pen_fg)
            painter.drawEllipse(QPoint(int(scx), int(scy)), int(sr), int(sr))

            # 2. Guía de máscara lunar interior (Ámbar punteado)
            if smr > 3:
                pen_mask_bg = QPen(QColor(0, 0, 0, 200), 2.5, Qt.DotLine)
                pen_mask_fg = QPen(QColor(255, 183, 77, 230), 1.3, Qt.DotLine)
                painter.setPen(pen_mask_bg)
                painter.drawEllipse(QPoint(int(scx), int(scy)), int(smr), int(smr))
                painter.setPen(pen_mask_fg)
                painter.drawEllipse(QPoint(int(scx), int(scy)), int(smr), int(smr))

            # Cruz central
            cl = 10
            painter.setPen(pen_bg)
            painter.drawLine(int(scx - cl), int(scy), int(scx + cl), int(scy))
            painter.drawLine(int(scx), int(scy - cl), int(scx), int(scy + cl))
            painter.setPen(pen_fg)
            painter.drawLine(int(scx - cl), int(scy), int(scx + cl), int(scy))
            painter.drawLine(int(scx), int(scy - cl), int(scx), int(scy + cl))

            painter.setPen(QColor(0, 240, 255))
            font = QFont()
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            info_txt = f"Limbo: R={self.radius:.1f}px | Máscara: R={mask_r:.1f}px ({self.mask_offset:+.1f}px)"
            painter.drawText(int(scx + sr + 8), int(scy), info_txt)

    def mousePressEvent(self, event):
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self.is_panning = True
            self.last_mouse_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.LeftButton:
            if self.base_pixmap and self.split_helper.enabled:
                iw = self.base_pixmap.width() * self.zoom_level
                ih = self.base_pixmap.height() * self.zoom_level
                target_rect = QRectF(self.pan_offset.x(), self.pan_offset.y(), iw, ih)
                if self.split_helper.handle_mouse_press(event.pos(), target_rect, is_double_click=False):
                    self.setCursor(Qt.SplitVCursor if self.split_helper.orientation == "horizontal" else Qt.SplitHCursor)
                    self.update()
                    return

            if self.pick_center_mode and self.base_pixmap is not None:
                img_x = (event.position().x() - self.pan_offset.x()) / self.zoom_level
                img_y = (event.position().y() - self.pan_offset.y()) / self.zoom_level
                iw, ih = self.base_pixmap.width(), self.base_pixmap.height()
                if 0 <= img_x < iw and 0 <= img_y < ih:
                    self.center_clicked.emit(img_x, img_y)
                    self.pick_center_mode = False
                    self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self.base_pixmap and self.split_helper.enabled:
            iw = self.base_pixmap.width() * self.zoom_level
            ih = self.base_pixmap.height() * self.zoom_level
            target_rect = QRectF(self.pan_offset.x(), self.pan_offset.y(), iw, ih)
            if self.split_helper.handle_mouse_press(event.pos(), target_rect, is_double_click=True):
                self.update()
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self.is_panning:
            delta = event.pos() - self.last_mouse_pos
            self.pan_offset += delta
            self.last_mouse_pos = event.pos()
            self.update()
            return

        if self.base_pixmap and self.split_helper.enabled:
            iw = self.base_pixmap.width() * self.zoom_level
            ih = self.base_pixmap.height() * self.zoom_level
            target_rect = QRectF(self.pan_offset.x(), self.pan_offset.y(), iw, ih)
            handled, cursor = self.split_helper.handle_mouse_move(event.pos(), target_rect)
            if handled:
                self.update()
                return
            if not self.pick_center_mode:
                if cursor is not None:
                    self.setCursor(cursor)
                elif not self.is_panning:
                    self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self.is_panning = False
            self.setCursor(Qt.CrossCursor if self.pick_center_mode else Qt.ArrowCursor)
            return

        if event.button() == Qt.LeftButton and self.split_helper.is_dragging:
            self.split_helper.handle_mouse_release()
            self.setCursor(Qt.ArrowCursor)
            self.update()
            return

    def wheelEvent(self, event):
        if self.base_pixmap is None:
            return
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 0.87
        new_zoom = np.clip(self.zoom_level * factor, 0.05, 30.0)

        mouse_pos = event.position()
        self.pan_offset = QPoint(
            int(mouse_pos.x() - (mouse_pos.x() - self.pan_offset.x()) * (new_zoom / self.zoom_level)),
            int(mouse_pos.y() - (mouse_pos.y() - self.pan_offset.y()) * (new_zoom / self.zoom_level))
        )
        self.zoom_level = new_zoom
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.base_pixmap is not None and self.zoom_level == 1.0:
            self.reset_view()

    def _draw_drag_feedback(self, painter: QPainter) -> None:
        """Dibuja un marco delimitador punteado y una insignia informativa durante el arrastre."""
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(ACCENT_COBALT), 2, Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(18, 18, 20, 180)))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(6, 6, -6, -6), 8.0, 8.0)

        cw, ch = 270, 42
        cx = (self.width() - cw) / 2
        cy = (self.height() - ch) / 2
        pill_rect = QRectF(cx, cy, cw, ch)
        painter.setPen(QPen(QColor(ACCENT_COBALT), 1.5))
        painter.setBrush(QBrush(QColor(26, 26, 30, 240)))
        painter.drawRoundedRect(pill_rect, 6.0, 6.0)
        painter.setPen(QColor(ON_PRIMARY))
        f = painter.font()
        f.setBold(True)
        f.setPointSize(10)
        painter.setFont(f)
        painter.drawText(pill_rect, Qt.AlignCenter, translate_text("Soltar archivo(s) para cargar"))
        painter.restore()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._drag_hover = True
            self.update()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._drag_hover = False
        self.update()
        event.accept()

    def dropEvent(self, event) -> None:
        self._drag_hover = False
        self.update()
        paths = collect_image_files_from_mime(event.mimeData())
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()
