"""Submódulo crop_tool de MaskCanvas."""
from typing import Optional, Tuple, Dict, Any, List, Union
import math
import cv2
import numpy as np
from core.tiled_mask import TiledMask256
from core.i18n import translate_text
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from gui.canvas_viewport import (
    CpuViewportSurface,
    GpuViewportSurface,
    resolve_use_gpu_viewport,
)
from gui.widgets.drop_widgets import collect_image_files_from_mime
from gui.theme import (
    ACCENT_COBALT, BG_CANVAS, BG_PANEL, ON_PRIMARY, OVERLAY_ACTIVE, OVERLAY_GUIDE,
    OVERLAY_MAGENTA, OVERLAY_PURPLE, OVERLAY_WARN, STATUS_INFO, TEXT_PRIMARY
)

try:
    import astroloom_rs
    HAS_RUST_RENDERER = hasattr(astroloom_rs, "render_canvas_frame_rs")
    HAS_RUST_BRUSH = hasattr(astroloom_rs, "stamp_brush_stroke_rs")
except ImportError:
    HAS_RUST_RENDERER = False
    HAS_RUST_BRUSH = False


def compute_level_line_delta(
    p0: QPointF, p1: QPointF, min_len_px: float = 12.0
) -> Optional[Tuple[str, float]]:
    """
    Calcula el ajuste angular (convención CropToolbar: + horario) para volver
    perfectamente horizontal o vertical la recta entre `p0` y `p1`.
    Retorna `(eje, delta_grados)` con eje `'H'` o `'V'`, o `None` si el trazo es muy corto.
    """
    dx = float(p1.x() - p0.x())
    dy = float(p1.y() - p0.y())
    if math.hypot(dx, dy) < min_len_px:
        return None
    if abs(dx) >= abs(dy):
        if dx < 0.0:
            dx, dy = -dx, -dy
        return ("H", -math.degrees(math.atan2(dy, dx)))
    if dy < 0.0:
        dx, dy = -dx, -dy
    return ("V", math.degrees(math.atan2(dx, dy)))


class CanvasCropToolMixin:
    """Mixin de crop_tool para MaskCanvas."""

    def set_crop_mode(self, enabled: bool) -> None:
        """Activa o desactiva la herramienta interactiva de recorte."""
        if self.crop_mode != enabled:
            self.crop_mode = enabled
            if enabled:
                self.layer_move_active = False
                if self.eyedropper_active:
                    self.set_eyedropper_active(False)
                if self.magnifier_active:
                    self.set_magnifier_active(False)
                if self.split_view_enabled:
                    self.split_view_enabled = False
                    self.split_toggled.emit(False)
                if self.is_zoomed:
                    self.is_zoomed = False
                    self.zoom_center_img = None
                    self.zoom_toggled.emit(False, 0.5, 0.5)
                if self.crop_rect_norm.isEmpty() or self.crop_rect_norm.width() <= 0:
                    self.crop_rect_norm = QRectF(0.0, 0.0, 1.0, 1.0)
                if self.crop_aspect_ratio is not None and self.base_pixmap:
                    self._enforce_aspect_ratio()
                self._emit_crop_size()
            else:
                self._crop_drag_mode = None
                self._crop_drag_start_pos = None
                self._crop_drag_start_rect = None
                if getattr(self, "crop_level_line_active", False):
                    self.set_crop_level_line_active(False)
                if not self.enable_masking:
                    self.setCursor(Qt.ArrowCursor)
            self.crop_toggled.emit(enabled)
            self.update()

    def set_native_image_size(self, size: Optional[Tuple[int, int]]) -> None:
        """Configura las dimensiones nativas reales (ancho, alto) de la imagen para el cálculo de píxeles."""
        self.native_image_size = size
        if self.crop_mode:
            self._emit_crop_size()
            self.update()

    def set_crop_aspect_ratio(self, ratio: Optional[float]) -> None:
        """Establece la relación de aspecto forzada (ancho / alto, ej. 16/9, 1.0) o None para libre."""
        self.crop_aspect_ratio = ratio
        if self.crop_mode and ratio is not None and self.base_pixmap and not self.base_pixmap.isNull():
            self._enforce_aspect_ratio()
            self._emit_crop_size()
            self.update()

    def set_crop_angle(self, angle: float) -> None:
        """Establece el ángulo de rotación / nivelación en grados (-45.0 a +45.0)."""
        self.crop_angle = float(angle)
        self.update()

    def set_crop_level_line_active(self, active: bool) -> None:
        """Activa o desactiva la regla interactiva de nivelación sobre el lienzo."""
        active_b = bool(active) and bool(self.crop_mode)
        if getattr(self, "crop_level_line_active", False) != active_b:
            self.crop_level_line_active = active_b
            if not active_b:
                if self._crop_drag_mode == "level_line":
                    self._crop_drag_mode = None
                self._crop_level_p0 = None
                self._crop_level_p1 = None
                self.setCursor(Qt.ArrowCursor)
            else:
                self.setCursor(Qt.CrossCursor)
            self.crop_level_line_toggled.emit(active_b)
            self.update()

    @staticmethod
    def _compute_level_line_delta(
        p0: QPointF, p1: QPointF, min_len_px: float = 12.0
    ) -> Optional[Tuple[str, float]]:
        return compute_level_line_delta(p0, p1, min_len_px=min_len_px)

    def set_crop_guides(self, guides: str) -> None:
        """Configura el tipo de guías de composición ('thirds', 'grid', 'none')."""
        if guides in ("thirds", "grid", "none"):
            self.crop_guides = guides
            self.update()

    def reset_crop_rect(self) -> None:
        """Restablece el marco de recorte al 100% de la imagen y el ángulo a 0°."""
        self.crop_rect_norm = QRectF(0.0, 0.0, 1.0, 1.0)
        self.crop_angle = 0.0
        if self.crop_aspect_ratio is not None and self.base_pixmap and not self.base_pixmap.isNull():
            self._enforce_aspect_ratio()
        self._emit_crop_size()
        self.update()

    def _get_crop_screen_rect(self) -> QRectF:
        """Calcula el rectángulo del marco de recorte proyectado en coordenadas de pantalla del widget."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return QRectF()
        target_rect, source_rect, scale = self.get_render_geometry()
        if scale <= 0:
            return QRectF()
        iw = float(self.base_pixmap.width())
        ih = float(self.base_pixmap.height())
        px_x = self.crop_rect_norm.x() * iw
        px_y = self.crop_rect_norm.y() * ih
        px_w = self.crop_rect_norm.width() * iw
        px_h = self.crop_rect_norm.height() * ih

        sx = target_rect.x() + (px_x - source_rect.x()) * scale
        sy = target_rect.y() + (px_y - source_rect.y()) * scale
        sw = px_w * scale
        sh = px_h * scale
        return QRectF(sx, sy, sw, sh)

    def _get_crop_handles(self, s: QRectF) -> Dict[str, QRectF]:
        """Calcula las cajas envolventes de los 8 tiradores de recorte en pantalla."""
        hr = 7.0
        d = hr * 2.0
        return {
            "tl": QRectF(s.left() - hr, s.top() - hr, d, d),
            "tc": QRectF(s.center().x() - hr, s.top() - hr, d, d),
            "tr": QRectF(s.right() - hr, s.top() - hr, d, d),
            "mr": QRectF(s.right() - hr, s.center().y() - hr, d, d),
            "br": QRectF(s.right() - hr, s.bottom() - hr, d, d),
            "bc": QRectF(s.center().x() - hr, s.bottom() - hr, d, d),
            "bl": QRectF(s.left() - hr, s.bottom() - hr, d, d),
            "ml": QRectF(s.left() - hr, s.center().y() - hr, d, d),
        }

    def _hit_test_crop(self, pt: QPointF) -> Optional[str]:
        """Determina sobre qué parte del marco de recorte está situado el cursor."""
        s = self._get_crop_screen_rect()
        if s.isEmpty():
            return None
        handles = self._get_crop_handles(s)
        for name, rect in handles.items():
            if rect.adjusted(-4, -4, 4, 4).contains(pt):
                return name
        if s.contains(pt):
            return "move"
        target_rect, _, _ = self.get_render_geometry()
        if target_rect.contains(pt):
            return "new"
        return None

    def _cursor_for_crop_handle(self, handle: Optional[str]) -> QCursor:
        """Retorna el cursor contextual adecuado según el tirador activo."""
        if handle in ("tl", "br"):
            return QCursor(Qt.SizeFDiagCursor)
        elif handle in ("tr", "bl"):
            return QCursor(Qt.SizeBDiagCursor)
        elif handle in ("tc", "bc"):
            return QCursor(Qt.SizeVerCursor)
        elif handle in ("ml", "mr"):
            return QCursor(Qt.SizeHorCursor)
        elif handle == "move":
            return QCursor(Qt.SizeAllCursor)
        elif handle == "new":
            return QCursor(Qt.CrossCursor)
        return QCursor(Qt.ArrowCursor)

    def _enforce_aspect_ratio(self, anchor: str = "center") -> None:
        """Ajusta crop_rect_norm para satisfacer exactamente crop_aspect_ratio."""
        if not self.crop_aspect_ratio or not self.base_pixmap or self.base_pixmap.isNull():
            return
        iw = float(self.base_pixmap.width())
        ih = float(self.base_pixmap.height())
        r_norm = self.crop_aspect_ratio * (ih / iw)
        r = self.crop_rect_norm
        cur_w = max(0.01, r.width())

        new_w = cur_w
        new_h = cur_w / r_norm
        if new_h > 1.0:
            new_h = 1.0
            new_w = new_h * r_norm
        if new_w > 1.0:
            new_w = 1.0
            new_h = new_w / r_norm

        if anchor == "tl":
            new_x = r.left()
            new_y = r.top()
            if new_x + new_w > 1.0:
                new_x = 1.0 - new_w
            if new_y + new_h > 1.0:
                new_y = 1.0 - new_h
        else:
            cx = r.center().x()
            cy = r.center().y()
            new_x = max(0.0, min(1.0 - new_w, cx - new_w / 2.0))
            new_y = max(0.0, min(1.0 - new_h, cy - new_h / 2.0))

        self.crop_rect_norm = QRectF(new_x, new_y, new_w, new_h)

    def _emit_crop_size(self) -> None:
        """Emite la señal de cambio de resolución del recorte actual."""
        if self.native_image_size:
            iw, ih = self.native_image_size
        elif self.base_pixmap and not self.base_pixmap.isNull():
            iw = self.base_pixmap.width()
            ih = self.base_pixmap.height()
        else:
            return
        px_w = int(round(self.crop_rect_norm.width() * iw))
        px_h = int(round(self.crop_rect_norm.height() * ih))
        self.crop_rect_changed.emit(px_w, px_h)

    def _handle_crop_drag(self, pt: QPointF) -> None:
        """Calcula la nueva geometría del marco de recorte durante el arrastre con el ratón."""
        if self._crop_drag_start_pos is None or self._crop_drag_start_rect is None or not self.base_pixmap:
            return
        target_rect, source_rect, scale = self.get_render_geometry()
        if scale <= 0:
            return

        iw = float(self.base_pixmap.width())
        ih = float(self.base_pixmap.height())
        dx_norm = (pt.x() - self._crop_drag_start_pos.x()) / (scale * iw)
        dy_norm = (pt.y() - self._crop_drag_start_pos.y()) / (scale * ih)

        orig = self._crop_drag_start_rect

        if self._crop_drag_mode == "move":
            new_x = float(np.clip(orig.x() + dx_norm, 0.0, 1.0 - orig.width()))
            new_y = float(np.clip(orig.y() + dy_norm, 0.0, 1.0 - orig.height()))
            self.crop_rect_norm = QRectF(new_x, new_y, orig.width(), orig.height())
            self._emit_crop_size()
            self.update()
            return

        if self._crop_drag_mode == "new":
            p1 = self._widget_to_norm_img(self._crop_drag_start_pos)
            p2 = self._widget_to_norm_img(pt)
            if p1 and p2:
                x1, x2 = min(p1.x(), p2.x()), max(p1.x(), p2.x())
                y1, y2 = min(p1.y(), p2.y()), max(p1.y(), p2.y())
                w = max(0.02, x2 - x1)
                h = max(0.02, y2 - y1)
                self.crop_rect_norm = QRectF(x1, y1, w, h)
                if self.crop_aspect_ratio is not None:
                    self._enforce_aspect_ratio(anchor="tl")
                self._emit_crop_size()
                self.update()
            return

        # Ajuste de bordes y esquinas
        left = orig.left()
        right = orig.right()
        top = orig.top()
        bottom = orig.bottom()

        if "l" in self._crop_drag_mode:
            left = min(right - 0.02, max(0.0, orig.left() + dx_norm))
        if "r" in self._crop_drag_mode:
            right = max(left + 0.02, min(1.0, orig.right() + dx_norm))
        if "t" in self._crop_drag_mode:
            top = min(bottom - 0.02, max(0.0, orig.top() + dy_norm))
        if "b" in self._crop_drag_mode:
            bottom = max(top + 0.02, min(1.0, orig.bottom() + dy_norm))

        new_w = right - left
        new_h = bottom - top

        # Imponer relación de aspecto fija si está configurada
        if self.crop_aspect_ratio is not None:
            r_norm = self.crop_aspect_ratio * (ih / iw)
            if self._crop_drag_mode in ("ml", "mr"):
                new_h = new_w / r_norm
                cy = (top + bottom) / 2.0
                top = max(0.0, cy - new_h / 2.0)
                bottom = min(1.0, top + new_h)
                if bottom >= 1.0:
                    top = max(0.0, 1.0 - new_h)
            elif self._crop_drag_mode in ("tc", "bc"):
                new_w = new_h * r_norm
                cx = (left + right) / 2.0
                left = max(0.0, cx - new_w / 2.0)
                right = min(1.0, left + new_w)
                if right >= 1.0:
                    left = max(0.0, 1.0 - new_w)
            elif self._crop_drag_mode == "br":
                new_h = new_w / r_norm
                bottom = top + new_h
                if bottom > 1.0:
                    bottom = 1.0
                    new_h = bottom - top
                    new_w = new_h * r_norm
                    right = left + new_w
            elif self._crop_drag_mode == "bl":
                new_h = new_w / r_norm
                bottom = top + new_h
                if bottom > 1.0:
                    bottom = 1.0
                    new_h = bottom - top
                    new_w = new_h * r_norm
                    left = right - new_w
            elif self._crop_drag_mode == "tr":
                new_h = new_w / r_norm
                top = bottom - new_h
                if top < 0.0:
                    top = 0.0
                    new_h = bottom - top
                    new_w = new_h * r_norm
                    right = left + new_w
            elif self._crop_drag_mode == "tl":
                new_h = new_w / r_norm
                top = bottom - new_h
                if top < 0.0:
                    top = 0.0
                    new_h = bottom - top
                    new_w = new_h * r_norm
                    left = right - new_w

        self.crop_rect_norm = QRectF(left, top, right - left, bottom - top)
        self._emit_crop_size()
        self.update()

    def _draw_crop_overlay(self, painter: QPainter) -> None:
        """Renderiza las zonas oscurecidas, el marco de recorte, tiradores y guías de composición."""
        if not self.crop_mode or not self.base_pixmap or self.base_pixmap.isNull():
            return
        target_rect, source_rect, scale = self.get_render_geometry()
        if scale <= 0:
            return
        s = self._get_crop_screen_rect()
        if s.isEmpty() or s.width() <= 2 or s.height() <= 2:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        # 1. Zona descartada oscurecida (4 rectángulos alrededor del área de recorte)
        mask_color = QColor(0, 0, 0, 160)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(mask_color))

        # Superior
        if s.top() > target_rect.top():
            painter.drawRect(QRectF(target_rect.left(), target_rect.top(), target_rect.width(), s.top() - target_rect.top()))
        # Inferior
        if s.bottom() < target_rect.bottom():
            painter.drawRect(QRectF(target_rect.left(), s.bottom(), target_rect.width(), target_rect.bottom() - s.bottom()))
        # Izquierda
        if s.left() > target_rect.left():
            painter.drawRect(QRectF(target_rect.left(), s.top(), s.left() - target_rect.left(), s.height()))
        # Derecha
        if s.right() < target_rect.right():
            painter.drawRect(QRectF(s.right(), s.top(), target_rect.right() - s.right(), s.height()))

        # 2. Guías de composición internas
        if self.crop_guides == "thirds":
            painter.setPen(QPen(QColor(255, 255, 255, 115), 1, Qt.SolidLine))
            x1 = s.left() + s.width() / 3.0
            x2 = s.left() + 2.0 * s.width() / 3.0
            y1 = s.top() + s.height() / 3.0
            y2 = s.top() + 2.0 * s.height() / 3.0
            painter.drawLine(QPointF(x1, s.top()), QPointF(x1, s.bottom()))
            painter.drawLine(QPointF(x2, s.top()), QPointF(x2, s.bottom()))
            painter.drawLine(QPointF(s.left(), y1), QPointF(s.right(), y1))
            painter.drawLine(QPointF(s.left(), y2), QPointF(s.right(), y2))
        elif self.crop_guides == "grid":
            painter.setPen(QPen(QColor(255, 255, 255, 80), 1, Qt.SolidLine))
            for i in range(1, 6):
                gx = s.left() + (i / 6.0) * s.width()
                gy = s.top() + (i / 6.0) * s.height()
                painter.drawLine(QPointF(gx, s.top()), QPointF(gx, s.bottom()))
                painter.drawLine(QPointF(s.left(), gy), QPointF(s.right(), gy))

        # 3. Borde del marco de recorte (alta visibilidad con sombra exterior)
        painter.setPen(QPen(QColor(0, 0, 0, 180), 3))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(s)
        painter.setPen(QPen(QColor(255, 255, 255, 240), 1.5))
        painter.drawRect(s)

        # 4. Tiradores y esquineros 
        c_len = min(18.0, min(s.width(), s.height()) * 0.25)
        c_thick = 3.0
        pen_handle = QPen(QColor(255, 255, 255, 255), c_thick, Qt.SolidLine, Qt.SquareCap)
        pen_shadow = QPen(QColor(0, 0, 0, 200), c_thick + 2, Qt.SolidLine, Qt.SquareCap)

        def draw_corner(corner_pt: QPointF, dx: float, dy: float):
            painter.setPen(pen_shadow)
            painter.drawLine(corner_pt, QPointF(corner_pt.x() + dx, corner_pt.y()))
            painter.drawLine(corner_pt, QPointF(corner_pt.x(), corner_pt.y() + dy))
            painter.setPen(pen_handle)
            painter.drawLine(corner_pt, QPointF(corner_pt.x() + dx, corner_pt.y()))
            painter.drawLine(corner_pt, QPointF(corner_pt.x(), corner_pt.y() + dy))

        draw_corner(QPointF(s.left(), s.top()), c_len, c_len)
        draw_corner(QPointF(s.right(), s.top()), -c_len, c_len)
        draw_corner(QPointF(s.left(), s.bottom()), c_len, -c_len)
        draw_corner(QPointF(s.right(), s.bottom()), -c_len, -c_len)

        def draw_edge_bar(p1: QPointF, p2: QPointF):
            painter.setPen(pen_shadow)
            painter.drawLine(p1, p2)
            painter.setPen(pen_handle)
            painter.drawLine(p1, p2)

        half_len = c_len * 0.7
        draw_edge_bar(QPointF(s.center().x() - half_len, s.top()), QPointF(s.center().x() + half_len, s.top()))
        draw_edge_bar(QPointF(s.center().x() - half_len, s.bottom()), QPointF(s.center().x() + half_len, s.bottom()))
        draw_edge_bar(QPointF(s.left(), s.center().y() - half_len), QPointF(s.left(), s.center().y() + half_len))
        draw_edge_bar(QPointF(s.right(), s.center().y() - half_len), QPointF(s.right(), s.center().y() + half_len))

        # 5. Píldora de resolución flotante informativa
        if self.native_image_size:
            iw, ih = self.native_image_size
        else:
            iw = self.base_pixmap.width()
            ih = self.base_pixmap.height()
        px_w = int(round(self.crop_rect_norm.width() * iw))
        px_h = int(round(self.crop_rect_norm.height() * ih))
        badge_txt = f"{px_w} × {px_h}"
        if abs(self.crop_angle) > 1e-2:
            badge_txt += f"  ({self.crop_angle:+.1f}°)"

        font_b = painter.font()
        font_b.setPointSize(9)
        font_b.setBold(True)
        painter.setFont(font_b)

        badge_w = 125.0 if abs(self.crop_angle) > 1e-2 else 95.0
        badge_h = 22.0
        badge_x = s.center().x() - badge_w / 2.0
        badge_y = s.bottom() - badge_h - 10.0
        if badge_y < s.top() + 10.0:
            badge_y = s.top() + 10.0
        badge_rect = QRectF(badge_x, badge_y, badge_w, badge_h)

        painter.setBrush(QBrush(QColor(16, 20, 28, 220)))
        painter.setPen(QPen(QColor(80, 160, 255, 180), 1))
        painter.drawRoundedRect(badge_rect, 4.0, 4.0)
        painter.setPen(QColor(OVERLAY_GUIDE))
        painter.drawText(badge_rect, Qt.AlignCenter, badge_txt)

        # 6. Línea guía interactiva de nivelación (Regla H/V)
        if (
            self._crop_drag_mode == "level_line"
            and self._crop_level_p0 is not None
            and self._crop_level_p1 is not None
        ):
            p0, p1 = self._crop_level_p0, self._crop_level_p1
            painter.setPen(QPen(QColor(0, 0, 0, 210), 3.5, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(p0, p1)
            painter.setPen(QPen(QColor(80, 200, 255, 245), 1.8, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(p0, p1)
            painter.setBrush(QBrush(QColor(80, 200, 255, 245)))
            painter.setPen(QPen(QColor(16, 20, 28, 230), 1.2))
            painter.drawEllipse(p0, 4.0, 4.0)
            painter.drawEllipse(p1, 4.0, 4.0)

            res = compute_level_line_delta(p0, p1)
            if res is not None:
                axis, delta = res
                lbl = f"{axis}: {delta:+.1f}°"
                tip_x = min(max(4.0, p1.x() + 10.0), max(4.0, float(self.width()) - 78.0))
                tip_y = max(4.0, p1.y() - 26.0)
                tip_rect = QRectF(tip_x, tip_y, 74.0, 20.0)
                painter.setBrush(QBrush(QColor(16, 20, 28, 225)))
                painter.setPen(QPen(QColor(80, 200, 255, 200), 1))
                painter.drawRoundedRect(tip_rect, 4.0, 4.0)
                painter.setPen(QColor(OVERLAY_GUIDE))
                painter.drawText(tip_rect, Qt.AlignCenter, lbl)

        painter.restore()
