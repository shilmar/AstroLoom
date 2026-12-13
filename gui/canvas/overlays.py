"""Submódulo overlays de MaskCanvas."""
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


class CanvasOverlaysMixin:
    """Mixin de overlays para MaskCanvas."""

    def set_eyedropper_active(self, active: bool, hint: str = "Clic: balancear WB") -> None:
        """Activa o desactiva la pipeta de balance de blancos interactiva."""
        self.eyedropper_hint = hint
        if self.eyedropper_active != active:
            self.eyedropper_active = active
            if active:
                if self.magnifier_active:
                    self.set_magnifier_active(False)
                self.layer_move_active = False
                self.setCursor(Qt.CrossCursor)
            else:
                self._hover_pos = None
                if not self.magnifier_active:
                    if self.enable_masking:
                        self.update_brush_cursor()
                    else:
                        self.setCursor(Qt.ArrowCursor)
            self.eyedropper_toggled.emit(active)
            self.update()

    def set_magnifier_active(self, active: bool) -> None:
        """Activa o desactiva la lupa de inspección flotante."""
        if self.magnifier_active != active:
            self.magnifier_active = active
            if active:
                if self.eyedropper_active:
                    self.set_eyedropper_active(False)
                self.layer_move_active = False
                self.setCursor(Qt.CrossCursor)
            else:
                self._hover_pos = None
                if not self.eyedropper_active:
                    if self.enable_masking:
                        self.update_brush_cursor()
                    else:
                        self.setCursor(Qt.ArrowCursor)
            self.magnifier_toggled.emit(active)
            self.update()

    def set_highlight_reticle(
        self,
        start_pt: Tuple[float, float],
        end_pt: Tuple[float, float],
        bbox: Optional[Tuple[int, int, int, int]] = None,
        color: str = "#ffea00",
        label: str = "",
        padding: float = 18.0,
    ) -> None:
        """Establece las coordenadas para resaltar una traza con un óvalo / cápsula luminosa."""
        self.highlight_streak = {
            "start_pt": (float(start_pt[0]), float(start_pt[1])),
            "end_pt": (float(end_pt[0]), float(end_pt[1])),
            "bbox": bbox,
            "color": color,
            "label": label,
            "padding": float(padding),
        }
        self.update()

    def clear_highlight_reticle(self) -> None:
        """Elimina el resalte visual de la traza."""
        if self.highlight_streak is not None:
            self.highlight_streak = None
            self.update()

    def set_multi_highlight_reticles(self, reticles: List[Dict[str, Any]]) -> None:
        """Establece múltiples cápsulas de resalte para mostrar todas las trazas simultáneamente."""
        self.highlight_streaks_multi = list(reticles)
        self.update()

    def clear_multi_highlight_reticles(self) -> None:
        """Elimina el resalte colectivo de trazas."""
        if self.highlight_streaks_multi:
            self.highlight_streaks_multi = []
            self.update()

    def set_radiant_overlay(
        self,
        point: Optional[Tuple[float, float]],
        rays: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Establece el marcador del punto radiante y las líneas de convergencia de meteoros."""
        self.radiant_point = (float(point[0]), float(point[1])) if point is not None else None
        self.radiant_rays = list(rays) if rays else []
        self.update()

    def clear_radiant_overlay(self) -> None:
        """Elimina el marcador del radiante y sus líneas de convergencia."""
        if self.radiant_point is not None or self.radiant_rays:
            self.radiant_point = None
            self.radiant_rays = []
            self.update()

    def set_bg_sample_mode(self, enabled: bool) -> None:
        """Activa o desactiva el modo de edición de puntos de muestreo de fondo (DBE / RBF)."""
        self.bg_sample_mode = bool(enabled)
        if enabled:
            if self.crop_mode:
                self.set_crop_mode(False)
            if self.eyedropper_active:
                self.set_eyedropper_active(False)
            if self.layer_brush_active:
                self.set_layer_brush_enabled(False)
            self.layer_move_active = False
            self.setCursor(Qt.CrossCursor)
        else:
            self._bg_hovered_idx = None
            self._bg_dragging_idx = None
            if not self.enable_masking:
                self.setCursor(Qt.ArrowCursor)
        self.bg_sample_mode_toggled.emit(self.bg_sample_mode)
        self.update()

    def set_bg_samples(self, points: List[Tuple[float, float]]) -> None:
        """Establece la lista de puntos de muestreo en coordenadas normalizadas [0.0, 1.0]."""
        self.bg_samples = [(float(x), float(y)) for x, y in points if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0]
        self.bg_samples_changed.emit()
        self.update()

    def get_bg_samples(self) -> List[Tuple[float, float]]:
        """Retorna la lista actual de puntos de muestreo normalizados."""
        return list(self.bg_samples)

    def clear_bg_samples(self) -> None:
        """Elimina todos los puntos de muestreo del lienzo."""
        if self.bg_samples:
            self.bg_samples.clear()
            self._bg_hovered_idx = None
            self._bg_dragging_idx = None
            self.bg_samples_changed.emit()
            self.update()

    def set_dust_spot_mode(self, enabled: bool) -> None:
        """Activa o desactiva la colocación y edición interactiva de manchas de polvo."""
        self.dust_spot_mode = enabled
        if enabled:
            if getattr(self, 'bg_sample_mode', False):
                self.set_bg_sample_mode(False)
            if getattr(self, 'layer_brush_active', False):
                self.set_layer_brush_enabled(False)
            self.layer_move_active = False
            self.setCursor(Qt.CrossCursor)
        else:
            self._dust_hovered_idx = None
            self._dust_dragging_idx = None
            if not self.enable_masking:
                self.setCursor(Qt.ArrowCursor)
        self.dust_spot_mode_toggled.emit(self.dust_spot_mode)
        self.update()

    def set_dust_spots(self, spots: List[Dict[str, Any]]) -> None:
        """Establece la lista de manchas de polvo registradas."""
        self.dust_spots = [dict(s) for s in spots]
        self.dust_spots_changed.emit()
        self.update()

    def get_dust_spots(self) -> List[Dict[str, Any]]:
        """Retorna la lista de manchas de polvo actuales."""
        return [dict(s) for s in self.dust_spots]

    def clear_dust_spots(self) -> None:
        """Elimina todas las manchas de polvo del lienzo."""
        if self.dust_spots:
            self.dust_spots.clear()
            self._dust_hovered_idx = None
            self._dust_dragging_idx = None
            self.dust_spots_changed.emit()
            self.update()

    def _hit_test_dust_spot(self, widget_pt: QPointF) -> Optional[int]:
        """Detecta si un punto del widget colisiona con el retículo de alguna mota de polvo."""
        if not self.dust_spots or not self.base_pixmap or self.base_pixmap.isNull():
            return None
        target_rect, _, scale = self.get_render_geometry()
        if scale <= 0:
            return None
        if self.is_zoomed and self.external_zoom_handler and self.external_full_shape is not None:
            long_edge = float(max(self.external_full_shape))
        else:
            long_edge = float(max(self.base_pixmap.width(), self.base_pixmap.height()))

        for idx in reversed(range(len(self.dust_spots))):
            spot = self.dust_spots[idx]
            s_pt = self._norm_img_to_widget(spot["x"], spot["y"])
            if s_pt is None:
                continue
            r_px = max(6.0, spot.get("radius", self.default_dust_radius) * long_edge * scale)
            dist = math.hypot(widget_pt.x() - s_pt.x(), widget_pt.y() - s_pt.y())
            if dist <= r_px + 4.0:
                return idx
        return None

    def set_bg_sample_box_size(self, size: int) -> None:
        """Ajusta el tamaño visual de la caja de muestreo en píxeles."""
        self.bg_sample_box_size = max(5, min(100, int(size)))
        self.update()

    def _hit_test_bg_sample(self, screen_pt: QPointF, tolerance_px: float = 14.0) -> Optional[int]:
        """Detecta si una posición de pantalla colisiona con un punto de ancla de fondo."""
        for idx, (nx, ny) in enumerate(self.bg_samples):
            s_pt = self._norm_img_to_widget(nx, ny)
            if s_pt is not None:
                dx = screen_pt.x() - s_pt.x()
                dy = screen_pt.y() - s_pt.y()
                if (dx * dx + dy * dy) <= (tolerance_px * tolerance_px):
                    return idx
        return None

    def _draw_bg_samples_overlay(self, painter: QPainter) -> None:
        """Renderiza las cajas de muestreo interactivo de fondo en el lienzo con estética DBE."""
        if not self.bg_samples or not self.base_pixmap or self.base_pixmap.isNull():
            return
        target_rect, source_rect, scale = self.get_render_geometry()
        if scale <= 0:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        if self.is_zoomed:
            # En Zoom 1:1, mostrar la caja con el tamaño nativo exacto en píxeles del parche muestreado
            box_px = max(6.0, float(self.bg_sample_box_size))
        else:
            # En vista ajustada (Fit), tamaño ergonómico visible de 18 px
            box_px = 18.0
        half_box = box_px / 2.0

        for idx, (nx, ny) in enumerate(self.bg_samples):
            s_pt = self._norm_img_to_widget(nx, ny)
            if s_pt is None:
                continue
            sx, sy = s_pt.x(), s_pt.y()
            if not target_rect.adjusted(-box_px, -box_px, box_px, box_px).contains(s_pt):
                continue

            is_active = (idx == self._bg_hovered_idx or idx == self._bg_dragging_idx)
            if is_active:
                pen_color = QColor(OVERLAY_WARN)
                fill_color = QColor(255, 213, 79, 65)
                cross_color = QColor(ON_PRIMARY)
                stroke_w = 2.0
            else:
                pen_color = QColor(OVERLAY_GUIDE)
                fill_color = QColor(0, 170, 255, 35)
                cross_color = QColor(OVERLAY_GUIDE)
                stroke_w = 1.2

            box_rect = QRectF(sx - half_box, sy - half_box, box_px, box_px)
            painter.setPen(QPen(pen_color, stroke_w))
            painter.setBrush(QBrush(fill_color))
            painter.drawRect(box_rect)

            painter.setPen(QPen(cross_color, 1.0))
            painter.drawLine(QPointF(sx - 3, sy), QPointF(sx + 3, sy))
            painter.drawLine(QPointF(sx, sy - 3), QPointF(sx, sy + 3))

        painter.restore()

    def _draw_dust_spots_overlay(self, painter: QPainter) -> None:
        """Renderiza las retículas circulares de manchas de polvo del sensor."""
        if not self.dust_spots or not self.base_pixmap or self.base_pixmap.isNull():
            return
        target_rect, source_rect, scale = self.get_render_geometry()
        if scale <= 0:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        if self.is_zoomed and self.external_zoom_handler and self.external_full_shape is not None:
            long_edge = float(max(self.external_full_shape))
        else:
            long_edge = float(max(self.base_pixmap.width(), self.base_pixmap.height()))

        for idx, spot in enumerate(self.dust_spots):
            s_pt = self._norm_img_to_widget(spot["x"], spot["y"])
            if s_pt is None:
                continue
            sx, sy = s_pt.x(), s_pt.y()
            r_px = max(6.0, spot.get("radius", self.default_dust_radius) * long_edge * scale)

            is_active = (idx == self._dust_hovered_idx or idx == self._dust_dragging_idx)
            if is_active:
                pen_color = QColor(OVERLAY_MAGENTA)  # Rosa magenta brillante
                fill_color = QColor(255, 64, 129, 65)
                cross_color = QColor(ON_PRIMARY)
                stroke_w = 2.0
            else:
                pen_color = QColor(OVERLAY_PURPLE)  # Púrpura cósmico
                fill_color = QColor(224, 64, 251, 35)
                cross_color = QColor(OVERLAY_PURPLE)
                stroke_w = 1.3

            # Retícula circular
            painter.setPen(QPen(pen_color, stroke_w, Qt.DashLine if not is_active else Qt.SolidLine))
            painter.setBrush(QBrush(fill_color))
            painter.drawEllipse(QPointF(sx, sy), r_px, r_px)

            # Cruz central
            painter.setPen(QPen(cross_color, 1.0))
            painter.drawLine(QPointF(sx - 4, sy), QPointF(sx + 4, sy))
            painter.drawLine(QPointF(sx, sy - 4), QPointF(sx, sy + 4))

        painter.restore()

    def _draw_single_streak_capsule(
        self,
        painter: QPainter,
        item: Dict[str, Any],
        target_rect: QRectF,
        source_rect: QRectF,
        is_selected: bool = False
    ) -> None:
        """Renderiza una cápsula / óvalo individual alrededor de una traza con su etiqueta."""
        x1, y1 = item["start_pt"]
        x2, y2 = item["end_pt"]
        pad = float(item.get("padding", 16.0))
        col_str = item.get("color", "#ffea00")
        label = item.get("label", "")

        # Fallback a bbox si start_pt y end_pt son nulos
        if abs(x1) < 1e-4 and abs(y1) < 1e-4 and abs(x2) < 1e-4 and abs(y2) < 1e-4:
            bbox = item.get("bbox")
            if bbox:
                x1, y1 = float(bbox[0]), float(bbox[1])
                x2, y2 = float(bbox[2]), float(bbox[3])

        scale_x = target_rect.width() / source_rect.width()
        scale_y = target_rect.height() / source_rect.height()

        sx1 = target_rect.x() + (x1 - source_rect.x()) * scale_x
        sy1 = target_rect.y() + (y1 - source_rect.y()) * scale_y
        sx2 = target_rect.x() + (x2 - source_rect.x()) * scale_x
        sy2 = target_rect.y() + (y2 - source_rect.y()) * scale_y

        dx = sx2 - sx1
        dy = sy2 - sy1
        length = math.hypot(dx, dy)
        mid_x = (sx1 + sx2) / 2.0
        mid_y = (sy1 + sy2) / 2.0
        angle_deg = math.degrees(math.atan2(dy, dx)) if length > 1e-4 else 0.0

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setClipRect(target_rect)

        painter.translate(mid_x, mid_y)
        painter.rotate(angle_deg)

        rect = QRectF(-length / 2.0 - pad, -pad, length + 2.0 * pad, 2.0 * pad)
        corner_r = pad

        # Borde exterior oscuro para contraste garantizado
        pen_w = 4.5 if is_selected else 3.0
        painter.setPen(QPen(QColor(0, 0, 0, 200), pen_w))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(rect, corner_r, corner_r)

        # Óvalo / cápsula luminosa principal
        reticle_color = QColor(col_str)
        if not reticle_color.isValid():
            reticle_color = QColor("#ffea00")

        pen_color_w = 2.5 if is_selected else 1.5
        painter.setPen(QPen(reticle_color, pen_color_w, Qt.SolidLine))
        alpha = 35 if is_selected else 18
        painter.setBrush(QBrush(QColor(reticle_color.red(), reticle_color.green(), reticle_color.blue(), alpha)))
        painter.drawRoundedRect(rect, corner_r, corner_r)

        # Puntos de mira en los extremos de la traza
        half_len = length / 2.0
        painter.setPen(QPen(reticle_color, 2.5 if is_selected else 2.0))
        painter.drawPoint(QPointF(-half_len, 0.0))
        painter.drawPoint(QPointF(half_len, 0.0))
        painter.restore()

        # Etiqueta flotante con ID de la traza
        if label:
            painter.save()
            painter.setClipRect(target_rect)
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(label) + 10
            th = 16

            lbl_x = max(target_rect.left() + 4, min(target_rect.right() - tw - 4, mid_x - tw / 2.0))
            lbl_y = max(target_rect.top() + 4, mid_y - pad - th - 4.0)

            badge_rect = QRectF(lbl_x, lbl_y, tw, th)
            painter.setPen(QPen(reticle_color, 1.2 if is_selected else 0.8))
            bg_alpha = 230 if is_selected else 180
            painter.setBrush(QBrush(QColor(16, 20, 28, bg_alpha)))
            painter.drawRoundedRect(badge_rect, 3.0, 3.0)

            painter.setPen(reticle_color)
            painter.drawText(badge_rect, Qt.AlignCenter, label)
            painter.restore()

    def _draw_streak_highlight(self, painter: QPainter) -> None:
        """Renderiza las cápsulas / óvalos de resalte de alta visibilidad para trazas individuales o múltiples."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return

        target_rect, source_rect, _ = self.get_render_geometry()
        if target_rect.isEmpty() or source_rect.isEmpty():
            return

        # 1. Dibujar todas las cápsulas colectivas (si está activo "Resaltar Todas")
        if self.highlight_streaks_multi:
            for item in self.highlight_streaks_multi:
                self._draw_single_streak_capsule(painter, item, target_rect, source_rect, is_selected=False)

        # 2. Dibujar cápsula individual seleccionada (con trazo más grueso y prioridad visual)
        if self.highlight_streak:
            self._draw_single_streak_capsule(painter, self.highlight_streak, target_rect, source_rect, is_selected=True)

    def _draw_radiant_overlay(self, painter: QPainter) -> None:
        """Dibuja el punto radiante celeste (o flecha direccional si queda fuera) y las líneas de convergencia."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return

        target_rect, source_rect, _ = self.get_render_geometry()
        if target_rect.isEmpty() or source_rect.isEmpty():
            return

        scale_x = target_rect.width() / source_rect.width()
        scale_y = target_rect.height() / source_rect.height()

        def to_screen(pt: Tuple[float, float]) -> Tuple[float, float]:
            return (
                target_rect.x() + (pt[0] - source_rect.x()) * scale_x,
                target_rect.y() + (pt[1] - source_rect.y()) * scale_y,
            )

        # 1. Líneas discontinuas de convergencia desde/hacia el radiante
        if self.radiant_rays:
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setClipRect(target_rect)
            for ray in self.radiant_rays:
                sx1, sy1 = to_screen(ray["radiant_pt"])
                sx2, sy2 = to_screen(ray["target_pt"])
                col = QColor(ray.get("color", STATUS_INFO))
                if not col.isValid():
                    col = QColor(STATUS_INFO)
                col.setAlpha(105)
                pen = QPen(col, 1.0, Qt.DashLine)
                pen.setDashPattern([5.0, 4.0])
                painter.setPen(pen)
                painter.drawLine(QPointF(sx1, sy1), QPointF(sx2, sy2))
            painter.restore()

        # 2. Marcador del punto radiante
        if self.radiant_point is not None:
            rx, ry = to_screen(self.radiant_point)
            rad_color = QColor(OVERLAY_MAGENTA)
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)

            if target_rect.contains(QPointF(rx, ry)):
                painter.setClipRect(target_rect)
                # Halo oscuro de contraste
                painter.setPen(QPen(QColor(0, 0, 0, 210), 4.0))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QPointF(rx, ry), 10.0, 10.0)
                painter.drawLine(QPointF(rx - 16.0, ry), QPointF(rx + 16.0, ry))
                painter.drawLine(QPointF(rx, ry - 16.0), QPointF(rx, ry + 16.0))

                # Diana principal
                painter.setPen(QPen(rad_color, 2.0))
                painter.setBrush(QBrush(QColor(255, 64, 129, 35)))
                painter.drawEllipse(QPointF(rx, ry), 10.0, 10.0)
                painter.drawLine(QPointF(rx - 16.0, ry), QPointF(rx + 16.0, ry))
                painter.drawLine(QPointF(rx, ry - 16.0), QPointF(rx, ry + 16.0))

                label = "Radiante"
                painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(label) + 10
                th = 16
                lbl_x = max(target_rect.left() + 4, min(target_rect.right() - tw - 4, rx + 14.0))
                lbl_y = max(target_rect.top() + 4, min(target_rect.bottom() - th - 4, ry - th / 2.0))
                badge_rect = QRectF(lbl_x, lbl_y, tw, th)
                painter.setPen(QPen(rad_color, 1.1))
                painter.setBrush(QBrush(QColor(16, 20, 28, 225)))
                painter.drawRoundedRect(badge_rect, 3.0, 3.0)
                painter.setPen(rad_color)
                painter.drawText(badge_rect, Qt.AlignCenter, label)
            else:
                # Si el radiante cae fuera del encuadre, dibujar flecha direccional en el borde
                cx, cy = target_rect.center().x(), target_rect.center().y()
                dx, dy = rx - cx, ry - cy
                if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                    inset = 18.0
                    half_w = max(1.0, target_rect.width() / 2.0 - inset)
                    half_h = max(1.0, target_rect.height() / 2.0 - inset)
                    tx = abs(dx) / half_w if abs(dx) > 1e-6 else 0.0
                    ty = abs(dy) / half_h if abs(dy) > 1e-6 else 0.0
                    t = max(tx, ty, 1e-6)
                    ex = cx + dx / t
                    ey = cy + dy / t

                    ang = math.atan2(dy, dx)
                    tip = QPointF(ex + math.cos(ang) * 9.0, ey + math.sin(ang) * 9.0)
                    left_p = QPointF(ex + math.cos(ang + 2.5) * 8.0, ey + math.sin(ang + 2.5) * 8.0)
                    right_p = QPointF(ex + math.cos(ang - 2.5) * 8.0, ey + math.sin(ang - 2.5) * 8.0)

                    arrow_poly = QPolygonF([tip, left_p, right_p])
                    painter.setPen(QPen(QColor(0, 0, 0, 210), 2.5))
                    painter.setBrush(QBrush(rad_color))
                    painter.drawPolygon(arrow_poly)
                    painter.setPen(QPen(rad_color, 1.4))
                    painter.drawPolygon(arrow_poly)

                    label = "Radiante"
                    painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                    fm = painter.fontMetrics()
                    tw = fm.horizontalAdvance(label) + 10
                    th = 16
                    lbl_x = max(target_rect.left() + 4, min(target_rect.right() - tw - 4, ex - tw / 2.0 - math.cos(ang) * 20.0))
                    lbl_y = max(target_rect.top() + 4, min(target_rect.bottom() - th - 4, ey - th / 2.0 - math.sin(ang) * 16.0))
                    badge_rect = QRectF(lbl_x, lbl_y, tw, th)
                    painter.setPen(QPen(rad_color, 1.1))
                    painter.setBrush(QBrush(QColor(16, 20, 28, 225)))
                    painter.drawRoundedRect(badge_rect, 3.0, 3.0)
                    painter.setPen(rad_color)
                    painter.drawText(badge_rect, Qt.AlignCenter, label)

            painter.restore()

    def _draw_magnifier(self, painter: QPainter) -> None:
        """Renderiza una lupa circular flotante de alta precisión centrada en la posición del cursor."""
        self._ensure_base_pixmap()
        if not self._hover_pos or self.base_pixmap is None or self.base_pixmap.isNull():
            return
        target_rect, source_rect, fit_scale = self.get_render_geometry()
        if not target_rect.contains(self._hover_pos):
            return

        ipt = self.widget_to_image_coords(self._hover_pos)
        if not ipt:
            return

        pos = self._hover_pos
        cx, cy = float(pos.x()), float(pos.y())
        lens_r = 95.0
        lens_diam = lens_r * 2.0
        lens_rect = QRectF(cx - lens_r, cy - lens_r, lens_diam, lens_diam)

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        # 1. Sombra exterior difusa para dar profundidad flotante
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(0, 0, 0, 110)))
        painter.drawEllipse(lens_rect.adjusted(3, 4, 3, 4))

        # 2. Recorte circular para el contenido magnificado
        clip_path = QPainterPath()
        clip_path.addEllipse(lens_rect)
        painter.setClipPath(clip_path)

        # 3. Dibujar contenido ampliado centrado
        zoom = self.magnifier_zoom
        eff_scale = fit_scale * zoom
        if eff_scale > 0:
            src_span = lens_diam / eff_scale
            src_x = float(ipt.x()) - (src_span / 2.0)
            src_y = float(ipt.y()) - (src_span / 2.0)
            src_rect = QRectF(src_x, src_y, src_span, src_span)

            painter.fillRect(lens_rect, QColor(14, 14, 18))
            painter.drawPixmap(lens_rect, self.base_pixmap, src_rect)

        # 4. Retícula / Punto de mira central de alta precisión
        gap = 5.0
        arm = 14.0
        painter.setPen(QPen(QColor(0, 0, 0, 200), 2.5))
        painter.drawLine(QPointF(cx - arm, cy), QPointF(cx - gap, cy))
        painter.drawLine(QPointF(cx + gap, cy), QPointF(cx + arm, cy))
        painter.drawLine(QPointF(cx, cy - arm), QPointF(cx, cy - gap))
        painter.drawLine(QPointF(cx, cy + gap), QPointF(cx, cy + arm))

        painter.setPen(QPen(QColor(128, 216, 255, 240), 1.2))
        painter.drawLine(QPointF(cx - arm, cy), QPointF(cx - gap, cy))
        painter.drawLine(QPointF(cx + gap, cy), QPointF(cx + arm, cy))
        painter.drawLine(QPointF(cx, cy - arm), QPointF(cx, cy - gap))
        painter.drawLine(QPointF(cx, cy + gap), QPointF(cx, cy + arm))

        painter.restore()

        # 5. Marco exterior metálico oscuro con aro cian de enfoque
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(24, 30, 42, 240), 5))
        painter.drawEllipse(lens_rect)
        painter.setPen(QPen(QColor(OVERLAY_GUIDE), 2))
        painter.drawEllipse(lens_rect.adjusted(2.5, 2.5, -2.5, -2.5))

        # 6. Insignia de aumento en la parte inferior de la lente
        badge_w, badge_h = 72.0, 18.0
        badge_rect = QRectF(cx - badge_w / 2.0, cy + lens_r - badge_h - 4, badge_w, badge_h)
        painter.setBrush(QBrush(QColor(16, 22, 32, 230)))
        painter.setPen(QPen(QColor(OVERLAY_GUIDE), 1))
        painter.drawRoundedRect(badge_rect, 4.0, 4.0)
        painter.setPen(QColor(ON_PRIMARY))
        bf = painter.font()
        bf.setBold(True)
        bf.setPointSize(8)
        painter.setFont(bf)
        painter.drawText(badge_rect, Qt.AlignCenter, translate_text(f"{zoom:.1f}x LUPA"))
        painter.restore()

    def _draw_eyedropper_badge(self, painter: QPainter) -> None:
        """Dibuja la mirilla y la insignia de muestra interactiva bajo la pipeta."""
        if not self._hover_pos or self.base_pixmap is None or self.base_pixmap.isNull():
            return
        target_rect, _, _ = self.get_render_geometry()
        if not target_rect.contains(self._hover_pos):
            return

        ipt = self.widget_to_image_coords(self._hover_pos)
        if not ipt:
            return

        pos = self._hover_pos
        cx, cy = pos.x(), pos.y()

        # Obtener color muestreado (u8 de display o float de orig)
        r_u8, g_u8, b_u8 = 128, 128, 128
        if self._cached_display_u8 is not None:
            h, w = self._cached_display_u8.shape[:2]
            ix = int(np.clip(ipt.x(), 0, w - 1))
            iy = int(np.clip(ipt.y(), 0, h - 1))
            pixel = self._cached_display_u8[iy, ix]
            r_u8, g_u8, b_u8 = int(pixel[0]), int(pixel[1]), int(pixel[2])

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        # 1. Mirilla de precisión en cruz con centro abierto
        cr = 12
        painter.setPen(QPen(QColor(0, 0, 0, 200), 2))
        painter.drawLine(cx - cr, cy, cx + cr, cy)
        painter.drawLine(cx, cy - cr, cx, cy + cr)
        painter.drawEllipse(QPointF(cx, cy), 4, 4)

        painter.setPen(QPen(QColor(OVERLAY_GUIDE), 1))
        painter.drawLine(cx - cr, cy, cx + cr, cy)
        painter.drawLine(cx, cy - cr, cx, cy + cr)
        painter.drawEllipse(QPointF(cx, cy), 4, 4)

        # 2. Insignia flotante al lado del cursor
        bx = cx + 18
        by = cy - 44
        bw, bh = 155, 46
        if bx + bw > self.width() - 8:
            bx = cx - bw - 18
        if by < 8:
            by = cy + 18

        b_rect = QRectF(bx, by, bw, bh)
        painter.setPen(QPen(QColor(OVERLAY_GUIDE), 1.2))
        painter.setBrush(QBrush(QColor(16, 22, 32, 235)))
        painter.drawRoundedRect(b_rect, 6.0, 6.0)

        # Cuadro de color de muestra
        swatch_rect = QRectF(bx + 8, by + 9, 28, 28)
        painter.setBrush(QBrush(QColor(r_u8, g_u8, b_u8)))
        painter.setPen(QPen(QColor(255, 255, 255, 180), 1))
        painter.drawRoundedRect(swatch_rect, 3.0, 3.0)

        # Textos de valores RGB y ayuda
        painter.setPen(QColor(ON_PRIMARY))
        f = painter.font()
        f.setBold(True)
        f.setPointSize(9)
        painter.setFont(f)
        painter.drawText(int(bx + 42), int(by + 21), f"R:{r_u8} G:{g_u8} B:{b_u8}")

        painter.setPen(QColor("#80cbc4"))
        f.setBold(False)
        f.setPointSize(8)
        painter.setFont(f)
        painter.drawText(int(bx + 42), int(by + 36), translate_text(getattr(self, "eyedropper_hint", "Clic: balancear WB")))

        painter.restore()

    def _draw_drag_feedback(self, painter: QPainter) -> None:
        """Dibuja un marco delimitador punteado y una insignia informativa durante el arrastre."""
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(OVERLAY_GUIDE), 2, Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(20, 35, 55, 130)))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(6, 6, -6, -6), 8.0, 8.0)

        from gui.icons import get_svg_pixmap
        cw, ch = 270, 42
        cx = (self.width() - cw) / 2
        cy = (self.height() - ch) / 2
        pill_rect = QRectF(cx, cy, cw, ch)
        painter.setPen(QPen(QColor(ACCENT_COBALT), 1.5))
        painter.setBrush(QBrush(QColor(26, 26, 30, 235)))
        painter.drawRoundedRect(pill_rect, 6.0, 6.0)
        icon_pix = get_svg_pixmap("upload", color=STATUS_INFO, size=16)
        if not icon_pix.isNull():
            painter.drawPixmap(int(cx + 14), int(cy + (ch - 16) / 2), icon_pix)
        painter.setPen(QColor(ON_PRIMARY))
        f = painter.font()
        f.setBold(True)
        f.setPointSize(10)
        painter.setFont(f)
        painter.drawText(pill_rect.adjusted(26, 0, 0, 0), Qt.AlignCenter, translate_text("Soltar archivo(s) para cargar"))
        painter.restore()
