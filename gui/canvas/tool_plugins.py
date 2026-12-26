"""
gui/canvas/tool_plugins.py - Plugins de herramientas y overlays específicos de dominio
para MaskCanvas (manchas de polvo, muestreo DBE/RBF y retículas/radiante de meteoros).
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

from gui.theme import (
    ON_PRIMARY,
    OVERLAY_GUIDE,
    OVERLAY_MAGENTA,
    OVERLAY_PURPLE,
    OVERLAY_WARN,
    STATUS_INFO,
)


class CanvasToolPlugin:
    """Interfaz mínima para herramientas/overlays enchufables de `MaskCanvas`."""

    active: bool = False

    def on_mouse_press(self, canvas, event) -> bool:
        return False

    def on_mouse_move(self, canvas, event) -> bool:
        return False

    def on_mouse_release(self, canvas, event) -> bool:
        return False

    def draw(self, canvas, painter: QPainter) -> None:
        return


class DustSpotTool(CanvasToolPlugin):
    """Herramienta interactiva de colocación, arrastre, donante y borrado de manchas de polvo."""

    def __init__(self) -> None:
        self.active: bool = False
        self.spots: List[Dict[str, Any]] = []
        self.hovered_idx: Optional[int] = None
        self.selected_idx: Optional[int] = None
        self.dragging_idx: Optional[int] = None
        self.dragging_donor: bool = False
        self.default_radius: float = 0.015

    def set_enabled(self, canvas, enabled: bool) -> None:
        self.active = bool(enabled)
        if self.active:
            if getattr(canvas, "inpaint_brush_mode", False):
                canvas.set_inpaint_brush_mode(False)
            if getattr(canvas, "bg_sample_mode", False):
                canvas.set_bg_sample_mode(False)
            if getattr(canvas, "layer_brush_active", False):
                canvas.set_layer_brush_enabled(False)
            canvas.layer_move_active = False
            canvas.setCursor(Qt.CrossCursor)
        else:
            self.hovered_idx = None
            self.dragging_idx = None
            self.dragging_donor = False
            if not canvas.enable_masking:
                canvas.setCursor(Qt.ArrowCursor)
        canvas.dust_spot_mode_toggled.emit(self.active)
        canvas.update()

    def set_spots(self, canvas, spots: List[Dict[str, Any]]) -> None:
        self.spots = [dict(s) for s in spots]
        if self.selected_idx is not None and self.selected_idx >= len(self.spots):
            self.selected_idx = len(self.spots) - 1 if self.spots else None
        canvas.dust_spots_changed.emit()
        canvas.update()

    def get_spots(self) -> List[Dict[str, Any]]:
        return [dict(s) for s in self.spots]

    def clear(self, canvas) -> None:
        if self.spots:
            self.spots.clear()
            self.hovered_idx = None
            self.selected_idx = None
            self.dragging_idx = None
            self.dragging_donor = False
            canvas.dust_spots_changed.emit()
            canvas.update()

    def _hit_test_donor(self, canvas, widget_pt: QPointF) -> Optional[int]:
        if not self.spots or not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return None
        _, _, scale = canvas.get_render_geometry()
        if scale <= 0:
            return None
        if canvas.is_zoomed and canvas.external_zoom_handler and canvas.external_full_shape is not None:
            long_edge = float(max(canvas.external_full_shape))
        else:
            long_edge = float(max(canvas.base_pixmap.width(), canvas.base_pixmap.height()))

        for idx in reversed(range(len(self.spots))):
            spot = self.spots[idx]
            off = spot.get("source_offset")
            if not off or len(off) < 2:
                continue
            d_pt = canvas._norm_img_to_widget(spot["x"] + float(off[0]), spot["y"] + float(off[1]))
            if d_pt is None:
                continue
            r_px = max(6.0, spot.get("radius", self.default_radius) * long_edge * scale)
            if math.hypot(widget_pt.x() - d_pt.x(), widget_pt.y() - d_pt.y()) <= r_px + 4.0:
                return idx
        return None

    def hit_test(self, canvas, widget_pt: QPointF) -> Optional[int]:
        if not self.spots or not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return None
        _, _, scale = canvas.get_render_geometry()
        if scale <= 0:
            return None
        if canvas.is_zoomed and canvas.external_zoom_handler and canvas.external_full_shape is not None:
            long_edge = float(max(canvas.external_full_shape))
        else:
            long_edge = float(max(canvas.base_pixmap.width(), canvas.base_pixmap.height()))

        for idx in reversed(range(len(self.spots))):
            spot = self.spots[idx]
            s_pt = canvas._norm_img_to_widget(spot["x"], spot["y"])
            if s_pt is None:
                continue
            r_px = max(6.0, spot.get("radius", self.default_radius) * long_edge * scale)
            if math.hypot(widget_pt.x() - s_pt.x(), widget_pt.y() - s_pt.y()) <= r_px + 4.0:
                return idx
        return None

    def on_mouse_press(self, canvas, event) -> bool:
        if not self.active:
            return False
        pt = event.position()
        target_rect, _, _ = canvas.get_render_geometry()
        if not target_rect.contains(pt):
            return False
        donor_idx = self._hit_test_donor(canvas, pt)
        hit_idx = self.hit_test(canvas, pt)
        if event.button() == Qt.LeftButton:
            if hit_idx is not None and (event.modifiers() & Qt.AltModifier):
                self.selected_idx = hit_idx
                if hasattr(canvas, "dust_spot_donor_refresh_requested"):
                    canvas.dust_spot_donor_refresh_requested.emit(hit_idx)
                canvas.update()
                return True
            if donor_idx is not None and hit_idx is None:
                self.selected_idx = donor_idx
                self.dragging_idx = donor_idx
                self.dragging_donor = True
                canvas.setCursor(Qt.ClosedHandCursor)
                canvas.update()
                return True
            if hit_idx is not None:
                self.selected_idx = hit_idx
                self.dragging_idx = hit_idx
                self.dragging_donor = False
                canvas.setCursor(Qt.ClosedHandCursor)
            else:
                norm = canvas._widget_to_norm_img(pt)
                if norm is not None:
                    self.spots.append({
                        "x": float(norm.x()),
                        "y": float(norm.y()),
                        "radius": self.default_radius,
                        "strength": 1.0,
                    })
                    self.selected_idx = len(self.spots) - 1
                    canvas.dust_spots_changed.emit()
            canvas.update()
            return True
        if event.button() == Qt.RightButton and hit_idx is not None:
            self.spots.pop(hit_idx)
            self.hovered_idx = None
            if self.selected_idx == hit_idx:
                self.selected_idx = None
            elif self.selected_idx is not None and self.selected_idx > hit_idx:
                self.selected_idx -= 1
            canvas.dust_spots_changed.emit()
            canvas.update()
            return True
        return False

    def on_mouse_move(self, canvas, event) -> bool:
        if not self.active:
            return False
        pt = event.position()
        if self.dragging_idx is not None and 0 <= self.dragging_idx < len(self.spots):
            norm = canvas._widget_to_norm_img(pt)
            if norm is not None:
                sp = self.spots[self.dragging_idx]
                if self.dragging_donor:
                    sp["source_offset"] = [float(norm.x() - sp["x"]), float(norm.y() - sp["y"])]
                else:
                    sp["x"] = float(norm.x())
                    sp["y"] = float(norm.y())
                canvas.dust_spots_changed.emit()
                canvas.update()
            return True
        hit_idx = self.hit_test(canvas, pt)
        donor_idx = self._hit_test_donor(canvas, pt) if hit_idx is None else None
        if hit_idx != self.hovered_idx:
            self.hovered_idx = hit_idx
            canvas.update()
        canvas.setCursor(Qt.PointingHandCursor if (hit_idx is not None or donor_idx is not None) else Qt.CrossCursor)
        return True

    def on_mouse_release(self, canvas, event) -> bool:
        if not self.active or self.dragging_idx is None:
            return False
        self.dragging_idx = None
        self.dragging_donor = False
        hit_idx = self.hit_test(canvas, event.position())
        donor_idx = self._hit_test_donor(canvas, event.position()) if hit_idx is None else None
        canvas.setCursor(Qt.PointingHandCursor if (hit_idx is not None or donor_idx is not None) else Qt.CrossCursor)
        canvas.dust_spots_changed.emit()
        canvas.update()
        return True

    def draw(self, canvas, painter: QPainter) -> None:
        if not (self.active or self.spots) or not self.spots or not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return
        _, _, scale = canvas.get_render_geometry()
        if scale <= 0:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        if canvas.is_zoomed and canvas.external_zoom_handler and canvas.external_full_shape is not None:
            long_edge = float(max(canvas.external_full_shape))
        else:
            long_edge = float(max(canvas.base_pixmap.width(), canvas.base_pixmap.height()))

        for idx, spot in enumerate(self.spots):
            s_pt = canvas._norm_img_to_widget(spot["x"], spot["y"])
            if s_pt is None:
                continue
            sx, sy = s_pt.x(), s_pt.y()
            r_px = max(6.0, spot.get("radius", self.default_radius) * long_edge * scale)

            is_active = (idx == self.hovered_idx or idx == self.dragging_idx or idx == self.selected_idx)
            if is_active:
                pen_color = QColor(OVERLAY_MAGENTA)
                fill_color = QColor(255, 64, 129, 65)
                cross_color = QColor(ON_PRIMARY)
                stroke_w = 2.0
            else:
                pen_color = QColor(OVERLAY_PURPLE)
                fill_color = QColor(224, 64, 251, 35)
                cross_color = QColor(OVERLAY_PURPLE)
                stroke_w = 1.3

            painter.setPen(QPen(pen_color, stroke_w, Qt.SolidLine if is_active else Qt.DashLine))
            painter.setBrush(QBrush(fill_color))
            painter.drawEllipse(QPointF(sx, sy), r_px, r_px)

            painter.setPen(QPen(cross_color, 1.0))
            painter.drawLine(QPointF(sx - 4, sy), QPointF(sx + 4, sy))
            painter.drawLine(QPointF(sx, sy - 4), QPointF(sx, sy + 4))

            # Mostrar parche donante si existe y la herramienta está activa
            off = spot.get("source_offset")
            if self.active and off and len(off) >= 2:
                d_pt = canvas._norm_img_to_widget(spot["x"] + float(off[0]), spot["y"] + float(off[1]))
                if d_pt is not None:
                    dx, dy = d_pt.x(), d_pt.y()
                    donor_pen = QPen(QColor(STATUS_INFO), 1.5 if is_active else 1.1, Qt.DashLine)
                    painter.setPen(donor_pen)
                    painter.setBrush(QBrush(QColor(56, 189, 248, 35 if is_active else 18)))
                    painter.drawLine(QPointF(sx, sy), QPointF(dx, dy))
                    painter.drawEllipse(QPointF(dx, dy), r_px, r_px)

        painter.restore()


class InpaintBrushTool(CanvasToolPlugin):
    """Pincel libre de borrado/inpainting no local (PatchMatch + Poisson) para trazas en toma única."""

    def __init__(self) -> None:
        self.active: bool = False
        self.strokes: List[Dict[str, Any]] = []
        self.brush_radius: float = 0.008  # normalizado respecto al lado mayor
        self._current_points: Optional[List[List[float]]] = None
        self._hover_pt: Optional[QPointF] = None

    def set_enabled(self, canvas, enabled: bool) -> None:
        self.active = bool(enabled)
        if self.active:
            if getattr(canvas, "dust_spot_mode", False):
                canvas.set_dust_spot_mode(False)
            if getattr(canvas, "bg_sample_mode", False):
                canvas.set_bg_sample_mode(False)
            if getattr(canvas, "layer_brush_active", False):
                canvas.set_layer_brush_enabled(False)
            canvas.layer_move_active = False
            canvas.setCursor(Qt.CrossCursor)
        else:
            self._current_points = None
            self._hover_pt = None
            if not canvas.enable_masking:
                canvas.setCursor(Qt.ArrowCursor)
        if hasattr(canvas, "inpaint_brush_mode_toggled"):
            canvas.inpaint_brush_mode_toggled.emit(self.active)
        canvas.update()

    def set_strokes(self, canvas, strokes: List[Dict[str, Any]]) -> None:
        self.strokes = [
            {"points": [[float(p[0]), float(p[1])] for p in (s.get("points") or [])], "radius": float(s.get("radius", self.brush_radius))}
            for s in (strokes or [])
            if isinstance(s, dict) and s.get("points")
        ]
        canvas.update()

    def get_strokes(self) -> List[Dict[str, Any]]:
        return [
            {"points": [[float(p[0]), float(p[1])] for p in s["points"]], "radius": float(s["radius"])}
            for s in self.strokes
        ]

    def clear(self, canvas) -> None:
        if self.strokes or self._current_points:
            self.strokes.clear()
            self._current_points = None
            if hasattr(canvas, "inpaint_strokes_changed"):
                canvas.inpaint_strokes_changed.emit()
            canvas.update()

    def undo_last(self, canvas) -> bool:
        if self.strokes:
            self.strokes.pop()
            if hasattr(canvas, "inpaint_strokes_changed"):
                canvas.inpaint_strokes_changed.emit()
            canvas.update()
            return True
        return False

    def on_mouse_press(self, canvas, event) -> bool:
        if not self.active:
            return False
        pt = event.position()
        target_rect, _, _ = canvas.get_render_geometry()
        if not target_rect.contains(pt):
            return False
        if event.button() == Qt.LeftButton:
            norm = canvas._widget_to_norm_img(pt)
            if norm is not None:
                self._current_points = [[float(norm.x()), float(norm.y())]]
                self._hover_pt = pt
                canvas.update()
                return True
        elif event.button() == Qt.RightButton:
            if self.undo_last(canvas):
                return True
        return False

    def on_mouse_move(self, canvas, event) -> bool:
        if not self.active:
            return False
        pt = event.position()
        self._hover_pt = pt
        if self._current_points is not None:
            norm = canvas._widget_to_norm_img(pt)
            if norm is not None:
                nx, ny = float(norm.x()), float(norm.y())
                last = self._current_points[-1]
                if math.hypot(nx - last[0], ny - last[1]) >= 0.0015:
                    self._current_points.append([nx, ny])
                canvas.update()
            return True
        canvas.update()
        return True

    def on_mouse_release(self, canvas, event) -> bool:
        if not self.active or self._current_points is None:
            return False
        pts = self._current_points
        self._current_points = None
        if pts:
            self.strokes.append({"points": pts, "radius": float(self.brush_radius)})
            if hasattr(canvas, "inpaint_strokes_changed"):
                canvas.inpaint_strokes_changed.emit()
        canvas.update()
        return True

    def draw(self, canvas, painter: QPainter) -> None:
        if not self.active or not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return
        _, _, scale = canvas.get_render_geometry()
        if scale <= 0:
            return
        if canvas.is_zoomed and canvas.external_zoom_handler and canvas.external_full_shape is not None:
            long_edge = float(max(canvas.external_full_shape))
        else:
            long_edge = float(max(canvas.base_pixmap.width(), canvas.base_pixmap.height()))

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        def _draw_polyline(pts: List[List[float]], r_norm: float, color: QColor) -> None:
            r_px = max(3.0, r_norm * long_edge * scale)
            w_pts = []
            for p in pts:
                wp = canvas._norm_img_to_widget(p[0], p[1])
                if wp is not None:
                    w_pts.append(wp)
            if not w_pts:
                return
            if len(w_pts) == 1:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(color))
                painter.drawEllipse(w_pts[0], r_px, r_px)
            else:
                pen = QPen(color, r_px * 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                for i in range(len(w_pts) - 1):
                    painter.drawLine(w_pts[i], w_pts[i + 1])

        for st in self.strokes:
            _draw_polyline(st["points"], st["radius"], QColor(255, 82, 82, 75))
        if self._current_points:
            _draw_polyline(self._current_points, self.brush_radius, QColor(255, 64, 129, 130))

        if self._hover_pt is not None:
            r_px = max(3.0, self.brush_radius * long_edge * scale)
            painter.setPen(QPen(QColor(OVERLAY_WARN), 1.4, Qt.SolidLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(self._hover_pt, r_px, r_px)

        painter.restore()


class BgSampleTool(CanvasToolPlugin):
    """Herramienta interactiva de puntos de muestreo de fondo (DBE / RBF)."""

    def __init__(self) -> None:
        self.active: bool = False
        self.samples: List[Tuple[float, float]] = []
        self.box_size: int = 25
        self.hovered_idx: Optional[int] = None
        self.dragging_idx: Optional[int] = None

    def set_enabled(self, canvas, enabled: bool) -> None:
        self.active = bool(enabled)
        if self.active:
            if canvas.crop_mode:
                canvas.set_crop_mode(False)
            if canvas.eyedropper_active:
                canvas.set_eyedropper_active(False)
            if canvas.layer_brush_active:
                canvas.set_layer_brush_enabled(False)
            canvas.layer_move_active = False
            canvas.setCursor(Qt.CrossCursor)
        else:
            self.hovered_idx = None
            self.dragging_idx = None
            if not canvas.enable_masking:
                canvas.setCursor(Qt.ArrowCursor)
        canvas.bg_sample_mode_toggled.emit(self.active)
        canvas.update()

    def set_samples(self, canvas, points: List[Tuple[float, float]]) -> None:
        self.samples = [(float(x), float(y)) for x, y in points if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0]
        canvas.bg_samples_changed.emit()
        canvas.update()

    def get_samples(self) -> List[Tuple[float, float]]:
        return list(self.samples)

    def clear(self, canvas) -> None:
        if self.samples:
            self.samples.clear()
            self.hovered_idx = None
            self.dragging_idx = None
            canvas.bg_samples_changed.emit()
            canvas.update()

    def set_box_size(self, canvas, size: int) -> None:
        self.box_size = max(5, min(100, int(size)))
        canvas.update()

    def hit_test(self, canvas, screen_pt: QPointF, tolerance_px: float = 14.0) -> Optional[int]:
        tol_sq = tolerance_px * tolerance_px
        for idx, (nx, ny) in enumerate(self.samples):
            s_pt = canvas._norm_img_to_widget(nx, ny)
            if s_pt is not None:
                dx = screen_pt.x() - s_pt.x()
                dy = screen_pt.y() - s_pt.y()
                if (dx * dx + dy * dy) <= tol_sq:
                    return idx
        return None

    def on_mouse_press(self, canvas, event) -> bool:
        if not self.active:
            return False
        pt = event.position()
        target_rect, _, _ = canvas.get_render_geometry()
        if not target_rect.contains(pt):
            return False
        hit_idx = self.hit_test(canvas, pt)
        if event.button() == Qt.LeftButton:
            if hit_idx is not None:
                self.dragging_idx = hit_idx
                canvas.setCursor(Qt.ClosedHandCursor)
            else:
                norm = canvas._widget_to_norm_img(pt)
                if norm is not None:
                    # Proteger el terreno: no permitir muestras de fondo en suelo si hay máscara
                    if getattr(canvas, "last_mask_array", None) is not None:
                        mh, mw = canvas.last_mask_array.shape[:2]
                        my = int(np.clip(norm.y() * (mh - 1), 0, mh - 1))
                        mx = int(np.clip(norm.x() * (mw - 1), 0, mw - 1))
                        if canvas.last_mask_array[my, mx] < 0.35:
                            return True
                    self.samples.append((float(norm.x()), float(norm.y())))
                    canvas.bg_samples_changed.emit()
            canvas.update()
            return True
        if event.button() == Qt.RightButton and hit_idx is not None:
            self.samples.pop(hit_idx)
            self.hovered_idx = None
            canvas.bg_samples_changed.emit()
            canvas.update()
            return True
        return False

    def on_mouse_move(self, canvas, event) -> bool:
        if not self.active:
            return False
        pt = event.position()
        if self.dragging_idx is not None and 0 <= self.dragging_idx < len(self.samples):
            norm = canvas._widget_to_norm_img(pt)
            if norm is not None:
                self.samples[self.dragging_idx] = (float(norm.x()), float(norm.y()))
                canvas.bg_samples_changed.emit()
                canvas.update()
            return True
        hit_idx = self.hit_test(canvas, pt)
        if hit_idx != self.hovered_idx:
            self.hovered_idx = hit_idx
            canvas.update()
        canvas.setCursor(Qt.PointingHandCursor if hit_idx is not None else Qt.CrossCursor)
        return True

    def on_mouse_release(self, canvas, event) -> bool:
        if not self.active or self.dragging_idx is None:
            return False
        self.dragging_idx = None
        hit_idx = self.hit_test(canvas, event.position())
        canvas.setCursor(Qt.PointingHandCursor if hit_idx is not None else Qt.CrossCursor)
        canvas.bg_samples_changed.emit()
        canvas.update()
        return True

    def draw(self, canvas, painter: QPainter) -> None:
        if not (self.active or self.samples) or not self.samples or not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return
        target_rect, _, scale = canvas.get_render_geometry()
        if scale <= 0:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        box_px = max(6.0, float(self.box_size)) if canvas.is_zoomed else 18.0
        half_box = box_px / 2.0

        for idx, (nx, ny) in enumerate(self.samples):
            s_pt = canvas._norm_img_to_widget(nx, ny)
            if s_pt is None:
                continue
            sx, sy = s_pt.x(), s_pt.y()
            if not target_rect.adjusted(-box_px, -box_px, box_px, box_px).contains(s_pt):
                continue

            is_active = (idx == self.hovered_idx or idx == self.dragging_idx)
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

            painter.setPen(QPen(pen_color, stroke_w))
            painter.setBrush(QBrush(fill_color))
            painter.drawRect(QRectF(sx - half_box, sy - half_box, box_px, box_px))

            painter.setPen(QPen(cross_color, 1.0))
            painter.drawLine(QPointF(sx - 3, sy), QPointF(sx + 3, sy))
            painter.drawLine(QPointF(sx, sy - 3), QPointF(sx, sy + 3))

        painter.restore()


class MeteorOverlayPlugin(CanvasToolPlugin):
    """Overlay de dominio para trazas de meteoros (cápsulas individuales/múltiples y radiante)."""

    def __init__(self) -> None:
        self.highlight_streak: Optional[Dict[str, Any]] = None
        self.highlight_streaks_multi: List[Dict[str, Any]] = []
        self.radiant_point: Optional[Tuple[float, float]] = None
        self.radiant_rays: List[Dict[str, Any]] = []

    def set_highlight_reticle(
        self,
        canvas,
        start_pt: Tuple[float, float],
        end_pt: Tuple[float, float],
        bbox: Optional[Tuple[int, int, int, int]] = None,
        color: str = "#ffea00",
        label: str = "",
        padding: float = 18.0,
    ) -> None:
        self.highlight_streak = {
            "start_pt": (float(start_pt[0]), float(start_pt[1])),
            "end_pt": (float(end_pt[0]), float(end_pt[1])),
            "bbox": bbox,
            "color": color,
            "label": label,
            "padding": float(padding),
        }
        canvas.update()

    def clear_highlight_reticle(self, canvas) -> None:
        if self.highlight_streak is not None:
            self.highlight_streak = None
            canvas.update()

    def set_multi_highlight_reticles(self, canvas, reticles: List[Dict[str, Any]]) -> None:
        self.highlight_streaks_multi = list(reticles)
        canvas.update()

    def clear_multi_highlight_reticles(self, canvas) -> None:
        if self.highlight_streaks_multi:
            self.highlight_streaks_multi = []
            canvas.update()

    def set_radiant_overlay(
        self,
        canvas,
        point: Optional[Tuple[float, float]],
        rays: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.radiant_point = (float(point[0]), float(point[1])) if point is not None else None
        self.radiant_rays = list(rays) if rays else []
        canvas.update()

    def clear_radiant_overlay(self, canvas) -> None:
        if self.radiant_point is not None or self.radiant_rays:
            self.radiant_point = None
            self.radiant_rays = []
            canvas.update()

    @staticmethod
    def _draw_single_streak_capsule(
        painter: QPainter,
        item: Dict[str, Any],
        target_rect: QRectF,
        source_rect: QRectF,
        is_selected: bool = False,
    ) -> None:
        x1, y1 = item["start_pt"]
        x2, y2 = item["end_pt"]
        pad = float(item.get("padding", 16.0))
        col_str = item.get("color", "#ffea00")
        label = item.get("label", "")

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

        painter.setPen(QPen(QColor(0, 0, 0, 200), 4.5 if is_selected else 3.0))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(rect, corner_r, corner_r)

        reticle_color = QColor(col_str)
        if not reticle_color.isValid():
            reticle_color = QColor("#ffea00")

        painter.setPen(QPen(reticle_color, 2.5 if is_selected else 1.5, Qt.SolidLine))
        alpha = 35 if is_selected else 18
        painter.setBrush(QBrush(QColor(reticle_color.red(), reticle_color.green(), reticle_color.blue(), alpha)))
        painter.drawRoundedRect(rect, corner_r, corner_r)

        half_len = length / 2.0
        painter.setPen(QPen(reticle_color, 2.5 if is_selected else 2.0))
        painter.drawPoint(QPointF(-half_len, 0.0))
        painter.drawPoint(QPointF(half_len, 0.0))
        painter.restore()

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
            painter.setBrush(QBrush(QColor(16, 20, 28, 230 if is_selected else 180)))
            painter.drawRoundedRect(badge_rect, 3.0, 3.0)
            painter.setPen(reticle_color)
            painter.drawText(badge_rect, Qt.AlignCenter, label)
            painter.restore()

    def draw_streaks(self, canvas, painter: QPainter) -> None:
        if not (self.highlight_streak or self.highlight_streaks_multi):
            return
        if not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return
        target_rect, source_rect, _ = canvas.get_render_geometry()
        if target_rect.isEmpty() or source_rect.isEmpty():
            return
        for item in self.highlight_streaks_multi:
            self._draw_single_streak_capsule(painter, item, target_rect, source_rect, is_selected=False)
        if self.highlight_streak:
            self._draw_single_streak_capsule(painter, self.highlight_streak, target_rect, source_rect, is_selected=True)

    def draw_radiant(self, canvas, painter: QPainter) -> None:
        if self.radiant_point is None and not self.radiant_rays:
            return
        if not canvas.base_pixmap or canvas.base_pixmap.isNull():
            return
        target_rect, source_rect, _ = canvas.get_render_geometry()
        if target_rect.isEmpty() or source_rect.isEmpty():
            return

        scale_x = target_rect.width() / source_rect.width()
        scale_y = target_rect.height() / source_rect.height()

        def to_screen(pt: Tuple[float, float]) -> Tuple[float, float]:
            return (
                target_rect.x() + (pt[0] - source_rect.x()) * scale_x,
                target_rect.y() + (pt[1] - source_rect.y()) * scale_y,
            )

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

        if self.radiant_point is not None:
            rx, ry = to_screen(self.radiant_point)
            rad_color = QColor(OVERLAY_MAGENTA)
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)
            if target_rect.contains(QPointF(rx, ry)):
                painter.setClipRect(target_rect)
                painter.setPen(QPen(QColor(0, 0, 0, 210), 4.0))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QPointF(rx, ry), 10.0, 10.0)
                painter.drawLine(QPointF(rx - 16.0, ry), QPointF(rx + 16.0, ry))
                painter.drawLine(QPointF(rx, ry - 16.0), QPointF(rx, ry + 16.0))

                painter.setPen(QPen(rad_color, 2.0))
                painter.setBrush(QBrush(QColor(255, 64, 129, 35)))
                painter.drawEllipse(QPointF(rx, ry), 10.0, 10.0)
                painter.drawLine(QPointF(rx - 16.0, ry), QPointF(rx + 16.0, ry))
                painter.drawLine(QPointF(rx, ry - 16.0), QPointF(rx, ry + 16.0))

                label = "Radiante"
                painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                fm = painter.fontMetrics()
                tw, th = fm.horizontalAdvance(label) + 10, 16
                lbl_x = max(target_rect.left() + 4, min(target_rect.right() - tw - 4, rx + 14.0))
                lbl_y = max(target_rect.top() + 4, min(target_rect.bottom() - th - 4, ry - th / 2.0))
                badge_rect = QRectF(lbl_x, lbl_y, tw, th)
                painter.setPen(QPen(rad_color, 1.1))
                painter.setBrush(QBrush(QColor(16, 20, 28, 225)))
                painter.drawRoundedRect(badge_rect, 3.0, 3.0)
                painter.setPen(rad_color)
                painter.drawText(badge_rect, Qt.AlignCenter, label)
            else:
                cx, cy = target_rect.center().x(), target_rect.center().y()
                dx, dy = rx - cx, ry - cy
                if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                    inset = 18.0
                    half_w = max(1.0, target_rect.width() / 2.0 - inset)
                    half_h = max(1.0, target_rect.height() / 2.0 - inset)
                    t = max(
                        abs(dx) / half_w if abs(dx) > 1e-6 else 0.0,
                        abs(dy) / half_h if abs(dy) > 1e-6 else 0.0,
                        1e-6,
                    )
                    ex, ey = cx + dx / t, cy + dy / t
                    ang = math.atan2(dy, dx)
                    arrow_poly = QPolygonF([
                        QPointF(ex + math.cos(ang) * 9.0, ey + math.sin(ang) * 9.0),
                        QPointF(ex + math.cos(ang + 2.5) * 8.0, ey + math.sin(ang + 2.5) * 8.0),
                        QPointF(ex + math.cos(ang - 2.5) * 8.0, ey + math.sin(ang - 2.5) * 8.0),
                    ])
                    painter.setPen(QPen(QColor(0, 0, 0, 210), 2.5))
                    painter.setBrush(QBrush(rad_color))
                    painter.drawPolygon(arrow_poly)
                    painter.setPen(QPen(rad_color, 1.4))
                    painter.drawPolygon(arrow_poly)

                    label = "Radiante"
                    painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                    fm = painter.fontMetrics()
                    tw, th = fm.horizontalAdvance(label) + 10, 16
                    lbl_x = max(target_rect.left() + 4, min(target_rect.right() - tw - 4, ex - tw / 2.0 - math.cos(ang) * 20.0))
                    lbl_y = max(target_rect.top() + 4, min(target_rect.bottom() - th - 4, ey - th / 2.0 - math.sin(ang) * 16.0))
                    badge_rect = QRectF(lbl_x, lbl_y, tw, th)
                    painter.setPen(QPen(rad_color, 1.1))
                    painter.setBrush(QBrush(QColor(16, 20, 28, 225)))
                    painter.drawRoundedRect(badge_rect, 3.0, 3.0)
                    painter.setPen(rad_color)
                    painter.drawText(badge_rect, Qt.AlignCenter, label)
            painter.restore()

    def draw(self, canvas, painter: QPainter) -> None:
        self.draw_streaks(canvas, painter)
        self.draw_radiant(canvas, painter)
