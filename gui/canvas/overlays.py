"""Submódulo overlays de MaskCanvas."""
from typing import (
    Optional,
    Tuple,
    Dict,
    Any,
    List,
)
import math
import numpy as np
from core.i18n import translate_text
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from gui.theme import (
    ACCENT_COBALT,
    ON_PRIMARY,
    OVERLAY_GUIDE,
    OVERLAY_MAGENTA,
    OVERLAY_PURPLE,
    OVERLAY_WARN,
    STATUS_INFO,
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

    # --- Propiedades de compatibilidad delegadas a los plugins de dominio ---
    @property
    def highlight_streak(self) -> Optional[Dict[str, Any]]:
        return self._meteor_overlay.highlight_streak

    @highlight_streak.setter
    def highlight_streak(self, value: Optional[Dict[str, Any]]) -> None:
        self._meteor_overlay.highlight_streak = value

    @property
    def highlight_streaks_multi(self) -> List[Dict[str, Any]]:
        return self._meteor_overlay.highlight_streaks_multi

    @highlight_streaks_multi.setter
    def highlight_streaks_multi(self, value: List[Dict[str, Any]]) -> None:
        self._meteor_overlay.highlight_streaks_multi = value

    @property
    def radiant_point(self) -> Optional[Tuple[float, float]]:
        return self._meteor_overlay.radiant_point

    @radiant_point.setter
    def radiant_point(self, value: Optional[Tuple[float, float]]) -> None:
        self._meteor_overlay.radiant_point = value

    @property
    def radiant_rays(self) -> List[Dict[str, Any]]:
        return self._meteor_overlay.radiant_rays

    @radiant_rays.setter
    def radiant_rays(self, value: List[Dict[str, Any]]) -> None:
        self._meteor_overlay.radiant_rays = value

    @property
    def bg_sample_mode(self) -> bool:
        return self._bg_sample_tool.active

    @bg_sample_mode.setter
    def bg_sample_mode(self, value: bool) -> None:
        self._bg_sample_tool.active = bool(value)

    @property
    def bg_samples(self) -> List[Tuple[float, float]]:
        return self._bg_sample_tool.samples

    @bg_samples.setter
    def bg_samples(self, value: List[Tuple[float, float]]) -> None:
        self._bg_sample_tool.samples = value

    @property
    def bg_sample_box_size(self) -> int:
        return self._bg_sample_tool.box_size

    @bg_sample_box_size.setter
    def bg_sample_box_size(self, value: int) -> None:
        self._bg_sample_tool.box_size = int(value)

    @property
    def _bg_hovered_idx(self) -> Optional[int]:
        return self._bg_sample_tool.hovered_idx

    @_bg_hovered_idx.setter
    def _bg_hovered_idx(self, value: Optional[int]) -> None:
        self._bg_sample_tool.hovered_idx = value

    @property
    def _bg_dragging_idx(self) -> Optional[int]:
        return self._bg_sample_tool.dragging_idx

    @_bg_dragging_idx.setter
    def _bg_dragging_idx(self, value: Optional[int]) -> None:
        self._bg_sample_tool.dragging_idx = value

    @property
    def dust_spot_mode(self) -> bool:
        return self._dust_tool.active

    @dust_spot_mode.setter
    def dust_spot_mode(self, value: bool) -> None:
        self._dust_tool.active = bool(value)

    @property
    def dust_spots(self) -> List[Dict[str, Any]]:
        return self._dust_tool.spots

    @dust_spots.setter
    def dust_spots(self, value: List[Dict[str, Any]]) -> None:
        self._dust_tool.spots = value

    @property
    def default_dust_radius(self) -> float:
        return self._dust_tool.default_radius

    @default_dust_radius.setter
    def default_dust_radius(self, value: float) -> None:
        self._dust_tool.default_radius = float(value)

    @property
    def _dust_hovered_idx(self) -> Optional[int]:
        return self._dust_tool.hovered_idx

    @_dust_hovered_idx.setter
    def _dust_hovered_idx(self, value: Optional[int]) -> None:
        self._dust_tool.hovered_idx = value

    @property
    def _dust_dragging_idx(self) -> Optional[int]:
        return self._dust_tool.dragging_idx

    @_dust_dragging_idx.setter
    def _dust_dragging_idx(self, value: Optional[int]) -> None:
        self._dust_tool.dragging_idx = value

    # --- Delegación pública hacia plugins de dominio ---
    def set_highlight_reticle(
        self,
        start_pt: Tuple[float, float],
        end_pt: Tuple[float, float],
        bbox: Optional[Tuple[int, int, int, int]] = None,
        color: str = "#ffea00",
        label: str = "",
        padding: float = 18.0,
    ) -> None:
        self._meteor_overlay.set_highlight_reticle(self, start_pt, end_pt, bbox=bbox, color=color, label=label, padding=padding)

    def clear_highlight_reticle(self) -> None:
        self._meteor_overlay.clear_highlight_reticle(self)

    def set_multi_highlight_reticles(self, reticles: List[Dict[str, Any]]) -> None:
        self._meteor_overlay.set_multi_highlight_reticles(self, reticles)

    def clear_multi_highlight_reticles(self) -> None:
        self._meteor_overlay.clear_multi_highlight_reticles(self)

    def set_radiant_overlay(
        self,
        point: Optional[Tuple[float, float]],
        rays: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._meteor_overlay.set_radiant_overlay(self, point, rays=rays)

    def clear_radiant_overlay(self) -> None:
        self._meteor_overlay.clear_radiant_overlay(self)

    def set_bg_sample_mode(self, enabled: bool) -> None:
        self._bg_sample_tool.set_enabled(self, enabled)

    def set_bg_samples(self, points: List[Tuple[float, float]]) -> None:
        self._bg_sample_tool.set_samples(self, points)

    def get_bg_samples(self) -> List[Tuple[float, float]]:
        return self._bg_sample_tool.get_samples()

    def clear_bg_samples(self) -> None:
        self._bg_sample_tool.clear(self)

    def set_bg_sample_box_size(self, size: int) -> None:
        self._bg_sample_tool.set_box_size(self, size)

    def _hit_test_bg_sample(self, screen_pt: QPointF, tolerance_px: float = 14.0) -> Optional[int]:
        return self._bg_sample_tool.hit_test(self, screen_pt, tolerance_px=tolerance_px)

    def _draw_bg_samples_overlay(self, painter: QPainter) -> None:
        self._bg_sample_tool.draw(self, painter)

    def set_dust_spot_mode(self, enabled: bool) -> None:
        self._dust_tool.set_enabled(self, enabled)

    def set_dust_spots(self, spots: List[Dict[str, Any]]) -> None:
        self._dust_tool.set_spots(self, spots)

    def get_dust_spots(self) -> List[Dict[str, Any]]:
        return self._dust_tool.get_spots()

    def clear_dust_spots(self) -> None:
        self._dust_tool.clear(self)

    def get_selected_dust_spot_index(self) -> Optional[int]:
        return self._dust_tool.selected_idx

    @property
    def inpaint_brush_mode(self) -> bool:
        return self._inpaint_tool.active

    @inpaint_brush_mode.setter
    def inpaint_brush_mode(self, value: bool) -> None:
        self._inpaint_tool.active = bool(value)

    @property
    def inpaint_strokes(self) -> List[Dict[str, Any]]:
        return self._inpaint_tool.strokes

    def set_inpaint_brush_mode(self, enabled: bool) -> None:
        self._inpaint_tool.set_enabled(self, enabled)

    def set_inpaint_brush_radius(self, radius_norm: float) -> None:
        self._inpaint_tool.brush_radius = max(0.002, min(0.08, float(radius_norm)))
        self.update()

    def set_inpaint_strokes(self, strokes: List[Dict[str, Any]]) -> None:
        self._inpaint_tool.set_strokes(self, strokes)

    def get_inpaint_strokes(self) -> List[Dict[str, Any]]:
        return self._inpaint_tool.get_strokes()

    def clear_inpaint_strokes(self) -> None:
        self._inpaint_tool.clear(self)

    def _hit_test_dust_spot(self, widget_pt: QPointF) -> Optional[int]:
        return self._dust_tool.hit_test(self, widget_pt)

    def _draw_dust_spots_overlay(self, painter: QPainter) -> None:
        self._dust_tool.draw(self, painter)

    def _draw_streak_highlight(self, painter: QPainter) -> None:
        self._meteor_overlay.draw_streaks(self, painter)

    def _draw_radiant_overlay(self, painter: QPainter) -> None:
        self._meteor_overlay.draw_radiant(self, painter)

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
