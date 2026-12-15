"""Submódulo mask_tools de MaskCanvas."""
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


class CanvasMaskToolsMixin:
    """Mixin de mask_tools para MaskCanvas."""

    def update_brush_cursor(self) -> None:
        """Genera dinámicamente un cursor circular concéntrico de alto contraste."""
        d = max(6, self.screen_brush_radius * 2)
        cursor_pix = QPixmap(d + 4, d + 4)
        cursor_pix.fill(Qt.transparent)

        p = QPainter(cursor_pix)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 230), 2))
        p.drawEllipse(2, 2, d, d)
        p.setPen(QPen(QColor(255, 255, 255, 230), 1))
        p.drawEllipse(2, 2, d, d)
        
        center = d // 2 + 2
        p.setPen(QPen(QColor(255, 255, 255, 240), 1))
        p.drawPoint(center, center)
        p.end()

        self.setCursor(QCursor(cursor_pix, center, center))

    def set_brush_radius(self, radius: int) -> None:
        """Actualiza el radio del pincel en coordenadas de pantalla."""
        self.screen_brush_radius = max(5, min(120, int(radius)))
        if self.enable_masking:
            self.update_brush_cursor()

    def set_brush_mode(self, mode: int) -> None:
        """Establece la clase del pincel: 2 para Cielo/Agua, 1 para Suelo/Excluir."""
        self.brush_mode = 2 if mode == 2 else 1

    def set_scribble_palette(self, palette: str) -> None:
        """Selecciona la paleta cromática de trazos: 'horizon' (Verde/Rojo) o 'reflection' (Cian/Magenta)."""
        self.scribble_palette = "reflection" if palette == "reflection" else "horizon"

    def set_layer_brush_enabled(self, enabled: bool) -> None:
        """Activa o desactiva el pincel interactivo de máscaras de capa."""
        self.layer_brush_active = enabled
        if enabled:
            self.crop_mode = False
            self.eyedropper_active = False
            self.magnifier_active = False
            self.enable_masking = False
            self.layer_move_active = False
            self.show_mask_overlay = True
        else:
            self._brush_drawing = False
            self._brush_hover_pos = None
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def set_layer_move_enabled(self, enabled: bool) -> None:
        """Activa o desactiva la interacción directa en el lienzo para mover y redimensionar la capa ráster."""
        self.layer_move_active = enabled
        if enabled:
            self.layer_brush_active = False
            self.crop_mode = False
            self.eyedropper_active = False
            self.magnifier_active = False
            self.dust_spot_mode = False
            self.bg_sample_mode = False
            self.enable_masking = False
            self.setCursor(Qt.SizeAllCursor)
        else:
            self._layer_move_dragging = False
            self._layer_move_start_pt = None
            self._layer_move_drag_button = None
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def set_active_gradient_layer(self, layer: Optional[Any]) -> None:
        """Activa o desactiva la visualización y manipulación interactiva del gizmo de gradiente (lineal o radial)."""
        is_grad = layer is not None and getattr(layer, "is_gradient", False)
        self.gradient_gizmo_active = is_grad
        self.active_gradient_layer = layer if is_grad else None
        self._gradient_dragging_handle = None
        self._gradient_drag_start_norm = None
        if is_grad:
            self.layer_move_active = False
        if not is_grad and self.cursor().shape() in (Qt.SizeAllCursor, Qt.CrossCursor, Qt.PointingHandCursor):
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def set_layer_brush_params(self, radius: int, hardness: float, flow: float, mode: str = "paint") -> None:
        """Actualiza los parámetros interactivos del pincel de capa."""
        self.layer_brush_radius = max(3, min(300, int(radius)))
        self.layer_brush_hardness = float(np.clip(hardness, 0.0, 1.0))
        self.layer_brush_flow = float(np.clip(flow, 0.01, 1.0))
        self.layer_brush_mode = "erase" if mode == "erase" else "paint"
        self.update()

    @property
    def layer_brush_mask(self) -> Optional[np.ndarray]:
        """Vista densa bajo demanda de la máscara CoW activa del pincel (compatibilidad)."""
        if self._layer_brush_tiled is None:
            return None
        return self._layer_brush_tiled.to_dense()

    @layer_brush_mask.setter
    def layer_brush_mask(self, value: Optional[Union[np.ndarray, TiledMask256]]) -> None:
        if value is None:
            self._layer_brush_tiled = None
        elif isinstance(value, TiledMask256):
            self._layer_brush_tiled = value.clone()
        else:
            self._layer_brush_tiled = TiledMask256.from_dense(value)

    def set_active_layer_mask(
        self, mask: Optional[Union[np.ndarray, TiledMask256]], show_overlay: bool = False
    ) -> None:
        """Establece la máscara actual (TiledMask256 CoW o array) sobre la que pintará el pincel."""
        self._stroke_start_tiled = None
        self._stroke_buffer_tiled = None
        if mask is not None:
            if isinstance(mask, TiledMask256):
                self._layer_brush_tiled = mask.clone()
            else:
                self._layer_brush_tiled = TiledMask256.from_dense(mask)
            if show_overlay:
                self.set_refined_mask(self._layer_brush_tiled, mode="ruby")
                self.set_mask_visible(True)
            else:
                self.set_refined_mask(None)
                self.set_mask_visible(False)
        else:
            self._layer_brush_tiled = None
            self.set_refined_mask(None)
            self.set_mask_visible(False)
        self.update()

    def set_masking_enabled(self, enabled: bool) -> None:
        """Activa o desactiva interactivamente el modo de trazado de máscaras."""
        if self.enable_masking != enabled:
            self.enable_masking = enabled
            if enabled:
                # Asegurar inicialización de la capa de trazos adaptada al tamaño actual
                self._ensure_scribble_pixmap()
                # Desactivar herramientas excluyentes
                if self.crop_mode:
                    self.set_crop_mode(False)
                if self.eyedropper_active:
                    self.set_eyedropper_active(False)
                if self.magnifier_active:
                    self.set_magnifier_active(False)
                self.update_brush_cursor()
            else:
                self.setCursor(Qt.ArrowCursor)
            self.update()

    def clear_scribbles(self) -> None:
        """Borra todos los trazos dibujados por el usuario sin alterar la máscara calculada."""
        if self.scribble_pixmap and not self.scribble_pixmap.isNull():
            self.scribble_pixmap.fill(Qt.transparent)
            self.update()

    def clear_mask(self) -> None:
        """Borra la máscara calculada y elimina el overlay de visualización."""
        self.last_mask_array = None
        self.refined_overlay = None
        self._mask_overlay_buf = None
        self._mask_overlay_qimage = None
        self.update()

    def clear_all_masking(self) -> None:
        """Elimina la máscara calculada y todos los trazos dibujados."""
        self.clear_scribbles()
        self._scribble_full_shape = None
        self.clear_mask()
        self._layer_brush_tiled = None
        self._stroke_start_tiled = None
        self._stroke_buffer_tiled = None

    def set_mask_visible(self, visible: bool) -> None:
        """Activa o desactiva la visibilidad del overlay de la máscara refinada."""
        self.show_mask_overlay = visible
        self.update()

    def set_scribbles_visible(self, visible: bool) -> None:
        """Activa o desactiva la visualización de los trazos pintados."""
        self.show_scribbles = visible
        self.update()

    def _gradient_ref_dims(self) -> Tuple[float, float]:
        """Dimensiones de referencia para radios y aspecto de gradientes (sensor completo en Zoom 1:1)."""
        if (
            self.is_zoomed
            and self.external_zoom_handler
            and self.external_crop_rect is not None
            and self.external_full_shape is not None
        ):
            fh, fw = self.external_full_shape
            return float(fw), float(fh)
        return float(self.base_pixmap.width()), float(self.base_pixmap.height())

    def _hit_test_gradient_gizmo(self, screen_pt: QPointF, tolerance_px: float = 12.0) -> Optional[str]:
        """Detecta si una posición de pantalla colisiona con algún tirador o eje del gradiente activo."""
        layer = self.active_gradient_layer
        if not self.gradient_gizmo_active or layer is None:
            return None

        tol_sq = tolerance_px * tolerance_px

        if layer.mask_type == "gradient_linear":
            p0 = getattr(layer, "linear_p0", (0.5, 0.75))
            p1 = getattr(layer, "linear_p1", (0.5, 0.35))
            mid = getattr(layer, "linear_midpoint", 0.5)
            prof = getattr(layer, "linear_profile", "smoothstep")
            is_refl = prof == "reflected"
            span_b = 1.0 if getattr(layer, "linear_symmetric", True) else float(getattr(layer, "linear_span_b", 1.0))

            s0 = self._norm_img_to_widget(p0[0], p0[1])
            s1 = self._norm_img_to_widget(p1[0], p1[1])
            if s0 is None or s1 is None:
                return None

            vx = s1.x() - s0.x()
            vy = s1.y() - s0.y()

            # 1. Tirador P0 (Inicio / Cresta 100%)
            if (screen_pt.x() - s0.x()) ** 2 + (screen_pt.y() - s0.y()) ** 2 <= tol_sq:
                return "p0"

            # 2. Tirador P1 (Borde A 0%)
            if (screen_pt.x() - s1.x()) ** 2 + (screen_pt.y() - s1.y()) ** 2 <= tol_sq:
                return "p1"

            if is_refl:
                # 3. Tirador P2 (Borde B 0%)
                s2_x = s0.x() - vx * span_b
                s2_y = s0.y() - vy * span_b
                if (screen_pt.x() - s2_x) ** 2 + (screen_pt.y() - s2_y) ** 2 <= tol_sq:
                    return "p2"

                # 4. Eje longitudinal completo (de P2 a P1 pasando por P0)
                v_tot_x = s1.x() - s2_x
                v_tot_y = s1.y() - s2_y
                len_tot_sq = v_tot_x * v_tot_x + v_tot_y * v_tot_y
                if len_tot_sq > 1e-4:
                    t = ((screen_pt.x() - s2_x) * v_tot_x + (screen_pt.y() - s2_y) * v_tot_y) / len_tot_sq
                    if 0.0 <= t <= 1.0:
                        proj_x = s2_x + t * v_tot_x
                        proj_y = s2_y + t * v_tot_y
                        dist_line_sq = (screen_pt.x() - proj_x) ** 2 + (screen_pt.y() - proj_y) ** 2
                        if dist_line_sq <= tol_sq:
                            return "axis"
            else:
                # 3. Tirador Punto Medio
                sm_x = s0.x() + vx * mid
                sm_y = s0.y() + vy * mid
                if (screen_pt.x() - sm_x) ** 2 + (screen_pt.y() - sm_y) ** 2 <= tol_sq:
                    return "midpoint"

                # 4. Eje central (traslación en bloque)
                len_sq = vx * vx + vy * vy
                if len_sq > 1e-4:
                    t = ((screen_pt.x() - s0.x()) * vx + (screen_pt.y() - s0.y()) * vy) / len_sq
                    if 0.0 <= t <= 1.0:
                        proj_x = s0.x() + t * vx
                        proj_y = s0.y() + t * vy
                        dist_line_sq = (screen_pt.x() - proj_x) ** 2 + (screen_pt.y() - proj_y) ** 2
                        if dist_line_sq <= tol_sq:
                            return "axis"

        elif layer.mask_type == "gradient_radial":
            center = getattr(layer, "radial_center", (0.5, 0.5))
            sc = self._norm_img_to_widget(center[0], center[1])
            if sc is None:
                return None

            target_rect, source_rect, scale = self.get_render_geometry()
            if scale <= 0:
                return None

            iw, ih = self._gradient_ref_dims()
            rx_px = max(6.0, float(getattr(layer, "radial_radius_x", 0.25)) * iw * scale)
            ry_px = max(6.0, float(getattr(layer, "radial_radius_y", 0.35)) * ih * scale)
            angle_deg = float(getattr(layer, "radial_angle", 0.0))

            # 1. Centro
            if (screen_pt.x() - sc.x()) ** 2 + (screen_pt.y() - sc.y()) ** 2 <= tol_sq:
                return "center"

            # Transformar punto a sistema local de la elipse
            rad = np.deg2rad(angle_deg)
            cos_t, sin_t = np.cos(rad), np.sin(rad)
            dx = screen_pt.x() - sc.x()
            dy = screen_pt.y() - sc.y()
            lx = dx * cos_t + dy * sin_t
            ly = -dx * sin_t + dy * cos_t

            # 2. Tirador de Rotación (rx_px + 24px)
            rot_stem_x = rx_px + 24.0
            rot_stem_y = 0.0
            if (lx - rot_stem_x) ** 2 + (ly - rot_stem_y) ** 2 <= tol_sq:
                return "rotate"

            # 3. Tiradores cardinales
            if (lx - rx_px) ** 2 + ly ** 2 <= tol_sq or (lx + rx_px) ** 2 + ly ** 2 <= tol_sq:
                return "rx"
            if lx ** 2 + (ly - ry_px) ** 2 <= tol_sq or lx ** 2 + (ly + ry_px) ** 2 <= tol_sq:
                return "ry"

            # 4. Borde de la elipse (traslación)
            norm_d = np.sqrt((lx / rx_px) ** 2 + (ly / ry_px) ** 2)
            if abs(norm_d - 1.0) * min(rx_px, ry_px) <= tolerance_px:
                return "body"

        return None

    def _ensure_scribble_pixmap(self) -> None:
        """Crea o redimensiona scribble_pixmap en coordenadas de imagen completa sin perder trazos en zoom/pan."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return

        if self.external_zoom_handler:
            full_shape = self.external_full_shape
            if full_shape is not None and full_shape[0] > 0 and full_shape[1] > 0:
                h_f, w_f = int(full_shape[0]), int(full_shape[1])
                max_dim = 1600
                if max(w_f, h_f) > max_dim:
                    ratio = float(max_dim) / float(max(w_f, h_f))
                    tw = max(1, int(round(w_f * ratio)))
                    th = max(1, int(round(h_f * ratio)))
                else:
                    tw, th = w_f, h_f

                if self.scribble_pixmap is not None and not self.scribble_pixmap.isNull():
                    if self._scribble_full_shape == (h_f, w_f):
                        return
                    if self.scribble_pixmap.size().width() == tw and self.scribble_pixmap.size().height() == th:
                        self._scribble_full_shape = (h_f, w_f)
                        return

                self.scribble_pixmap = QPixmap(tw, th)
                self.scribble_pixmap.fill(Qt.transparent)
                self._scribble_full_shape = (h_f, w_f)
                return

            # Sin external_full_shape aún (ej. restore_base_pixmap), conservar trazos existentes
            if self.scribble_pixmap is not None and not self.scribble_pixmap.isNull():
                return
            self.scribble_pixmap = QPixmap(self.base_pixmap.width(), self.base_pixmap.height())
            self.scribble_pixmap.fill(Qt.transparent)
        else:
            w, h = self.base_pixmap.width(), self.base_pixmap.height()
            if self.scribble_pixmap is None or self.scribble_pixmap.isNull() or self.scribble_pixmap.size() != self.base_pixmap.size():
                self.scribble_pixmap = QPixmap(w, h)
                self.scribble_pixmap.fill(Qt.transparent)

    def _draw_scribbles(self, painter: QPainter, target_rect: QRectF, source_rect: QRectF) -> None:
        """Dibuja scribble_pixmap alineado con la geometría actual (Fit, draft o recorte Zoom 1:1)."""
        if not (self.enable_masking and self.show_scribbles and self.scribble_pixmap and not self.scribble_pixmap.isNull()):
            return
        if not self.base_pixmap or self.base_pixmap.isNull():
            return

        sw = float(self.scribble_pixmap.width())
        sh = float(self.scribble_pixmap.height())

        if self.is_zoomed and self.external_zoom_handler and self.external_crop_rect is not None and self.external_full_shape is not None:
            x1, y1, _, _ = self.external_crop_rect
            h_f, w_f = self.external_full_shape
            if w_f > 0 and h_f > 0:
                sx = sw / float(w_f)
                sy = sh / float(h_f)
                scribble_src = QRectF(
                    (float(x1) + source_rect.x()) * sx,
                    (float(y1) + source_rect.y()) * sy,
                    source_rect.width() * sx,
                    source_rect.height() * sy,
                )
                painter.drawPixmap(target_rect, self.scribble_pixmap, scribble_src)
                return

        bw = float(self.base_pixmap.width())
        bh = float(self.base_pixmap.height())
        if bw > 0 and bh > 0 and (sw != bw or sh != bh):
            sx = sw / bw
            sy = sh / bh
            scribble_src = QRectF(
                source_rect.x() * sx,
                source_rect.y() * sy,
                source_rect.width() * sx,
                source_rect.height() * sy,
            )
            painter.drawPixmap(target_rect, self.scribble_pixmap, scribble_src)
        else:
            painter.drawPixmap(target_rect, self.scribble_pixmap, source_rect)

    def paint_on_scribble(self, p1: QPoint, p2: QPoint) -> None:
        """Dibuja un trazo o punto continuo sobre la capa de semillas de segmentación."""
        _, _, scale = self.get_render_geometry()
        if scale <= 0 or not self.base_pixmap or self.base_pixmap.isNull():
            return
        self._ensure_scribble_pixmap()
        if not self.scribble_pixmap or self.scribble_pixmap.isNull():
            return

        sw = float(self.scribble_pixmap.width())
        sh = float(self.scribble_pixmap.height())

        if self.is_zoomed and self.external_zoom_handler and self.external_crop_rect is not None and self.external_full_shape is not None:
            x1, y1, _, _ = self.external_crop_rect
            h_f, w_f = self.external_full_shape
            if w_f <= 0 or h_f <= 0:
                return
            sx = sw / float(w_f)
            sy = sh / float(h_f)
            sp1 = QPointF((float(x1) + float(p1.x())) * sx, (float(y1) + float(p1.y())) * sy)
            sp2 = QPointF((float(x1) + float(p2.x())) * sx, (float(y1) + float(p2.y())) * sy)
        else:
            bw = float(self.base_pixmap.width())
            bh = float(self.base_pixmap.height())
            if bw <= 0 or bh <= 0:
                return
            sx = sw / bw
            sy = sh / bh
            sp1 = QPointF(float(p1.x()) * sx, float(p1.y()) * sy)
            sp2 = QPointF(float(p2.x()) * sx, float(p2.y()) * sy)

        native_d = max(1.5, ((self.screen_brush_radius * 2.0) / scale) * ((sx + sy) / 2.0))
        painter = QPainter(self.scribble_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        if getattr(self, "scribble_palette", "horizon") == "reflection":
            # Cian (G > R -> clase 2: Agua) y Magenta (R > G -> clase 1: Orilla/Excluir)
            color = QColor(25, 215, 245, 85) if self.brush_mode == 2 else QColor(235, 45, 200, 85)
        else:
            color = QColor(40, 240, 60, 70) if self.brush_mode == 2 else QColor(240, 40, 40, 70)
        painter.setPen(QPen(color, native_d, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))

        if sp1 == sp2:
            painter.drawPoint(sp1)
        else:
            painter.drawLine(sp1, sp2)
        painter.end()
        self.update()

    def _map_point_to_layer_mask(self, ipt: QPoint, screen_radius: int) -> Tuple[Optional[QPoint], int]:
        """Transforma coordenadas de lienzo/recorte a coordenadas maestras de la máscara CoW."""
        if not ipt or self._layer_brush_tiled is None:
            return None, screen_radius

        h_m, w_m = self._layer_brush_tiled.shape

        if self.is_zoomed and self.external_zoom_handler and self.external_crop_rect is not None and self.external_full_shape is not None:
            x1, y1, x2, y2 = self.external_crop_rect
            h_f, w_f = self.external_full_shape
            if h_f <= 0 or w_f <= 0:
                return ipt, screen_radius

            sensor_x = float(x1 + ipt.x())
            sensor_y = float(y1 + ipt.y())

            sx = float(w_m) / float(w_f)
            sy = float(h_m) / float(h_f)

            mx = int(round(sensor_x * sx))
            my = int(round(sensor_y * sy))
            mask_r = max(1, int(round(float(screen_radius) * sx)))
            return QPoint(mx, my), mask_r
        else:
            _, _, scale = self.get_render_geometry()
            native_r = max(2, int(screen_radius / max(1e-4, scale)))
            if self.base_pixmap and not self.base_pixmap.isNull():
                pw = max(1.0, float(self.base_pixmap.width()))
                ph = max(1.0, float(self.base_pixmap.height()))
                sx = float(w_m) / pw
                sy = float(h_m) / ph
                mx = int(round(ipt.x() * sx))
                my = int(round(ipt.y() * sy))
                mx = max(0, min(w_m - 1, mx))
                my = max(0, min(h_m - 1, my))
                mask_r = max(1, int(round(native_r * ((sx + sy) / 2.0))))
                return QPoint(mx, my), mask_r
            return ipt, native_r

    def _apply_brush_line(self, p1: QPoint, p2: QPoint, native_radius: int) -> Optional[Tuple[int, int, int, int]]:
        """Traza un segmento de pincel continuo sobre TiledMask256 CoW (Rust o fallback Python). Retorna el dirty_rect."""
        if self._layer_brush_tiled is None:
            return None

        h, w = self._layer_brush_tiled.shape
        if self._stroke_buffer_tiled is None or self._stroke_start_tiled is None:
            self._stroke_start_tiled = self._layer_brush_tiled.clone()
            self._stroke_buffer_tiled = TiledMask256(h, w, 0.0)

        erase = (self.layer_brush_mode != "paint")
        r = float(max(2, int(native_radius)))

        return self._layer_brush_tiled.stamp_brush_stroke(
            (float(p1.x()), float(p1.y())),
            (float(p2.x()), float(p2.y())),
            r,
            float(self.layer_brush_hardness),
            float(self.layer_brush_flow),
            bool(erase),
            stroke_buf=self._stroke_buffer_tiled,
            stroke_orig=self._stroke_start_tiled,
        )

    def _apply_brush_stamp(self, pt: QPoint, native_radius: int) -> Optional[Tuple[int, int, int, int]]:
        """Aplica una estampación radial sobre la máscara de capa activa delegando en el kernel ROI."""
        return self._apply_brush_line(pt, pt, native_radius)

    def _draw_layer_brush_cursor(self, painter: QPainter) -> None:
        """Renderiza los anillos interactivos del pincel (radio exterior y núcleo de dureza) centrados en el cursor."""
        pos = self._brush_hover_pos
        if not pos or self.crop_mode or self.eyedropper_active or self.magnifier_active:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        r = float(self.layer_brush_radius)
        h = float(np.clip(self.layer_brush_hardness, 0.0, 1.0))
        h_r = max(1.0, r * h)

        is_erase = (self.layer_brush_mode == "erase")
        color_outer = QColor(255, 75, 75, 220) if is_erase else QColor(255, 255, 255, 200)
        color_inner = QColor(255, 120, 120, 160) if is_erase else QColor(0, 230, 255, 170)

        # 1. Círculo exterior (Límite del pincel)
        painter.setPen(QPen(color_outer, 1.25, Qt.SolidLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(pos, r, r)

        # 2. Círculo interior punteado (Núcleo de dureza / feather)
        if 0.05 < h < 0.98:
            painter.setPen(QPen(color_inner, 1.0, Qt.DashLine))
            painter.drawEllipse(pos, h_r, h_r)

        # 3. Punto guía central
        painter.setPen(QPen(color_outer, 2.5))
        painter.drawPoint(pos)
        painter.restore()

    def _draw_gradient_gizmo(self, painter: QPainter) -> None:
        """Renderiza los manejadores y líneas guía interactivas para máscaras de gradiente lineal o radial."""
        layer = self.active_gradient_layer
        if not self.gradient_gizmo_active or layer is None:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        pen_cyan = QPen(QColor(OVERLAY_GUIDE), 1.8)
        pen_dashed = QPen(QColor(OVERLAY_GUIDE), 1.4, Qt.DashLine)
        pen_dotted = QPen(QColor(128, 216, 255, 140), 1.2, Qt.DotLine)
        brush_cyan = QBrush(QColor(OVERLAY_ACTIVE))
        brush_white = QBrush(QColor(ON_PRIMARY))
        brush_mid = QBrush(QColor(OVERLAY_WARN))
        pen_white = QPen(QColor(ON_PRIMARY), 1.5)

        if layer.mask_type == "gradient_linear":
            p0 = getattr(layer, "linear_p0", (0.5, 0.75))
            p1 = getattr(layer, "linear_p1", (0.5, 0.35))
            mid = getattr(layer, "linear_midpoint", 0.5)
            prof = getattr(layer, "linear_profile", "smoothstep")
            is_refl = prof == "reflected"
            span_b = 1.0 if getattr(layer, "linear_symmetric", True) else float(getattr(layer, "linear_span_b", 1.0))

            s0 = self._norm_img_to_widget(p0[0], p0[1])
            s1 = self._norm_img_to_widget(p1[0], p1[1])
            if s0 is not None and s1 is not None:
                vx = s1.x() - s0.x()
                vy = s1.y() - s0.y()
                len_axis = float(np.hypot(vx, vy))
                if len_axis > 1e-3:
                    ux = vx / len_axis
                    uy = vy / len_axis
                    px = -uy
                    py = ux
                else:
                    px, py = 0.0, 1.0

                span_bar = 90.0

                if is_refl:
                    s2 = QPointF(s0.x() - vx * span_b, s0.y() - vy * span_b)

                    # 1. Eje longitudinal P2 -> P1 pasando por P0
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.0))
                    painter.drawLine(s2, s1)
                    painter.setPen(pen_dashed)
                    painter.drawLine(s2, s1)

                    # 2. Barra de cresta P0 (100% de opacidad)
                    p0_a = QPointF(s0.x() - px * span_bar, s0.y() - py * span_bar)
                    p0_b = QPointF(s0.x() + px * span_bar, s0.y() + py * span_bar)
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.5))
                    painter.drawLine(p0_a, p0_b)
                    painter.setPen(pen_cyan)
                    painter.drawLine(p0_a, p0_b)

                    # 3. Barra perpendicular Borde A P1 (0% de opacidad)
                    p1_a = QPointF(s1.x() - px * span_bar, s1.y() - py * span_bar)
                    p1_b = QPointF(s1.x() + px * span_bar, s1.y() + py * span_bar)
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.5))
                    painter.drawLine(p1_a, p1_b)
                    painter.setPen(pen_dashed)
                    painter.drawLine(p1_a, p1_b)

                    # 4. Barra perpendicular Borde B P2 (0% de opacidad)
                    p2_a = QPointF(s2.x() - px * span_bar, s2.y() - py * span_bar)
                    p2_b = QPointF(s2.x() + px * span_bar, s2.y() + py * span_bar)
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.5))
                    painter.drawLine(p2_a, p2_b)
                    painter.setPen(pen_dashed)
                    painter.drawLine(p2_a, p2_b)

                    # 5. Tiradores
                    # Tirador P0 (Cresta: Cyan sólido con borde blanco)
                    painter.setBrush(brush_cyan)
                    painter.setPen(pen_white)
                    painter.drawEllipse(s0, 6.0, 6.0)

                    # Tirador P1 (Borde A: Blanco con borde cyan)
                    painter.setBrush(brush_white)
                    painter.setPen(pen_cyan)
                    painter.drawEllipse(s1, 6.0, 6.0)

                    # Tirador P2 (Borde B: Blanco con borde ámbar si asimétrico, cyan si simétrico)
                    painter.setBrush(brush_white)
                    pen_p2 = QPen(QColor(OVERLAY_WARN), 2.0) if not getattr(layer, "linear_symmetric", True) else pen_cyan
                    painter.setPen(pen_p2)
                    painter.drawEllipse(s2, 6.0, 6.0)

                else:
                    # 1. Eje central P0 -> P1 con sombra suave para contraste
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.0))
                    painter.drawLine(s0, s1)
                    painter.setPen(pen_dashed)
                    painter.drawLine(s0, s1)

                    # 2. Barra perpendicular de inicio P0 (100% de opacidad)
                    p0_a = QPointF(s0.x() - px * span_bar, s0.y() - py * span_bar)
                    p0_b = QPointF(s0.x() + px * span_bar, s0.y() + py * span_bar)
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.5))
                    painter.drawLine(p0_a, p0_b)
                    painter.setPen(pen_cyan)
                    painter.drawLine(p0_a, p0_b)

                    # 3. Barra perpendicular de fin P1 (0% de opacidad)
                    p1_a = QPointF(s1.x() - px * span_bar, s1.y() - py * span_bar)
                    p1_b = QPointF(s1.x() + px * span_bar, s1.y() + py * span_bar)
                    painter.setPen(QPen(QColor(0, 0, 0, 160), 3.5))
                    painter.drawLine(p1_a, p1_b)
                    painter.setPen(pen_dashed)
                    painter.drawLine(p1_a, p1_b)

                    # 4. Línea de Punto Medio
                    sm = QPointF(s0.x() + vx * mid, s0.y() + vy * mid)
                    pm_a = QPointF(sm.x() - px * (span_bar * 0.6), sm.y() - py * (span_bar * 0.6))
                    pm_b = QPointF(sm.x() + px * (span_bar * 0.6), sm.y() + py * (span_bar * 0.6))
                    painter.setPen(pen_dotted)
                    painter.drawLine(pm_a, pm_b)

                    # 5. Tiradores circulares
                    # Tirador P0 (Cyan sólido con borde blanco)
                    painter.setBrush(brush_cyan)
                    painter.setPen(pen_white)
                    painter.drawEllipse(s0, 6.0, 6.0)

                    # Tirador P1 (Blanco con borde cyan)
                    painter.setBrush(brush_white)
                    painter.setPen(pen_cyan)
                    painter.drawEllipse(s1, 6.0, 6.0)

                    # Tirador Punto Medio (Rombo)
                    painter.setBrush(brush_mid)
                    painter.setPen(pen_white)
                    mid_diamond = QPainterPath()
                    mid_diamond.moveTo(sm.x(), sm.y() - 5.0)
                    mid_diamond.lineTo(sm.x() + 5.0, sm.y())
                    mid_diamond.lineTo(sm.x(), sm.y() + 5.0)
                    mid_diamond.lineTo(sm.x() - 5.0, sm.y())
                    mid_diamond.closeSubpath()
                    painter.drawPath(mid_diamond)

        elif layer.mask_type == "gradient_radial":
            center = getattr(layer, "radial_center", (0.5, 0.5))
            sc = self._norm_img_to_widget(center[0], center[1])
            if sc is not None:
                target_rect, source_rect, scale = self.get_render_geometry()
                iw, ih = self._gradient_ref_dims()
                rx_px = max(6.0, float(getattr(layer, "radial_radius_x", 0.25)) * iw * scale)
                ry_px = max(6.0, float(getattr(layer, "radial_radius_y", 0.35)) * ih * scale)
                angle_deg = float(getattr(layer, "radial_angle", 0.0))
                feather = float(getattr(layer, "radial_feather", 0.5))

                painter.save()
                painter.translate(sc)
                painter.rotate(angle_deg)

                # 1. Elipse exterior principal (límite 0% opacidad)
                rect_outer = QRectF(-rx_px, -ry_px, rx_px * 2.0, ry_px * 2.0)
                painter.setPen(QPen(QColor(0, 0, 0, 160), 3.0))
                painter.drawEllipse(rect_outer)
                painter.setPen(pen_dashed)
                painter.drawEllipse(rect_outer)

                # 2. Elipse interior (límite 100% opacidad antes del desvanecimiento)
                inner_factor = max(0.0, 1.0 - feather)
                if inner_factor > 0.02:
                    rx_in = rx_px * inner_factor
                    ry_in = ry_px * inner_factor
                    rect_inner = QRectF(-rx_in, -ry_in, rx_in * 2.0, ry_in * 2.0)
                    painter.setPen(pen_dotted)
                    painter.drawEllipse(rect_inner)

                # 3. Tiradores cardinales (4 puntos)
                painter.setBrush(brush_white)
                painter.setPen(pen_cyan)
                painter.drawEllipse(QPointF(rx_px, 0.0), 5.0, 5.0)
                painter.drawEllipse(QPointF(-rx_px, 0.0), 5.0, 5.0)
                painter.drawEllipse(QPointF(0.0, ry_px), 5.0, 5.0)
                painter.drawEllipse(QPointF(0.0, -ry_px), 5.0, 5.0)

                # 4. Vástago y Tirador de Rotación
                stem_end = QPointF(rx_px + 24.0, 0.0)
                painter.setPen(pen_cyan)
                painter.drawLine(QPointF(rx_px, 0.0), stem_end)
                painter.setBrush(brush_cyan)
                painter.setPen(pen_white)
                painter.drawEllipse(stem_end, 5.5, 5.5)

                # 5. Centro (cruz y círculo)
                painter.setPen(pen_white)
                painter.drawLine(QPointF(-6.0, 0.0), QPointF(6.0, 0.0))
                painter.drawLine(QPointF(0.0, -6.0), QPointF(0.0, 6.0))
                painter.setBrush(brush_cyan)
                painter.drawEllipse(QPointF(0.0, 0.0), 4.0, 4.0)

                painter.restore()

        painter.restore()

    def get_scribbles_matrix(self) -> Optional[np.ndarray]:
        """
        Extrae la matriz bidimensional de etiquetas de usuario.
        Retorna:
            np.ndarray uint8: 0 (sin marcar), 1 (suelo seguro), 2 (cielo seguro).
        """
        if not self.scribble_pixmap or self.scribble_pixmap.isNull(): 
            return None
        
        qimg = self.scribble_pixmap.toImage().convertToFormat(QImage.Format_RGBA8888)
        arr = np.array(qimg.constBits(), dtype=np.uint8, copy=True).reshape((qimg.height(), qimg.width(), 4))
        scribbles = np.zeros((qimg.height(), qimg.width()), dtype=np.uint8)
        
        has_stroke = arr[..., 3] > 20
        scribbles[(arr[..., 0] > arr[..., 1]) & has_stroke] = 1
        scribbles[(arr[..., 1] > arr[..., 0]) & has_stroke] = 2
        return scribbles

    def set_refined_mask(
        self,
        mask_float: Optional[Union[np.ndarray, TiledMask256]],
        mode: str = "bicolor",
        dirty_rect: Optional[Tuple[int, int, int, int]] = None,
        secondary_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Genera el overlay semitransparente coloreado para la máscara calculada.
        Soporta TiledMask256 CoW extrayendo únicamente el dirty_rect o la resolución de pantalla.
        """
        self._mask_overlay_mode = mode
        if mask_float is None:
            self.last_mask_array = None
            self.refined_overlay = None
            self._mask_overlay_buf = None
            self._mask_overlay_qimage = None
            self.update()
            return

        self.last_mask_array = mask_float

        if isinstance(mask_float, TiledMask256):
            mh, mw = mask_float.shape
            mx1, my1, mx2, my2 = 0, 0, mw, mh
            if self.is_zoomed and self.external_crop_rect is not None and self.external_full_shape is not None:
                x1, y1, x2, y2 = self.external_crop_rect
                fh, fw = self.external_full_shape
                if fh > 0 and fw > 0:
                    sx_z = float(mw) / float(fw)
                    sy_z = float(mh) / float(fh)
                    cx1 = max(0, min(mw, int(round(x1 * sx_z))))
                    cy1 = max(0, min(mh, int(round(y1 * sy_z))))
                    cx2 = max(0, min(mw, int(round(x2 * sx_z))))
                    cy2 = max(0, min(mh, int(round(y2 * sy_z))))
                    if cx2 > cx1 and cy2 > cy1:
                        mx1, my1, mx2, my2 = cx1, cy1, cx2, cy2

            src_w = max(1, mx2 - mx1)
            src_h = max(1, my2 - my1)
            w, h = src_w, src_h
            if self.base_pixmap and not self.base_pixmap.isNull():
                bw = self.base_pixmap.width()
                bh = self.base_pixmap.height()
                if bw > 0 and bh > 0:
                    w, h = bw, bh

            can_use_dirty = (
                dirty_rect is not None and
                self._mask_overlay_buf is not None and
                self._mask_overlay_buf.shape[:2] == (h, w) and
                self._mask_overlay_qimage is not None
            )
            if can_use_dirty:
                dx0, dy0, dx1, dy1 = dirty_rect
                # Convertir dirty_rect (coords de máscara) al subespacio visible (0..w, 0..h)
                sx_d = float(w) / float(src_w)
                sy_d = float(h) / float(src_h)
                rx0 = max(0, min(w, int(math.floor((dx0 - mx1) * sx_d))))
                ry0 = max(0, min(h, int(math.floor((dy0 - my1) * sy_d))))
                rx1 = max(0, min(w, int(math.ceil((dx1 - mx1) * sx_d))))
                ry1 = max(0, min(h, int(math.ceil((dy1 - my1) * sy_d))))
                if rx0 < rx1 and ry0 < ry1:
                    sx0 = max(mx1, min(mx2 - 1, int(math.floor(mx1 + rx0 / sx_d))))
                    sy0 = max(my1, min(my2 - 1, int(math.floor(my1 + ry0 / sy_d))))
                    sx1 = max(sx0 + 1, min(mx2, int(math.ceil(mx1 + rx1 / sx_d))))
                    sy1 = max(sy0 + 1, min(my2, int(math.ceil(my1 + ry1 / sy_d))))
                    sub_m = mask_float.extract_region(sy0, sx0, sy1, sx1, ry1 - ry0, rx1 - rx0)
                    sub_b = self._mask_overlay_buf[ry0:ry1, rx0:rx1]
                    if mode == "ruby":
                        sub_b[..., 0] = 235
                        sub_b[..., 1] = 40
                        sub_b[..., 2] = 40
                        sub_b[..., 3] = (np.clip(sub_m, 0.0, 1.0) * 135).astype(np.uint8)
                    elif mode == "bw":
                        val_sub = (np.clip(sub_m, 0.0, 1.0) * 255.0).astype(np.uint8)
                        sub_b[..., 0] = val_sub
                        sub_b[..., 1] = val_sub
                        sub_b[..., 2] = val_sub
                        sub_b[..., 3] = 255
                    else:
                        sub_b[..., 0] = ((1.0 - np.clip(sub_m, 0.0, 1.0)) * 220).astype(np.uint8)
                        sub_b[..., 1] = (np.clip(sub_m, 0.0, 1.0) * 220).astype(np.uint8)
                        sub_b[..., 2] = 30
                        sub_b[..., 3] = 50
                    self._mask_overlay_qimage = QImage(
                        self._mask_overlay_buf.data, w, h, 4 * w, QImage.Format_RGBA8888
                    )
                self.update()
                return

            mask_f = np.clip(mask_float.extract_region(my1, mx1, my2, mx2, h, w), 0.0, 1.0)
            dirty_rect = None
        else:
            if mask_float.ndim == 3:
                mask_float = mask_float[..., 0]

            mask_f = mask_float.astype(np.float32)
            if mask_f.max() > 1.05:
                mask_f = mask_f / 255.0
            mask_f = np.clip(mask_f, 0.0, 1.0)

            h, w = mask_f.shape

            # Si el visor opera en modo Zoom 100% externo, recortar la ventana correspondiente
            if self.is_zoomed and self.external_crop_rect is not None and self.external_full_shape is not None:
                x1, y1, x2, y2 = self.external_crop_rect
                fh, fw = self.external_full_shape
                if fh > 0 and fw > 0:
                    sx = float(w) / float(fw)
                    sy = float(h) / float(fh)
                    mx1 = max(0, min(w, int(round(x1 * sx))))
                    my1 = max(0, min(h, int(round(y1 * sy))))
                    mx2 = max(0, min(w, int(round(x2 * sx))))
                    my2 = max(0, min(h, int(round(y2 * sy))))
                    if mx2 > mx1 and my2 > my1:
                        mask_f = mask_f[my1:my2, mx1:mx2]
                        h, w = mask_f.shape[:2]
                        dirty_rect = None

            # Si hay una imagen base en el canvas, asegurar coincidencia exacta de resolución
            if self.base_pixmap and not self.base_pixmap.isNull():
                bw = self.base_pixmap.width()
                bh = self.base_pixmap.height()
                if (w != bw or h != bh) and bw > 0 and bh > 0:
                    mask_f = cv2.resize(mask_f, (bw, bh), interpolation=cv2.INTER_LINEAR)
                    h, w = bh, bw
                    dirty_rect = None

        # Actualización ultrarrápida por Dirty Rect in-place sobre el buffer persistente
        can_use_dirty = (
            dirty_rect is not None and
            self._mask_overlay_buf is not None and
            self._mask_overlay_buf.shape[:2] == (h, w) and
            self._mask_overlay_qimage is not None
        )

        if can_use_dirty:
            rx0, ry0, rx1, ry1 = dirty_rect
            rx0 = max(0, min(w, rx0))
            rx1 = max(0, min(w, rx1))
            ry0 = max(0, min(h, ry0))
            ry1 = max(0, min(h, ry1))
            if rx0 < rx1 and ry0 < ry1:
                sub_m = mask_f[ry0:ry1, rx0:rx1]
                sub_b = self._mask_overlay_buf[ry0:ry1, rx0:rx1]
                if mode == "ruby":
                    sub_b[..., 0] = 235
                    sub_b[..., 1] = 40
                    sub_b[..., 2] = 40
                    sub_b[..., 3] = (sub_m * 135).astype(np.uint8)
                elif mode == "bw":
                    val_sub = (np.clip(sub_m, 0.0, 1.0) * 255.0).astype(np.uint8)
                    sub_b[..., 0] = val_sub
                    sub_b[..., 1] = val_sub
                    sub_b[..., 2] = val_sub
                    sub_b[..., 3] = 255
                else:
                    sub_b[..., 0] = ((1.0 - sub_m) * 220).astype(np.uint8)
                    sub_b[..., 1] = (sub_m * 220).astype(np.uint8)
                    sub_b[..., 2] = 30
                    sub_b[..., 3] = 50
                # Renovar cabecera QImage (zero-copy) para invalidar caché de textura en QOpenGLWidget
                self._mask_overlay_qimage = QImage(
                    self._mask_overlay_buf.data, w, h, 4 * w, QImage.Format_RGBA8888
                )
                self.update()
                return

        # Ruta completa: crear o regenerar el buffer persistente y QImage
        if self._mask_overlay_buf is None or self._mask_overlay_buf.shape[:2] != (h, w):
            self._mask_overlay_buf = np.zeros((h, w, 4), dtype=np.uint8)

        if mode == "ruby":
            self._mask_overlay_buf[..., 0] = 235
            self._mask_overlay_buf[..., 1] = 40
            self._mask_overlay_buf[..., 2] = 40
            self._mask_overlay_buf[..., 3] = (mask_f * 135).astype(np.uint8)
        elif mode == "cyan":
            self._mask_overlay_buf[..., 0] = 25
            self._mask_overlay_buf[..., 1] = 205
            self._mask_overlay_buf[..., 2] = 235
            self._mask_overlay_buf[..., 3] = (mask_f * 145).astype(np.uint8)
        elif mode == "bw":
            val_u8 = (np.clip(mask_f, 0.0, 1.0) * 255.0).astype(np.uint8)
            self._mask_overlay_buf[..., 0] = val_u8
            self._mask_overlay_buf[..., 1] = val_u8
            self._mask_overlay_buf[..., 2] = val_u8
            self._mask_overlay_buf[..., 3] = 255
        else:
            self._mask_overlay_buf[..., 0] = ((1.0 - mask_f) * 220).astype(np.uint8)
            self._mask_overlay_buf[..., 1] = (mask_f * 220).astype(np.uint8)
            self._mask_overlay_buf[..., 2] = 30
            self._mask_overlay_buf[..., 3] = 50
            if secondary_mask is not None:
                sec = secondary_mask[..., 0] if secondary_mask.ndim == 3 else secondary_mask
                sec_f = np.clip(sec.astype(np.float32, copy=False), 0.0, 1.0)
                if sec_f.shape != (h, w):
                    sec_f = cv2.resize(sec_f, (w, h), interpolation=cv2.INTER_LINEAR)
                cyan_hit = sec_f > 0.05
                if np.any(cyan_hit):
                    cw = sec_f[cyan_hit]
                    self._mask_overlay_buf[cyan_hit, 0] = (
                        (1.0 - cw) * self._mask_overlay_buf[cyan_hit, 0] + cw * 25.0
                    ).astype(np.uint8)
                    self._mask_overlay_buf[cyan_hit, 1] = (
                        (1.0 - cw) * self._mask_overlay_buf[cyan_hit, 1] + cw * 205.0
                    ).astype(np.uint8)
                    self._mask_overlay_buf[cyan_hit, 2] = (
                        (1.0 - cw) * self._mask_overlay_buf[cyan_hit, 2] + cw * 235.0
                    ).astype(np.uint8)
                    self._mask_overlay_buf[cyan_hit, 3] = np.maximum(
                        self._mask_overlay_buf[cyan_hit, 3],
                        (cw * 140.0).astype(np.uint8),
                    )

        # Renovar cabecera QImage (zero-copy) para invalidar caché de textura en QOpenGLWidget
        self._mask_overlay_qimage = QImage(
            self._mask_overlay_buf.data, w, h, 4 * w, QImage.Format_RGBA8888
        )

        # Para compatibilidad con otras rutas que consulten refined_overlay
        if not getattr(self, '_brush_drawing', False):
            self.refined_overlay = QPixmap.fromImage(self._mask_overlay_qimage)
        self.update()
