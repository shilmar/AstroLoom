"""Submódulo viewport_render de MaskCanvas."""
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


class CanvasViewportRenderMixin:
    """Mixin de viewport_render para MaskCanvas."""

    def clear_image(self) -> None:
        """Limpia la imagen del lienzo, liberando pixmaps y overlays asociados."""
        self.orig_rgb = None
        self._cached_display_u8 = None
        self._cached_u16 = None
        self._cached_lut_u8 = None
        self._render_buf = None
        self._before_render_buf = None
        self.base_pixmap = None
        self.before_pixmap = None
        self._cached_before_arr = None
        self._cached_before_u16 = None
        self._cached_lut_before_u8 = None
        self._before_pixmap_stale = False
        self._gpu_base_active = False
        self._base_pixmap_stale = False
        if self._viewport_backend == "gpu" and self._viewport is not None and hasattr(self._viewport, "set_after_image"):
            self._viewport.set_after_image(None)
            self._viewport.set_before_image(None)
        self.clipping_overlay = None
        self.clear_all_masking()
        self.scribble_pixmap = None
        self.highlight_streak = None
        self.highlight_streaks_multi = []
        self.radiant_point = None
        self.radiant_rays = []
        self.update()

    def load_image(self, rgb_float: np.ndarray, display_stretched: Optional[np.ndarray] = None) -> None:
        """
        Carga y transfiere un array float32 RGB [0.0, 1.0] a la superficie de renderizado.
        Optimizado mediante submuestreo rápido para evitar latencias en tomas de alta resolución.
        """
        self.orig_rgb = np.ascontiguousarray(rgb_float, dtype=np.float32)
        h, w = self.orig_rgb.shape[:2]

        if display_stretched is None:
            # Submuestreo rápido (stride 4) para cálculo instantáneo del percentil sin bloquear GUI
            fast_sample = self.orig_rgb[::4, ::4]
            p_hi = float(np.percentile(fast_sample, 99.5)) if np.max(fast_sample) > 0 else 1.0
            norm = np.clip(self.orig_rgb / max(p_hi, 1e-4), 0.0, 1.0)
            display = cv2.convertScaleAbs(np.power(norm, 0.4), alpha=255.0)
            self._cached_display_u8 = np.ascontiguousarray(display, dtype=np.uint8)
            render_input = self._cached_display_u8
        else:
            if display_stretched.dtype == np.uint8:
                display = display_stretched
                self._cached_display_u8 = np.ascontiguousarray(display, dtype=np.uint8)
                render_input = self._cached_display_u8
            else:
                display = cv2.convertScaleAbs(np.clip(display_stretched, 0.0, 1.0), alpha=255.0)
                self._cached_display_u8 = np.ascontiguousarray(display, dtype=np.uint8)
                render_input = self._cached_display_u8

        total_bytes = w * h * 4
        if self._render_buf is None or len(self._render_buf) != total_bytes:
            self._render_buf = bytearray(total_bytes)

        buf = astroloom_rs.render_canvas_frame_rs(
            render_input,
            show_shadows=self.show_clipping_shadows,
            show_highlights=self.show_clipping_highlights,
            out=self._render_buf,
        )
        qimg = QImage(buf, w, h, 4 * w, QImage.Format_RGB32)
        self.base_pixmap = QPixmap.fromImage(qimg)
        self.clipping_overlay = None

        # Ajustar dimensiones de capas auxiliares si la resolución ha cambiado
        if self.enable_masking:
            self._ensure_scribble_pixmap()

        # Si hay una máscara previa activa, regenerar el overlay únicamente si la resolución ha cambiado
        if self.last_mask_array is not None and self.show_mask_overlay:
            if self.refined_overlay is None or self.refined_overlay.size() != self.base_pixmap.size():
                self.set_refined_mask(self.last_mask_array, mode=getattr(self, '_mask_overlay_mode', 'bicolor'))
        elif self.last_mask_array is None:
            self.clear_mask()
        elif self.refined_overlay and self.refined_overlay.size() != self.base_pixmap.size():
            self.clear_mask()

        # Resetear centro de zoom si la nueva resolución es diferente
        if self.zoom_center_img:
            if self.zoom_center_img.x() >= w or self.zoom_center_img.y() >= h:
                self.zoom_center_img = QPoint(w // 2, h // 2)

        self._cached_u16 = None
        self._cached_lut_u8 = None
        self._base_pixmap_stale = False
        if self._viewport_backend == "gpu" and self._viewport is not None and hasattr(self._viewport, "set_after_image"):
            self._viewport.set_after_image(render_input)
            self._gpu_base_active = True
        else:
            self._gpu_base_active = False

        self.update()

    def _materialize_pixmap_u8(
        self,
        arr_u8: np.ndarray,
        buf_attr: str,
        show_shadows: bool = False,
        show_highlights: bool = False,
    ) -> QPixmap:
        h, w = arr_u8.shape[:2]
        total_bytes = w * h * 4
        out_buf = getattr(self, buf_attr, None)
        if out_buf is None or len(out_buf) != total_bytes:
            out_buf = bytearray(total_bytes)
            setattr(self, buf_attr, out_buf)
        rendered = astroloom_rs.render_canvas_frame_rs(
            np.ascontiguousarray(arr_u8, dtype=np.uint8),
            show_shadows=show_shadows,
            show_highlights=show_highlights,
            out=out_buf,
        )
        return QPixmap.fromImage(QImage(rendered, w, h, 4 * w, QImage.Format_RGB32))

    def _ensure_base_pixmap(self) -> None:
        """Materializa self.base_pixmap bajo demanda (p. ej. para lupa o snapshot) si se omitió en GPU."""
        if not getattr(self, "_base_pixmap_stale", False):
            return
        if self._cached_u16 is not None and self._cached_lut_u8 is not None:
            from core.display_transfer import apply_display_lut16
            h, w = self._cached_u16.shape[:2]
            if self._cached_display_u8 is None or self._cached_display_u8.shape[:2] != (h, w):
                self._cached_display_u8 = np.empty((h, w, 3), dtype=np.uint8)
            apply_display_lut16(self._cached_u16, self._cached_lut_u8, self._cached_display_u8)

        if self._cached_display_u8 is None or self._cached_display_u8.size == 0:
            return
        self.base_pixmap = self._materialize_pixmap_u8(
            self._cached_display_u8,
            "_render_buf",
            show_shadows=self.show_clipping_shadows,
            show_highlights=self.show_clipping_highlights,
        )
        self._base_pixmap_stale = False

    def _ensure_before_pixmap(self) -> None:
        """Materializa self.before_pixmap bajo demanda cuando la ruta OpenGL no está activa (p. ej. Zoom 1:1)."""
        if not getattr(self, "_before_pixmap_stale", False):
            return
        if self._cached_before_u16 is not None and self._cached_lut_before_u8 is not None:
            from core.display_transfer import apply_display_lut16
            bh, bw = self._cached_before_u16.shape[:2]
            before_u8 = np.empty((bh, bw, 3), dtype=np.uint8)
            apply_display_lut16(self._cached_before_u16, self._cached_lut_before_u8, before_u8)
            self._cached_before_arr = before_u8

        if self._cached_before_arr is None or self._cached_before_arr.size == 0:
            return
        arr = self._cached_before_arr
        if arr.dtype != np.uint8:
            arr = cv2.convertScaleAbs(np.clip(arr, 0.0, 1.0), alpha=255.0)
        self.before_pixmap = self._materialize_pixmap_u8(arr, "_before_render_buf")
        self._before_pixmap_stale = False

    def update_display_u16_lut(
        self,
        img_u16: np.ndarray,
        lut_after: np.ndarray,
        before_u16: Optional[np.ndarray] = None,
        lut_before: Optional[np.ndarray] = None,
    ) -> None:
        """
        Ruta GPU 16-bit directa: sube la imagen uint16 a VRAM una sola vez y
        actualiza únicamente el LUT 1D (64 KB) en cada movimiento de slider.
        En modo CPU realiza el fallback automático con apply_display_lut16.
        """
        if self._viewport_backend == "gpu" and self._viewport is not None and hasattr(self._viewport, "set_after_image"):
            h, w = img_u16.shape[:2]
            self._cached_u16 = img_u16
            self._cached_lut_u8 = lut_after
            if self.base_pixmap is None or self.base_pixmap.isNull() or self.base_pixmap.size() != QPixmap(w, h).size():
                # Mantener dimensiones válidas sin reconstruir píxeles en CPU
                self.base_pixmap = QPixmap(w, h)
            self._base_pixmap_stale = True
            self._viewport.set_after_image(img_u16, lut_u8=lut_after)
            if self.split_view_enabled and before_u16 is not None:
                bh, bw = before_u16.shape[:2]
                self._cached_before_u16 = before_u16
                self._cached_lut_before_u8 = lut_before
                self._cached_before_arr = None
                if self.before_pixmap is None or self.before_pixmap.isNull() or (self.before_pixmap.width(), self.before_pixmap.height()) != (bw, bh):
                    self.before_pixmap = QPixmap(bw, bh)
                self._before_pixmap_stale = True
                self._viewport.set_before_image(before_u16, lut_u8=lut_before)
            self._gpu_base_active = True
            self.clipping_overlay = None
            self.update()
            return

        from core.display_transfer import apply_display_lut16
        h, w = img_u16.shape[:2]
        if self._cached_display_u8 is None or self._cached_display_u8.shape[:2] != (h, w):
            self._cached_display_u8 = np.empty((h, w, 3), dtype=np.uint8)
        apply_display_lut16(img_u16, lut_after, self._cached_display_u8)
        before_u8 = None
        if self.split_view_enabled and before_u16 is not None and lut_before is not None:
            before_u8 = np.empty((before_u16.shape[0], before_u16.shape[1], 3), dtype=np.uint8)
            apply_display_lut16(before_u16, lut_before, before_u8)
        self.update_display_u8(self._cached_display_u8, before_u8=before_u8)

    def update_display_u8(self, display_u8: np.ndarray, before_u8: Optional[np.ndarray] = None) -> None:
        """
        Ruta ultrarrápida de pintado en pantalla (Display Transfer / STF) para arrastre continuo a >500 FPS.
        En GPU sube la textura directamente sin reconstruir QImage/QPixmap en CPU.
        """
        h, w = display_u8.shape[:2]
        self._cached_display_u8 = np.ascontiguousarray(display_u8, dtype=np.uint8)
        self._cached_u16 = None
        self._cached_lut_u8 = None

        if self._viewport_backend == "gpu" and self._viewport is not None and hasattr(self._viewport, "set_after_image"):
            if self.base_pixmap is None or self.base_pixmap.isNull() or (self.base_pixmap.width(), self.base_pixmap.height()) != (w, h):
                self.base_pixmap = QPixmap(w, h)
            self._base_pixmap_stale = True
            self._viewport.set_after_image(self._cached_display_u8)
            if before_u8 is not None and self.split_view_enabled:
                b_u8 = np.ascontiguousarray(before_u8, dtype=np.uint8)
                bh, bw = b_u8.shape[:2]
                self._cached_before_arr = b_u8
                self._cached_before_u16 = None
                self._cached_lut_before_u8 = None
                if self.before_pixmap is None or self.before_pixmap.isNull() or (self.before_pixmap.width(), self.before_pixmap.height()) != (bw, bh):
                    self.before_pixmap = QPixmap(bw, bh)
                self._before_pixmap_stale = True
                self._viewport.set_before_image(b_u8)
            self._gpu_base_active = True
            self.clipping_overlay = None
            self.update()
            return

        total_bytes = w * h * 4
        if self._render_buf is None or len(self._render_buf) != total_bytes:
            self._render_buf = bytearray(total_bytes)

        buf = astroloom_rs.render_canvas_frame_rs(
            self._cached_display_u8,
            show_shadows=self.show_clipping_shadows,
            show_highlights=self.show_clipping_highlights,
            out=self._render_buf,
        )
        qimg = QImage(buf, w, h, 4 * w, QImage.Format_RGB32)
        self.base_pixmap = QPixmap.fromImage(qimg)
        self._base_pixmap_stale = False
        self._gpu_base_active = False
        self.clipping_overlay = None

        if before_u8 is not None and self.split_view_enabled:
            b_u8 = np.ascontiguousarray(before_u8, dtype=np.uint8)
            bh, bw = b_u8.shape[:2]
            b_total = bw * bh * 4
            if self._before_render_buf is None or len(self._before_render_buf) != b_total:
                self._before_render_buf = bytearray(b_total)
            buf_b = astroloom_rs.render_canvas_frame_rs(b_u8, show_clipping=False, out=self._before_render_buf)
            qimg_b = QImage(buf_b, bw, bh, 4 * bw, QImage.Format_RGB32)
            self.before_pixmap = QPixmap.fromImage(qimg_b)

        self.update()

    def _update_clipping_overlay(self) -> None:
        """
        Actualiza el renderizado con indicadores de recorte de sombras y luces.
        En GPU los indicadores se evalúan directamente en el shader sin recalcular en CPU.
        """
        if self._gpu_base_active and self._viewport_backend == "gpu":
            self.clipping_overlay = None
            self.update()
            return

        if self._cached_display_u8 is None or self._cached_display_u8.size == 0:
            self.clipping_overlay = None
            self.update()
            return

        h, w = self._cached_display_u8.shape[:2]
        total_bytes = w * h * 4
        if self._render_buf is None or len(self._render_buf) != total_bytes:
            self._render_buf = bytearray(total_bytes)
        buf = astroloom_rs.render_canvas_frame_rs(
            self._cached_display_u8,
            show_shadows=self.show_clipping_shadows,
            show_highlights=self.show_clipping_highlights,
            out=self._render_buf,
        )
        qimg = QImage(buf, w, h, 4 * w, QImage.Format_RGB32)
        self.base_pixmap = QPixmap.fromImage(qimg)
        self._base_pixmap_stale = False
        self.clipping_overlay = None
        self.update()

    def set_clipping_state(self, show_shadows: bool, show_highlights: bool) -> None:
        """Activa o desactiva la visualización de los recortes de sombras y luces."""
        if self.show_clipping_shadows != show_shadows or self.show_clipping_highlights != show_highlights:
            self.show_clipping_shadows = show_shadows
            self.show_clipping_highlights = show_highlights
            self._update_clipping_overlay()

    def set_split_view_enabled(self, enabled: bool) -> None:
        """Activa o desactiva la visualización dividida con cortina interactiva."""
        if self.split_view_enabled != enabled:
            self.split_view_enabled = enabled
            if enabled and (self.before_pixmap is None or self.before_pixmap.isNull()) and self.base_pixmap:
                self.before_pixmap = self.base_pixmap.copy()
            self.split_toggled.emit(enabled)
            self.update()

    def set_before_pixmap(self, pixmap: Optional[QPixmap]) -> None:
        """Establece la imagen de referencia previa ('Antes') para el comparador."""
        self.before_pixmap = pixmap
        self._cached_before_arr = None
        self._cached_before_u16 = None
        self._cached_lut_before_u8 = None
        self._before_pixmap_stale = False
        if self._viewport_backend == "gpu" and self._viewport is not None and hasattr(self._viewport, "set_before_image"):
            if pixmap is None or pixmap.isNull():
                self._viewport.set_before_image(None)
            else:
                qimg = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
                w_p, h_p, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
                arr = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h_p * bpl).reshape((h_p, bpl))
                rgb = np.ascontiguousarray(arr[:, : w_p * 3].reshape((h_p, w_p, 3)))
                self._viewport.set_before_image(rgb)
        if self.split_view_enabled:
            self.update()

    def set_before_image(self, img: Optional[np.ndarray]) -> None:
        """
        Establece la imagen previa ('Antes') para el comparador Split-View
        a partir de un array NumPy (float32 o uint8) renderizado de forma nativa a 60+ FPS.
        """
        if self._viewport_backend == "gpu" and self._viewport is not None and hasattr(self._viewport, "set_before_image"):
            self._viewport.set_before_image(img)
            self._cached_before_u16 = None
            self._cached_lut_before_u8 = None
            if img is None:
                self.before_pixmap = None
                self._cached_before_arr = None
                self._before_pixmap_stale = False
            else:
                bh, bw = img.shape[:2]
                self._cached_before_arr = np.ascontiguousarray(img)
                if self.before_pixmap is None or self.before_pixmap.isNull() or (self.before_pixmap.width(), self.before_pixmap.height()) != (bw, bh):
                    self.before_pixmap = QPixmap(bw, bh)
                self._before_pixmap_stale = True
            if self.split_view_enabled:
                self.update()
            return

        self._cached_before_u16 = None
        self._cached_lut_before_u8 = None
        self._cached_before_arr = np.ascontiguousarray(img) if img is not None else None
        self._before_pixmap_stale = False
        if img is None:
            self.before_pixmap = None
        else:
            arr_u8 = img if img.dtype == np.uint8 else cv2.convertScaleAbs(np.clip(img, 0.0, 1.0), alpha=255.0)
            self.before_pixmap = self._materialize_pixmap_u8(
                np.ascontiguousarray(arr_u8, dtype=np.uint8), "_before_render_buf"
            )

        if self.split_view_enabled:
            self.update()

    def set_split_position(self, pos: float) -> None:
        """Ajusta la posición normalizada (0.01 a 0.99) de la cortina divisoria."""
        clamped = max(0.01, min(0.99, float(pos)))
        if abs(self.split_position - clamped) > 1e-4:
            self.split_position = clamped
            self.split_position_changed.emit(self.split_position)
            self.update()

    def set_split_orientation(self, orientation: str) -> None:
        """Establece la orientación de la cortina ('vertical' u 'horizontal')."""
        ori = orientation.lower().strip()
        if ori not in ("vertical", "horizontal"):
            ori = "vertical"
        if self.split_orientation != ori:
            self.split_orientation = ori
            self.split_orientation_changed.emit(ori)
            self.update()

    def toggle_split_orientation(self) -> str:
        """Alterna entre cortina vertical y horizontal."""
        new_ori = "horizontal" if self.split_orientation == "vertical" else "vertical"
        self.set_split_orientation(new_ori)
        return new_ori

    def _norm_img_to_widget(self, nx: float, ny: float) -> Optional[QPointF]:
        """Convierte una coordenada normalizada [0.0, 1.0] de la imagen a coordenadas del widget."""
        target_rect, source_rect, scale = self.get_render_geometry()
        if not self.base_pixmap or self.base_pixmap.isNull() or scale <= 0:
            return None

        # Sincronización exacta en modo Zoom 1:1 con recorte externo (desacopla el viewport del sensor completo)
        if self.is_zoomed and self.external_zoom_handler and self.external_crop_rect is not None and self.external_full_shape is not None:
            x1, y1, _, _ = self.external_crop_rect
            fh, fw = self.external_full_shape
            sensor_x = nx * float(fw)
            sensor_y = ny * float(fh)
            crop_px_x = sensor_x - float(x1)
            crop_px_y = sensor_y - float(y1)
            sx = target_rect.x() + (crop_px_x - source_rect.x()) * scale
            sy = target_rect.y() + (crop_px_y - source_rect.y()) * scale
            return QPointF(sx, sy)

        iw = float(self.base_pixmap.width())
        ih = float(self.base_pixmap.height())
        px_x = nx * iw
        px_y = ny * ih
        sx = target_rect.x() + (px_x - source_rect.x()) * scale
        sy = target_rect.y() + (px_y - source_rect.y()) * scale
        return QPointF(sx, sy)

    def center_on_image_point(self, pt: Tuple[float, float], zoom_in: bool = True) -> None:
        """Centra la vista en coordenadas de la imagen, con opción de activar zoom 1:1."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return
        ref_pm = self.base_pixmap
        if (
            self.is_zoomed
            and self.external_zoom_handler
            and getattr(self, '_zoom_background_pixmap', None) is not None
            and not self._zoom_background_pixmap.isNull()
        ):
            ref_pm = self._zoom_background_pixmap
        w_i = ref_pm.width()
        h_i = ref_pm.height()
        ix = int(round(max(0.0, min(float(w_i - 1), float(pt[0])))))
        iy = int(round(max(0.0, min(float(h_i - 1), float(pt[1])))))

        if zoom_in:
            self._zoom_factor = None
            self.is_panning = False
            if not self.is_zoomed:
                self._ensure_base_pixmap()
                self._zoom_background_pixmap = self.base_pixmap.copy()
                self.is_zoomed = True
            self.zoom_center_img = QPoint(ix, iy)
            self._pan_visual_offset = QPoint(0, 0)
            rel_x = ix / max(1.0, float(w_i))
            rel_y = iy / max(1.0, float(h_i))
            self.zoom_toggled.emit(True, rel_x, rel_y)
        else:
            if self.is_zoomed:
                self.zoom_center_img = QPoint(ix, iy)
        self.update()

    def set_zoom_100(self, active: bool = True, center: Optional[QPoint] = None) -> None:
        """Activa o desactiva la visualización con aumento 1:1 (píxel nativo)."""
        if self.is_zoomed == active and self._zoom_factor is None:
            return
        if active:
            if not self.base_pixmap or self.base_pixmap.isNull():
                return
            w_i = self.base_pixmap.width()
            h_i = self.base_pixmap.height()
            pt = (float(center.x()), float(center.y())) if center else (w_i / 2.0, h_i / 2.0)
            self.center_on_image_point(pt, zoom_in=True)
        else:
            self.is_zoomed = False
            self._zoom_factor = None
            self.zoom_center_img = None
            self._zoom_background_pixmap = None
            self._pan_visual_offset = QPoint(0, 0)
            self.is_panning = False
            self.setCursor(Qt.ArrowCursor)
            self.zoom_toggled.emit(False, 0.5, 0.5)
            if not self.external_zoom_handler:
                self.update()

    def fit_view(self) -> None:
        """Ajusta la vista para que la imagen completa encaje en el lienzo."""
        self.set_zoom_100(False)

    def _get_split_screen_coord(self) -> Optional[float]:
        """Calcula la coordenada en pantalla de la cortina (x para vertical, y para horizontal)."""
        if not self.split_view_enabled:
            return None
        target_rect, _, _ = self.get_render_geometry()
        if target_rect.isEmpty():
            return None
        if self.split_orientation == "horizontal":
            if target_rect.height() <= 0:
                return None
            return target_rect.y() + target_rect.height() * self.split_position
        else:
            if target_rect.width() <= 0:
                return None
            return target_rect.x() + target_rect.width() * self.split_position

    def get_render_geometry(self) -> Tuple[QRectF, QRectF, float]:
        """Calcula los rectángulos de origen y destino para el escalado proporcional de la imagen."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return QRectF(), QRectF(), 1.0

        w_w, h_w = float(self.width()), float(self.height())
        w_i, h_i = float(self.base_pixmap.width()), float(self.base_pixmap.height())

        fit_scale = min(w_w / w_i, h_w / h_i)

        if not self.is_zoomed and (self._zoom_factor is None or self.external_zoom_handler):
            tw, th = w_i * fit_scale, h_i * fit_scale
            target_rect = QRectF((w_w - tw) / 2.0, (h_w - th) / 2.0, tw, th)
            source_rect = QRectF(0.0, 0.0, w_i, h_i)
            return target_rect, source_rect, fit_scale
        elif self._zoom_factor is not None and not self.external_zoom_handler:
            eff_scale = max(fit_scale, min(16.0, fit_scale * self._zoom_factor))
            view_w_img = min(w_i, w_w / eff_scale)
            view_h_img = min(h_i, h_w / eff_scale)
            cx = float(self.zoom_center_img.x()) if self.zoom_center_img else (w_i / 2.0)
            cy = float(self.zoom_center_img.y()) if self.zoom_center_img else (h_i / 2.0)
            src_x = max(0.0, min(w_i - view_w_img, cx - view_w_img / 2.0))
            src_y = max(0.0, min(h_i - view_h_img, cy - view_h_img / 2.0))
            tw = view_w_img * eff_scale
            th = view_h_img * eff_scale
            source_rect = QRectF(src_x, src_y, view_w_img, view_h_img)
            target_rect = QRectF((w_w - tw) / 2.0, (h_w - th) / 2.0, tw, th)
            return target_rect, source_rect, eff_scale
        elif self.is_zoomed and self.external_zoom_handler:
            # Modo Zoom 1:1 con recorte extendido a escala 1:1 nativa y desplazamiento visual fluido (60 FPS)
            vox = float(self._pan_visual_offset.x()) if hasattr(self, '_pan_visual_offset') and self._pan_visual_offset else 0.0
            voy = float(self._pan_visual_offset.y()) if hasattr(self, '_pan_visual_offset') and self._pan_visual_offset else 0.0
            
            if self.external_crop_rect is not None and getattr(self, 'external_sensor_center', None) is not None:
                x1, y1, x2, y2 = self.external_crop_rect
                cx, cy = self.external_sensor_center
                crop_screen_x = (w_w / 2.0) - (cx - x1)
                crop_screen_y = (h_w / 2.0) - (cy - y1)
                target_rect = QRectF(crop_screen_x + vox, crop_screen_y + voy, w_i, h_i)
            else:
                target_rect = QRectF((w_w - w_i) / 2.0 + vox, (h_w - h_i) / 2.0 + voy, w_i, h_i)

            source_rect = QRectF(0.0, 0.0, w_i, h_i)
            return target_rect, source_rect, 1.0
        else:
            # Modo zoom 1:1 local centrado
            cx = float(self.zoom_center_img.x()) if self.zoom_center_img else (w_i / 2.0)
            cy = float(self.zoom_center_img.y()) if self.zoom_center_img else (h_i / 2.0)

            crop_w = min(w_i, w_w)
            crop_h = min(h_i, h_w)

            src_x = max(0.0, min(w_i - crop_w, cx - crop_w / 2.0))
            src_y = max(0.0, min(h_i - crop_h, cy - crop_h / 2.0))

            source_rect = QRectF(src_x, src_y, crop_w, crop_h)
            target_rect = QRectF((w_w - crop_w) / 2.0, (h_w - crop_h) / 2.0, crop_w, crop_h)
            return target_rect, source_rect, 1.0

    def widget_to_image_coords(self, pt: QPoint) -> Optional[QPoint]:
        """Transforma coordenadas de la ventana (widget) a píxeles de la imagen original."""
        target_rect, source_rect, scale = self.get_render_geometry()
        if not target_rect.contains(pt) or scale <= 0:
            return None

        rel_x = (pt.x() - target_rect.x()) / scale
        rel_y = (pt.y() - target_rect.y()) / scale

        img_x = int(source_rect.x() + rel_x)
        img_y = int(source_rect.y() + rel_y)

        if not self.base_pixmap:
            return None

        img_x = max(0, min(self.base_pixmap.width() - 1, img_x))
        img_y = max(0, min(self.base_pixmap.height() - 1, img_y))
        return QPoint(img_x, img_y)

    def _toggle_right_click_zoom(self, pt: QPoint) -> None:
        """Alterna el zoom 1:1 centrado en la posición de coordenadas del lienzo dada."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return
        ipt = self.widget_to_image_coords(pt)
        w_i = float(self.base_pixmap.width())
        h_i = float(self.base_pixmap.height())

        if not self.is_zoomed:
            self._ensure_base_pixmap()
            self._zoom_background_pixmap = self.base_pixmap.copy()
            self.is_zoomed = True
            self.zoom_center_img = ipt if ipt else QPoint(int(w_i / 2), int(h_i / 2))
            rel_x = self.zoom_center_img.x() / max(1.0, w_i)
            rel_y = self.zoom_center_img.y() / max(1.0, h_i)
            self.zoom_toggled.emit(True, rel_x, rel_y)
        else:
            self.is_zoomed = False
            self._zoom_factor = None
            self.zoom_center_img = None
            self._zoom_background_pixmap = None
            self._pan_visual_offset = QPoint(0, 0)
            self.is_panning = False
            self.setCursor(Qt.ArrowCursor)
            self.zoom_toggled.emit(False, 0.5, 0.5)

        if not self.external_zoom_handler:
            self.update()

    def _apply_wheel_zoom(self, event) -> None:
        """Aplica zoom continuo centrado en el cursor respetando el modo Ajustar."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        w_w, h_w = float(max(1, self.width())), float(max(1, self.height()))
        w_i, h_i = float(max(1, self.base_pixmap.width())), float(max(1, self.base_pixmap.height()))
        fit_scale = min(w_w / w_i, h_w / h_i)

        cur_factor = self._zoom_factor if self._zoom_factor is not None else ((1.0 / max(1e-6, fit_scale)) if self.is_zoomed else 1.0)
        step = 1.18 if delta > 0 else (1.0 / 1.18)
        new_factor = cur_factor * step
        max_factor = max(4.0, 16.0 / max(1e-6, fit_scale))

        if new_factor <= 1.02:
            self._zoom_factor = None
            self.is_zoomed = False
            self.zoom_center_img = None
            self.zoom_toggled.emit(False, 0.5, 0.5)
            self.zoom_factor_changed.emit(0.0)
            self.update()
            return

        new_factor = min(max_factor, new_factor)
        ipt = self.widget_to_image_coords(event.position().toPoint())
        if ipt is not None:
            self.zoom_center_img = ipt
        elif self.zoom_center_img is None:
            self.zoom_center_img = QPoint(int(w_i // 2), int(h_i // 2))
        self._zoom_factor = new_factor
        self.is_zoomed = True
        self.zoom_factor_changed.emit(fit_scale * new_factor)
        self.update()

    def _init_viewport_surface(self, use_gpu_viewport: Optional[bool] = None) -> None:
        """Instancia la superficie de renderizado (GPU QOpenGLWidget o CPU QWidget)."""
        want_gpu = resolve_use_gpu_viewport(use_gpu_viewport)
        self._mount_viewport_surface(want_gpu)

    def _mount_viewport_surface(self, want_gpu: bool) -> None:
        old_vp = self._viewport
        if old_vp is not None:
            self._viewport_layout.removeWidget(old_vp)
            old_vp.deleteLater()
            self._viewport = None

        if want_gpu and GpuViewportSurface is not None:
            gpu_vp = GpuViewportSurface(
                self._paint_surface,
                parent=self,
                geometry_provider=self._get_gpu_render_state,
            )
            gpu_vp.gl_init_failed.connect(self._on_gpu_init_failed)
            self._viewport = gpu_vp
            self._viewport_backend = "gpu"
        else:
            self._viewport = CpuViewportSurface(self._paint_surface, parent=self)
            self._viewport_backend = "cpu"
            self._gpu_base_active = False

        self._viewport_layout.addWidget(self._viewport)
        self._viewport.show()

    def _on_gpu_init_failed(self, reason: str) -> None:
        """Conmuta automáticamente a CpuViewportSurface si initializeGL() falla."""
        if self._viewport_backend == "cpu":
            return
        self._gpu_fallback_reason = reason
        self._mount_viewport_surface(want_gpu=False)
        self.viewport_backend_changed.emit("cpu", reason)
        self.update()

    def set_gpu_viewport_enabled(self, enabled: bool) -> str:
        """Permite activar o desactivar el backend GPU en tiempo de ejecución."""
        if enabled:
            self._gpu_fallback_reason = None
        self._mount_viewport_surface(want_gpu=bool(enabled))
        self.viewport_backend_changed.emit(self._viewport_backend, "manual")
        self.update()
        return self._viewport_backend

    def get_viewport_backend(self) -> str:
        """Devuelve el backend activo ('gpu' o 'cpu')."""
        return self._viewport_backend

    def _is_gl_base_drawn(self) -> bool:
        return (
            self._gpu_base_active
            and self._viewport_backend == "gpu"
            and self._viewport is not None
            and getattr(self._viewport, "_gl_ready", False)
            and hasattr(self._viewport, "has_after_texture")
            and self._viewport.has_after_texture()
            and not (self.is_zoomed and self.external_zoom_handler and getattr(self, '_zoom_background_pixmap', None) and not self._zoom_background_pixmap.isNull())
        )

    def _get_gpu_render_state(self) -> dict:
        if not self._is_gl_base_drawn() or not self.base_pixmap or self.base_pixmap.isNull():
            return {"draw_gl_base": False}
        target_rect, source_rect, _ = self.get_render_geometry()
        return {
            "draw_gl_base": True,
            "target_rect": target_rect,
            "source_rect": source_rect,
            "img_w": self.base_pixmap.width(),
            "img_h": self.base_pixmap.height(),
            "crop_angle": self.crop_angle if self.crop_mode else 0.0,
            "show_shadows": self.show_clipping_shadows,
            "show_highlights": self.show_clipping_highlights,
            "split_enabled": self.split_view_enabled,
            "split_horiz": (self.split_orientation == "horizontal"),
            "split_pos": self.split_position,
        }

    def _paint_surface(self, painter: QPainter) -> None:
        gl_base_drawn = self._is_gl_base_drawn()
        if not gl_base_drawn:
            self._ensure_base_pixmap()
            if self.split_view_enabled:
                self._ensure_before_pixmap()
            painter.fillRect(self.rect(), QColor(BG_CANVAS))
        if not self.base_pixmap or self.base_pixmap.isNull():
            painter.setPen(QColor(130, 130, 130))
            painter.drawText(self.rect(), Qt.AlignCenter, translate_text("Carga una toma o imagen para previsualizar aquí."))
            if self._drag_hover:
                self._draw_drag_feedback(painter)
            return

        target_rect, source_rect, _ = self.get_render_geometry()
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)

        # Superposición de fondo en Zoom 1:1 con recorte externo (mantiene la visión continua del sensor)
        if not gl_base_drawn and self.is_zoomed and self.external_zoom_handler and getattr(self, '_zoom_background_pixmap', None) and not self._zoom_background_pixmap.isNull():
            if self.external_crop_rect is not None and self.external_full_shape is not None:
                h_f, w_f = self.external_full_shape
                x1, y1, x2, y2 = self.external_crop_rect
                bg_x = target_rect.x() - x1
                bg_y = target_rect.y() - y1
                bg_rect = QRectF(bg_x, bg_y, float(w_f), float(h_f))
                painter.drawPixmap(bg_rect, self._zoom_background_pixmap, QRectF(self._zoom_background_pixmap.rect()))

        # MODO RECORTE CON ROTACIÓN ACTIVA (Nivelación de horizonte)
        if self.crop_mode and abs(self.crop_angle) > 1e-3:
            if not gl_base_drawn:
                painter.save()
                center_pt = target_rect.center()
                painter.translate(center_pt)
                painter.rotate(self.crop_angle)
                painter.translate(-center_pt)
                painter.drawPixmap(target_rect, self.base_pixmap, source_rect)
                painter.restore()
        # MODO COMPARADOR DIVIDIDO ("ANTES / DESPUÉS")
        elif self.split_view_enabled and self.before_pixmap and not self.before_pixmap.isNull():
            is_horiz = (self.split_orientation == "horizontal")

            if is_horiz:
                split_y = target_rect.y() + target_rect.height() * self.split_position
                rect_antes = QRectF(target_rect.x(), target_rect.y(), target_rect.width(), max(0.0, split_y - target_rect.y()))
                rect_desp = QRectF(target_rect.x(), split_y, target_rect.width(), max(0.0, target_rect.bottom() - split_y))
            else:
                split_x = target_rect.x() + target_rect.width() * self.split_position
                rect_antes = QRectF(target_rect.x(), target_rect.y(), max(0.0, split_x - target_rect.x()), target_rect.height())
                rect_desp = QRectF(split_x, target_rect.y(), max(0.0, target_rect.right() - split_x), target_rect.height())

            # 1. Zona "Antes" (Arriba si horizontal, Izquierda si vertical)
            if not gl_base_drawn:
                painter.save()
                painter.setClipRect(rect_antes)
                if self.before_pixmap.size() == self.base_pixmap.size():
                    painter.drawPixmap(target_rect, self.before_pixmap, source_rect)
                else:
                    painter.drawPixmap(target_rect, self.before_pixmap, QRectF(self.before_pixmap.rect()))
                painter.restore()

            # 2. Zona "Después" (Abajo si horizontal, Derecha si vertical)
            painter.save()
            painter.setClipRect(rect_desp)
            if not gl_base_drawn:
                painter.drawPixmap(target_rect, self.base_pixmap, source_rect)
            if self.clipping_overlay and not self.clipping_overlay.isNull():
                painter.drawPixmap(target_rect, self.clipping_overlay, source_rect)
            if self.show_mask_overlay and self.last_mask_array is not None:
                if (
                    self._mask_overlay_qimage is not None and 
                    self._mask_overlay_buf is not None and 
                    self._mask_overlay_buf.shape[:2] == (self.base_pixmap.height(), self.base_pixmap.width())
                ):
                    painter.drawImage(target_rect, self._mask_overlay_qimage, source_rect)
                elif self.refined_overlay and not self.refined_overlay.isNull() and self.refined_overlay.size() == self.base_pixmap.size():
                    painter.drawPixmap(target_rect, self.refined_overlay, source_rect)
            self._draw_scribbles(painter, target_rect, source_rect)
            painter.restore()

            # 3. Línea Divisoria (Horizontal o Vertical)
            painter.setPen(QPen(QColor(0, 0, 0, 180), 4))
            if is_horiz:
                painter.drawLine(QPointF(target_rect.left(), split_y), QPointF(target_rect.right(), split_y))
            else:
                painter.drawLine(QPointF(split_x, target_rect.top()), QPointF(split_x, target_rect.bottom()))

            painter.setPen(QPen(QColor(245, 248, 255, 235), 2))
            if is_horiz:
                painter.drawLine(QPointF(target_rect.left(), split_y), QPointF(target_rect.right(), split_y))
            else:
                painter.drawLine(QPointF(split_x, target_rect.top()), QPointF(split_x, target_rect.bottom()))

            # 4. Tirador Central Circular
            handle_r = 15.0
            if is_horiz:
                handle_cx = target_rect.center().x()
                handle_cy = split_y
            else:
                handle_cx = split_x
                handle_cy = target_rect.center().y()

            handle_rect = QRectF(handle_cx - handle_r, handle_cy - handle_r, handle_r * 2, handle_r * 2)

            painter.setBrush(QBrush(QColor(0, 0, 0, 160)))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(handle_rect.adjusted(1, 2, 1, 2))

            painter.setBrush(QBrush(QColor(BG_PANEL)))
            painter.setPen(QPen(QColor(ACCENT_COBALT), 2))
            painter.drawEllipse(handle_rect)

            painter.setBrush(QBrush(QColor(ACCENT_COBALT)))
            painter.setPen(Qt.NoPen)

            if is_horiz:
                # Flechas arriba y abajo [ ▴=▾ ]
                tri_top = QPainterPath()
                tri_top.moveTo(handle_cx, handle_cy - 5.5)
                tri_top.lineTo(handle_cx - 4.5, handle_cy - 2.0)
                tri_top.lineTo(handle_cx + 4.5, handle_cy - 2.0)
                tri_top.closeSubpath()
                painter.drawPath(tri_top)

                tri_bot = QPainterPath()
                tri_bot.moveTo(handle_cx, handle_cy + 5.5)
                tri_bot.lineTo(handle_cx - 4.5, handle_cy + 2.0)
                tri_bot.lineTo(handle_cx + 4.5, handle_cy + 2.0)
                tri_bot.closeSubpath()
                painter.drawPath(tri_bot)
            else:
                # Flechas izquierda y derecha [ ◂||▸ ]
                tri_l = QPainterPath()
                tri_l.moveTo(split_x - 5.5, handle_cy)
                tri_l.lineTo(split_x - 2.0, handle_cy - 4.5)
                tri_l.lineTo(split_x - 2.0, handle_cy + 4.5)
                tri_l.closeSubpath()
                painter.drawPath(tri_l)

                tri_r = QPainterPath()
                tri_r.moveTo(split_x + 5.5, handle_cy)
                tri_r.lineTo(split_x + 2.0, handle_cy - 4.5)
                tri_r.lineTo(split_x + 2.0, handle_cy + 4.5)
                tri_r.closeSubpath()
                painter.drawPath(tri_r)

            # 5. Píldoras Flotantes Identificativas [ ANTES ] / [ DESPUÉS ]
            font_badge = painter.font()
            font_badge.setPointSize(9)
            font_badge.setBold(True)
            painter.setFont(font_badge)

            badge_antes_w, badge_desp_w, badge_h = 64.0, 76.0, 22.0

            if is_horiz:
                badge_x = target_rect.left() + 12.0
                b_antes_y = max(target_rect.top() + 8.0, split_y - badge_h - 10.0)
                b_antes_y = min(b_antes_y, split_y - badge_h - 6.0)
                b_antes_y = max(target_rect.top() + 8.0, b_antes_y)
                rect_b_antes = QRectF(badge_x, b_antes_y, badge_antes_w, badge_h)

                b_desp_y = min(target_rect.bottom() - badge_h - 8.0, split_y + 10.0)
                b_desp_y = max(split_y + 6.0, b_desp_y)
                b_desp_y = min(target_rect.bottom() - badge_h - 8.0, b_desp_y)
                rect_b_desp = QRectF(badge_x, b_desp_y, badge_desp_w, badge_h)
            else:
                badge_y = target_rect.top() + 12.0
                badge_antes_x = max(target_rect.left() + 10.0, split_x - badge_antes_w - 12.0)
                badge_antes_x = min(badge_antes_x, split_x - badge_antes_w - 6.0)
                badge_antes_x = max(target_rect.left() + 8.0, badge_antes_x)
                rect_b_antes = QRectF(badge_antes_x, badge_y, badge_antes_w, badge_h)

                badge_desp_x = min(target_rect.right() - badge_desp_w - 8.0, split_x + 12.0)
                badge_desp_x = max(split_x + 6.0, badge_desp_x)
                badge_desp_x = min(target_rect.right() - badge_desp_w - 8.0, badge_desp_x)
                rect_b_desp = QRectF(badge_desp_x, badge_y, badge_desp_w, badge_h)

            painter.setBrush(QBrush(QColor(16, 18, 24, 215)))
            painter.setPen(QPen(QColor(90, 100, 120), 1))
            painter.drawRoundedRect(rect_b_antes, 4.0, 4.0)
            painter.setPen(QColor(TEXT_PRIMARY))
            painter.drawText(rect_b_antes, Qt.AlignCenter, translate_text("ANTES"))

            painter.setBrush(QBrush(QColor(16, 24, 36, 215)))
            painter.setPen(QPen(QColor(0, 112, 255, 180), 1))
            painter.drawRoundedRect(rect_b_desp, 4.0, 4.0)
            painter.setPen(QColor(OVERLAY_GUIDE))
            painter.drawText(rect_b_desp, Qt.AlignCenter, translate_text("DESPUÉS"))

        else:
            # MODO COMPLETO ESTÁNDAR
            if not gl_base_drawn:
                painter.drawPixmap(target_rect, self.base_pixmap, source_rect)

            # Overlay de recorte de sombras y luces
            if self.clipping_overlay and not self.clipping_overlay.isNull():
                painter.drawPixmap(target_rect, self.clipping_overlay, source_rect)

            # Overlay de máscara refinada
            if self.show_mask_overlay and self.last_mask_array is not None:
                if (
                    self._mask_overlay_qimage is not None and 
                    self._mask_overlay_buf is not None and 
                    self._mask_overlay_buf.shape[:2] == (self.base_pixmap.height(), self.base_pixmap.width())
                ):
                    painter.drawImage(target_rect, self._mask_overlay_qimage, source_rect)
                elif self.refined_overlay and not self.refined_overlay.isNull() and self.refined_overlay.size() == self.base_pixmap.size():
                    painter.drawPixmap(target_rect, self.refined_overlay, source_rect)
                
            self._draw_scribbles(painter, target_rect, source_rect)

        # Realimentación visual al arrastrar archivos sobre el visor
        if self._drag_hover:
            self._draw_drag_feedback(painter)

        # Retícula de Resalte de Trazas de Meteoros / Satélites
        if self.highlight_streak or self.highlight_streaks_multi:
            self._draw_streak_highlight(painter)

        # Marcador del Radiante y Caminos de Convergencia
        if self.radiant_point is not None or self.radiant_rays:
            self._draw_radiant_overlay(painter)

        # Lupa de Inspección Flotante (Floating Magnifier)
        if self.magnifier_active:
            self._draw_magnifier(painter)

        # Insignia interactiva de la Pipeta de Balance de Blancos
        if self.eyedropper_active:
            self._draw_eyedropper_badge(painter)

        # Superposición de Recorte Interactivo (Crop Overlay)
        if self.crop_mode:
            self._draw_crop_overlay(painter)

        # Anillos y cursor interactivo del Pincel de Ajuste Local
        if self.layer_brush_active and self._brush_hover_pos is not None:
            self._draw_layer_brush_cursor(painter)

        # Superposición de Puntos de Muestreo de Fondo (DBE / RBF)
        if self.bg_sample_mode or self.bg_samples:
            self._draw_bg_samples_overlay(painter)

        # Superposición de Manchas de Polvo y Curación (Sensor Dust Spots)
        if self.dust_spot_mode or self.dust_spots:
            self._draw_dust_spots_overlay(painter)

        # Superposición de Gizmo de Gradiente Lineal y Radial Interactivo
        if self.gradient_gizmo_active and self.active_gradient_layer is not None:
            self._draw_gradient_gizmo(painter)

    def set_external_crop(
        self, 
        crop_rect: Optional[Tuple[int, int, int, int]], 
        full_shape: Optional[Tuple[int, int]],
        sensor_center: Optional[Tuple[float, float]] = None
    ) -> None:
        """Establece la geometría de recorte externa (Zoom 100%) para sincronizar overlays y centrado exacto."""
        if (
            self.external_crop_rect == crop_rect and
            self.external_full_shape == full_shape and
            self.external_sensor_center == sensor_center
        ):
            return
        self.external_crop_rect = crop_rect
        self.external_full_shape = full_shape
        self.external_sensor_center = sensor_center
        self._pan_visual_offset = QPoint(0, 0)
        if self.last_mask_array is not None and self.show_mask_overlay:
            self.set_refined_mask(self.last_mask_array, mode=getattr(self, '_mask_overlay_mode', 'bicolor'))

    def _widget_to_norm_img(self, pt: QPointF) -> Optional[QPointF]:
        """Convierte una coordenada del widget en coordenada normalizada [0.0, 1.0] de la imagen."""
        target_rect, source_rect, scale = self.get_render_geometry()
        if not self.base_pixmap or self.base_pixmap.isNull() or scale <= 0:
            return None

        rel_x = (pt.x() - target_rect.x()) / scale
        rel_y = (pt.y() - target_rect.y()) / scale
        px_x = source_rect.x() + rel_x
        px_y = source_rect.y() + rel_y

        # Sincronización exacta en modo Zoom 1:1 con recorte externo
        if self.is_zoomed and self.external_zoom_handler and self.external_crop_rect is not None and self.external_full_shape is not None:
            x1, y1, _, _ = self.external_crop_rect
            fh, fw = self.external_full_shape
            sensor_x = float(x1) + px_x
            sensor_y = float(y1) + px_y
            nx = float(np.clip(sensor_x / float(fw), 0.0, 1.0))
            ny = float(np.clip(sensor_y / float(fh), 0.0, 1.0))
            return QPointF(nx, ny)

        iw = float(self.base_pixmap.width())
        ih = float(self.base_pixmap.height())
        nx = float(np.clip(px_x / iw, 0.0, 1.0))
        ny = float(np.clip(px_y / ih, 0.0, 1.0))
        return QPointF(nx, ny)

    def restore_base_pixmap(
        self, 
        pixmap: QPixmap, 
        orig_rgb: Optional[np.ndarray] = None,
        mask_overlay: Optional[QPixmap] = None,
        cached_display_u8: Optional[np.ndarray] = None,
    ) -> None:
        """Restaura instantáneamente el QPixmap base previo sin recalcular (coste 0 ms)."""
        self.base_pixmap = pixmap
        self._base_pixmap_stale = False
        if orig_rgb is not None:
            self.orig_rgb = orig_rgb
        if cached_display_u8 is not None:
            self._cached_display_u8 = np.ascontiguousarray(cached_display_u8, dtype=np.uint8)
        self._cached_u16 = None
        self._cached_lut_u8 = None
        if (
            cached_display_u8 is not None
            and self._viewport_backend == "gpu"
            and self._viewport is not None
            and hasattr(self._viewport, "set_after_image")
        ):
            self._viewport.set_after_image(self._cached_display_u8)
            self._gpu_base_active = True
        else:
            self._gpu_base_active = False
        self.is_zoomed = False
        self._zoom_factor = None
        self.zoom_center_img = None
        self._zoom_background_pixmap = None
        self._pan_visual_offset = QPoint(0, 0)
        self.external_crop_rect = None
        self.external_full_shape = None
        self.external_sensor_center = None
        self.is_panning = False
        self.setCursor(Qt.ArrowCursor)

        if mask_overlay is not None and not mask_overlay.isNull() and mask_overlay.size() == pixmap.size():
            self.refined_overlay = mask_overlay
        elif self.last_mask_array is not None and self.show_mask_overlay:
            self.set_refined_mask(self.last_mask_array, mode=getattr(self, '_mask_overlay_mode', 'bicolor'))
        elif self.refined_overlay and self.refined_overlay.size() != self.base_pixmap.size():
            self.refined_overlay = None

        if self.show_clipping_shadows or self.show_clipping_highlights:
            self._update_clipping_overlay()

        self.update()

    def add_pan_visual_offset(self, dx: int, dy: int) -> None:
        """Añade desplazamiento visual instantáneo al lienzo durante el arrastre panorámico."""
        if not hasattr(self, '_pan_visual_offset') or self._pan_visual_offset is None:
            self._pan_visual_offset = QPoint(0, 0)
        self._pan_visual_offset += QPoint(dx, dy)
        self.update()

    def reset_pan_visual_offset(self) -> None:
        """Restablece el desplazamiento visual tras refinar el recorte a alta resolución."""
        self._pan_visual_offset = QPoint(0, 0)
        self.update()
