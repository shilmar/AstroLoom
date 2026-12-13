# gui/canvas.py
"""
gui/canvas.py - Lienzo interactivo acelerado para previsualización, zoom 100%
y dibujo interactivo de trazos para la segmentación de cielo y suelo.
"""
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
    ACCENT_COBALT, BG_CANVAS, BG_PANEL, ON_PRIMARY, OVERLAY_ACTIVE, OVERLAY_GUIDE, OVERLAY_MAGENTA, OVERLAY_PURPLE, OVERLAY_WARN, STATUS_INFO, TEXT_PRIMARY
)

try:
    import astroloom_rs
    HAS_RUST_RENDERER = hasattr(astroloom_rs, "render_canvas_frame_rs")
    HAS_RUST_BRUSH = hasattr(astroloom_rs, "stamp_brush_stroke_rs")
except ImportError:
    HAS_RUST_RENDERER = False
    HAS_RUST_BRUSH = False


class MaskCanvas(QWidget):
    """
    Widget de renderizado gráfico de alta precisión.
    Soporta visualización RGB normalizada [0.0, 1.0], trazos guiados multicanal,
    superposición continua de máscaras alfa, ampliación 1:1 nativa al píxel y
    modo comparador 'Antes / Después' con cortina divisoria interactiva.
    """
    brush_size_changed = Signal(int)
    zoom_toggled = Signal(bool, float, float)  # (is_zoomed, rel_x, rel_y)
    zoom_factor_changed = Signal(float)        # Factor de escala efectivo (0.0 si Ajustar)
    split_toggled = Signal(bool)
    split_position_changed = Signal(float)
    split_orientation_changed = Signal(str)
    files_dropped = Signal(list)
    color_sampled = Signal(float, float, float)  # (r, g, b) float32 [0.0, 1.0]
    eyedropper_toggled = Signal(bool)
    magnifier_toggled = Signal(bool)
    crop_rect_changed = Signal(int, int)         # (pixel_w, pixel_h)
    crop_toggled = Signal(bool)
    crop_applied = Signal()
    layer_brush_stroke_started = Signal()        # Inicio de trazado interactivo
    layer_brush_stroke_finished = Signal(object) # np.ndarray máscara de capa tras pintar
    layer_brush_radius_changed = Signal(int)     # Sincronización de radio con rueda
    pan_started = Signal()
    pan_moved = Signal(int, int)                 # (dx, dy) desplazamiento en píxeles
    pan_finished = Signal()
    bg_samples_changed = Signal()
    bg_sample_mode_toggled = Signal(bool)
    dust_spots_changed = Signal()
    dust_spot_mode_toggled = Signal(bool)
    layer_move_offset_dragged = Signal(float, float) # (dx_norm, dy_norm) desplazamiento relativo
    layer_move_scale_wheel = Signal(float)           # factor multiplicativo de escala
    layer_move_finished = Signal()
    gradient_changed = Signal()                      # Emite cuando se manipulan los gizmos de gradiente lineal/radial
    gradient_drag_started = Signal()                 # Emite al iniciar la manipulación de un gradiente
    gradient_drag_finished = Signal()                # Emite al soltar el ratón tras manipular un gradiente
    viewport_backend_changed = Signal(str, str)      # (backend: 'gpu'|'cpu', reason)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        enable_masking: bool = True,
        use_gpu_viewport: Optional[bool] = None,
    ):
        super().__init__(parent)
        self.enable_masking = enable_masking
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._viewport_layout = QVBoxLayout(self)
        self._viewport_layout.setContentsMargins(0, 0, 0, 0)
        self._viewport_layout.setSpacing(0)
        self._viewport: Optional[QWidget] = None
        self._viewport_backend: str = "cpu"
        self._gpu_fallback_reason: Optional[str] = None
        self._gpu_base_active: bool = False
        self._base_pixmap_stale: bool = False
        self._cached_u16: Optional[np.ndarray] = None
        self._cached_lut_u8: Optional[np.ndarray] = None
        self._init_viewport_surface(use_gpu_viewport)

        self._drag_hover: bool = False
        self._hover_pos: Optional[QPoint] = None
        self.orig_rgb: Optional[np.ndarray] = None
        self.base_pixmap: Optional[QPixmap] = None
        self.scribble_pixmap: Optional[QPixmap] = None
        self._scribble_full_shape: Optional[Tuple[int, int]] = None
        self.refined_overlay: Optional[QPixmap] = None
        self._mask_overlay_buf: Optional[np.ndarray] = None
        self._mask_overlay_qimage: Optional[QImage] = None
        self.last_mask_array: Optional[np.ndarray] = None

        self.show_mask_overlay: bool = True
        self.show_scribbles: bool = True
        self.brush_mode: int = 2            # 2: Cielo (Verde), 1: Suelo (Rojo)
        self.screen_brush_radius: int = 20
        self.last_img_pt: Optional[QPoint] = None
        self.drawing: bool = False

        # Pincel interactivo de máscaras de capa (Ajuste Local con Dureza y Opacidad)
        self.layer_brush_active: bool = False
        self.layer_brush_radius: int = 35
        self.layer_brush_hardness: float = 0.5
        self.layer_brush_flow: float = 0.8
        self.layer_brush_mode: str = "paint"   # "paint" o "erase"
        self._layer_brush_tiled: Optional[TiledMask256] = None
        self._brush_drawing: bool = False
        self._brush_hover_pos: Optional[QPoint] = None
        self._stroke_start_tiled: Optional[TiledMask256] = None
        self._stroke_buffer_tiled: Optional[TiledMask256] = None

        # Transformación espacial interactiva de capas ráster (Mover / Escalar)
        self.layer_move_active: bool = False
        self._layer_move_dragging: bool = False
        self._layer_move_start_pt: Optional[QPoint] = None

        # Gizmos interactivos para máscaras de Gradiente Lineal y Radial
        self.gradient_gizmo_active: bool = False
        self.active_gradient_layer: Optional[Any] = None
        self._gradient_dragging_handle: Optional[str] = None
        self._gradient_drag_start_norm: Optional[QPointF] = None
        self._gradient_initial_p0: Optional[Tuple[float, float]] = None
        self._gradient_initial_p1: Optional[Tuple[float, float]] = None
        self._gradient_initial_center: Optional[Tuple[float, float]] = None
        self._gradient_initial_rx: float = 0.25
        self._gradient_initial_ry: float = 0.35
        self._gradient_initial_angle: float = 0.0

        # Parámetros del modo Zoom 1:1
        self.setFocusPolicy(Qt.StrongFocus)
        self._space_held: bool = False
        self.is_zoomed: bool = False
        self.wheel_zoom_enabled: bool = False
        self._zoom_factor: Optional[float] = None
        self.zoom_center_img: Optional[QPoint] = None
        self.is_panning: bool = False
        self._pan_start_pos: Optional[QPoint] = None
        self._pan_visual_offset: QPoint = QPoint(0, 0)
        self._zoom_background_pixmap: Optional[QPixmap] = None
        self.external_zoom_handler: bool = False  # True si el tab gestiona el recorte externo
        self.external_crop_rect: Optional[Tuple[int, int, int, int]] = None
        self.external_full_shape: Optional[Tuple[int, int]] = None
        self.external_sensor_center: Optional[Tuple[float, float]] = None

        # Capa e indicadores de recorte de sombras (negros) y luces (blancos)
        self.show_clipping_shadows: bool = False
        self.show_clipping_highlights: bool = False
        self.clipping_overlay: Optional[QPixmap] = None
        self._cached_display_u8: Optional[np.ndarray] = None
        self._render_buf: Optional[bytearray] = None
        self._before_render_buf: Optional[bytearray] = None

        # Modo Comparador "Antes / Después" con Cortina Divisoria (Split View)
        self.split_view_enabled: bool = False
        self.split_position: float = 0.5   # Coordenada normalizada (0.0 a 1.0)
        self.split_orientation: str = "vertical"  # "vertical" u "horizontal"
        self.before_pixmap: Optional[QPixmap] = None
        self._cached_before_arr: Optional[np.ndarray] = None
        self._cached_before_u16: Optional[np.ndarray] = None
        self._cached_lut_before_u8: Optional[np.ndarray] = None
        self._before_pixmap_stale: bool = False
        self.is_dragging_split: bool = False

        # Pipeta de Balance de Blancos (Eyedropper)
        self.eyedropper_active: bool = False
        self.eyedropper_hint: str = "Clic: balancear WB"
        self.last_sampled_coords: Optional[tuple[float, float]] = None
        self.last_sampled_display_rgb: Optional[tuple[float, float, float]] = None

        # Lupa de Inspección Flotante (Floating Magnifier)
        self.magnifier_active: bool = False
        self.magnifier_zoom: float = 2.5

        # Herramienta Interactiva de Recorte (Crop Tool)
        self.crop_mode: bool = False
        self.crop_rect_norm: QRectF = QRectF(0.0, 0.0, 1.0, 1.0)
        self.crop_aspect_ratio: Optional[float] = None
        self.crop_angle: float = 0.0
        self.crop_guides: str = "thirds"  # "thirds", "grid", "none"
        self._crop_drag_mode: Optional[str] = None
        self._crop_drag_start_pos: Optional[QPointF] = None
        self._crop_drag_start_rect: Optional[QRectF] = None
        self.native_image_size: Optional[Tuple[int, int]] = None  # (width, height) reales del sensor
        self.highlight_streak: Optional[Dict[str, Any]] = None
        self.highlight_streaks_multi: List[Dict[str, Any]] = []
        self.radiant_point: Optional[Tuple[float, float]] = None
        self.radiant_rays: List[Dict[str, Any]] = []

        # Herramienta Interactiva de Muestreo de Fondo (DBE / RBF)
        self.bg_sample_mode: bool = False
        self.bg_samples: List[Tuple[float, float]] = []
        self.bg_sample_box_size: int = 25
        self._bg_hovered_idx: Optional[int] = None
        self._bg_dragging_idx: Optional[int] = None

        # Herramienta Interactiva de Corrección de Manchas de Polvo (Sensor Dust Spot Mode)
        self.dust_spot_mode: bool = False
        self.dust_spots: List[Dict[str, Any]] = []
        self._dust_hovered_idx: Optional[int] = None
        self._dust_dragging_idx: Optional[int] = None
        self.default_dust_radius: float = 0.015

        if self.enable_masking:
            self.update_brush_cursor()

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
        """Establece la clase del pincel: 2 para Cielo (Verde), 1 para Suelo (Rojo)."""
        self.brush_mode = 2 if mode == 2 else 1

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

    def set_mask_visible(self, visible: bool) -> None:
        """Activa o desactiva la visibilidad del overlay de la máscara refinada."""
        self.show_mask_overlay = visible
        self.update()

    def set_scribbles_visible(self, visible: bool) -> None:
        """Activa o desactiva la visualización de los trazos pintados."""
        self.show_scribbles = visible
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

            iw = float(self.base_pixmap.width())
            ih = float(self.base_pixmap.height())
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

    def center_on_image_point(self, pt: Tuple[float, float], zoom_in: bool = True) -> None:
        """Centra la vista en coordenadas de la imagen, con opción de activar zoom 1:1."""
        if not self.base_pixmap or self.base_pixmap.isNull():
            return
        w_i = self.base_pixmap.width()
        h_i = self.base_pixmap.height()
        ix = int(round(max(0.0, min(float(w_i - 1), float(pt[0])))))
        iy = int(round(max(0.0, min(float(h_i - 1), float(pt[1])))))

        if zoom_in:
            self._zoom_factor = None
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
        if self.is_zoomed == active:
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

        if not self.is_zoomed and self._zoom_factor is None:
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
        elif self.external_zoom_handler:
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

    def mousePressEvent(self, event) -> None:
        if not self.base_pixmap or self.base_pixmap.isNull():
            return

        pos = event.position().toPoint()

        # -4.bis Manejo de Gizmo de Gradiente Lineal y Radial Interactivo
        if self.gradient_gizmo_active and self.active_gradient_layer is not None and event.button() == Qt.LeftButton:
            handle = self._hit_test_gradient_gizmo(event.position())
            if handle is not None:
                self._gradient_dragging_handle = handle
                self._gradient_drag_start_norm = self._widget_to_norm_img(event.position())
                self._gradient_initial_p0 = getattr(self.active_gradient_layer, "linear_p0", (0.5, 0.75))
                self._gradient_initial_p1 = getattr(self.active_gradient_layer, "linear_p1", (0.5, 0.35))
                self._gradient_initial_span_b = float(getattr(self.active_gradient_layer, "linear_span_b", 1.0))
                self._gradient_initial_center = getattr(self.active_gradient_layer, "radial_center", (0.5, 0.5))
                self._gradient_initial_rx = float(getattr(self.active_gradient_layer, "radial_radius_x", 0.25))
                self._gradient_initial_ry = float(getattr(self.active_gradient_layer, "radial_radius_y", 0.35))
                self._gradient_initial_angle = float(getattr(self.active_gradient_layer, "radial_angle", 0.0))
                if handle in ("axis", "center", "body"):
                    self.setCursor(Qt.ClosedHandCursor)
                elif handle == "rotate":
                    self.setCursor(Qt.PointingHandCursor)
                else:
                    self.setCursor(Qt.CrossCursor)
                self.gradient_drag_started.emit()
                self.update()
                event.accept()
                return

        # -4. Manejo de Transformación Espacial de Capa Ráster (Mover)
        if self.layer_move_active and event.button() in (Qt.LeftButton, Qt.RightButton):
            self._layer_move_dragging = True
            self._layer_move_drag_button = event.button()
            self._layer_move_start_pt = event.position().toPoint()
            self._layer_move_press_pt = event.position().toPoint()
            self._layer_move_has_dragged = False
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        # -3. Manejo de Manchas de Polvo (Sensor Dust Spot Mode)
        if self.dust_spot_mode:
            pt = event.position()
            target_rect, _, _ = self.get_render_geometry()
            if target_rect.contains(pt):
                hit_idx = self._hit_test_dust_spot(pt)
                if event.button() == Qt.LeftButton:
                    if hit_idx is not None:
                        self._dust_dragging_idx = hit_idx
                        self.setCursor(Qt.ClosedHandCursor)
                    else:
                        norm = self._widget_to_norm_img(pt)
                        if norm is not None:
                            new_spot = {
                                "x": float(norm.x()),
                                "y": float(norm.y()),
                                "radius": self.default_dust_radius,
                                "strength": 1.0,
                            }
                            self.dust_spots.append(new_spot)
                            self.dust_spots_changed.emit()
                    self.update()
                    event.accept()
                    return
                elif event.button() == Qt.RightButton:
                    if hit_idx is not None:
                        self.dust_spots.pop(hit_idx)
                        self._dust_hovered_idx = None
                        self.dust_spots_changed.emit()
                        self.update()
                        event.accept()
                        return

        # -2. Manejo de Puntos de Muestreo de Fondo (DBE / RBF)
        if self.bg_sample_mode:
            pt = event.position()
            target_rect, _, _ = self.get_render_geometry()
            if target_rect.contains(pt):
                hit_idx = self._hit_test_bg_sample(pt)
                if event.button() == Qt.LeftButton:
                    if hit_idx is not None:
                        self._bg_dragging_idx = hit_idx
                        self.setCursor(Qt.ClosedHandCursor)
                    else:
                        norm = self._widget_to_norm_img(pt)
                        if norm is not None:
                            # Proteger el terreno: no permitir colocar muestras de fondo en el suelo si hay máscara
                            if getattr(self, 'last_mask_array', None) is not None:
                                mh, mw = self.last_mask_array.shape[:2]
                                my = int(np.clip(norm.y() * (mh - 1), 0, mh - 1))
                                mx = int(np.clip(norm.x() * (mw - 1), 0, mw - 1))
                                if self.last_mask_array[my, mx] < 0.35:
                                    event.accept()
                                    return
                            self.bg_samples.append((float(norm.x()), float(norm.y())))
                            self.bg_samples_changed.emit()
                    self.update()
                    event.accept()
                    return
                elif event.button() == Qt.RightButton:
                    if hit_idx is not None:
                        self.bg_samples.pop(hit_idx)
                        self._bg_hovered_idx = None
                        self.bg_samples_changed.emit()
                        self.update()
                        event.accept()
                        return

        # -1. Manejo prioritario del Recorte Interactivo (Crop Tool)
        if self.crop_mode and event.button() == Qt.LeftButton:
            pt = event.position()
            target_rect, _, _ = self.get_render_geometry()
            hit = self._hit_test_crop(pt)
            if hit is not None:
                self._crop_drag_mode = hit
                self._crop_drag_start_pos = pt
                self._crop_drag_start_rect = QRectF(self.crop_rect_norm)
                event.accept()
                return
            elif target_rect.contains(pt):
                self._crop_drag_mode = "new"
                self._crop_drag_start_pos = pt
                norm_pt = self._widget_to_norm_img(pt)
                if norm_pt:
                    self.crop_rect_norm = QRectF(norm_pt.x(), norm_pt.y(), 0.001, 0.001)
                    self._crop_drag_start_rect = QRectF(self.crop_rect_norm)
                    self._emit_crop_size()
                    self.update()
                event.accept()
                return

        # 0. Manejo de la Pipeta de Balance de Blancos (Eyedropper)
        if self.eyedropper_active and event.button() == Qt.LeftButton:
            ipt = self.widget_to_image_coords(pos)
            if ipt and self.orig_rgb is not None:
                h, w = self.orig_rgb.shape[:2]
                ix = int(np.clip(ipt.x(), 0, w - 1))
                iy = int(np.clip(ipt.y(), 0, h - 1))
                x1 = max(0, ix - 2)
                x2 = min(w, ix + 3)
                y1 = max(0, iy - 2)
                y2 = min(h, iy + 3)
                patch = self.orig_rgb[y1:y2, x1:x2]
                r, g, b = np.mean(patch, axis=(0, 1))[:3]
                self.last_sampled_coords = (float(ix) / float(max(1, w)), float(iy) / float(max(1, h)))

                if self._cached_display_u8 is not None:
                    dh, dw = self._cached_display_u8.shape[:2]
                    d_ix = int(np.clip(ix * dw / max(1, w), 0, dw - 1))
                    d_iy = int(np.clip(iy * dh / max(1, h), 0, dh - 1))
                    d_x1 = max(0, d_ix - 2)
                    d_x2 = min(dw, d_ix + 3)
                    d_y1 = max(0, d_iy - 2)
                    d_y2 = min(dh, d_iy + 3)
                    d_patch = self._cached_display_u8[d_y1:d_y2, d_x1:d_x2]
                    dr, dg, db = np.mean(d_patch, axis=(0, 1))[:3]
                    self.last_sampled_display_rgb = (float(dr), float(dg), float(db))
                else:
                    self.last_sampled_display_rgb = (float(r * 255.0), float(g * 255.0), float(b * 255.0))

                self.color_sampled.emit(float(r), float(g), float(b))
                self.set_eyedropper_active(False)
            event.accept()
            return

        # 1. Comprobar interacción con la Cortina Divisoria (Split View)
        if self.split_view_enabled and event.button() == Qt.LeftButton:
            split_coord = self._get_split_screen_coord()
            target_rect, _, _ = self.get_render_geometry()
            if split_coord is not None and not target_rect.isEmpty() and target_rect.contains(pos):
                cur_val = pos.y() if self.split_orientation == "horizontal" else pos.x()
                if abs(cur_val - split_coord) <= 14:
                    self.is_dragging_split = True
                    cursor_shape = Qt.SplitVCursor if self.split_orientation == "horizontal" else Qt.SplitHCursor
                    self.setCursor(cursor_shape)
                    event.accept()
                    return

        # 2. Alternar Zoom con Clic Derecho
        if event.button() == Qt.RightButton:
            self._toggle_right_click_zoom(event.position().toPoint())
            event.accept()
            return

        # 3. Desplazamiento panorámico (Pan) en Zoom 1:1:
        # - Botón Izquierdo cuando el pincel NO está activo.
        # - Botón Central (rueda) o Espacio + Botón Izquierdo en cualquier momento (incluso con pincel activo).
        is_space_held = getattr(self, '_space_held', False)
        is_pan_click = (
            (self.is_zoomed and event.button() == Qt.MiddleButton) or
            (self.is_zoomed and event.button() == Qt.LeftButton and (is_space_held or not (self.layer_brush_active or self.enable_masking)))
        )
        if is_pan_click and not self.crop_mode and not self.eyedropper_active:
            self.is_panning = True
            self._pan_start_pos = pos
            self.setCursor(Qt.ClosedHandCursor)
            self.pan_started.emit()
            event.accept()
            return

        # Interacción de Pincel de Ajuste Local (Capas)
        if self.layer_brush_active and event.button() == Qt.LeftButton and not is_space_held:
            ipt = self.widget_to_image_coords(event.position().toPoint())
            if ipt and self.base_pixmap and not self.base_pixmap.isNull():
                self._brush_drawing = True

                # Inicializar _layer_brush_tiled únicamente si no existe (0 MB iniciales)
                if self._layer_brush_tiled is None:
                    if self.is_zoomed and self.external_zoom_handler:
                        if self._zoom_background_pixmap and not self._zoom_background_pixmap.isNull():
                            w_m = self._zoom_background_pixmap.width()
                            h_m = self._zoom_background_pixmap.height()
                        elif self.external_full_shape:
                            h_m, w_m = self.external_full_shape
                        else:
                            w_m = self.base_pixmap.width()
                            h_m = self.base_pixmap.height()
                    elif self.external_full_shape:
                        h_m, w_m = self.external_full_shape
                    else:
                        w_m = self.base_pixmap.width()
                        h_m = self.base_pixmap.height()
                    self._layer_brush_tiled = TiledMask256(h_m, w_m, 0.0)

                h_m, w_m = self._layer_brush_tiled.shape
                self._stroke_start_tiled = self._layer_brush_tiled.clone()
                self._stroke_buffer_tiled = TiledMask256(h_m, w_m, 0.0)

                mask_pt, mask_r = self._map_point_to_layer_mask(ipt, self.layer_brush_radius)
                if mask_pt:
                    self._last_mask_pt = mask_pt
                    dirty = self._apply_brush_stamp(mask_pt, mask_r)
                    self.set_refined_mask(self._layer_brush_tiled, mode="ruby", dirty_rect=dirty)
                    self.set_mask_visible(True)
                    self.layer_brush_stroke_started.emit()
                    self.update()
                event.accept()
                return

        if not self.enable_masking:
            return

        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.show_scribbles = True
            ipt = self.widget_to_image_coords(event.position().toPoint())
            if ipt:
                self.last_img_pt = ipt
                self.paint_on_scribble(ipt, ipt)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position().toPoint()

        # -4.bis Manejo de Arrastre de Gizmo de Gradiente
        if self.gradient_gizmo_active and self._gradient_dragging_handle is not None and self.active_gradient_layer is not None:
            norm_pt = self._widget_to_norm_img(event.position())
            layer = self.active_gradient_layer
            h_type = self._gradient_dragging_handle

            if norm_pt is not None:
                if layer.mask_type == "gradient_linear":
                    if h_type == "p0":
                        layer.linear_p0 = (float(np.clip(norm_pt.x(), 0.0, 1.0)), float(np.clip(norm_pt.y(), 0.0, 1.0)))
                    elif h_type == "p1":
                        layer.linear_p1 = (float(np.clip(norm_pt.x(), 0.0, 1.0)), float(np.clip(norm_pt.y(), 0.0, 1.0)))
                    elif h_type == "p2":
                        p0 = layer.linear_p0
                        p1 = layer.linear_p1
                        iw = float(self.base_pixmap.width())
                        ih = float(self.base_pixmap.height())
                        aspect = (iw / ih) if ih > 0 else 1.0
                        vx = (p1[0] - p0[0]) * aspect
                        vy = p1[1] - p0[1]
                        lsq = vx * vx + vy * vy
                        if lsq > 1e-5:
                            dx = (norm_pt.x() - p0[0]) * aspect
                            dy = norm_pt.y() - p0[1]
                            proj_b = -(dx * vx + dy * vy) / lsq
                            if getattr(layer, "linear_symmetric", True):
                                scale_factor = max(0.05, float(proj_b))
                                layer.linear_p1 = (
                                    float(np.clip(p0[0] + (p1[0] - p0[0]) * scale_factor, 0.0, 1.0)),
                                    float(np.clip(p0[1] + (p1[1] - p0[1]) * scale_factor, 0.0, 1.0))
                                )
                            else:
                                layer.linear_span_b = float(np.clip(proj_b, 0.1, 3.0))
                    elif h_type == "midpoint":
                        p0 = layer.linear_p0
                        p1 = layer.linear_p1
                        iw = float(self.base_pixmap.width())
                        ih = float(self.base_pixmap.height())
                        aspect = (iw / ih) if ih > 0 else 1.0
                        vx = (p1[0] - p0[0]) * aspect
                        vy = p1[1] - p0[1]
                        lsq = vx * vx + vy * vy
                        if lsq > 1e-5:
                            dx = (norm_pt.x() - p0[0]) * aspect
                            dy = norm_pt.y() - p0[1]
                            t = (dx * vx + dy * vy) / lsq
                            layer.linear_midpoint = float(np.clip(t, 0.05, 0.95))
                    elif h_type == "axis" and self._gradient_drag_start_norm is not None and self._gradient_initial_p0 and self._gradient_initial_p1:
                        dx = norm_pt.x() - self._gradient_drag_start_norm.x()
                        dy = norm_pt.y() - self._gradient_drag_start_norm.y()
                        layer.linear_p0 = (
                            float(np.clip(self._gradient_initial_p0[0] + dx, 0.0, 1.0)),
                            float(np.clip(self._gradient_initial_p0[1] + dy, 0.0, 1.0))
                        )
                        layer.linear_p1 = (
                            float(np.clip(self._gradient_initial_p1[0] + dx, 0.0, 1.0)),
                            float(np.clip(self._gradient_initial_p1[1] + dy, 0.0, 1.0))
                        )
                elif layer.mask_type == "gradient_radial":
                    if (h_type == "center" or h_type == "body") and self._gradient_drag_start_norm is not None and self._gradient_initial_center:
                        dx = norm_pt.x() - self._gradient_drag_start_norm.x()
                        dy = norm_pt.y() - self._gradient_drag_start_norm.y()
                        layer.radial_center = (
                            float(np.clip(self._gradient_initial_center[0] + dx, 0.0, 1.0)),
                            float(np.clip(self._gradient_initial_center[1] + dy, 0.0, 1.0))
                        )
                    elif h_type in ("rx", "ry", "rotate"):
                        cx, cy = layer.radial_center
                        iw = float(self.base_pixmap.width())
                        ih = float(self.base_pixmap.height())
                        aspect = (iw / ih) if ih > 0 else 1.0
                        inv_aspect = 1.0 / max(1e-5, aspect)
                        dx = norm_pt.x() - cx
                        dy = norm_pt.y() - cy
                        ctrl_pressed = bool(event.modifiers() & Qt.ControlModifier)
                        if h_type == "rotate":
                            ang_rad = np.arctan2(dy * ih, dx * iw)
                            layer.radial_angle = float(np.rad2deg(ang_rad))
                        elif h_type == "rx":
                            rad = np.deg2rad(layer.radial_angle)
                            cos_t, sin_t = np.cos(rad), np.sin(rad)
                            lx = abs(dx * cos_t + (dy * inv_aspect) * sin_t)
                            if ctrl_pressed:
                                # Mantener círculo perfecto en píxeles de imagen (rx * iw == ry * ih)
                                rx_val = float(np.clip(lx, max(0.02, 0.02 * inv_aspect), min(1.5, 1.5 * inv_aspect)))
                                layer.radial_radius_x = rx_val
                                layer.radial_radius_y = float(rx_val * aspect)
                            else:
                                layer.radial_radius_x = float(np.clip(lx, 0.02, 1.5))
                        elif h_type == "ry":
                            rad = np.deg2rad(layer.radial_angle)
                            cos_t, sin_t = np.cos(rad), np.sin(rad)
                            ly = abs(-(dx * aspect) * sin_t + dy * cos_t)
                            if ctrl_pressed:
                                ry_val = float(np.clip(ly, max(0.02, 0.02 * aspect), min(1.5, 1.5 * aspect)))
                                layer.radial_radius_y = ry_val
                                layer.radial_radius_x = float(ry_val * inv_aspect)
                            else:
                                layer.radial_radius_y = float(np.clip(ly, 0.02, 1.5))

                self.gradient_changed.emit()
                self.update()
            event.accept()
            return

        # Cursor reactivo al sobrevolar gizmos de gradiente cuando no se arrastra
        if self.gradient_gizmo_active and self._gradient_dragging_handle is None and self.active_gradient_layer is not None:
            hover_h = self._hit_test_gradient_gizmo(event.position())
            if hover_h in ("axis", "center", "body"):
                self.setCursor(Qt.SizeAllCursor)
            elif hover_h == "rotate":
                self.setCursor(Qt.PointingHandCursor)
            elif hover_h in ("p0", "p1", "p2", "midpoint", "rx", "ry"):
                self.setCursor(Qt.CrossCursor)

        # -4. Manejo de Transformación Espacial de Capa Ráster (Mover)
        if self.layer_move_active and self._layer_move_dragging and self._layer_move_start_pt is not None:
            pt = event.position().toPoint()
            dx = pt.x() - self._layer_move_start_pt.x()
            dy = pt.y() - self._layer_move_start_pt.y()
            self._layer_move_start_pt = pt

            press_pt = getattr(self, '_layer_move_press_pt', pt)
            if abs(pt.x() - press_pt.x()) > 3 or abs(pt.y() - press_pt.y()) > 3:
                self._layer_move_has_dragged = True

            is_scale_drag = (getattr(self, '_layer_move_drag_button', Qt.LeftButton) == Qt.RightButton) or bool(event.modifiers() & Qt.ShiftModifier)
            if is_scale_drag:
                drag_val = -dy if abs(dy) >= abs(dx) else dx
                if drag_val != 0:
                    scale_factor = 1.0 + (float(drag_val) * 0.01)
                    self.layer_move_scale_wheel.emit(float(np.clip(scale_factor, 0.70, 1.30)))
                event.accept()
                return

            if self.is_zoomed and getattr(self, 'external_full_shape', None) is not None:
                h_f, w_f = self.external_full_shape
                dx_norm = float(dx) / max(1.0, float(w_f))
                dy_norm = float(dy) / max(1.0, float(h_f))
            else:
                target_rect, _, _ = self.get_render_geometry()
                w_disp = max(1.0, float(target_rect.width()))
                h_disp = max(1.0, float(target_rect.height()))
                dx_norm = float(dx) / w_disp
                dy_norm = float(dy) / h_disp
            self.layer_move_offset_dragged.emit(dx_norm, dy_norm)
            event.accept()
            return

        # -3. Manejo de Manchas de Polvo (Sensor Dust Spot Mode)
        if self.dust_spot_mode:
            pt = event.position()
            if self._dust_dragging_idx is not None and 0 <= self._dust_dragging_idx < len(self.dust_spots):
                norm = self._widget_to_norm_img(pt)
                if norm is not None:
                    self.dust_spots[self._dust_dragging_idx]["x"] = float(norm.x())
                    self.dust_spots[self._dust_dragging_idx]["y"] = float(norm.y())
                    self.dust_spots_changed.emit()
                    self.update()
                event.accept()
                return
            else:
                hit_idx = self._hit_test_dust_spot(pt)
                if hit_idx != self._dust_hovered_idx:
                    self._dust_hovered_idx = hit_idx
                    self.update()
                if hit_idx is not None:
                    self.setCursor(Qt.PointingHandCursor)
                else:
                    self.setCursor(Qt.CrossCursor)
                event.accept()
                return

        # -2. Manejo de Puntos de Muestreo de Fondo (DBE / RBF)
        if self.bg_sample_mode:
            pt = event.position()
            if self._bg_dragging_idx is not None and 0 <= self._bg_dragging_idx < len(self.bg_samples):
                norm = self._widget_to_norm_img(pt)
                if norm is not None:
                    self.bg_samples[self._bg_dragging_idx] = (float(norm.x()), float(norm.y()))
                    self.bg_samples_changed.emit()
                    self.update()
                event.accept()
                return
            else:
                hit_idx = self._hit_test_bg_sample(pt)
                if hit_idx != self._bg_hovered_idx:
                    self._bg_hovered_idx = hit_idx
                    self.update()
                if hit_idx is not None:
                    self.setCursor(Qt.PointingHandCursor)
                else:
                    self.setCursor(Qt.CrossCursor)
                event.accept()
                return

        # -1. Manejo de Recorte Interactivo (Crop Tool)
        if self.crop_mode:
            pt = event.position()
            if event.buttons() & Qt.LeftButton and self._crop_drag_mode is not None:
                self._handle_crop_drag(pt)
                event.accept()
                return
            else:
                hit = self._hit_test_crop(pt)
                self.setCursor(self._cursor_for_crop_handle(hit))
                event.accept()
                return

        # 0. Seguimiento de posición para Pipeta o Lupa Flotante
        if self.eyedropper_active or self.magnifier_active:
            self._hover_pos = pos
            self.update()
            if self.eyedropper_active:
                event.accept()
                return

        # 1. Pincel de Capa de Ajuste Local
        if self.layer_brush_active:
            self._brush_hover_pos = pos
            target_rect, _, _ = self.get_render_geometry()
            if target_rect.contains(pos):
                self.setCursor(Qt.BlankCursor)
            else:
                self.setCursor(Qt.ArrowCursor)

            if self._brush_drawing and self._layer_brush_tiled is not None:
                ipt = self.widget_to_image_coords(pos)
                if ipt and getattr(self, '_last_mask_pt', None):
                    mask_pt, mask_r = self._map_point_to_layer_mask(ipt, self.layer_brush_radius)
                    if mask_pt:
                        dirty = self._apply_brush_line(self._last_mask_pt, mask_pt, mask_r)
                        self._last_mask_pt = mask_pt
                        self.set_refined_mask(self._layer_brush_tiled, mode="ruby", dirty_rect=dirty)
            self.update()
            if self._brush_drawing:
                event.accept()
                return

        # 2. Arrastre y hover sobre la cortina divisoria
        if self.split_view_enabled:
            target_rect, _, _ = self.get_render_geometry()
            if self.is_dragging_split:
                if not target_rect.isEmpty():
                    if self.split_orientation == "horizontal":
                        if target_rect.height() > 0:
                            rel_pos = (pos.y() - target_rect.y()) / target_rect.height()
                            self.set_split_position(rel_pos)
                    else:
                        if target_rect.width() > 0:
                            rel_pos = (pos.x() - target_rect.x()) / target_rect.width()
                            self.set_split_position(rel_pos)
                event.accept()
                return

            split_coord = self._get_split_screen_coord()
            if split_coord is not None and not target_rect.isEmpty() and target_rect.contains(pos):
                cur_val = pos.y() if self.split_orientation == "horizontal" else pos.x()
                if abs(cur_val - split_coord) <= 10:
                    cursor_shape = Qt.SplitVCursor if self.split_orientation == "horizontal" else Qt.SplitHCursor
                    self.setCursor(cursor_shape)
                    event.accept()
                    return
                elif not self.enable_masking and not self.layer_brush_active:
                    self.setCursor(Qt.ArrowCursor)

        # Manejo de desplazamiento panorámico (Pan) continuo y cursor en Zoom 1:1
        if self.is_zoomed and not self.crop_mode:
            target_rect, _, _ = self.get_render_geometry()
            if self.is_panning and (event.buttons() & (Qt.LeftButton | Qt.MiddleButton)):
                dx = pos.x() - self._pan_start_pos.x()
                dy = pos.y() - self._pan_start_pos.y()
                if dx != 0 or dy != 0:
                    self._pan_start_pos = pos
                    self.pan_moved.emit(dx, dy)
                    if not self.external_zoom_handler and self.zoom_center_img:
                        _, _, cur_scale = self.get_render_geometry()
                        inv_s = 1.0 / max(0.05, cur_scale)
                        w_i = self.base_pixmap.width() if self.base_pixmap else 1
                        h_i = self.base_pixmap.height() if self.base_pixmap else 1
                        nx = max(0, min(w_i - 1, int(round(self.zoom_center_img.x() - dx * inv_s))))
                        ny = max(0, min(h_i - 1, int(round(self.zoom_center_img.y() - dy * inv_s))))
                        self.zoom_center_img = QPoint(nx, ny)
                        self.update()
                event.accept()
                return
            elif target_rect.contains(pos) and not self.eyedropper_active and not self.split_view_enabled and not (self.layer_brush_active or self.enable_masking):
                self.setCursor(Qt.OpenHandCursor)

        if not self.enable_masking:
            return
        if self.drawing and self.base_pixmap and not self.base_pixmap.isNull():
            ipt = self.widget_to_image_coords(event.position().toPoint())
            if ipt and self.last_img_pt:
                self.paint_on_scribble(self.last_img_pt, ipt)
                self.last_img_pt = ipt

    def mouseDoubleClickEvent(self, event) -> None:
        """Doble clic sobre la cortina divisoria para autocentrarla al 50%, o sobre el marco de recorte para aplicar."""
        if self.crop_mode and event.button() == Qt.LeftButton:
            s = self._get_crop_screen_rect()
            if not s.isEmpty() and s.contains(event.position()):
                self.crop_applied.emit()
                event.accept()
                return

        if self.split_view_enabled and event.button() == Qt.LeftButton:
            pos = event.position().toPoint()
            split_coord = self._get_split_screen_coord()
            target_rect, _, _ = self.get_render_geometry()
            if split_coord is not None and not target_rect.isEmpty() and target_rect.contains(pos):
                cur_val = pos.y() if self.split_orientation == "horizontal" else pos.x()
                if abs(cur_val - split_coord) <= 22:
                    self.set_split_position(0.5)
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._gradient_dragging_handle is not None and event.button() == Qt.LeftButton:
            self._gradient_dragging_handle = None
            self._gradient_drag_start_norm = None
            self.setCursor(Qt.ArrowCursor)
            self.gradient_drag_finished.emit()
            self.update()
            event.accept()
            return

        if self.layer_move_active and self._layer_move_dragging:
            was_right_click = (getattr(self, '_layer_move_drag_button', None) == Qt.RightButton)
            has_dragged = getattr(self, '_layer_move_has_dragged', False)
            self._layer_move_dragging = False
            self._layer_move_start_pt = None
            self._layer_move_drag_button = None
            self.setCursor(Qt.SizeAllCursor if self.layer_move_active else Qt.ArrowCursor)
            self.layer_move_finished.emit()
            if was_right_click and not has_dragged:
                self._toggle_right_click_zoom(event.position().toPoint())
            event.accept()
            return

        if self.dust_spot_mode and self._dust_dragging_idx is not None:
            self._dust_dragging_idx = None
            hit_idx = self._hit_test_dust_spot(event.position())
            self.setCursor(Qt.PointingHandCursor if hit_idx is not None else Qt.CrossCursor)
            self.dust_spots_changed.emit()
            self.update()
            event.accept()
            return

        if self.bg_sample_mode and self._bg_dragging_idx is not None:
            self._bg_dragging_idx = None
            hit_idx = self._hit_test_bg_sample(event.position())
            self.setCursor(Qt.PointingHandCursor if hit_idx is not None else Qt.CrossCursor)
            self.bg_samples_changed.emit()
            self.update()
            event.accept()
            return

        if event.button() == Qt.LeftButton and self.layer_brush_active:
            if self._brush_drawing:
                self._brush_drawing = False
                self.last_img_pt = None
                self._last_mask_pt = None
                self._stroke_start_tiled = None
                self._stroke_buffer_tiled = None
                if self._layer_brush_tiled is not None:
                    if self._mask_overlay_qimage is not None and not self._mask_overlay_qimage.isNull():
                        self.refined_overlay = QPixmap.fromImage(self._mask_overlay_qimage)
                    self.layer_brush_stroke_finished.emit(self._layer_brush_tiled.clone())
                self.update()
                event.accept()
                return

        if event.button() == Qt.LeftButton and self.crop_mode:
            if self._crop_drag_mode is not None:
                self._crop_drag_mode = None
                self._crop_drag_start_pos = None
                self._crop_drag_start_rect = None
                self._emit_crop_size()
                self.update()
                event.accept()
                return
        if event.button() == Qt.LeftButton and self.is_dragging_split:
            self.is_dragging_split = False
            event.accept()
            return
        if (event.button() in (Qt.LeftButton, Qt.MiddleButton)) and self.is_panning:
            self.is_panning = False
            self.setCursor(Qt.OpenHandCursor if (self.is_zoomed and not (self.layer_brush_active or self.enable_masking)) else Qt.ArrowCursor)
            self.pan_finished.emit()
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            self.drawing = False
            self.last_img_pt = None

    def leaveEvent(self, event) -> None:
        if self.is_panning:
            self.is_panning = False
            self.pan_finished.emit()
            self.setCursor(Qt.ArrowCursor)
        if self._brush_hover_pos is not None:
            self._brush_hover_pos = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
        if self._hover_pos is not None:
            self._hover_pos = None
            self.update()
        if self.crop_mode:
            self.setCursor(Qt.ArrowCursor)
        super().leaveEvent(event)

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

    def wheelEvent(self, event) -> None:
        """Permite escalar herramientas activas o hacer zoom continuo (Ctrl+Rueda / wheel_zoom_enabled)."""
        is_ctrl = bool(event.modifiers() & Qt.ControlModifier)
        if is_ctrl and not self.external_zoom_handler:
            self._apply_wheel_zoom(event)
            event.accept()
            return
        if self.layer_move_active:
            delta = event.angleDelta().y()
            if delta != 0:
                factor = 1.05 if delta > 0 else 0.95
                self.layer_move_scale_wheel.emit(factor)
            event.accept()
            return
        elif self.magnifier_active:
            delta = event.angleDelta().y()
            if delta > 0:
                self.magnifier_zoom = min(8.0, round(self.magnifier_zoom + 0.5, 1))
            elif delta < 0:
                self.magnifier_zoom = max(1.5, round(self.magnifier_zoom - 0.5, 1))
            self.update()
            event.accept()
            return
        elif self.layer_brush_active:
            delta = event.angleDelta().y()
            if delta != 0:
                step = 3 if delta > 0 else -3
                new_r = max(5, min(250, self.layer_brush_radius + step))
                if new_r != self.layer_brush_radius:
                    self.layer_brush_radius = new_r
                    self.layer_brush_radius_changed.emit(new_r)
                    self.update()
            event.accept()
            return
        elif self.enable_masking:
            delta = event.angleDelta().y()
            if delta != 0:
                step = 3 if delta > 0 else -3
                new_r = max(5, min(120, self.screen_brush_radius + step))
                if new_r != self.screen_brush_radius:
                    self.set_brush_radius(new_r)
                    self.brush_size_changed.emit(self.screen_brush_radius)
                event.accept()
                return
        if self.wheel_zoom_enabled and not self.external_zoom_handler:
            self._apply_wheel_zoom(event)
            event.accept()
            return
        super().wheelEvent(event)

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

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            if self.layer_move_active:
                self.set_layer_move_enabled(False)
                self.layer_move_finished.emit()
                event.accept()
                return
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            if self.is_zoomed and not self.is_panning:
                self.setCursor(Qt.OpenHandCursor)
                self.update()
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if self.is_zoomed and not self.is_panning:
                self.setCursor(Qt.OpenHandCursor if (self.is_zoomed and not (self.layer_brush_active or self.enable_masking)) else Qt.ArrowCursor)
                self.update()
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        if self._space_held:
            self._space_held = False
            if self.is_zoomed and not self.is_panning:
                self.setCursor(Qt.OpenHandCursor if not (self.layer_brush_active or self.enable_masking) else Qt.ArrowCursor)
        super().focusOutEvent(event)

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

    def update(self) -> None:  # type: ignore[override]
        super().update()
        if getattr(self, "_viewport", None) is not None:
            self._viewport.update()

    def paintEvent(self, event) -> None:
        if getattr(self, "_viewport", None) is not None:
            return
        painter = QPainter(self)
        try:
            self._paint_surface(painter)
        finally:
            painter.end()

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
                iw = float(self.base_pixmap.width())
                ih = float(self.base_pixmap.height())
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

    def set_refined_mask(
        self,
        mask_float: Optional[Union[np.ndarray, TiledMask256]],
        mode: str = "bicolor",
        dirty_rect: Optional[Tuple[int, int, int, int]] = None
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

        # Renovar cabecera QImage (zero-copy) para invalidar caché de textura en QOpenGLWidget
        self._mask_overlay_qimage = QImage(
            self._mask_overlay_buf.data, w, h, 4 * w, QImage.Format_RGBA8888
        )

        # Para compatibilidad con otras rutas que consulten refined_overlay
        if not getattr(self, '_brush_drawing', False):
            self.refined_overlay = QPixmap.fromImage(self._mask_overlay_qimage)
        self.update()

    # =========================================================================
    # HERRAMIENTA INTERACTIVA DE RECORTE (CROP TOOL)
    # =========================================================================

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

        painter.restore()