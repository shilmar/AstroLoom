"""Widget principal MaskCanvas y manejo de eventos Qt."""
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
from gui.canvas.viewport_render import CanvasViewportRenderMixin
from gui.canvas.mask_tools import CanvasMaskToolsMixin
from gui.canvas.crop_tool import CanvasCropToolMixin
from gui.canvas.overlays import CanvasOverlaysMixin


class MaskCanvas(
    CanvasViewportRenderMixin,
    CanvasMaskToolsMixin,
    CanvasCropToolMixin,
    CanvasOverlaysMixin,
    QWidget,
):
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
    crop_level_line_toggled = Signal(bool)
    crop_level_angle_picked = Signal(float)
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
        self.brush_mode: int = 2            # 2: Cielo/Agua, 1: Suelo/Excluir
        self.scribble_palette: str = "horizon"  # "horizon" (Verde/Rojo) | "reflection" (Cian/Magenta)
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
        self.crop_level_line_active: bool = False
        self._crop_level_p0: Optional[QPointF] = None
        self._crop_level_p1: Optional[QPointF] = None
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
            if self.crop_level_line_active or (bool(event.modifiers() & Qt.ControlModifier) and target_rect.contains(pt)):
                if not self.crop_level_line_active:
                    self.set_crop_level_line_active(True)
                self._crop_drag_mode = "level_line"
                self._crop_level_p0 = pt
                self._crop_level_p1 = pt
                self.update()
                event.accept()
                return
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
                        iw, ih = self._gradient_ref_dims()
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
                        iw, ih = self._gradient_ref_dims()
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
                        iw, ih = self._gradient_ref_dims()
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
            if event.buttons() & Qt.LeftButton and self._crop_drag_mode == "level_line":
                self._crop_level_p1 = pt
                self.update()
                event.accept()
                return
            if event.buttons() & Qt.LeftButton and self._crop_drag_mode is not None:
                self._handle_crop_drag(pt)
                event.accept()
                return
            if self.crop_level_line_active:
                self.setCursor(Qt.CrossCursor)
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
            if self._crop_drag_mode == "level_line":
                p0, p1 = self._crop_level_p0, self._crop_level_p1
                self._crop_drag_mode = None
                self._crop_level_p0 = None
                self._crop_level_p1 = None
                res = self._compute_level_line_delta(p0, p1) if (p0 is not None and p1 is not None) else None
                self.set_crop_level_line_active(False)
                if res is not None:
                    _, delta = res
                    new_angle = float(np.clip(self.crop_angle + delta, -45.0, 45.0))
                    self.crop_level_angle_picked.emit(new_angle)
                self.update()
                event.accept()
                return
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
