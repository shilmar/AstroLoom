"""
gui/widgets/mask_layers/layer_list_view.py - Modelo, delegado y vista ligeros (QListView)
para la pila de capas de MaskLayersWidget sin reconstruir widgets hijo en cada clic.
"""
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import re

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolTip,
)

from core.mask_layers import (
    LAYER_KIND_IMAGE,
    LIMIT_MASK_GROUND,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_COLOR,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_GROUND,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    MASK_TYPE_SKY,
    MaskLayer,
)
from gui.icons import get_svg_pixmap
from gui.theme import (
    BG_CANVAS,
    BG_CARD,
    BG_CARD_ALT,
    BG_CARD_HEADER,
    BG_HOVER,
    BG_INPUT,
    BG_PANEL,
    BORDER_BASE,
    STATUS_INFO,
    STATUS_WARNING,
    TEXT_MUTED,
    TEXT_PRIMARY,
)

ROLE_LAYER = int(Qt.UserRole) + 1
_ROW_GAP = 3
_RGBA_RE = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)")


def _parse_css_color(spec: str) -> QColor:
    """Convierte `#RRGGBB` o `rgba(r, g, b, a)` en `QColor` válido."""
    if not spec:
        return QColor(BORDER_BASE)
    m = _RGBA_RE.match(spec.strip())
    if m:
        r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None:
            a_val = float(m.group(4))
            a = int(round(a_val * 255.0)) if a_val <= 1.0 else int(round(a_val))
        else:
            a = 255
        return QColor(r, g, b, max(0, min(255, a)))
    return QColor(spec)


def _layer_icon_and_tag(layer: MaskLayer) -> Tuple[str, str]:
    if layer.mask_type == MASK_TYPE_IMAGE_BASE:
        return "file", "Fondo Base"
    if layer.mask_type == MASK_TYPE_IMAGE_STARS:
        return "star", "Estrellas"
    if layer.mask_type == MASK_TYPE_IMAGE_STARLESS:
        return "sparkles", "Starless"
    if layer.mask_type == MASK_TYPE_IMAGE_GROUND:
        return "mountain", "Paisaje Suelo"
    if layer.mask_type == MASK_TYPE_IMAGE_RASTER:
        b_labels = {
            "normal": "Normal",
            "luminosity": "Luminosidad",
            "screen": "Trama",
            "soft_light": "Luz Suave",
            "overlay": "Superponer",
            "multiply": "Multiplicar",
        }
        b_mode = getattr(layer, "blend_mode", "normal").lower()
        return "sun", f"Ráster ({b_labels.get(b_mode, b_mode.capitalize())})"

    type_tag = {
        MASK_TYPE_BRUSH: "Pincel",
        MASK_TYPE_LUMA: "Luminancia",
        MASK_TYPE_COLOR: "Color HSV",
        MASK_TYPE_GROUND: "Máscara Suelo",
        MASK_TYPE_SKY: "Máscara Cielo",
        MASK_TYPE_GRADIENT_LINEAR: "Grad. Lineal",
        MASK_TYPE_GRADIENT_RADIAL: "Grad. Radial",
    }.get(layer.mask_type, "Ajuste")
    icon_name = {
        MASK_TYPE_BRUSH: "brush",
        MASK_TYPE_LUMA: "sparkles",
        MASK_TYPE_COLOR: "palette",
        MASK_TYPE_GROUND: "mountain",
        MASK_TYPE_SKY: "cloud",
        MASK_TYPE_GRADIENT_LINEAR: "sliders",
        MASK_TYPE_GRADIENT_RADIAL: "target",
    }.get(layer.mask_type, "layers")
    return icon_name, type_tag


def _has_brush_mask_safe(layer: MaskLayer) -> bool:
    if hasattr(layer, "has_brush_mask"):
        return bool(layer.has_brush_mask)
    return getattr(layer, "brush_mask", None) is not None


@dataclass(frozen=True)
class LayerRowLayout:
    """Geometría compartida entre `paint()`, `editorEvent()` y `helpEvent()`."""
    card_rect: QRect
    thumb_primary: QRect
    thumb_mask: Optional[QRect]
    icon_rect: QRect
    title_rect: QRect
    limit_badge_rect: Optional[QRect]
    eye_rect: QRect


def compute_layer_row_layout(
    option_rect: QRect,
    layer: MaskLayer,
    tw: int,
    th: int,
    ico_sz: int,
) -> LayerRowLayout:
    """Calcula rectángulos deterministas para cada zona interactiva de una fila de capa."""
    card = option_rect.adjusted(0, 0, 0, -_ROW_GAP)
    cy = card.top() + card.height() // 2
    x = card.left() + 8  # 3px borde izquierdo + 5px padding

    thumb_w = tw + 2
    thumb_h = th + 2
    thumb_primary = QRect(x, cy - thumb_h // 2, thumb_w, thumb_h)
    x = thumb_primary.right() + 7

    thumb_mask: Optional[QRect] = None
    if getattr(layer, "supports_layer_mask", False):
        thumb_mask = QRect(x, cy - thumb_h // 2, thumb_w, thumb_h)
        x = thumb_mask.right() + 7

    ico_box = ico_sz + 2
    icon_rect = QRect(x, cy - ico_box // 2, ico_box, ico_box)
    x = icon_rect.right() + 7

    eye_w, eye_h = 26, 22
    eye_rect = QRect(card.right() - 4 - eye_w, cy - eye_h // 2, eye_w, eye_h)
    right_limit = eye_rect.left() - 6

    limit_badge_rect: Optional[QRect] = None
    limit_mode = getattr(layer, "limit_mask", "none")
    if layer.mask_type != MASK_TYPE_IMAGE_STARS and limit_mode in (LIMIT_MASK_SKY, LIMIT_MASK_GROUND):
        badge_w, badge_h = 30, 20
        limit_badge_rect = QRect(right_limit - badge_w, cy - badge_h // 2, badge_w, badge_h)
        right_limit = limit_badge_rect.left() - 6

    title_w = max(10, right_limit - x)
    title_rect = QRect(x, card.top() + 2, title_w, max(12, card.height() - 4))
    return LayerRowLayout(
        card_rect=card,
        thumb_primary=thumb_primary,
        thumb_mask=thumb_mask,
        icon_rect=icon_rect,
        title_rect=title_rect,
        limit_badge_rect=limit_badge_rect,
        eye_rect=eye_rect,
    )


class LayerListModel(QAbstractListModel):
    """Modelo Qt ligero que expone la lista `MaskLayersWidget.layers` sin duplicar datos."""

    def __init__(self, layers_getter: Callable[[], List[MaskLayer]], parent=None):
        super().__init__(parent)
        self._layers_getter = layers_getter

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._layers_getter())

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid():
            return None
        layers = self._layers_getter()
        row = index.row()
        if not (0 <= row < len(layers)):
            return None
        layer = layers[row]
        if role == Qt.DisplayRole:
            return layer.name
        if role == ROLE_LAYER:
            return layer
        return None

    def layer_at(self, row: int) -> Optional[MaskLayer]:
        layers = self._layers_getter()
        if 0 <= row < len(layers):
            return layers[row]
        return None

    def notify_reset(self) -> None:
        self.beginResetModel()
        self.endResetModel()

    def notify_row_changed(self, row: int) -> None:
        if 0 <= row < self.rowCount():
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx)

    def notify_all_changed(self) -> None:
        cnt = self.rowCount()
        if cnt > 0:
            self.dataChanged.emit(self.index(0, 0), self.index(cnt - 1, 0))


class LayerItemDelegate(QStyledItemDelegate):
    """Dibuja cada fila de capa con doble miniatura opcional, badge de límite y botón ojo."""

    def __init__(
        self,
        *,
        thumb_spec_getter: Callable[[], Tuple[dict, int, int]],
        domain_colors_getter: Callable[[MaskLayer], Tuple[str, str]],
        thumb_pixmap_getter: Callable[[MaskLayer], QPixmap],
        raster_mask_pixmap_getter: Callable[[MaskLayer], QPixmap],
        selected_layer_id_getter: Callable[[], Optional[str]],
        on_row_clicked: Callable[[int, str], None],
        on_thumb_double_clicked: Callable[[int], None],
        parent=None,
    ):
        super().__init__(parent)
        self._thumb_spec_getter = thumb_spec_getter
        self._domain_colors_getter = domain_colors_getter
        self._thumb_pixmap_getter = thumb_pixmap_getter
        self._raster_mask_pixmap_getter = raster_mask_pixmap_getter
        self._selected_layer_id_getter = selected_layer_id_getter
        self._on_row_clicked = on_row_clicked
        self._on_thumb_double_clicked = on_thumb_double_clicked

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        spec, _, _ = self._thumb_spec_getter()
        return QSize(0, int(spec["row_height"]) + _ROW_GAP)

    def row_layout_for(self, option_rect: QRect, layer: MaskLayer) -> LayerRowLayout:
        spec, tw, th = self._thumb_spec_getter()
        return compute_layer_row_layout(option_rect, layer, tw, th, int(spec["icon_size"]))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        layer: Optional[MaskLayer] = index.data(ROLE_LAYER)
        if layer is None:
            return

        spec, tw, th = self._thumb_spec_getter()
        ico_sz = int(spec["icon_size"])
        title_pt = int(spec["title_pt"])
        layout = compute_layer_row_layout(option.rect, layer, tw, th, ico_sz)

        active_col_str, dim_col_str = self._domain_colors_getter(layer)
        active_col = _parse_css_color(active_col_str)
        dim_col = _parse_css_color(dim_col_str)

        sel_id = self._selected_layer_id_getter()
        is_selected = bool(option.state & QStyle.State_Selected) or (sel_id is not None and layer.id == sel_id)
        is_hovered = bool(option.state & QStyle.State_MouseOver)

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        # 1. Tarjeta de fondo + borde semántico izquierdo (3px)
        card = QRectF(layout.card_rect).adjusted(0.5, 0.5, -0.5, -0.5)
        bg = QColor(BG_CARD_ALT) if is_selected else (QColor(BG_CARD) if is_hovered else QColor(BG_PANEL))
        border = QColor(BORDER_BASE) if is_selected else (QColor(BG_HOVER) if is_hovered else QColor(BG_CARD_ALT))
        left_accent = active_col if (is_selected or is_hovered) else dim_col

        card_path = QPainterPath()
        card_path.addRoundedRect(card, 4.0, 4.0)
        painter.fillPath(card_path, QBrush(bg))
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(card_path)

        painter.save()
        painter.setClipPath(card_path)
        painter.fillRect(QRectF(card.left(), card.top(), 3.0, card.height()), left_accent)
        painter.restore()

        # 2. Miniatura principal (y miniatura secundaria de máscara si supports_layer_mask)
        target = getattr(layer, "active_target", "image")
        pix_primary = self._thumb_pixmap_getter(layer)
        is_img_active = is_selected and (target == "image") if layout.thumb_mask is not None else is_selected
        p_border_col = active_col if is_img_active else (dim_col if layer.enabled else QColor(BG_CARD_HEADER))
        p_border_w = 2.0 if (layout.thumb_mask is not None and is_img_active) else 1.0
        self._draw_thumb_box(painter, layout.thumb_primary, pix_primary, p_border_col, p_border_w, Qt.SolidLine)

        if layout.thumb_mask is not None:
            pix_mask = self._raster_mask_pixmap_getter(layer)
            has_mask = _has_brush_mask_safe(layer)
            is_mask_active = is_selected and (target == "mask")
            m_border_col = (
                QColor(STATUS_INFO)
                if is_mask_active
                else (QColor("#28324a") if (has_mask and layer.enabled) else QColor(BG_INPUT))
            )
            m_border_w = 2.0 if is_mask_active else 1.0
            m_pen_style = Qt.SolidLine if (has_mask or is_mask_active) else Qt.DashLine
            self._draw_thumb_box(painter, layout.thumb_mask, pix_mask, m_border_col, m_border_w, m_pen_style)

        # 3. Icono de tipo
        icon_name, type_tag = _layer_icon_and_tag(layer)
        ico_col_str = active_col_str if layer.enabled else TEXT_MUTED
        pix_ico = get_svg_pixmap(icon_name, color=ico_col_str, size=ico_sz)
        if not pix_ico.isNull():
            ix = layout.icon_rect.left() + (layout.icon_rect.width() - pix_ico.width()) // 2
            iy = layout.icon_rect.top() + (layout.icon_rect.height() - pix_ico.height()) // 2
            painter.drawPixmap(ix, iy, pix_ico)

        # 4. Título + etiqueta [tipo]
        fg_col = QColor(TEXT_PRIMARY if layer.enabled else TEXT_MUTED)
        tag_col = active_col if layer.enabled else QColor(TEXT_MUTED)
        title_font = QFont(option.font)
        title_font.setPointSize(title_pt)
        title_font.setBold(bool(layer.is_system_layer))
        tag_font = QFont(option.font)
        tag_font.setPointSize(max(9, title_pt - 1))
        tag_font.setBold(False)

        tag_text = f"  [{type_tag}]"
        fm_tag = QFontMetrics(tag_font)
        tag_w = fm_tag.horizontalAdvance(tag_text)
        avail_name_w = max(20, layout.title_rect.width() - tag_w)
        fm_title = QFontMetrics(title_font)
        name_elided = fm_title.elidedText(layer.name, Qt.ElideRight, avail_name_w)
        name_w = fm_title.horizontalAdvance(name_elided)

        painter.setFont(title_font)
        painter.setPen(fg_col)
        painter.drawText(
            QRect(layout.title_rect.left(), layout.title_rect.top(), name_w + 2, layout.title_rect.height()),
            Qt.AlignVCenter | Qt.AlignLeft,
            name_elided,
        )

        tag_x = layout.title_rect.left() + name_w
        if tag_x < layout.title_rect.right():
            painter.setFont(tag_font)
            painter.setPen(tag_col)
            painter.drawText(
                QRect(tag_x, layout.title_rect.top(), max(0, layout.title_rect.right() - tag_x), layout.title_rect.height()),
                Qt.AlignVCenter | Qt.AlignLeft,
                tag_text,
            )

        # 5. Badge de límite Cielo/Suelo
        if layout.limit_badge_rect is not None:
            is_sky_lim = getattr(layer, "limit_mask", "none") == LIMIT_MASK_SKY
            lim_col_str = STATUS_INFO if is_sky_lim else STATUS_WARNING
            br = QRectF(layout.limit_badge_rect).adjusted(0.5, 0.5, -0.5, -0.5)
            painter.setBrush(QBrush(QColor(15, 23, 42, 180)))
            painter.setPen(QPen(QColor(lim_col_str), 1.0))
            painter.drawRoundedRect(br, 4.0, 4.0)

            excl_font = QFont(option.font)
            excl_font.setPointSize(10)
            excl_font.setBold(True)
            painter.setFont(excl_font)
            painter.setPen(QColor(STATUS_WARNING))
            painter.drawText(
                QRect(layout.limit_badge_rect.left() + 3, layout.limit_badge_rect.top(), 8, layout.limit_badge_rect.height()),
                Qt.AlignCenter,
                "!",
            )
            pix_lim = get_svg_pixmap("cloud" if is_sky_lim else "mountain", color=lim_col_str, size=12)
            if not pix_lim.isNull():
                lx = layout.limit_badge_rect.left() + 13
                ly = layout.limit_badge_rect.top() + (layout.limit_badge_rect.height() - pix_lim.height()) // 2
                painter.drawPixmap(lx, ly, pix_lim)

        # 6. Botón ojo (visibilidad)
        eye_color_str = TEXT_PRIMARY if layer.enabled else TEXT_MUTED
        pix_eye = get_svg_pixmap("eye" if layer.enabled else "eye_off", color=eye_color_str, size=14)
        if not pix_eye.isNull():
            ex = layout.eye_rect.left() + (layout.eye_rect.width() - pix_eye.width()) // 2
            ey = layout.eye_rect.top() + (layout.eye_rect.height() - pix_eye.height()) // 2
            painter.drawPixmap(ex, ey, pix_eye)

        painter.restore()

    @staticmethod
    def _draw_thumb_box(
        painter: QPainter,
        rect: QRect,
        pix: QPixmap,
        border_col: QColor,
        border_w: float,
        pen_style: Qt.PenStyle,
    ) -> None:
        rf = QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setBrush(QBrush(QColor(BG_CANVAS)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(rf, 3.0, 3.0)
        if pix is not None and not pix.isNull():
            inner = rect.adjusted(1, 1, -1, -1)
            px = inner.left() + (inner.width() - pix.width()) // 2
            py = inner.top() + (inner.height() - pix.height()) // 2
            painter.drawPixmap(px, py, pix)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(border_col, border_w, pen_style))
        painter.drawRoundedRect(rf, 3.0, 3.0)

    def _hit_zone(self, pos: QPoint, option_rect: QRect, layer: MaskLayer) -> str:
        layout = self.row_layout_for(option_rect, layer)
        if layout.eye_rect.contains(pos):
            return "eye"
        if layout.thumb_mask is not None and layout.thumb_mask.contains(pos):
            return "thumb_mask"
        if layout.thumb_primary.contains(pos):
            return "thumb_image" if layout.thumb_mask is not None else "thumb"
        return "row"

    def editorEvent(self, event, model, option: QStyleOptionViewItem, index: QModelIndex) -> bool:
        if not index.isValid():
            return False
        layer: Optional[MaskLayer] = index.data(ROLE_LAYER)
        if layer is None:
            return False

        etype = event.type()
        if etype == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            zone = self._hit_zone(pos, option.rect, layer)
            self._on_row_clicked(index.row(), zone)
            return True

        if etype == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            zone = self._hit_zone(pos, option.rect, layer)
            if zone in ("thumb", "thumb_image", "thumb_mask"):
                self._on_thumb_double_clicked(index.row())
                return True

        return super().editorEvent(event, model, option, index)

    def helpEvent(self, event, view, option: QStyleOptionViewItem, index: QModelIndex) -> bool:
        if event.type() == QEvent.ToolTip and index.isValid():
            layer: Optional[MaskLayer] = index.data(ROLE_LAYER)
            if layer is not None:
                pos = event.pos()
                layout = self.row_layout_for(option.rect, layer)
                tip = ""
                if layout.eye_rect.contains(pos):
                    tip = "Capa visible (clic para ocultar)" if layer.enabled else "Capa oculta (clic para mostrar)"
                elif layout.limit_badge_rect is not None and layout.limit_badge_rect.contains(pos):
                    is_sky = getattr(layer, "limit_mask", "none") == LIMIT_MASK_SKY
                    tip = (
                        "Limitado a: Solo Cielo (Imantar)\nEsta capa no afectará al suelo."
                        if is_sky
                        else "Limitado a: Solo Suelo (Imantar)\nEsta capa no afectará al cielo."
                    )
                elif layout.thumb_mask is not None and layout.thumb_mask.contains(pos):
                    if _has_brush_mask_safe(layer):
                        tip = "Máscara de Capa (B/N).\nHaz clic para seleccionarla y pintar.\nDoble clic para previsualizar."
                    else:
                        tip = "Sin Máscara de Capa.\nHaz clic para añadir una máscara pintable."
                elif layout.thumb_primary.contains(pos):
                    if layout.thumb_mask is not None:
                        if layer.mask_type == MASK_TYPE_IMAGE_STARS:
                            tip = "Contenido de Capa de Estrellas.\nHaz clic para seleccionarlo."
                        elif layer.layer_kind == LAYER_KIND_IMAGE:
                            tip = "Contenido de Imagen Ráster.\nHaz clic para seleccionarlo."
                        else:
                            tip = "Selección Base de la Capa.\nHaz clic para editar sus parámetros o gizmo."
                    else:
                        tip = "Miniatura de capa.\nHaz doble clic para previsualizar la máscara en el lienzo."
                if tip:
                    QToolTip.showText(event.globalPos(), tip, view)
                    return True
                QToolTip.hideText()
        return super().helpEvent(event, view, option, index)


class LayerListView(QListView):
    """QListView con helpers `currentRow`/`setCurrentRow`/`count` compatibles con QListWidget."""

    currentRowChanged = Signal(int)
    hoveredRowChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WA_Hover, True)
        self._hovered_row = -1
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setCursor(Qt.PointingHandCursor)

    def setModel(self, model) -> None:
        old_model = self.model()
        if old_model is not None:
            for sig in (old_model.modelReset, old_model.rowsRemoved):
                try:
                    sig.disconnect(self._clear_hover)
                except (TypeError, RuntimeError):
                    pass
        self._clear_hover()
        super().setModel(model)
        sel = self.selectionModel()
        if sel is not None:
            sel.currentRowChanged.connect(self._emit_current_row_changed)
        if model is not None:
            model.modelReset.connect(self._clear_hover)
            model.rowsRemoved.connect(self._clear_hover)

    def _clear_hover(self, *_args) -> None:
        if self._hovered_row != -1:
            self._hovered_row = -1
            self.hoveredRowChanged.emit(-1)

    def mouseMoveEvent(self, event) -> None:
        idx = self.indexAt(event.position().toPoint())
        row = idx.row() if idx.isValid() else -1
        if row != self._hovered_row:
            self._hovered_row = row
            self.hoveredRowChanged.emit(row)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._clear_hover()
        super().leaveEvent(event)

    def _emit_current_row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self.currentRowChanged.emit(current.row() if current.isValid() else -1)

    def currentRow(self) -> int:
        idx = self.currentIndex()
        return idx.row() if idx.isValid() else -1

    def setCurrentRow(self, row: int) -> None:
        model = self.model()
        if model is None:
            return
        if 0 <= row < model.rowCount():
            self.setCurrentIndex(model.index(row, 0))
        else:
            self.clearSelection()
            self.setCurrentIndex(QModelIndex())

    def count(self) -> int:
        model = self.model()
        return model.rowCount() if model is not None else 0
