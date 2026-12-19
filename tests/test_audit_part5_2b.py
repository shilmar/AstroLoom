"""Tests de verificación para la Parte 5.2b de la auditoría:
- Migración de MaskLayersWidget.list_layers a QListView + LayerListModel + LayerItemDelegate.
- Hit-testing por zonas (ojo, miniatura base, miniatura máscara +M, doble clic) sin destruir widgets.
"""
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QListView, QStyleOptionViewItem

from core.mask_layers import (
    LAYER_KIND_IMAGE,
    LIMIT_MASK_GROUND,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARS,
    MaskLayer,
)
from gui.widgets.mask_layers import LayerItemDelegate, LayerListModel, LayerListView
from gui.widgets.mask_layers_widget import MaskLayersWidget
from tests.conftest import close_widget


def _mouse_event(etype, pt: QPointF):
    return QMouseEvent(etype, pt, pt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)


def test_layer_list_uses_model_delegate_without_row_widgets(qapp):
    """MaskLayersWidget usa QListView + QAbstractListModel + QStyledItemDelegate y pinta S/M/L sin errores."""
    w = MaskLayersWidget()
    try:
        w.resize(360, 500)
        assert isinstance(w.list_layers, QListView)
        assert isinstance(w.list_layers, LayerListView)
        assert isinstance(w._layer_model, LayerListModel)
        assert isinstance(w._layer_delegate, LayerItemDelegate)

        l_stars = MaskLayer(name="Estrellas", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARS, is_system_layer=True)
        l_grad = MaskLayer(name="Grad Sky", mask_type=MASK_TYPE_GRADIENT_LINEAR, limit_mask=LIMIT_MASK_SKY)
        l_brush = MaskLayer(name="Pincel", mask_type=MASK_TYPE_BRUSH, limit_mask=LIMIT_MASK_GROUND, enabled=False)
        l_raster = MaskLayer(name="Corona", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_RASTER, blend_mode="screen")
        l_base = MaskLayer(name="Fondo", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_BASE, is_system_layer=True)

        w.layers = [l_stars, l_grad, l_brush, l_raster, l_base]
        w._rebuild_list_items(select_layer_id=l_grad.id)

        assert w.list_layers.count() == 5
        assert w.list_layers.currentRow() == 1
        assert w.get_selected_layer().id == l_grad.id

        # Renderizar en los 3 modos de miniatura (S, M, L)
        for mode in ("S", "M", "L"):
            w.set_thumbnail_size_mode(mode)
            pix = w.list_layers.grab()
            assert not pix.isNull()
    finally:
        close_widget(w, qapp)


def test_layer_delegate_hit_zones_and_no_model_reset_on_click(qapp):
    """Clic en ojo, miniatura base, miniatura máscara (+M), fila y doble clic funcionan sin modelReset."""
    w = MaskLayersWidget()
    try:
        w.resize(360, 480)
        w.set_getters(img_getter=lambda: np.zeros((120, 180, 3), dtype=np.float32))

        l_grad = MaskLayer(name="Gradiente", mask_type=MASK_TYPE_GRADIENT_LINEAR, limit_mask=LIMIT_MASK_SKY)
        l_brush = MaskLayer(name="Pincel", mask_type=MASK_TYPE_BRUSH)
        w.layers = [l_grad, l_brush]
        w._rebuild_list_items(select_layer_id=l_grad.id)

        resets = []
        w._layer_model.modelReset.connect(lambda: resets.append(1))

        opt = QStyleOptionViewItem()
        opt.rect = QRect(0, 0, 340, w._layer_delegate.sizeHint(opt, w._layer_model.index(0, 0)).height())

        # 1. Clic en miniatura de máscara (+M) de la fila 0 -> crea TiledMask256 y cambia active_target a 'mask'
        lay0 = w._layer_delegate.row_layout_for(opt.rect, l_grad)
        assert lay0.thumb_mask is not None
        assert not l_grad.has_brush_mask
        assert w._layer_delegate.editorEvent(
            _mouse_event(QEvent.MouseButtonPress, QPointF(lay0.thumb_mask.center())),
            w._layer_model,
            opt,
            w._layer_model.index(0, 0),
        )
        assert l_grad.has_brush_mask
        assert l_grad.active_target == "mask"
        assert resets == []

        # 2. Clic en miniatura primaria -> vuelve a active_target == 'image'
        assert w._layer_delegate.editorEvent(
            _mouse_event(QEvent.MouseButtonPress, QPointF(lay0.thumb_primary.center())),
            w._layer_model,
            opt,
            w._layer_model.index(0, 0),
        )
        assert l_grad.active_target == "image"
        assert resets == []

        # 3. Clic en el botón ojo -> alterna visibilidad sin modelReset
        assert l_grad.enabled is True
        assert w._layer_delegate.editorEvent(
            _mouse_event(QEvent.MouseButtonPress, QPointF(lay0.eye_rect.center())),
            w._layer_model,
            opt,
            w._layer_model.index(0, 0),
        )
        assert l_grad.enabled is False
        assert resets == []

        # 4. Clic en el cuerpo de la fila 1 -> selecciona fila 1 sin modelReset
        lay1 = w._layer_delegate.row_layout_for(opt.rect, l_brush)
        assert w._layer_delegate.editorEvent(
            _mouse_event(QEvent.MouseButtonPress, QPointF(lay1.title_rect.center())),
            w._layer_model,
            opt,
            w._layer_model.index(1, 0),
        )
        assert w.list_layers.currentRow() == 1
        assert w.get_selected_layer().id == l_brush.id
        assert resets == []

        # 5. Doble clic en miniatura -> alterna btn_preview_mask
        before_checked = w.btn_preview_mask.isChecked()
        assert w._layer_delegate.editorEvent(
            _mouse_event(QEvent.MouseButtonDblClick, QPointF(lay1.thumb_primary.center())),
            w._layer_model,
            opt,
            w._layer_model.index(1, 0),
        )
        assert w.btn_preview_mask.isChecked() is (not before_checked)

        # 6. select_layer_by_id / select_layer_by_type no resetean el modelo
        assert w.select_layer_by_id(l_grad.id) is True
        assert w.list_layers.currentRow() == 0
        assert w.select_layer_by_type(MASK_TYPE_BRUSH) is True
        assert w.list_layers.currentRow() == 1
        assert resets == []
    finally:
        close_widget(w, qapp)
