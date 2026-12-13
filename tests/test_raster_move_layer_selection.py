import os
import sys
import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPixmap

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from gui.tab_developer import DeveloperTab
from core.mask_layers import MaskLayer, MASK_TYPE_IMAGE_RASTER, MASK_TYPE_IMAGE_STARLESS
from tests.conftest import close_widget


def test_raster_move_deactivates_on_layer_switch(qapp):
    tab = DeveloperTab()
    try:
        base_layer = MaskLayer(
            id="test-base-0",
            name="Starless Base",
            mask_type=MASK_TYPE_IMAGE_STARLESS,
        )
        tab.mask_layers_widget.layers.append(base_layer)

        raster_layer = MaskLayer(
            id="test-raster-1",
            name="Capa Raster 1",
            layer_kind="image",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.zeros((100, 100, 3), dtype=np.float32),
        )
        tab.mask_layers_widget.layers.append(raster_layer)
        tab.mask_layers_widget._rebuild_list_items(select_layer_id="test-raster-1")

        tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(True)
        assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is True
        assert tab.canvas.layer_move_active is True

        tab.mask_layers_widget._on_layer_selection_changed(0)

        assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
        assert tab.canvas.layer_move_active is False
    finally:
        close_widget(tab, qapp)


def test_raster_move_deactivates_between_two_raster_layers(qapp):
    tab = DeveloperTab()
    try:
        raster_1 = MaskLayer(
            id="test-raster-1",
            name="Capa Raster 1",
            layer_kind="image",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.zeros((100, 100, 3), dtype=np.float32),
        )
        raster_2 = MaskLayer(
            id="test-raster-2",
            name="Capa Raster 2",
            layer_kind="image",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.zeros((100, 100, 3), dtype=np.float32),
        )
        tab.mask_layers_widget.layers.extend([raster_1, raster_2])
        tab.mask_layers_widget._rebuild_list_items(select_layer_id="test-raster-1")

        tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(True)
        assert tab.canvas.layer_move_active is True

        tab.mask_layers_widget._on_layer_selection_changed(1)

        assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
        assert tab.canvas.layer_move_active is False
    finally:
        close_widget(tab, qapp)


def test_raster_move_deactivates_on_layer_delete(qapp):
    tab = DeveloperTab()
    try:
        raster_layer = MaskLayer(
            id="test-raster-del",
            name="Capa Raster a Eliminar",
            layer_kind="image",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.zeros((100, 100, 3), dtype=np.float32),
        )
        tab.mask_layers_widget.layers.append(raster_layer)
        tab.mask_layers_widget._rebuild_list_items(select_layer_id="test-raster-del")

        tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(True)
        assert tab.canvas.layer_move_active is True

        tab.mask_layers_widget._delete_selected()

        assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
        assert tab.canvas.layer_move_active is False
    finally:
        close_widget(tab, qapp)


def test_raster_move_escape_key_cancels(qapp):
    tab = DeveloperTab()
    try:
        raster_layer = MaskLayer(
            id="test-raster-esc",
            name="Capa Raster Esc",
            layer_kind="image",
            mask_type=MASK_TYPE_IMAGE_RASTER,
            image_data=np.zeros((100, 100, 3), dtype=np.float32),
        )
        tab.mask_layers_widget.layers.append(raster_layer)
        tab.mask_layers_widget._rebuild_list_items(select_layer_id="test-raster-esc")

        tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(True)
        assert tab.canvas.layer_move_active is True

        esc_event = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        tab.keyPressEvent(esc_event)

        assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
        assert tab.canvas.layer_move_active is False
    finally:
        close_widget(tab, qapp)


def test_right_click_zoom_vs_right_drag_in_move_mode(qapp):
    tab = DeveloperTab()
    try:
        canvas = tab.canvas
        canvas.resize(200, 200)
        canvas.base_pixmap = QPixmap(200, 200)

        canvas.set_layer_move_enabled(True)
        assert canvas.layer_move_active is True
        assert canvas.is_zoomed is False

        # Arrastre derecho (> 5 px) NO debe conmutar zoom
        pt0 = QPointF(100.0, 100.0)
        pt1 = QPointF(125.0, 125.0)
        canvas.mousePressEvent(QMouseEvent(QMouseEvent.MouseButtonPress, pt0, pt0, Qt.RightButton, Qt.RightButton, Qt.NoModifier))
        canvas.mouseMoveEvent(QMouseEvent(QMouseEvent.MouseMove, pt1, pt1, Qt.NoButton, Qt.RightButton, Qt.NoModifier))
        canvas.mouseReleaseEvent(QMouseEvent(QMouseEvent.MouseButtonRelease, pt1, pt1, Qt.RightButton, Qt.NoButton, Qt.NoModifier))
        assert canvas.is_zoomed is False

        # Clic derecho sin arrastre alterna a zoomed
        canvas.mousePressEvent(QMouseEvent(QMouseEvent.MouseButtonPress, pt0, pt0, Qt.RightButton, Qt.RightButton, Qt.NoModifier))
        canvas.mouseReleaseEvent(QMouseEvent(QMouseEvent.MouseButtonRelease, pt0, pt0, Qt.RightButton, Qt.NoButton, Qt.NoModifier))
        assert canvas.is_zoomed is True
    finally:
        close_widget(tab, qapp)
