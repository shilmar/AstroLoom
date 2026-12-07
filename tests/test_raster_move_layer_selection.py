import os
import sys
import numpy as np
import pytest
from PySide6.QtCore import Qt, QPoint, QPointF
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from gui.tab_developer import DeveloperTab
from core.mask_layers import MaskLayer, MASK_TYPE_IMAGE_RASTER, MASK_TYPE_IMAGE_STARLESS


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_raster_move_deactivates_on_layer_switch(qapp):
    tab = DeveloperTab()
    
    # Capa base 0
    base_layer = MaskLayer(
        id="test-base-0",
        name="Starless Base",
        mask_type=MASK_TYPE_IMAGE_STARLESS,
    )
    tab.mask_layers_widget.layers.append(base_layer)

    # Añadir capa ráster en pos 1
    raster_layer = MaskLayer(
        id="test-raster-1",
        name="Capa Raster 1",
        layer_kind="image",
        mask_type=MASK_TYPE_IMAGE_RASTER,
        image_data=np.zeros((100, 100, 3), dtype=np.float32),
    )
    tab.mask_layers_widget.layers.append(raster_layer)
    tab.mask_layers_widget._rebuild_list_items(select_layer_id="test-raster-1")
    
    # Activar mover y redimensionar
    tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(True)
    assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is True
    assert tab.canvas.layer_move_active is True
    
    # Cambiar de capa a la primera capa (Starless Base en fila 0)
    tab.mask_layers_widget._on_layer_selection_changed(0)
    
    assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
    assert tab.canvas.layer_move_active is False


def test_raster_move_deactivates_between_two_raster_layers(qapp):
    tab = DeveloperTab()
    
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
    
    # Cambiar a la capa raster 2 (fila 1)
    tab.mask_layers_widget._on_layer_selection_changed(1)
    
    assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
    assert tab.canvas.layer_move_active is False


def test_raster_move_deactivates_on_layer_delete(qapp):
    tab = DeveloperTab()
    
    # Añadir capa ráster
    raster_layer = MaskLayer(
        id="test-raster-del",
        name="Capa Raster a Eliminar",
        layer_kind="image",
        mask_type=MASK_TYPE_IMAGE_RASTER,
        image_data=np.zeros((100, 100, 3), dtype=np.float32),
    )
    tab.mask_layers_widget.layers.append(raster_layer)
    tab.mask_layers_widget._rebuild_list_items(select_layer_id="test-raster-del")
    
    # Activar mover y redimensionar
    tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(True)
    assert tab.canvas.layer_move_active is True
    
    # Eliminar la capa
    tab.mask_layers_widget._delete_selected()
    
    assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
    assert tab.canvas.layer_move_active is False


def test_raster_move_escape_key_cancels(qapp):
    tab = DeveloperTab()
    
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
    
    # Enviar Escape key
    esc_event = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    tab.keyPressEvent(esc_event)
    
    assert tab.mask_layers_widget.grp_transform.btn_toggle_move.isChecked() is False
    assert tab.canvas.layer_move_active is False


def test_right_click_zoom_in_move_mode(qapp):
    tab = DeveloperTab()
    canvas = tab.canvas
    pix = QPixmap(200, 200)
    canvas.base_pixmap = pix
    
    canvas.set_layer_move_enabled(True)
    assert canvas.layer_move_active is True
    assert canvas.is_zoomed is False
    
    # Clic derecho sin arrastrar: press y release en el mismo punto
    pt = QPointF(100.0, 100.0)
    press_ev = QMouseEvent(QMouseEvent.MouseButtonPress, pt, pt, Qt.RightButton, Qt.RightButton, Qt.NoModifier)
    canvas.mousePressEvent(press_ev)
    
    release_ev = QMouseEvent(QMouseEvent.MouseButtonRelease, pt, pt, Qt.RightButton, Qt.NoButton, Qt.NoModifier)
    canvas.mouseReleaseEvent(release_ev)
    
    # Debe haber alternado a zoomed!
    assert canvas.is_zoomed is True
