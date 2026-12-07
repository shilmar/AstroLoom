import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from core.mask_layers import MASK_TYPE_GRADIENT_RADIAL, MaskLayer
from gui.canvas import MaskCanvas


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def _make_move_event(pos: QPointF, modifiers: Qt.KeyboardModifier) -> QMouseEvent:
    return QMouseEvent(
        QEvent.Type.MouseMove,
        pos,
        pos,
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        modifiers,
    )


def test_radial_resize_ctrl_keeps_perfect_circle(qapp):
    canvas = MaskCanvas(enable_masking=True)
    canvas.resize(400, 200)
    # Imagen rectangular 200x100 (aspect = 2.0) para verificar compensación de aspecto
    img = np.ones((100, 200, 3), dtype=np.float32) * 0.5
    canvas.load_image(img)

    layer = MaskLayer(
        id="rad1",
        name="Radial",
        mask_type=MASK_TYPE_GRADIENT_RADIAL,
        radial_center=(0.5, 0.5),
        radial_radius_x=0.25,
        radial_radius_y=0.35,
        radial_angle=0.0,
    )
    canvas.set_active_gradient_layer(layer)

    # Arrastrar tirador rx con Ctrl pulsado -> rx * 200 == ry * 100
    canvas._gradient_dragging_handle = "rx"
    pos_rx = canvas._norm_img_to_widget(0.70, 0.50)
    assert pos_rx is not None
    canvas.mouseMoveEvent(_make_move_event(pos_rx, Qt.KeyboardModifier.ControlModifier))
    assert layer.radial_radius_x == pytest.approx(0.20, abs=1e-2)
    assert layer.radial_radius_y == pytest.approx(layer.radial_radius_x * 2.0, abs=1e-4)

    # Arrastrar tirador ry con Ctrl pulsado -> rx * 200 == ry * 100
    canvas._gradient_dragging_handle = "ry"
    pos_ry = canvas._norm_img_to_widget(0.50, 0.80)
    assert pos_ry is not None
    canvas.mouseMoveEvent(_make_move_event(pos_ry, Qt.KeyboardModifier.ControlModifier))
    assert layer.radial_radius_y == pytest.approx(0.30, abs=1e-2)
    assert layer.radial_radius_x == pytest.approx(layer.radial_radius_y * 0.5, abs=1e-4)

    # Sin Ctrl, arrastrar rx modifica solo rx y deja ry intacto
    ry_before = layer.radial_radius_y
    canvas._gradient_dragging_handle = "rx"
    pos_free = canvas._norm_img_to_widget(0.85, 0.50)
    assert pos_free is not None
    canvas.mouseMoveEvent(_make_move_event(pos_free, Qt.KeyboardModifier.NoModifier))
    assert layer.radial_radius_x == pytest.approx(0.35, abs=1e-2)
    assert layer.radial_radius_y == pytest.approx(ry_before, abs=1e-6)
