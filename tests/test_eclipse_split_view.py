import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from tests.conftest import close_widget
from gui.widgets.split_view_helper import SplitViewHelper
from gui.tab_eclipse import EclipseCanvas


def test_split_view_helper_state(qapp):
    helper = SplitViewHelper()
    assert not helper.enabled
    assert helper.orientation == "vertical"
    assert helper.position == 0.5

    # Toggle orientation
    assert helper.toggle_orientation() == "horizontal"
    assert helper.orientation == "horizontal"
    assert helper.toggle_orientation() == "vertical"
    assert helper.orientation == "vertical"

    # Set position clamping
    helper.set_position(1.5)
    assert helper.position == 0.99
    helper.set_position(-0.5)
    assert helper.position == 0.01
    helper.set_position(0.4)
    assert abs(helper.position - 0.4) < 1e-4


def test_split_view_helper_images_and_draw(qapp):
    helper = SplitViewHelper()
    helper.set_enabled(True)

    img_before = np.ones((100, 100, 3), dtype=np.float32) * 0.2
    img_after = np.ones((100, 100, 3), dtype=np.float32) * 0.8

    helper.set_before_image(img_before)
    assert helper.before_pixmap is not None
    assert not helper.before_pixmap.isNull()

    # Create pixmap for after
    qimg_after = QImage(100, 100, QImage.Format_RGB888)
    qimg_after.fill(Qt.white)
    pix_after = QPixmap.fromImage(qimg_after)

    # Test drawing on target QPixmap
    target_pix = QPixmap(100, 100)
    target_pix.fill(Qt.black)
    painter = QPainter(target_pix)
    target_rect = QRectF(0, 0, 100, 100)

    # Vertical draw: left half (<50) must be darker before (0.2 -> ~51), right half (>50) white after (255)
    helper.draw(painter, target_rect, helper.before_pixmap, pix_after)
    painter.end()
    v_img = target_pix.toImage()
    assert v_img.pixelColor(20, 50).red() < 100
    assert v_img.pixelColor(80, 50).red() > 240

    # Horizontal draw: top half (<50) dark before, bottom half (>50) white after (sample away from center pill badge)
    target_pix.fill(Qt.black)
    painter.begin(target_pix)
    helper.toggle_orientation()
    helper.draw(painter, target_rect, helper.before_pixmap, pix_after)
    painter.end()
    h_img = target_pix.toImage()
    assert h_img.pixelColor(10, 20).red() < 100
    assert h_img.pixelColor(10, 80).red() > 240


def test_split_view_helper_mouse_interaction(qapp):
    helper = SplitViewHelper()
    helper.set_enabled(True)
    helper.set_position(0.5)
    target_rect = QRectF(0, 0, 200, 200)

    # Split coord for vertical at 0.5 of width 200 is 100
    coord = helper.get_split_coord(target_rect)
    assert coord == 100.0

    # Hover near split line (x=102)
    handled, cursor = helper.handle_mouse_move(QPoint(102, 50), target_rect)
    assert not handled
    assert cursor == Qt.SplitHCursor

    # Hover far from split line (x=50)
    handled, cursor = helper.handle_mouse_move(QPoint(50, 50), target_rect)
    assert not handled
    assert cursor is None

    # Press on split line (x=100)
    pressed = helper.handle_mouse_press(QPoint(100, 50), target_rect)
    assert pressed
    assert helper.is_dragging

    # Drag to x=150 (rel = 150/200 = 0.75)
    handled, cursor = helper.handle_mouse_move(QPoint(150, 50), target_rect)
    assert handled
    assert abs(helper.position - 0.75) < 1e-3

    # Release
    released = helper.handle_mouse_release()
    assert released
    assert not helper.is_dragging

    # Double click near split line (x=150) resets to 0.5
    dbl_click = helper.handle_mouse_press(QPoint(150, 50), target_rect, is_double_click=True)
    assert dbl_click
    assert helper.position == 0.5
    assert not helper.is_dragging


def test_eclipse_canvas_split_integration(qapp):
    canvas = EclipseCanvas()
    try:
        img_after = np.ones((80, 80, 3), dtype=np.float32)
        img_before = np.zeros((80, 80, 3), dtype=np.float32)

        canvas.set_image(img_after)
        canvas.set_before_image(img_before)
        canvas.set_split_view_enabled(True)
        canvas.set_split_orientation("vertical")

        assert canvas.split_helper.enabled
        assert canvas.split_helper.orientation == "vertical"
        assert canvas.split_helper.before_pixmap is not None

        new_ori = canvas.toggle_split_orientation()
        assert new_ori == "horizontal"
        assert canvas.split_helper.orientation == "horizontal"
    finally:
        close_widget(canvas, qapp)
