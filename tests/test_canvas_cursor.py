import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPainter, QPixmap

from gui.canvas import MaskCanvas
from tests.conftest import close_widget


def _make_canvas(qapp, enable_masking: bool = False) -> MaskCanvas:
    canvas = MaskCanvas(enable_masking=enable_masking, use_gpu_viewport=False)
    canvas.resize(200, 200)
    pix = QPixmap(200, 200)
    pix.fill(Qt.gray)
    canvas.base_pixmap = pix
    canvas.orig_rgb = np.full((200, 200, 3), 0.5, dtype=np.float32)
    return canvas


def _mouse_event(event_type, pos: QPointF, button=Qt.NoButton, buttons=Qt.NoButton):
    return QMouseEvent(event_type, pos, pos, button, buttons, Qt.NoModifier)


def _key_event(event_type, key):
    return QKeyEvent(event_type, key, Qt.NoModifier)


def test_space_pan_cursor_and_ring_with_layer_brush(qapp):
    canvas = _make_canvas(qapp)
    try:
        canvas.set_layer_brush_enabled(True)
        canvas.is_zoomed = True

        # Hover over image shows blank OS cursor + brush hover pos
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(60, 60)))
        assert canvas.cursor().shape() == Qt.BlankCursor
        assert canvas._brush_hover_pos is not None

        # Holding Space switches to OpenHandCursor and stays OpenHandCursor on move
        canvas.keyPressEvent(_key_event(QEvent.KeyPress, Qt.Key_Space))
        assert canvas.cursor().shape() == Qt.OpenHandCursor
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(70, 70)))
        assert canvas.cursor().shape() == Qt.OpenHandCursor

        # Brush ring is not drawn while Space is held in zoom mode
        pix = QPixmap(200, 200)
        pix.fill(Qt.black)
        painter = QPainter(pix)
        canvas._draw_layer_brush_cursor(painter)
        painter.end()
        assert pix.toImage().pixelColor(70, 70).red() == 0

        # Dragging with Space+Left keeps ClosedHandCursor during pan move
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, QPointF(70, 70), Qt.LeftButton, Qt.LeftButton))
        assert canvas.is_panning
        assert canvas.cursor().shape() == Qt.ClosedHandCursor
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(90, 80), Qt.NoButton, Qt.LeftButton))
        assert canvas.cursor().shape() == Qt.ClosedHandCursor

        # Releasing mouse while Space is still held returns to OpenHandCursor
        canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, QPointF(90, 80), Qt.LeftButton, Qt.NoButton))
        assert not canvas.is_panning
        assert canvas.cursor().shape() == Qt.OpenHandCursor

        # Releasing Space restores BlankCursor for layer brush inside image
        canvas.keyReleaseEvent(_key_event(QEvent.KeyRelease, Qt.Key_Space))
        assert canvas.cursor().shape() == Qt.BlankCursor
    finally:
        close_widget(canvas)


def test_split_view_divider_overrides_layer_brush_cursor(qapp):
    canvas = _make_canvas(qapp)
    try:
        canvas.set_layer_brush_enabled(True)
        canvas.set_split_view_enabled(True)
        canvas.set_split_orientation("vertical")
        canvas.set_split_position(0.5)  # x=100

        # Hover off divider -> brush active
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(40, 100)))
        assert canvas.cursor().shape() == Qt.BlankCursor
        assert canvas._brush_hover_pos is not None

        # Hover on divider handle edge (x=112, within 14px) -> split cursor, brush ring cleared
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(112, 100)))
        assert canvas.cursor().shape() == Qt.SplitHCursor
        assert canvas._brush_hover_pos is None

        # Drag divider -> stays SplitHCursor with no brush ring
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, QPointF(100, 100), Qt.LeftButton, Qt.LeftButton))
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(140, 100), Qt.NoButton, Qt.LeftButton))
        assert canvas.cursor().shape() == Qt.SplitHCursor
        assert canvas._brush_hover_pos is None

        # Release on divider keeps SplitHCursor; moving off restores BlankCursor
        canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, QPointF(140, 100), Qt.LeftButton, Qt.NoButton))
        assert canvas.cursor().shape() == Qt.SplitHCursor
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(40, 100)))
        assert canvas.cursor().shape() == Qt.BlankCursor
        assert canvas._brush_hover_pos is not None
    finally:
        close_widget(canvas)


def test_split_view_divider_restores_masking_brush_cursor(qapp):
    canvas = _make_canvas(qapp, enable_masking=True)
    try:
        canvas.set_split_view_enabled(True)
        canvas.set_split_orientation("vertical")
        canvas.set_split_position(0.5)

        assert canvas.cursor().shape() == Qt.BitmapCursor
        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(100, 100)))
        assert canvas.cursor().shape() == Qt.SplitHCursor

        canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, QPointF(40, 100)))
        assert canvas.cursor().shape() == Qt.BitmapCursor
    finally:
        close_widget(canvas)
