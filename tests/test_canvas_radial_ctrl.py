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
    from tests.conftest import close_widget
    canvas = MaskCanvas(enable_masking=True)
    try:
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
    finally:
        close_widget(canvas, qapp)


def test_radial_zoom_100_external_crop_hit_test_and_drag(qapp):
    """En Zoom 1:1 externo los tiradores y radios deben usar full_shape y no el tamaño del mosaico."""
    from tests.conftest import close_widget
    canvas = MaskCanvas(enable_masking=True)
    try:
        canvas.external_zoom_handler = True
        canvas.resize(400, 300)
        # Sensor completo portrait 1000x2000; recorte 1:1 landscape 400x300 centrado en (500, 1000)
        mosaic = np.ones((300, 400, 3), dtype=np.float32) * 0.5
        canvas.is_zoomed = True
        canvas.set_external_crop((300, 850, 700, 1150), (2000, 1000), sensor_center=(500.0, 1000.0))
        canvas.load_image(mosaic)

        layer = MaskLayer(
            id="rad_z",
            name="Radial Zoom",
            mask_type=MASK_TYPE_GRADIENT_RADIAL,
            radial_center=(0.5, 0.5),
            radial_radius_x=0.10,   # 100 px en sensor 1000px
            radial_radius_y=0.05,   # 100 px en sensor 2000px
            radial_angle=0.0,
        )
        canvas.set_active_gradient_layer(layer)

        # Tirador rx en 0.5 + 0.10 = 0.60 (a +100 px del centro), NO +40 px del mosaico
        pos_rx_full = canvas._norm_img_to_widget(0.60, 0.50)
        assert pos_rx_full is not None
        assert canvas._hit_test_gradient_gizmo(pos_rx_full) == "rx"

        pos_rx_wrong_crop = canvas._norm_img_to_widget(0.54, 0.50)
        assert pos_rx_wrong_crop is not None
        assert canvas._hit_test_gradient_gizmo(pos_rx_wrong_crop) is None

        # Ctrl+drag ry en Zoom 1:1 mantiene círculo en píxeles de sensor completo (rx * 1000 == ry * 2000)
        canvas._gradient_dragging_handle = "ry"
        pos_ry_new = canvas._norm_img_to_widget(0.50, 0.56)
        assert pos_ry_new is not None
        canvas.mouseMoveEvent(_make_move_event(pos_ry_new, Qt.KeyboardModifier.ControlModifier))
        assert layer.radial_radius_y == pytest.approx(0.06, abs=1e-2)
        assert layer.radial_radius_x == pytest.approx(layer.radial_radius_y * 2.0, abs=1e-4)
    finally:
        close_widget(canvas, qapp)


def test_radial_panel_sliders_and_stars_mask_preview(qapp):
    """Los sliders Semieje X/Y actualizan radial_radius_x/y y Capa de Estrellas emite su máscara espacial."""
    from core.mask_layers import MASK_TYPE_IMAGE_STARS, SCOPE_TARGET_STARS, LAYER_KIND_IMAGE
    from gui.widgets.mask_layers.mask_definition_panels import MaskDefinitionWidget

    base = np.full((64, 64, 3), 0.4, dtype=np.float32)
    stars = np.zeros((64, 64, 3), dtype=np.float32)
    stars[10, 10] = 0.8

    rad_layer = MaskLayer(
        id="r1",
        name="Grad. Radial",
        mask_type=MASK_TYPE_GRADIENT_RADIAL,
        radial_radius_x=0.40,
        radial_radius_y=0.22,
    )
    stars_layer = MaskLayer(
        id="s1",
        name="Estrellas",
        layer_kind=LAYER_KIND_IMAGE,
        mask_type=MASK_TYPE_IMAGE_STARS,
        target_scope=SCOPE_TARGET_STARS,
        is_system_layer=True,
    )
    stars_mask = np.zeros((64, 64), dtype=np.float32)
    stars_mask[:32, :] = 1.0
    stars_layer.set_brush_mask(stars_mask)

    current = [rad_layer]
    from tests.conftest import close_widget
    panel = MaskDefinitionWidget()
    try:
        panel.set_getters(
            img_getter=lambda: base,
            stars_getter=lambda: stars,
            layers_getter=lambda: [rad_layer, stars_layer],
            selected_layer_getter=lambda: current[0],
        )
        panel.update_for_layer(rad_layer)
        assert panel.slider_rad_rx.value() == 40
        assert panel.slider_rad_ry.value() == 22

        panel.slider_rad_rx.setValue(55)
        panel.slider_rad_ry.setValue(18)
        assert rad_layer.radial_radius_x == pytest.approx(0.55)
        assert rad_layer.radial_radius_y == pytest.approx(0.18)

        emitted = []
        panel.preview_mask_requested.connect(emitted.append)
        current[0] = stars_layer
        panel.update_for_layer(stars_layer)
        panel.btn_preview_mask.setChecked(True)
        assert emitted and emitted[-1] is not None
        # Toda la zona de cielo (no solo los píxeles de estrellas) debe mostrarse en la máscara
        assert float(np.mean(emitted[-1][:30, :])) > 0.99
        assert float(np.mean(emitted[-1][34:, :])) < 0.01
    finally:
        close_widget(panel, qapp)
