"""Tests de verificación para la Parte 5.2c de la auditoría:
- Desacoplamiento de herramientas/overlays de dominio en MaskCanvas:
  DustSpotTool, BgSampleTool, MeteorOverlayPlugin y register_tool_plugin().
"""
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from gui.canvas import (
    BgSampleTool,
    CanvasToolPlugin,
    DustSpotTool,
    MaskCanvas,
    MeteorOverlayPlugin,
)
from tests.conftest import close_widget


def _mouse(etype, pt: QPointF, button=Qt.LeftButton, buttons=Qt.LeftButton):
    return QMouseEvent(etype, pt, pt, button, buttons, Qt.NoModifier)


def test_dust_spot_tool_plugin_lifecycle_and_render(qapp):
    """DustSpotTool añade, arrastra, elimina manchas de polvo y se desactiva mutuamente con DBE."""
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    try:
        canvas.resize(400, 300)
        canvas.load_image(np.full((200, 300, 3), 0.3, dtype=np.float32))
        assert isinstance(canvas._dust_tool, DustSpotTool)

        changed = []
        canvas.dust_spots_changed.connect(lambda: changed.append(len(canvas.dust_spots)))

        canvas.set_bg_sample_mode(True)
        assert canvas.bg_sample_mode is True
        canvas.set_dust_spot_mode(True)
        assert canvas.dust_spot_mode is True
        assert canvas.bg_sample_mode is False

        target_rect, _, _ = canvas.get_render_geometry()
        p1 = target_rect.center()
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, p1, Qt.LeftButton, Qt.LeftButton))
        assert len(canvas.get_dust_spots()) == 1
        assert changed[-1] == 1

        # Arrastrar la mota recién creada
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, p1, Qt.LeftButton, Qt.LeftButton))
        assert canvas._dust_dragging_idx == 0
        p2 = QPointF(p1.x() + 40.0, p1.y() - 20.0)
        canvas.mouseMoveEvent(_mouse(QEvent.MouseMove, p2, Qt.NoButton, Qt.LeftButton))
        canvas.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, p2, Qt.LeftButton, Qt.NoButton))
        assert canvas._dust_dragging_idx is None
        assert canvas.dust_spots[0]["x"] > 0.55

        # Pintar overlay sin errores
        assert not canvas.grab().isNull()

        # Borrar con clic derecho
        s_pt = canvas._norm_img_to_widget(canvas.dust_spots[0]["x"], canvas.dust_spots[0]["y"])
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, s_pt, Qt.RightButton, Qt.RightButton))
        assert len(canvas.get_dust_spots()) == 0
    finally:
        close_widget(canvas, qapp)


def test_bg_sample_tool_plugin_ground_guard_and_render(qapp):
    """BgSampleTool respeta la máscara de suelo, permite arrastrar/borrar y dibuja cajas DBE."""
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    try:
        canvas.resize(400, 300)
        canvas.load_image(np.full((200, 300, 3), 0.2, dtype=np.float32))
        assert isinstance(canvas._bg_sample_tool, BgSampleTool)

        # Mitad superior cielo (1.0), mitad inferior suelo (0.0)
        mask = np.zeros((200, 300), dtype=np.float32)
        mask[:100, :] = 1.0
        canvas.last_mask_array = mask

        canvas.set_bg_sample_mode(True)
        canvas.set_bg_sample_box_size(31)
        assert canvas.bg_sample_box_size == 31

        target_rect, _, _ = canvas.get_render_geometry()
        pt_ground = QPointF(target_rect.center().x(), target_rect.top() + target_rect.height() * 0.8)
        pt_sky = QPointF(target_rect.center().x(), target_rect.top() + target_rect.height() * 0.25)

        # Suelo rechazado
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, pt_ground, Qt.LeftButton, Qt.LeftButton))
        assert len(canvas.get_bg_samples()) == 0

        # Cielo aceptado
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, pt_sky, Qt.LeftButton, Qt.LeftButton))
        assert len(canvas.get_bg_samples()) == 1

        assert not canvas.grab().isNull()

        # Borrar con clic derecho
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, pt_sky, Qt.RightButton, Qt.RightButton))
        assert len(canvas.get_bg_samples()) == 0
    finally:
        close_widget(canvas, qapp)


def test_meteor_overlay_and_custom_tool_plugin(qapp):
    """MeteorOverlayPlugin renderiza cápsulas + radiante (dentro/fuera) y register_tool_plugin despacha eventos."""
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    try:
        canvas.resize(400, 300)
        canvas.load_image(np.full((200, 300, 3), 0.1, dtype=np.float32))
        assert isinstance(canvas._meteor_overlay, MeteorOverlayPlugin)

        canvas.set_highlight_reticle((40, 40), (140, 100), label="M1")
        canvas.set_multi_highlight_reticles([{"start_pt": (10, 20), "end_pt": (90, 60), "label": "M2"}])
        canvas.set_radiant_overlay((150, 80), rays=[{"radiant_pt": (150, 80), "target_pt": (40, 40)}])
        assert not canvas.grab().isNull()

        # Radiante fuera de encuadre (flecha en borde)
        canvas.set_radiant_overlay((-200, -150), rays=[{"radiant_pt": (-200, -150), "target_pt": (100, 100)}])
        assert not canvas.grab().isNull()

        canvas.clear_highlight_reticle()
        canvas.clear_multi_highlight_reticles()
        canvas.clear_radiant_overlay()
        assert canvas.highlight_streak is None
        assert canvas.highlight_streaks_multi == []
        assert canvas.radiant_point is None

        # Plugin personalizado registrado dinámicamente
        calls = []

        class DummyPlugin(CanvasToolPlugin):
            active = True

            def on_mouse_press(self, c, ev):
                calls.append("press")
                return True

            def draw(self, c, painter):
                calls.append("draw")

        canvas.register_tool_plugin(DummyPlugin())
        target_rect, _, _ = canvas.get_render_geometry()
        canvas.mousePressEvent(_mouse(QEvent.MouseButtonPress, target_rect.center()))
        canvas.grab()
        assert "press" in calls
        assert "draw" in calls
    finally:
        close_widget(canvas, qapp)
