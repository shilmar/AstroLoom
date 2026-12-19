"""Tests de verificación para la Parte 5.2a de la auditoría:
- Protección Copy-on-Write de TiledMask256 (sin llamadas espurias a to_dense()).
- Unificación del Split-View de MaskCanvas sobre SplitViewHelper.
"""
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from core.mask_layers import (
    LAYER_KIND_IMAGE,
    MASK_TYPE_BRUSH,
    MASK_TYPE_IMAGE_RASTER,
    MaskLayer,
    apply_all_mask_layers,
    compute_layer_mask,
)
from core.masking import estimate_horizon_angle
from core.tiled_mask import TiledMask256
from gui.canvas import MaskCanvas


def _forbid_to_dense(monkeypatch, tiled: TiledMask256):
    def _boom():
        raise AssertionError("to_dense() no debe invocarse en rutas CoW-safe")
    monkeypatch.setattr(tiled, "to_dense", _boom)


def test_compute_layer_mask_refine_edges_preserves_cow(monkeypatch):
    """refine_edges en compute_layer_mask no debe materializar layer.brush_mask (to_dense)."""
    h, w = 128, 128
    base = np.linspace(0.1, 0.9, h * w * 3, dtype=np.float32).reshape(h, w, 3)

    tiled = TiledMask256(1024, 1024, default_val=0.0)
    tiled.stamp_brush_stroke((200.0, 200.0), (800.0, 800.0), 80.0, 0.5, 1.0, False)

    layer = MaskLayer(
        name="Brush CoW",
        mask_type=MASK_TYPE_BRUSH,
        refine_edges=True,
        refine_strength=0.6,
    )
    layer.set_brush_mask(tiled)
    _forbid_to_dense(monkeypatch, layer.brush_tiled)

    m1 = compute_layer_mask(layer, base)
    assert m1.shape == (h, w)
    assert float(m1.max()) > 0.1

    # Modificar máscara e invalidar versión: debe recalcular sin llamar a to_dense()
    layer.brush_tiled.stamp_brush_stroke((100.0, 900.0), (900.0, 100.0), 100.0, 0.5, 1.0, False)
    layer.invalidate_brush_proxies()
    m2 = compute_layer_mask(layer, base)
    assert not np.allclose(m1, m2)


def test_estimate_horizon_angle_tiled_mask_preserves_cow(monkeypatch):
    """estimate_horizon_angle debe usar extract_region en TiledMask256 sin llamar a to_dense."""
    h, w = 600, 1024
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Horizonte inclinado ~5 grados (pendiente tan(5°) ≈ 0.0875)
    horizon_y = 300.0 + (xx - w / 2.0) * np.tan(np.radians(-5.0))
    dense = (yy < horizon_y).astype(np.float32)
    tiled = TiledMask256.from_dense(dense)
    _forbid_to_dense(monkeypatch, tiled)

    angle = estimate_horizon_angle(sky_mask=tiled)
    assert angle is not None
    assert abs(angle - 5.0) < 0.7


def test_compose_raster_layer_does_not_materialize_brush_mask_eagerly(monkeypatch):
    """compose_mask_layers no debe evaluar layer.brush_mask en getattr(..., default) sobre capas ráster."""
    h, w = 64, 64
    base = np.full((h, w, 3), 0.3, dtype=np.float32)
    raster_img = np.full((h, w, 3), 0.7, dtype=np.float32)
    tiled = TiledMask256(1024, 1024, default_val=1.0)
    layer = MaskLayer(
        name="Ráster CoW",
        layer_kind=LAYER_KIND_IMAGE,
        mask_type=MASK_TYPE_IMAGE_RASTER,
        opacity=0.5,
        image_data=raster_img,
    )
    layer.set_brush_mask(tiled)
    _forbid_to_dense(monkeypatch, layer.brush_tiled)

    out = apply_all_mask_layers(base, [layer])
    assert out.shape == (h, w, 3)
    assert np.allclose(out, 0.5, atol=1e-2)


def test_mask_canvas_split_view_delegates_to_helper(qapp):
    """MaskCanvas delega estado, señales, interacción de ratón y renderizado Split-View a SplitViewHelper."""
    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    canvas.resize(400, 300)
    img_a = np.full((200, 300, 3), 0.2, dtype=np.float32)
    img_b = np.full((200, 300, 3), 0.8, dtype=np.float32)
    canvas.load_image(img_b)
    canvas.set_before_image(img_a)

    toggled_events = []
    pos_events = []
    ori_events = []
    canvas.split_toggled.connect(toggled_events.append)
    canvas.split_position_changed.connect(pos_events.append)
    canvas.split_orientation_changed.connect(ori_events.append)

    canvas.set_split_view_enabled(True)
    assert canvas.split_view_enabled is True
    assert canvas._split_helper.enabled is True
    assert toggled_events == [True]

    canvas.set_split_position(0.35)
    assert pytest.approx(canvas.split_position, abs=1e-4) == 0.35
    assert pytest.approx(canvas._split_helper.position, abs=1e-4) == 0.35
    assert len(pos_events) == 1

    # Cambio de orientación y renderizado CPU sin errores
    assert canvas.toggle_split_orientation() == "horizontal"
    assert canvas.split_orientation == "horizontal"
    assert ori_events == ["horizontal"]
    pix_h = canvas.grab()
    assert not pix_h.isNull()

    assert canvas.toggle_split_orientation() == "vertical"
    pix_v = canvas.grab()
    assert not pix_v.isNull()

    # Arrastre de la cortina con ratón + doble clic para centrar en 0.5
    target_rect, _, _ = canvas.get_render_geometry()
    coord_x = canvas._get_split_screen_coord()
    assert coord_x is not None
    mid_y = target_rect.center().y()

    p_press = QPointF(coord_x, mid_y)
    ev_press = QMouseEvent(
        QEvent.MouseButtonPress,
        p_press,
        p_press,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    canvas.mousePressEvent(ev_press)
    assert canvas.is_dragging_split is True

    new_x = target_rect.x() + target_rect.width() * 0.72
    p_move = QPointF(new_x, mid_y)
    ev_move = QMouseEvent(
        QEvent.MouseMove,
        p_move,
        p_move,
        Qt.NoButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    canvas.mouseMoveEvent(ev_move)
    assert pytest.approx(canvas.split_position, abs=0.02) == 0.72

    ev_release = QMouseEvent(
        QEvent.MouseButtonRelease,
        p_move,
        p_move,
        Qt.LeftButton,
        Qt.NoButton,
        Qt.NoModifier,
    )
    canvas.mouseReleaseEvent(ev_release)
    assert canvas.is_dragging_split is False

    # Doble clic sobre la cortina -> vuelve a 0.5
    coord_x2 = canvas._get_split_screen_coord()
    p_dbl = QPointF(coord_x2, mid_y)
    ev_dbl = QMouseEvent(
        QEvent.MouseButtonDblClick,
        p_dbl,
        p_dbl,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    canvas.mouseDoubleClickEvent(ev_dbl)
    assert pytest.approx(canvas.split_position, abs=1e-4) == 0.5

    # Compatibilidad con asignación directa (usada en ViewerTab)
    canvas.split_view_enabled = False
    assert canvas._split_helper.enabled is False
    canvas.close()
