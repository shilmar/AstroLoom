"""Tests enfocados para ergonomía de slider fino, hold de historial, hover de máscara e histograma de entrada en curvas."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QStringListModel, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider

from gui.developer.canvas_tools.layer_tools import LayerCanvasToolsMixin
from gui.developer.history_presets import HistoryPresetsMixin
from gui.developer.render_engine import RenderMixin
from gui.widgets.curve_widget import (
    MODE_LUMA_SAT,
    MODE_RGB,
    CurveWidget,
    propagate_histogram_through_lut,
)
from gui.widgets.mask_layers.layer_list_view import LayerListView
from gui.widgets.precision_slider import PrecisionSliderRow, _FineSlider


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _make_mouse_event(ev_type, pos: QPointF, button=Qt.LeftButton, modifiers=Qt.NoModifier):
    return QMouseEvent(ev_type, pos, pos, button, button, modifiers)


def _handle_center(slider: _FineSlider) -> QPointF:
    opt = QStyleOptionSlider()
    slider.initStyleOption(opt)
    rect = slider.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, slider)
    return QPointF(rect.center())


def test_fine_slider_dead_zone_and_shift_precision(qapp):
    row = PrecisionSliderRow("Prueba", min_val=0, max_val=1000, default_val=500)
    row.resize(400, 24)
    row.show()
    qapp.processEvents()
    s: _FineSlider = row.slider

    pressed = []
    released = []
    s.sliderPressed.connect(lambda: pressed.append(True))
    s.sliderReleased.connect(lambda: released.append(True))

    start = _handle_center(s)
    s.mousePressEvent(_make_mouse_event(QEvent.MouseButtonPress, start))
    assert len(pressed) == 1

    # Dentro de la zona muerta (3 px): sin cambio.
    s.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, start + QPointF(3, 0)))
    assert s.value() == 500

    # Primer paso tras zona muerta (5 px): avanza ~1 px, no 5 px.
    s.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, start + QPointF(5, 0)))
    val_5px = s.value()
    assert 500 <= val_5px <= 515

    # Arrastre largo normal vs Shift (1/10): comparar deltas.
    span = s._track_span()
    base_pos = start + QPointF(5, 0)
    delta_px = 60.0
    s.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, base_pos + QPointF(delta_px, 0)))
    normal_delta = s.value() - val_5px
    expected_normal = round((delta_px / span) * 1000.0)
    assert abs(normal_delta - expected_normal) <= 2

    # Activar Shift en mitad del arrastre no provoca salto.
    val_before_shift = s.value()
    shift_start = base_pos + QPointF(delta_px, 0)
    s.mouseMoveEvent(
        _make_mouse_event(QEvent.MouseMove, shift_start, modifiers=Qt.ShiftModifier)
    )
    assert s.value() == val_before_shift

    # Con Shift, 60 px mueven ~1/10 del recorrido normal.
    s.mouseMoveEvent(
        _make_mouse_event(QEvent.MouseMove, shift_start + QPointF(delta_px, 0), modifiers=Qt.ShiftModifier)
    )
    shift_delta = s.value() - val_before_shift
    assert abs(shift_delta - expected_normal * 0.1) <= 2

    # Soltar emite sliderReleased una sola vez.
    s.mouseReleaseEvent(_make_mouse_event(QEvent.MouseButtonRelease, shift_start + QPointF(delta_px, 0)))
    assert len(released) == 1


def test_fine_slider_shift_past_end_no_dead_zone_and_hide_releases(qapp):
    s = _FineSlider(Qt.Horizontal)
    s.setRange(0, 1000)
    s.setValue(950)
    s.resize(300, 24)
    s.show()
    qapp.processEvents()

    released = []
    s.sliderReleased.connect(lambda: released.append(True))

    start = _handle_center(s)
    s.mousePressEvent(_make_mouse_event(QEvent.MouseButtonPress, start))
    # Arrastrar muy pasado del borde derecho.
    far_right = start + QPointF(400, 0)
    s.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, far_right))
    assert s.value() == 1000

    # Activar Shift estando fuera y retroceder inmediatamente debe bajar desde 1000.
    s.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, far_right - QPointF(25, 0), modifiers=Qt.ShiftModifier))
    assert s.value() < 1000

    # Ocultar el slider durante el drag cierra el hold y emite release.
    s.hide()
    assert len(released) == 1
    assert not s._is_held


def test_fine_slider_double_click_resets_once(qapp):
    row = PrecisionSliderRow("Test", min_val=0, max_val=100, default_val=25)
    row.setValue(80)
    resets = []
    row.resetRequested.connect(lambda: resets.append(True))
    row.slider.mouseDoubleClickEvent(_make_mouse_event(QEvent.MouseButtonDblClick, QPointF(10, 10)))
    assert row.value() == 25
    assert len(resets) == 1


def test_undo_debounce_defers_while_slider_held():
    class _Dummy(HistoryPresetsMixin):
        def __init__(self):
            self._is_slider_pressed = True
            self._undo_debounce_timer = MagicMock()
            self.commits = 0

        def _commit_action(self, action_label=None):
            self.commits += 1

    d = _Dummy()
    d._on_undo_debounce_timeout()
    assert d.commits == 0
    d._undo_debounce_timer.start.assert_called_once()

    d._is_slider_pressed = False
    d._on_undo_debounce_timeout()
    assert d.commits == 1


def test_layer_list_view_hover_signal_dedup_and_reset(qapp):
    view = LayerListView()
    model = QStringListModel(["Capa 0", "Capa 1", "Capa 2"])
    view.setModel(model)
    view.resize(200, 180)
    view.show()
    qapp.processEvents()

    events = []
    view.hoveredRowChanged.connect(events.append)

    r0 = view.visualRect(model.index(0, 0)).center()
    r1 = view.visualRect(model.index(1, 0)).center()

    view.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, QPointF(r0), button=Qt.NoButton))
    view.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, QPointF(r0.x() + 2, r0.y()), button=Qt.NoButton))
    view.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, QPointF(r1), button=Qt.NoButton))
    assert events == [0, 1]

    view.leaveEvent(QEvent(QEvent.Leave))
    assert events == [0, 1, -1]

    view.mouseMoveEvent(_make_mouse_event(QEvent.MouseMove, QPointF(r0), button=Qt.NoButton))
    model.setStringList(["Nueva"])
    assert events[-1] == -1


def test_hover_mask_overlay_snapshots_and_restores():
    class _CanvasStub:
        def __init__(self):
            self.show_mask_overlay = True
            self.last_mask_array = np.full((4, 4), 0.25, dtype=np.float32)
            self._mask_overlay_mode = "bicolor"
            self.enable_masking = False
            self.calls = []

        def set_refined_mask(self, arr, mode="bicolor"):
            self.last_mask_array = arr
            self._mask_overlay_mode = mode
            self.calls.append(("set_refined", None if arr is None else float(arr.mean()), mode))

        def set_mask_visible(self, vis):
            self.show_mask_overlay = vis
            self.calls.append(("set_visible", vis))

    class _Host(LayerCanvasToolsMixin):
        def __init__(self):
            self.canvas = _CanvasStub()
            self.current_mask = None

        def _set_mask_overlay_ui_state(self, active):
            pass

    host = _Host()
    prev_mask = host.canvas.last_mask_array
    hover_m = np.full((4, 4), 0.9, dtype=np.float32)

    host._on_layer_hover_mask_requested((hover_m, "ruby"))
    assert host.canvas.last_mask_array is hover_m
    assert host.canvas._mask_overlay_mode == "ruby"
    assert host.canvas.show_mask_overlay is True

    # Al salir del hover, restaura exactamente el estado anterior.
    host._on_layer_hover_mask_requested(None)
    assert host.canvas.last_mask_array is prev_mask
    assert host.canvas._mask_overlay_mode == "bicolor"
    assert host.canvas.show_mask_overlay is True


def test_propagate_histogram_conserves_mass_and_avoids_combing():
    hist = np.zeros(256, dtype=np.float32)
    hist[10:60] = 100.0
    lut = np.clip(np.linspace(0.0, 1.0, 4096, dtype=np.float32) * 2.0, 0.0, 1.0)
    out = propagate_histogram_through_lut(hist, lut)

    assert abs(float(out.sum()) - float(hist.sum())) < 1e-1
    # El tramo estirado [20..118] no debe tener huecos vacíos (sin efecto peine).
    assert np.all(out[22:118] > 0.0)


def test_curve_widget_excludes_clip_bins_and_separates_clipping(qapp):
    w = CurveWidget()
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    img[:32, :, :] = 0.0  # 50% en negro puro (clip en bin 0).
    w.set_histogram_from_image(img, update_clipping=False)

    assert w.hist_data is not None
    # El pico interior (~127) debe normalizarse a 1.0 sin quedar aplastado por el bin 0.
    assert float(np.max(w.hist_data[1:255])) == pytest.approx(1.0, abs=1e-4)
    # update_clipping=False no toca las banderas de recorte.
    assert w.has_shadow_clip is False
    assert w.has_highlight_clip is False

    w.set_clipping_indicators(True, True)
    assert w.has_shadow_clip is True
    assert w.has_highlight_clip is True

    # Al cambiar a Luma vs Sat con curva RGB no identidad, se propaga el histograma.
    rgb_hist = w.hist_data.copy()
    w.points = [(0.0, 0.0), (0.5, 0.8), (1.0, 1.0)]
    w._update_lut()
    w.set_mode(MODE_LUMA_SAT)
    assert w.hist_data is not None
    assert not np.allclose(w.hist_data, rgb_hist)
    w.set_mode(MODE_RGB)


def test_refresh_histograms_uses_pre_curve_input_and_caches(qapp):
    stretch_in = np.full((32, 32, 3), 0.25, dtype=np.float32)
    stretched_out = np.full((32, 32, 3), 0.90, dtype=np.float32)

    class _Host(RenderMixin):
        def __init__(self):
            self.is_zoomed_100 = False
            self._last_rendered_preview = stretched_out
            self._cache_ms_stretch_img = stretch_in
            self._cache_ms_stretch_key = ("k1",)
            self._cache_ms_stretch_sig = ("s1",)
            self.combo_curve_scope = SimpleNamespace(currentIndex=lambda: 0)
            self.proxy_mask = None
            self.live_histogram = MagicMock()
            self.live_histogram.isVisible.return_value = True
            self.live_histogram._has_shadow_clip = False
            self.live_histogram._has_highlight_clip = True
            self.curve_widget = MagicMock()
            self.curve_widget.isVisible.return_value = True

    h = _Host()
    h._refresh_histograms_now()
    # Histograma en vivo usa la salida; CurveWidget usa la entrada pre-curva.
    h.live_histogram.update_from_image.assert_called_once()
    lh_args, lh_kwargs = h.live_histogram.update_from_image.call_args
    assert lh_args[0] is stretched_out
    assert lh_kwargs["mask"] is None
    assert lh_kwargs["mask_available"] is False
    h.curve_widget.set_clipping_indicators.assert_called_with(False, True)
    h.curve_widget.set_histogram_from_image.assert_called_once()
    call_args, call_kwargs = h.curve_widget.set_histogram_from_image.call_args
    assert call_args[0] is stretch_in
    assert call_kwargs["update_clipping"] is False

    # Segunda llamada con misma firma de entrada no recalcula el histograma de curvas.
    h._refresh_histograms_now()
    assert h.curve_widget.set_histogram_from_image.call_count == 1
