"""Tests enfocados para Scopes (Waveform/Parade/Vectorscopio + ponderación por máscara) y Pinned RGB Readouts."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from core.histogram import compute_scopes
from gui.canvas.readouts import (
    format_readout_text,
    hit_test_readout,
    is_in_before_half,
    norm_img_to_widget,
    sample_readout_pixel,
)
from gui.widgets.live_histogram import LiveRGBHistogramWidget


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_mask_ones_equals_unweighted_for_all_scopes():
    rng = np.random.default_rng(42)
    img = rng.uniform(0.0, 1.0, size=(64, 96, 3)).astype(np.float32)
    ones = np.ones((64, 96), dtype=np.float32)

    for mode in ("rgb", "waveform", "parade", "vectorscope"):
        a = compute_scopes(img, mode=mode, mask=None)
        b = compute_scopes(img, mode=mode, mask=ones)
        np.testing.assert_allclose(a["hist_r"], b["hist_r"], atol=1e-6)
        np.testing.assert_allclose(a["hist_g"], b["hist_g"], atol=1e-6)
        np.testing.assert_allclose(a["hist_b"], b["hist_b"], atol=1e-6)
        np.testing.assert_allclose(a["hist_lum"], b["hist_lum"], atol=1e-6)
        assert a["has_shadow_clip"] == b["has_shadow_clip"]
        assert a["has_highlight_clip"] == b["has_highlight_clip"]
        if mode in ("waveform", "parade"):
            np.testing.assert_allclose(a["waveform"], b["waveform"], atol=1e-5)
        if mode == "vectorscope":
            np.testing.assert_allclose(a["vectorscope"], b["vectorscope"], atol=1e-5)


def test_mask_zeros_produces_empty_scopes_without_nan():
    img = np.full((32, 48, 3), 0.5, dtype=np.float32)
    zeros = np.zeros((32, 48), dtype=np.float32)

    for mode in ("rgb", "waveform", "parade", "vectorscope"):
        res = compute_scopes(img, mode=mode, mask=zeros)
        assert not res["has_shadow_clip"]
        assert not res["has_highlight_clip"]
        assert np.all(res["hist_r"] == 0.0)
        assert np.all(np.isfinite(res["hist_r"]))
        if mode in ("waveform", "parade"):
            assert np.all(res["waveform"] == 0.0)
        if mode == "vectorscope":
            assert np.all(res["vectorscope"] == 0.0)


def test_weighted_faint_feather_does_not_light_interior_vectorscope():
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[:, :32] = (0.8, 0.2, 0.2)  # rojo a la izquierda
    img[:, 32:] = (0.1, 0.2, 0.9)  # azul a la derecha
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[:, :32] = 1.0
    mask[0, 32] = 1.0 / 255.0  # 1 solo píxel de pluma tenue en el lado azul

    res = compute_scopes(img, mode="vectorscope", mask=mask)
    vs = res["vectorscope"]
    # El lado azul (Cb > 0, Cr < 0) NO debe iluminarse por un píxel de pluma 1/255.
    # Vectorscope: x=Cb+0.5, y=0.5-Cr -> azul cae en cuadrante inferior-derecho (y>104, x>104).
    blue_quad = vs[110:, 110:]
    assert float(blue_quad.sum()) == 0.0


def test_weighted_clip_floor_preserves_clip_flag():
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    img[0, 0] = (0.0, 0.0, 0.0)  # un solo píxel en clip negro
    mask = np.ones((64, 64), dtype=np.float32)
    mask[0, 0] = 1.0 / 255.0
    res = compute_scopes(img, mode="rgb", mask=mask)
    assert res["has_shadow_clip"] is True
    assert res["has_highlight_clip"] is False


def test_waveform_ramp_and_vectorscope_color_direction():
    grad = np.zeros((32, 256, 3), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    grad[:, :, :] = ramp[np.newaxis, :, np.newaxis]
    wf = compute_scopes(grad, mode="waveform")["waveform"]
    assert wf[0, 0, 0] > 0.0
    assert wf[0, 255, 255] > 0.0
    assert wf[0, 0, 255] == 0.0

    # Imagen roja pura debe aterrizar en Cr > 0 (mitad superior del vectorscopio: y < mid).
    red_img = np.zeros((32, 32, 3), dtype=np.float32)
    red_img[:, :, 0] = 1.0
    vs = compute_scopes(red_img, mode="vectorscope")["vectorscope"]
    ys, xs = np.nonzero(vs > 0.0)
    assert ys.size > 0
    assert float(ys.mean()) < 104.0


def test_live_histogram_widget_switches_modes_and_paints(qapp):
    w = LiveRGBHistogramWidget()
    w.resize(280, 142)
    img = np.random.default_rng(7).uniform(0.0, 1.0, size=(64, 96, 3)).astype(np.float32)
    mask = np.ones((64, 96), dtype=np.float32)
    changes = []
    w.scopeChanged.connect(lambda: changes.append(w.scope_mode()))

    for mode in ("waveform", "parade", "vectorscope", "rgb"):
        w.set_scope_mode(mode)
        w.update_from_image(img, mask=mask, mask_available=True)
        pm = w.grab()
        assert not pm.isNull()

    w.set_mask_weighted(True)
    w.update_from_image(img, mask=mask, mask_available=True)
    assert w.is_mask_weighted() is True
    assert len(changes) == 5


def test_sample_readout_picks_pixel_nearest_mean():
    # Parche 3x3: 8 píxeles en 0.2 y 1 outlier en 1.0 -> la media ~0.29, el más cercano es 0.2 exacto.
    img = np.full((5, 5, 3), 0.2, dtype=np.float32)
    img[2, 2] = (1.0, 1.0, 1.0)
    s = sample_readout_pixel(img, 0.5, 0.5, radius=1)
    assert s is not None
    assert s[:3] == pytest.approx((0.2, 0.2, 0.2), abs=1e-5)
    assert s[3] == pytest.approx(0.2, abs=1e-5)
    assert "R:51" in format_readout_text(s, "rgb_l", 0)
    assert format_readout_text(s, "l", 0) == "#1 L:51"
    assert "0.200" in format_readout_text(s, "lin", 0)


def test_readout_geometry_hit_test_and_split_hide(qapp):
    pm = QPixmap(200, 100)
    canvas = SimpleNamespace(
        base_pixmap=pm,
        is_zoomed=False,
        external_zoom_handler=False,
        external_crop_rect=None,
        external_full_shape=None,
        split_view_enabled=False,
        _split_helper=SimpleNamespace(orientation="vertical", position=0.5),
        _pinned_readouts=[{"id": 1, "u": 0.25, "v": 0.5}, {"id": 2, "u": 0.75, "v": 0.5}],
        _readout_display_mode="rgb_l",
        get_render_geometry=lambda: (QRectF(10.0, 20.0, 400.0, 200.0), QRectF(0.0, 0.0, 200.0, 100.0), 2.0),
    )

    p1 = norm_img_to_widget(canvas, 0.25, 0.5)
    p2 = norm_img_to_widget(canvas, 0.75, 0.5)
    assert p1 == QPointF(110.0, 120.0)
    assert p2 == QPointF(310.0, 120.0)
    assert hit_test_readout(canvas, p1) == 0
    assert hit_test_readout(canvas, p2) == 1

    # En split view vertical al 50%, p1 está en la mitad 'Antes' y se oculta para hit-test.
    canvas.split_view_enabled = True
    assert is_in_before_half(canvas, p1) is True
    assert is_in_before_half(canvas, p2) is False
    assert hit_test_readout(canvas, p1) is None
    assert hit_test_readout(canvas, p2) == 1
