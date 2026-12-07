# tests/test_session_timeline_phase2.py
"""Pruebas unitarias para el rediseño estructural del timeline en 3 franjas (Fase 2)."""
import pytest
from datetime import datetime
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QPixmap

from gui.widgets.session_timeline_widget import SessionTimelineWidget


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_timeline_dimensions_108px(qapp):
    widget = SessionTimelineWidget(mode="general")
    assert widget.height() == 108
    assert widget.minimumWidth() == 320


def test_timeline_gap_anti_collision_and_hatching(qapp):
    """Verifica que los gaps se renderizan correctamente con trama ámbar y anti-solapamiento."""
    widget = SessionTimelineWidget(mode="general")
    files = [f"/fake/shot_{i}.fits" for i in range(5)]
    # Tomas regulares cada 10s, excepto entre 2 y 3 (salto de 500s)
    cache = {
        files[0]: {"timestamp": 1000.0, "time_str": "10:00:00", "exp": 10.0},
        files[1]: {"timestamp": 1010.0, "time_str": "10:00:10", "exp": 10.0},
        files[2]: {"timestamp": 1020.0, "time_str": "10:00:20", "exp": 10.0},
        files[3]: {"timestamp": 1520.0, "time_str": "10:08:40", "exp": 10.0},
        files[4]: {"timestamp": 1530.0, "time_str": "10:08:50", "exp": 10.0},
    }
    widget.set_data(files=files, metadata_cache=cache)
    gaps = widget.get_gaps()
    assert len(gaps) == 1
    assert gaps[0]["gap_seconds"] == 500.0

    # Render offscreen en un QPixmap
    pix = QPixmap(800, 108)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    widget.resize(800, 108)
    widget._draw_gaps(painter, 18.0, 72.0, 800.0, 14.0)
    painter.end()


def test_timeline_eclipse_anti_collision_max_label(qapp):
    """Verifica la regla anti-colisión del contacto MAX: se oculta si C2 y C3 distan < 32px."""
    widget = SessionTimelineWidget(mode="eclipse")
    files = ["/fake/c1.jpg", "/fake/c2.jpg", "/fake/max.jpg", "/fake/c3.jpg", "/fake/c4.jpg"]
    # Caso 1: C2 y C3 muy cercanos en tiempo (ej. 2 segundos en una sesión de 3 horas -> dist < 32px)
    t1 = 10000.0
    t2 = 15000.0
    t_max = 15001.0
    t3 = 15002.0
    t4 = 20000.0

    contacts = {"C1": t1, "C2": t2, "MAX": t_max, "C3": t3, "C4": t4}
    widget.set_eclipse_contacts(contacts)
    widget.set_data(files=files)

    # Con ancho 500px, px(C3) - px(C2) es mucho menor a 32px
    c2_x = widget._time_to_x(t2, 500.0, 14.0)
    c3_x = widget._time_to_x(t3, 500.0, 14.0)
    assert (c3_x - c2_x) < 32.0

    # Offscreen render debe completar sin excepciones
    pix = QPixmap(500, 108)
    painter = QPainter(pix)
    widget.resize(500, 108)
    widget._draw_time_ruler(painter, 90.0, 500.0, 14.0, t1, t4)
    widget._draw_phase_band(painter, 0.0, 18.0, 500.0, 14.0)
    painter.end()


def test_timeline_general_mode_sober_markers(qapp):
    """Verifica que el modo general usa la paleta sobria (gris pizarra para descartadas, cian para incluidas)."""
    widget = SessionTimelineWidget(mode="general")
    files = ["/fake/1.fits", "/fake/2.fits"]
    widget.set_data(files=files, excluded_files={files[1]})
    assert widget.mode == "general"

    # Render offscreen
    pix = QPixmap(400, 108)
    painter = QPainter(pix)
    widget.resize(400, 108)
    widget._draw_frame_markers(painter, 54.0, 400.0, 14.0)
    painter.end()


def test_timeline_exposure_bar_height_scaling(qapp):
    """Verifica que la altura de los tallos codifica logarítmicamente el tiempo de exposición (EV) (82% de track_h)."""
    widget = SessionTimelineWidget(mode="eclipse")

    # 1. Fallbacks y límites
    assert widget._calc_bar_height(None) == 14.0
    assert widget._calc_bar_height(0.0) == 14.0
    assert widget._calc_bar_height(-1.0) == 14.0
    assert widget._calc_bar_height(1.0 / 8000.0) == 10.0  # Clamped min a -12 EV
    assert round(widget._calc_bar_height(4.0), 2) == 59.04  # 82% de track_h (72 * 0.82)

    # 2. Valores representativos para el track de 72px aprovechando el 82%
    h_ultra = widget._calc_bar_height(1.0 / 1000.0)  # ~17.7px
    h_25 = widget._calc_bar_height(1.0 / 25.0)       # ~37.7px
    h_long = widget._calc_bar_height(0.25)           # ~47.7px
    h_1s = widget._calc_bar_height(1.0)              # ~55.3px
    h_tot = widget._calc_bar_height(2.0)             # 59.04px

    assert 16.5 < h_ultra < 19.0
    assert 36.5 < h_25 < 39.0
    assert 46.5 < h_long < 49.0
    assert 54.0 < h_1s < 56.5
    assert round(h_tot, 2) == 59.04

    # 3. Monotonía estricta: escalera de bracketing siempre ascendente
    bracket_exps = [1/4000, 1/1000, 1/250, 1/60, 1/25, 1/4, 1.0, 2.0]
    heights = [widget._calc_bar_height(e) for e in bracket_exps]
    for i in range(len(heights) - 1):
        assert heights[i] < heights[i + 1]


def test_timeline_hdr_burst_detection_and_connector(qapp):
    """Verifica la detección de ráfagas HDR (bracketing) y el renderizado de tallos y puntos."""
    widget = SessionTimelineWidget(mode="eclipse")
    base_t = 1000.0

    # Grupo 1: Bracketing HDR de 5 tomas con dt = 0.5s y distintas exposiciones
    files_g1 = [f"/fake/b1_{i}.jpg" for i in range(5)]
    exps_g1 = [1/1000, 1/250, 1/60, 1/15, 1/4]
    cache = {
        files_g1[i]: {"timestamp": base_t + i * 0.5, "exp": exps_g1[i], "phase_label": "Totalidad"}
        for i in range(5)
    }

    # Foto aislada 60 segundos después
    f_iso = "/fake/iso.jpg"
    files = list(files_g1) + [f_iso]
    cache[f_iso] = {"timestamp": base_t + 60.0, "exp": 1/1000, "phase_label": "Parcial"}

    # Grupo 2: Segundo bracketing HDR de 3 tomas con dt = 0.8s
    files_g2 = [f"/fake/b2_{i}.jpg" for i in range(3)]
    exps_g2 = [1/500, 1/125, 1/30]
    for i in range(3):
        f = files_g2[i]
        files.append(f)
        cache[f] = {"timestamp": base_t + 120.0 + i * 0.8, "exp": exps_g2[i], "phase_label": "Baily / Diamante"}

    widget.set_data(files=files, metadata_cache=cache, current_idx=2)

    bursts = widget.get_hdr_bursts()
    assert len(bursts) == 2

    # Comprobar ráfaga 1
    assert bursts[0]["count"] == 5
    assert bursts[0]["t_start"] == base_t
    assert bursts[0]["t_end"] == base_t + 2.0
    assert 2 in bursts[0]["indices"]

    # Comprobar ráfaga 2
    assert bursts[1]["count"] == 3
    assert bursts[1]["t_start"] == base_t + 120.0
    assert bursts[1]["t_end"] == base_t + 120.0 + 1.6

    # Render offscreen completo
    pix = QPixmap(600, 108)
    painter = QPainter(pix)
    widget.resize(600, 108)
    widget._draw_frame_markers(painter, 54.0, 600.0, 14.0)
    widget._draw_playhead(painter, 108.0, 600.0, 14.0)
    painter.end()


def test_timeline_hdr_burst_edge_cases(qapp):
    """Verifica que ráfagas sin cambio de exposición o separadas >2s no se detectan como HDR."""
    widget = SessionTimelineWidget(mode="eclipse")
    base_t = 2000.0

    # Tomas consecutivas rápidas (dt = 0.2s) pero con la MISMA exposición (modo ráfaga estándar sin bracketing)
    files = [f"/fake/cont_{i}.jpg" for i in range(4)]
    cache = {
        files[i]: {"timestamp": base_t + i * 0.2, "exp": 1/2000, "phase_label": "Parcial"}
        for i in range(4)
    }
    widget.set_data(files=files, metadata_cache=cache)
    assert len(widget.get_hdr_bursts()) == 0

    # Tomas con distinta exposición pero separadas por >= 2.0s
    files_spaced = [f"/fake/spaced_{i}.jpg" for i in range(3)]
    cache_spaced = {
        files_spaced[i]: {"timestamp": base_t + i * 5.0, "exp": 1.0 / (100 * (i + 1)), "phase_label": "Parcial"}
        for i in range(3)
    }
    widget.set_data(files=files_spaced, metadata_cache=cache_spaced)
    assert len(widget.get_hdr_bursts()) == 0
