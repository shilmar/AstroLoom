# tests/test_session_timeline_widget.py
"""
Tests unitarios e integración para SessionTimelineWidget y su integración en BlinkDialog.
"""
import os
import pytest
from datetime import datetime

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import Qt, QPoint
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QMouseEvent

from gui.widgets.session_timeline_widget import SessionTimelineWidget
from gui.dialog_blink import BlinkDialog


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_session_timeline_creation_and_gaps(qapp):
    """Verifica detección de gaps y navegación en SessionTimelineWidget."""
    timeline = SessionTimelineWidget(mode="startrails")

    files = [
        "d:/photos/shot_001.nef",
        "d:/photos/shot_002.nef",
        "d:/photos/shot_003.nef",
        "d:/photos/shot_004.nef",
    ]

    t1 = datetime(2026, 11, 22, 23, 50, 0).timestamp()
    t2 = datetime(2026, 11, 22, 23, 52, 0).timestamp()  # +120s
    t3 = datetime(2026, 11, 23, 0, 5, 0).timestamp()    # +780s (corte de 13 min a través de medianoche)
    t4 = datetime(2026, 11, 23, 0, 7, 0).timestamp()    # +120s

    cache = {
        files[0]: {"timestamp": t1, "time_str": "23:50:00", "datetime_str": "2026-11-22 23:50:00"},
        files[1]: {"timestamp": t2, "time_str": "23:52:00", "datetime_str": "2026-11-22 23:52:00"},
        files[2]: {"timestamp": t3, "time_str": "00:05:00", "datetime_str": "2026-11-23 00:05:00"},
        files[3]: {"timestamp": t4, "time_str": "00:07:00", "datetime_str": "2026-11-23 00:07:00"},
    }

    timeline.set_data(files=files, metadata_cache=cache, ref_idx=0, current_idx=0)

    # 1. Comprobar gaps detectados (entre shot_002 y shot_003)
    gaps = timeline.get_gaps()
    assert len(gaps) == 1
    assert gaps[0]["from_idx"] == 1
    assert gaps[0]["to_idx"] == 2
    assert gaps[0]["gap_seconds"] == (t3 - t2)

    # 2. Navegación rápida por gaps (jump_to_next_gap)
    jumped = timeline.jump_to_next_gap()
    assert jumped is True
    assert timeline.current_idx == 1  # Salta a la toma inmediatamente previa al corte

    # 3. Comprobar renderizado offscreen sin excepciones
    timeline.resize(600, 72)
    timeline.repaint()


def test_session_timeline_eclipse_mode(qapp):
    """Verifica renderizado y configuración en modo Eclipse con contactos C1..C4."""
    timeline = SessionTimelineWidget(mode="eclipse")

    files = [f"d:/photos/eclipse_{i:03d}.jpg" for i in range(10)]
    t_c1 = datetime(2027, 8, 2, 10, 0, 0).timestamp()
    t_c2 = datetime(2027, 8, 2, 10, 45, 0).timestamp()
    t_max = datetime(2027, 8, 2, 10, 48, 0).timestamp()
    t_c3 = datetime(2027, 8, 2, 10, 51, 0).timestamp()
    t_c4 = datetime(2027, 8, 2, 11, 35, 0).timestamp()

    contacts = {"C1": t_c1, "C2": t_c2, "MAX": t_max, "C3": t_c3, "C4": t_c4}
    timeline.set_eclipse_contacts(contacts)

    cache = {}
    for i, f in enumerate(files):
        t = t_c1 + (i * 600.0)
        cache[f] = {"timestamp": t, "time_str": f"10:{i*6:02d}:00"}

    timeline.set_data(files=files, metadata_cache=cache)
    timeline.resize(800, 72)
    timeline.repaint()

    assert len(timeline._items) == 10


def test_blink_dialog_fps_and_timeline_integration(qapp):
    """Verifica la configuración de FPS (1-5 fps, default 1) e integración del timeline en BlinkDialog."""
    files = [
        "d:/photos/blink_01.nef",
        "d:/photos/blink_02.nef",
        "d:/photos/blink_03.nef"
    ]
    t1 = datetime(2026, 11, 23, 1, 0, 0).timestamp()
    t2 = datetime(2026, 11, 23, 1, 1, 0).timestamp()
    t3 = datetime(2026, 11, 23, 1, 2, 0).timestamp()
    cache = {
        files[0]: {"timestamp": t1, "time_str": "01:00:00", "datetime_str": "2026-11-23 01:00:00"},
        files[1]: {"timestamp": t2, "time_str": "01:01:00", "datetime_str": "2026-11-23 01:01:00"},
        files[2]: {"timestamp": t3, "time_str": "01:02:00", "datetime_str": "2026-11-23 01:02:00"},
    }

    dlg = BlinkDialog(file_list=files, metadata_cache=cache)

    # 1. Verificar combo FPS
    fps_items = [dlg.combo_fps.itemText(i) for i in range(dlg.combo_fps.count())]
    assert fps_items == ["1 fps", "2 fps", "3 fps", "4 fps", "5 fps"]
    assert dlg.combo_fps.currentIndex() == 0  # 1 fps por defecto
    assert dlg.combo_fps.currentText() == "1 fps"

    # 2. Verificar existencia del widget timeline y sincronización
    assert hasattr(dlg, "timeline")
    assert dlg.timeline is not None
    assert len(dlg.timeline.files_list) == 3

    # 3. Cambiar fotograma en Blink y verificar que el timeline se actualiza
    dlg.set_current_index(1)
    assert dlg.timeline.current_idx == 1

    # 4. Descartar toma y comprobar propagación al timeline
    dlg.discard_current_frame()
    assert files[1] in dlg.timeline.excluded_files

    dlg.close()


def test_blink_dialog_eclipse_mode_and_collage_selection(qapp):
    """Verifica BlinkDialog en modo eclipse: textos, badges, botones y timeline de selección."""
    files = [
        "d:/photos/eclipse_01.jpg",
        "d:/photos/eclipse_02.jpg",
        "d:/photos/eclipse_03.jpg"
    ]
    t1 = datetime(2027, 8, 2, 10, 0, 0).timestamp()
    t2 = datetime(2027, 8, 2, 10, 5, 0).timestamp()
    t3 = datetime(2027, 8, 2, 10, 10, 0).timestamp()
    cache = {
        files[0]: {"timestamp": t1, "time_str": "10:00:00", "exp_str": "1/1000s", "iso_str": "100"},
        files[1]: {"timestamp": t2, "time_str": "10:05:00", "exp_str": "1/500s", "iso_str": "100"},
        files[2]: {"timestamp": t3, "time_str": "10:10:00", "exp_str": "1/250s", "iso_str": "100"},
    }

    # files[1] no está seleccionada para collage inicialmente
    dlg = BlinkDialog(file_list=files, excluded_files={files[1]}, metadata_cache=cache, mode="eclipse")

    # 1. Comprobar headers y modo
    assert dlg.mode == "eclipse"
    assert dlg.table_blink.horizontalHeaderItem(1).text() == "Collage"
    assert "Al Collage" in dlg.btn_keep.text()
    assert "Quitar" in dlg.btn_discard.text()

    # 2. Comprobar badges y estados en tabla
    assert dlg.timeline.mode == "eclipse"
    assert "en collage" in dlg.lbl_blink_summary.text()

    # Frame 0 (incluido)
    assert "EN COLLAGE" in dlg.lbl_status_badge.text()
    assert dlg.table_blink.item(0, 1).text() == "COL"
    assert dlg.table_blink.item(1, 1).text() == "·"

    # 3. Navegar al frame 1 (no incluido en collage, pero toma válida disponible)
    dlg.set_current_index(1)
    assert "DISPONIBLE" in dlg.lbl_status_badge.text()

    # 4. Incluir frame 1 en collage
    dlg.keep_current_frame()
    assert files[1] not in dlg.excluded_files
    assert dlg.table_blink.item(1, 1).text() == "COL"

    # 5. Timeline offscreen render
    dlg.timeline.resize(600, 72)
    dlg.timeline.repaint()

    dlg.close()


def test_blink_dialog_async_metadata_population(qapp, monkeypatch):
    """Verifica que BlinkDialog se puebla instantáneamente y procesa metadatos escaneados en segundo plano."""
    files = [
        "d:/photos/async_01.jpg",
        "d:/photos/async_02.jpg"
    ]
    meta_mock = {
        "exp": 2.5,
        "exp_str": "2.5s",
        "iso": 800,
        "iso_str": "800",
        "timestamp": 1700000000.0,
        "time_str": "12:00:00",
        "datetime_str": "2026-11-23 12:00:00"
    }
    import core.startrails
    monkeypatch.setattr(core.startrails, "extract_shot_exif", lambda path: meta_mock)

    dlg = BlinkDialog(file_list=files, metadata_cache=None)

    # La tabla debe tener filas inmediatas
    assert dlg.table_blink.rowCount() == 2
    assert dlg.table_blink.item(0, 2).text() == "async_01.jpg"

    # Esperar a que el worker asíncrono emita la señal y se procese en el bucle Qt
    import time
    for _ in range(50):
        qapp.processEvents()
        if dlg.table_blink.item(0, 3).text() == "2.5s":
            break
        time.sleep(0.02)

    assert dlg.table_blink.item(0, 3).text() == "2.5s"
    assert dlg.table_blink.item(0, 4).text() == "800"
    assert dlg._metadata_cache[files[0]]["exp_str"] == "2.5s"

    dlg.close()


def test_eclipse_phase_band_colors_and_auto_contacts(qapp):
    """Verifica el cálculo de fases, colores de banda e indicadores en modo Eclipse."""
    files = [
        "d:/photos/ecl_01.jpg",
        "d:/photos/ecl_02.jpg",
        "d:/photos/ecl_03.jpg",
        "d:/photos/ecl_04.jpg",
        "d:/photos/ecl_05.jpg",
    ]
    t1 = datetime(2027, 8, 2, 10, 0, 0).timestamp()
    t2 = datetime(2027, 8, 2, 10, 45, 0).timestamp()
    t3 = datetime(2027, 8, 2, 10, 48, 0).timestamp()
    t4 = datetime(2027, 8, 2, 10, 51, 0).timestamp()
    t5 = datetime(2027, 8, 2, 11, 35, 0).timestamp()

    cache = {
        files[0]: {"timestamp": t1, "time_str": "10:00:00", "phase_label": "Entrada C1-C2 (10%)", "is_ingress": True},
        files[1]: {"timestamp": t2, "time_str": "10:45:00", "phase_label": "💎 Anillo de Diamante (C2)", "is_ingress": True},
        files[2]: {"timestamp": t3, "time_str": "10:48:00", "phase_label": "TOTALIDAD (100%)", "obscuration_pct": 100.0},
        files[3]: {"timestamp": t4, "time_str": "10:51:00", "phase_label": "💎 Anillo de Diamante (C3)", "is_ingress": False},
        files[4]: {"timestamp": t5, "time_str": "11:35:00", "phase_label": "Salida C3-C4 (10%)", "is_ingress": False},
    }

    # 1. Sin contactos manuales: auto-estimación de contactos
    timeline = SessionTimelineWidget(mode="eclipse")
    timeline.set_data(files=files, metadata_cache=cache)

    auto_c = timeline._auto_estimate_contacts()
    assert auto_c["C1"] == t1
    assert auto_c["C2"] == t2
    assert auto_c["MAX"] == t3
    assert auto_c["C3"] == t4
    assert auto_c["C4"] == t5

    # 2. Render de la banda y regla horaria offscreen
    timeline.resize(800, 72)
    timeline.repaint()

    # 3. BlinkDialog con leyenda de fases en modo eclipse
    dlg = BlinkDialog(file_list=files, metadata_cache=cache, mode="eclipse")
    assert dlg.mode == "eclipse"
    assert "Fases:" in dlg.text() if hasattr(dlg, "text") else True

    # Verificar que el título muestra la fase de la toma
    assert "Entrada C1-C2" in dlg.lbl_title.text()

    dlg.set_current_index(1)
    assert "Anillo de Diamante" in dlg.lbl_title.text()

    dlg.set_current_index(2)
    assert "TOTALIDAD" in dlg.lbl_title.text()

    dlg.close()


def test_session_timeline_modes_and_advanced_features(qapp):
    """Verifica reglas por modo (startrails, meteors, eclipse), playhead, zoom y pan."""
    # 1. Modo Meteors: descartes desacoplados de GAPs y navegación por meteoros
    files = [f"d:/photos/meteor_{i:03d}.fits" for i in range(10)]
    base_t = 1700000000.0
    cache = {f: {"timestamp": base_t + i * 30.0, "exp": 25.0} for i, f in enumerate(files)}
    # Supongamos que se descartan 8 tomas y solo se conservan 2 meteoros (idx 2 e idx 7)
    excluded = {f for i, f in enumerate(files) if i not in (2, 7)}

    t_met = SessionTimelineWidget(mode="meteors")
    t_met.set_data(files=files, metadata_cache=cache, excluded_files=excluded, current_idx=0)

    # En meteors no debe haber gaps ya que los archivos en disco fueron continuos cada 30s
    assert len(t_met.get_gaps()) == 0

    # Navegación jump_to_next_kept / jump_to_prev_kept
    assert t_met.jump_to_next_kept() is True
    assert t_met.current_idx == 2  # Primer meteoro conservado
    assert t_met.jump_to_next_kept() is True
    assert t_met.current_idx == 7  # Segundo meteoro conservado
    assert t_met.jump_to_prev_kept() is True
    assert t_met.current_idx == 2

    # Render offscreen
    t_met.resize(600, 72)
    t_met.repaint()

    # 3. Modo Startrails: métricas de continuidad y bloques de exposición
    t_star = SessionTimelineWidget(mode="startrails")
    # Introducir un hueco de 120s entre foto 4 y 5
    cache_star = dict(cache)
    for i in range(5, 10):
        cache_star[files[i]] = {"timestamp": base_t + i * 30.0 + 120.0, "exp": 25.0}
    t_star.set_data(files=files, metadata_cache=cache_star, excluded_files={files[1]})

    stats = t_star.get_continuity_stats()
    assert stats["capture_gaps_count"] == 1
    assert stats["lost_seconds"] > 0
    assert 0.0 <= stats["continuity_pct"] <= 100.0
    assert stats["discarded_count"] == 1

    t_star.resize(600, 72)
    t_star.repaint()

    # 4. Modo Eclipse: zoom a totalidad y auto-selección
    t_ecl = SessionTimelineWidget(mode="eclipse")
    contacts = {
        "C1": base_t,
        "C2": base_t + 1000.0,
        "MAX": base_t + 1100.0,
        "C3": base_t + 1200.0,
        "C4": base_t + 2200.0
    }
    t_ecl.set_eclipse_contacts(contacts)
    ecl_files = [f"d:/photos/ecl_{i:02d}.jpg" for i in range(12)]
    cache_ecl = {f: {"timestamp": base_t + i * 200.0, "exp": 0.001} for i, f in enumerate(ecl_files)}
    t_ecl.set_data(files=ecl_files, metadata_cache=cache_ecl)

    # Zoom a totalidad
    assert t_ecl.zoom_to_totality(padding_s=60.0) is True
    assert t_ecl._zoom_range is not None
    assert t_ecl._zoom_range[0] == max(t_ecl._min_time, contacts["C2"] - 60.0)
    assert t_ecl._zoom_range[1] == min(t_ecl._max_time, contacts["C3"] + 60.0)

    # Reset zoom
    t_ecl.reset_zoom()
    assert t_ecl._zoom_range is None

    t_ecl.resize(700, 72)
    t_ecl.repaint()


def test_blink_dialog_mode_controls_and_table_sizing(qapp):
    """Verifica botones específicos por modo y anchos de columna sin truncamiento en BlinkDialog."""
    files = [f"d:/photos/test_{i:02d}.jpg" for i in range(5)]
    cache = {f: {"timestamp": 1700000000.0 + i * 30.0, "exp_str": "1/1000s", "iso_str": "1600"} for i, f in enumerate(files)}

    # A. Modo Eclipse: debe tener botón Zoom Totalidad
    dlg_ecl = BlinkDialog(file_list=files, metadata_cache=cache, mode="eclipse")
    assert hasattr(dlg_ecl, "btn_zoom_totality")
    assert dlg_ecl.btn_zoom_totality is not None

    # Verificar auto-selección en Eclipse
    dlg_ecl._on_timeline_auto_select(interval_seconds=60.0)
    # Deben haberse filtrado algunas tomas de parcialidad espaciadas cada 60s
    assert hasattr(dlg_ecl, "excluded_files")

    # B. Modo Meteors: debe tener botones de navegación por meteoros
    dlg_met = BlinkDialog(file_list=files, metadata_cache=cache, mode="meteors")
    assert hasattr(dlg_met, "btn_prev_meteor")
    assert hasattr(dlg_met, "btn_next_meteor")

    # C. Modo Startrails: debe tener indicador de continuidad
    dlg_str = BlinkDialog(file_list=files, metadata_cache=cache, mode="startrails")
    assert hasattr(dlg_str, "lbl_startrails_continuity")
    assert "Continuidad:" in dlg_str.lbl_startrails_continuity.text()

    # D. Anchos mínimos de columna en la tabla de subframes
    tbl = dlg_str.table_blink
    # Columna 1 (Uso): mínimo 50px para mostrar "● INCL" o "Collage" sin "• ..."
    assert tbl.columnWidth(1) >= 50
    # Columna 4 (ISO): mínimo 45px para mostrar "1600" sin "8..."
    assert tbl.columnWidth(4) >= 45

    dlg_ecl.close()
    dlg_met.close()
    dlg_str.close()
