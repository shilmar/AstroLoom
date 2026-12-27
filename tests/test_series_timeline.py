# tests/test_series_timeline.py
"""
Tests unitarios para la integración de timestamps, manejo de cruce de medianoche,
datos de línea de tiempo y detección de gaps en SeriesFilesTableWidget.
"""
import os
import pytest
from datetime import datetime

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from gui.widgets.series_table_widget import SeriesFilesTableWidget, TimeTableWidgetItem, MetadataScanWorker


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_time_table_widget_item_cross_midnight(qapp):
    """Verifica que TimeTableWidgetItem compara por timestamp UserRole y no por string."""
    item1 = TimeTableWidgetItem("23:55:00")
    # Epoch timestamp para 2026-11-22 23:55:00
    ts1 = datetime(2026, 11, 22, 23, 55, 0).timestamp()
    item1.setData(Qt.UserRole, ts1)

    item2 = TimeTableWidgetItem("00:05:00")
    # Epoch timestamp para 2026-11-23 00:05:00 (10 minutos después)
    ts2 = datetime(2026, 11, 23, 0, 5, 0).timestamp()
    item2.setData(Qt.UserRole, ts2)

    # En string: "00:05:00" < "23:55:00" (falso orden cronológico)
    # Con TimeTableWidgetItem: item1 < item2 debe ser True
    assert item1 < item2
    assert not (item2 < item1)


def test_series_table_timeline_and_gaps(qapp):
    """Verifica la extracción de timeline, roles de celda y detección de gaps en SeriesFilesTableWidget."""
    widget = SeriesFilesTableWidget(mode="lights")

    files = [
        "d:/photos/frame_001.nef",
        "d:/photos/frame_002.nef",
        "d:/photos/frame_003.nef",
        "d:/photos/frame_004.nef",
    ]

    # Simular metadatos de tomas que cruzan la medianoche y tienen un gap
    t1 = datetime(2026, 11, 22, 23, 55, 0).timestamp()
    t2 = datetime(2026, 11, 22, 23, 57, 0).timestamp()  # +120s
    t3 = datetime(2026, 11, 23, 0, 1, 0).timestamp()    # +240s (cruce de medianoche)
    t4 = datetime(2026, 11, 23, 2, 0, 0).timestamp()    # +7140s (gap por nubes / batería)

    metadata_cache = {
        files[0]: {
            "exp": 30.0, "exp_str": "30s", "iso": 1600, "iso_str": "1600",
            "timestamp": t1, "time_str": "23:55:00", "datetime_str": "2026-11-22 23:55:00"
        },
        files[1]: {
            "exp": 30.0, "exp_str": "30s", "iso": 1600, "iso_str": "1600",
            "timestamp": t2, "time_str": "23:57:00", "datetime_str": "2026-11-22 23:57:00"
        },
        files[2]: {
            "exp": 30.0, "exp_str": "30s", "iso": 1600, "iso_str": "1600",
            "timestamp": t3, "time_str": "00:01:00", "datetime_str": "2026-11-23 00:01:00"
        },
        files[3]: {
            "exp": 30.0, "exp_str": "30s", "iso": 1600, "iso_str": "1600",
            "timestamp": t4, "time_str": "02:00:00", "datetime_str": "2026-11-23 02:00:00"
        },
    }

    widget.set_metadata_cache(metadata_cache)
    widget.set_files(files)

    # 1. Verificar get_timestamp y get_datetime_str
    assert widget.get_timestamp(files[0]) == t1
    assert widget.get_timestamp(files[2]) == t3
    assert widget.get_datetime_str(files[2]) == "2026-11-23 00:01:00"

    # 2. Verificar datos de celda de la tabla
    row_t3 = files.index(files[2])
    time_item = widget.table.item(row_t3, widget.col_time)
    assert time_item is not None
    assert time_item.text() == "00:01:00"
    assert time_item.data(Qt.UserRole) == t3
    assert time_item.data(Qt.UserRole + 1) == "2026-11-23 00:01:00"

    # 3. Verificar get_timeline_data
    timeline = widget.get_timeline_data()
    assert len(timeline) == 4
    assert timeline[0]["timestamp"] == t1
    assert timeline[2]["timestamp"] == t3
    assert timeline[2]["is_active"] is True

    # 4. Verificar detección de gaps
    # Entre tomas nominales hay ~120s a 240s; entre t3 y t4 hay >7000s
    gaps = widget.detect_time_gaps(gap_multiplier=2.5)
    assert len(gaps) == 1
    assert gaps[0]["from_idx"] == 2
    assert gaps[0]["to_idx"] == 3
    assert gaps[0]["gap_seconds"] == (t4 - t3)


def test_sort_by_time_cross_midnight(qapp):
    """Verifica que sort_by_time ordena cronológicamente respetando el cambio de día."""
    widget = SeriesFilesTableWidget(mode="lights")

    # Archivos introducidos en orden no cronológico (ej: cámara reseteó contador)
    files = [
        "d:/photos/IMG_0001.JPG",  # del día 23 a las 00:10
        "d:/photos/IMG_9999.JPG",  # del día 22 a las 23:50
    ]

    t_day2 = datetime(2026, 11, 23, 0, 10, 0).timestamp()
    t_day1 = datetime(2026, 11, 22, 23, 50, 0).timestamp()

    metadata_cache = {
        files[0]: {"timestamp": t_day2, "time_str": "00:10:00", "datetime_str": "2026-11-23 00:10:00"},
        files[1]: {"timestamp": t_day1, "time_str": "23:50:00", "datetime_str": "2026-11-22 23:50:00"},
    }

    widget.set_metadata_cache(metadata_cache)
    widget.set_files(files)

    # Llamar a ordenación cronológica continua
    widget.sort_by_time(ascending=True)

    # Debe colocar primero IMG_9999.JPG (23:50) y luego IMG_0001.JPG (00:10)
    assert widget.files_list[0] == files[1]
    assert widget.files_list[1] == files[0]


def test_metadata_scan_worker_parallel(qapp):
    """Verifica que MetadataScanWorker procesa concurrentemente con 2 workers."""
    paths = [f"test_photo_{i:03d}.jpg" for i in range(6)]
    meta_batch = {
        p: {"exposure_time": 10.0, "iso": 800, "timestamp": 1000.0 + i * 15}
        for i, p in enumerate(paths)
    }

    results = []
    def on_progress(curr, total, path, meta):
        results.append((curr, total, path, meta))

    worker = MetadataScanWorker(paths=paths, meta_batch=meta_batch, max_workers=2)
    worker.progress.connect(on_progress)
    worker.run()

    assert len(results) == 6
    assert all(r[1] == 6 for r in results)
    processed_paths = {r[2] for r in results}
    assert processed_paths == set(paths)
    for r in results:
        assert r[3]["iso"] == 800
        assert r[3]["exp"] == 10.0


def test_metadata_scan_worker_cancellation(qapp):
    """Verifica que la cancelación cooperativa detiene el escaneo en vuelo y pre-ejecución."""
    # Pre-ejecución
    paths = [f"cancel_photo_{i:03d}.jpg" for i in range(20)]
    worker = MetadataScanWorker(paths=paths, max_workers=2)
    worker.cancel()
    assert worker._is_cancelled is True

    results = []
    worker.progress.connect(lambda c, t, p, m: results.append(p))
    worker.run()
    assert len(results) == 0

    # En vuelo: cancelar justo al recibir el primer progreso
    worker2 = MetadataScanWorker(paths=paths, max_workers=1)
    seen = []

    def _on_prog(curr, total, path, meta):
        seen.append(path)
        worker2.cancel()

    worker2.progress.connect(_on_prog)
    worker2.run()
    assert 1 <= len(seen) < len(paths), f"Se esperaba detener antes de {len(paths)}, procesó {len(seen)}"

