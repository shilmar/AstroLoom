import os
import sys
import tempfile
import numpy as np
import tifffile
import cv2
import pytest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.startrails import generate_startrail
from core.log_hub import log_hub
from gui.tab_startrails import StartrailsTab


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_startrails_generation_timing_traces():
    """Verifica que generate_startrail registre las trazas de tiempo de generación y fases."""
    with tempfile.TemporaryDirectory() as temp_dir:
        files = []
        for i in range(3):
            fp = os.path.join(temp_dir, f"frame_{i}.tif")
            img = np.full((64, 64, 3), 0.2 * (i + 1), dtype=np.float32)
            tifffile.imwrite(fp, img, photometric="rgb")
            files.append(fp)

        log_hub.clear()
        progress_msgs = []

        def on_prog(pct, msg):
            progress_msgs.append((pct, msg))

        final_img, video_path = generate_startrail(
            files=files,
            mode="lighten",
            progress_callback=on_prog
        )

        assert final_img is not None
        assert final_img.shape == (64, 64, 3)

        # Verificar que el callback final incluye el tiempo en segundos
        assert len(progress_msgs) > 0
        final_pct, final_msg = progress_msgs[-1]
        assert final_pct == 100
        assert "finalizada en" in final_msg
        assert "s" in final_msg

        # Verificar trazas en log_hub
        logs = [msg for _, mod, msg in log_hub.get_history() if mod == "Startrails"]
        assert any("GENERACIÓN STARTRAILS" in msg for msg in logs)
        assert any("STARTRAILS RENDIMIENTO" in msg for msg in logs)
        assert any("I/O y Carga" in msg for msg in logs)
        assert any("Acumulación Cielo" in msg for msg in logs)


def test_startrails_streak_detection_timing_traces():
    """Verifica que la detección y supresión de trazas registre tiempos individuales y acumulados."""
    with tempfile.TemporaryDirectory() as temp_dir:
        files = []
        for i in range(3):
            fp = os.path.join(temp_dir, f"frame_{i}.tif")
            img = np.zeros((120, 120, 3), dtype=np.float32)
            if i == 1:
                # Simular traza brillante de satélite
                cv2.line(img, (10, 10), (100, 100), (1.0, 1.0, 1.0), 2)
            tifffile.imwrite(fp, img, photometric="rgb")
            files.append(fp)

        log_hub.clear()
        final_img, _ = generate_startrail(
            files=files,
            mode="lighten",
            suppress_streaks=True,
            streak_sensitivity=0.8
        )

        assert final_img is not None
        logs = [msg for _, mod, msg in log_hub.get_history() if mod == "Startrails"]
        # Debe haber registrado la detección y supresión de la traza con tiempo en ms
        assert any("DETECCIÓN TRAZAS" in msg and "ms" in msg for msg in logs)
        assert any("Detección y Supresión Trazas" in msg for msg in logs)


def test_startrails_gui_horizon_detection_timing(qapp):
    """Verifica que la detección de suelo/horizonte en StartrailsTab registre la duración."""
    tab = StartrailsTab()
    test_img = np.zeros((80, 80, 3), dtype=np.float32)
    # Mitad superior clara (cielo) y mitad inferior oscura (suelo)
    test_img[:40, :] = 0.8
    test_img[40:, :] = 0.1
    tab.canvas.load_image(test_img)

    log_hub.clear()
    tab._run_ai_mask_startrails(force_algorithmic=True)

    assert tab.current_mask is not None
    logs = [msg for _, mod, msg in log_hub.get_history() if mod == "Startrails"]
    assert any("DETECCIÓN HORIZONTE" in msg and "s" in msg for msg in logs)


def test_startrails_calibration_with_flats_and_darks():
    """Verifica que la calibración con darks y flats corrija el viñeteo y registre métricas."""
    from core.startrails import build_master_flat, build_master_dark

    with tempfile.TemporaryDirectory() as temp_dir:
        # Generar tomas light con viñeteo simulado
        files = []
        h, w = 60, 60
        y, x = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((x - w/2)**2 + (y - h/2)**2)
        max_dist = np.sqrt((w/2)**2 + (h/2)**2)
        # Viñeteo: 1.0 en el centro, 0.5 en esquinas
        vignette_profile = 1.0 - 0.5 * (dist_from_center / max_dist)
        vignette_3d = np.repeat(vignette_profile[..., np.newaxis], 3, axis=2).astype(np.float32)

        for i in range(2):
            fp = os.path.join(temp_dir, f"frame_{i}.tif")
            base = np.full((h, w, 3), 0.4, dtype=np.float32) * vignette_3d
            tifffile.imwrite(fp, base, photometric="rgb")
            files.append(fp)

        # Generar dark (ruido térmico offset 0.05)
        darks = []
        for i in range(2):
            dp = os.path.join(temp_dir, f"dark_{i}.tif")
            d_img = np.full((h, w, 3), 0.05, dtype=np.float32)
            tifffile.imwrite(dp, d_img, photometric="rgb")
            darks.append(dp)

        # Generar flats (perfil de viñeteo)
        flats = []
        for i in range(2):
            flp = os.path.join(temp_dir, f"flat_{i}.tif")
            tifffile.imwrite(flp, vignette_3d, photometric="rgb")
            flats.append(flp)

        # Probar build_master_flat directamente
        m_flat = build_master_flat(flats)
        assert m_flat is not None
        assert m_flat.shape == (h, w, 3)
        # Media de cada canal debe estar normalizada a ~1.0
        for ch in range(3):
            assert abs(float(np.mean(m_flat[:, :, ch])) - 1.0) < 1e-3

        # Ejecutar generación completa con calibración
        final_img, _, metrics = generate_startrail(
            files=files,
            mode="lighten",
            dark_files=darks,
            flat_files=flats,
            return_metrics=True
        )

        assert final_img is not None
        assert "t_flat" in metrics
        assert "t_dark" in metrics


def test_startrails_gui_tabs_and_calibration_lists(qapp):
    """Verifica la navegación por pestañas (Lights/Darks/Flats) y las acciones de calibración."""
    tab = StartrailsTab()

    # Comprobar pestañas unificadas
    assert tab.tabs_files.count() == 3
    assert tab.tabs_files.tabText(0) == "Lights"
    assert tab.tabs_files.tabText(1) == "Darks"
    assert tab.tabs_files.tabText(2) == "Flats"

    # En Lights, los botones REF y Blink deben estar visibles
    tab.tabs_files.setCurrentIndex(0)
    assert not tab.btn_set_ref.isHidden()
    assert not tab.btn_blink.isHidden()

    # En Darks, se deben ocultar botones específicos de Lights
    tab.tabs_files.setCurrentIndex(1)
    assert tab.btn_set_ref.isHidden()
    assert tab.btn_blink.isHidden()

    # Añadir darks
    tab.add_darks_files(["/fake/path/dark1.tif", "/fake/path/dark2.tif"])
    assert len(tab.dark_files) == 2
    assert tab.table_darks.rowCount() == 2
    assert tab.table_darks.columnCount() == 4

    # Añadir flats
    tab.tabs_files.setCurrentIndex(2)
    assert tab.btn_set_ref.isHidden()
    tab.add_flats_files(["/fake/path/flat1.tif", "/fake/path/flat2.tif"])
    assert len(tab.flat_files) == 2
    assert tab.table_flats.rowCount() == 2
    assert tab.table_flats.columnCount() == 5

    # Borrado individual en flats
    tab.table_widget_flats.remove_file("/fake/path/flat1.tif")
    assert len(tab.flat_files) == 1
    assert tab.table_flats.rowCount() == 1

    # Limpieza de pestaña activa
    tab._on_clear_current_tab_files()
    assert len(tab.flat_files) == 0
    assert tab.table_flats.rowCount() == 0

    # Comprobar columnas de la tabla de Lights (ahora 7 incluyendo Hora) y redimensionado
    assert tab.table_files.columnCount() == 7
    assert tab.table_widget_lights.headers == ["Usar", "REF", "Archivo", "Hora", "Exp.", "ISO", "f/"]
    initial_h = tab.tabs_files.height()
    tab._on_tabs_height_adjusted(40)
    assert tab.tabs_files.height() == initial_h + 40
    tab._on_reset_tabs_auto_fit()
    tab.close()


def test_blink_dialog_sidebar_and_navigation(qapp):
    """Verifica el panel lateral y navegación por tabla en BlinkDialog."""
    from gui.dialog_blink import BlinkDialog
    files = ["/fake/shot1.tif", "/fake/shot2.tif", "/fake/shot3.tif"]
    dlg = BlinkDialog(file_list=files, current_index=0)

    # Tabla lateral presente con 3 tomas y 5 columnas (#, Uso, Archivo, Exp, ISO)
    assert dlg.table_blink.rowCount() == 3
    assert dlg.table_blink.columnCount() == 5
    assert not dlg.side_panel.isHidden()

    # Ocultar y mostrar panel lateral
    dlg._toggle_side_panel()
    assert dlg.side_panel.isHidden()
    dlg._toggle_side_panel()
    assert not dlg.side_panel.isHidden()

    # Descartar toma actual y verificar actualización de badge en la tabla
    dlg.discard_current_frame()
    assert dlg.file_list[0] in dlg.excluded_files
    assert dlg.table_blink.item(0, 1).text() == "·"
    assert "Descartada" in dlg.table_blink.item(0, 1).toolTip()
    dlg.close()


def test_series_files_table_widget_async_and_metadata(qapp, tmp_path):
    """Verifica el widget genérico SeriesFilesTableWidget, carga inmediata y escaneo asíncrono."""
    import time
    from gui.widgets.series_table_widget import SeriesFilesTableWidget

    # Crear archivos temporales de prueba
    files = []
    for i in range(3):
        f = tmp_path / f"test_shot_{i:02d}.tif"
        f.write_bytes(b"dummy")
        files.append(str(f))

    w = SeriesFilesTableWidget(mode="lights")
    assert w.headers == ["Usar", "REF", "Archivo", "Hora", "Exp.", "ISO", "f/"]
    assert w.rowCount() == 0

    # Ingesta instantánea de archivos
    w.add_files(files)
    assert w.rowCount() == 3
    assert len(w.files_list) == 3
    # Comprobar que los nombres de archivo se poblaron al instante
    assert "test_shot_00.tif" in w.table.item(0, 2).text()

    # Esperar brevemente a que el worker asíncrono de metadatos complete la extracción
    if w._worker is not None and w._worker.isRunning():
        w._worker.wait(2000)
    qapp.processEvents()

    # Las celdas de Hora deben tener un valor (hora del archivo)
    time_text = w.table.item(0, 3).text()
    assert time_text != ""
    assert time_text != "—"  # Fallback a mtime genera HH:MM:SS

    # Probar cambio de toma de referencia
    w.set_reference_index(1)
    assert w.get_reference_index() == 1
    assert w.table.item(0, 1).text() == ""
    assert "● REF" in w.table.item(1, 1).text()

    # Probar exclusión de tomas
    w.set_excluded_files({files[0]})
    assert files[0] in w.excluded_files
    assert len(w.get_active_files()) == 2

    # Probar cancelación y limpieza
    w.clear_files()
    assert w.rowCount() == 0
    assert len(w.files_list) == 0

    w.close()

