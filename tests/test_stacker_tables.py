# tests/test_stacker_tables.py
import sys
import os
import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from gui.tab_stacker import StackerTab
from core.frame_culling import FrameQualityResult


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


def test_stacker_tables_initialization(qapp):
    """Verifica que StackerTab inicializa las 5 tablas con los modos adecuados."""
    tab = StackerTab()

    # Verificar existencia de las 5 tablas
    assert hasattr(tab, "table_widget_lights")
    assert hasattr(tab, "table_widget_darks")
    assert hasattr(tab, "table_widget_flats")
    assert hasattr(tab, "table_widget_bias")
    assert hasattr(tab, "table_widget_ground")

    # Modos esperados
    assert tab.table_widget_lights.mode == "lights"
    assert tab.table_widget_lights.show_quality is True
    assert tab.table_widget_lights.col_quality >= 0
    assert tab.table_widget_lights.col_del >= 0

    assert tab.table_widget_darks.mode == "darks"
    assert tab.table_widget_darks.col_del >= 0

    assert tab.table_widget_flats.mode == "flats"
    assert tab.table_widget_flats.col_del >= 0

    assert tab.table_widget_bias.mode == "bias"
    assert tab.table_widget_bias.col_del >= 0

    assert tab.table_widget_ground.mode in ("ground", "suelo")
    assert tab.table_widget_ground.col_del >= 0


def test_stacker_tables_ingest_and_sync(qapp, tmp_path):
    """Verifica la ingesta de archivos en los 5 tipos y la sincronización con las listas."""
    tab = StackerTab()

    # Crear imágenes simuladas
    files = {}
    for name in ["light_1.png", "light_2.png", "dark_1.png", "flat_1.png", "bias_1.png", "ground_1.png"]:
        p = str(tmp_path / name)
        cv2.imwrite(p, np.full((30, 40, 3), 50, dtype=np.uint8))
        files[name] = p

    # Ingesta en cada pestaña
    tab.add_files_to_tab("Lights", [files["light_1.png"], files["light_2.png"]])
    tab.add_files_to_tab("Darks", [files["dark_1.png"]])
    tab.add_files_to_tab("Flats", [files["flat_1.png"]])
    tab.add_files_to_tab("Bias", [files["bias_1.png"]])
    tab.add_files_to_tab("Suelo", [files["ground_1.png"]])

    # Verificación de listas reflejadas por las propiedades
    assert len(tab.lights_list) == 2
    assert len(tab.darks_list) == 1
    assert len(tab.flats_list) == 1
    assert len(tab.bias_list) == 1
    assert len(tab.ground_list) == 1

    # Verificación de filas en las tablas
    assert tab.table_widget_lights.rowCount() == 2
    assert tab.table_widget_darks.rowCount() == 1
    assert tab.table_widget_flats.rowCount() == 1
    assert tab.table_widget_bias.rowCount() == 1
    assert tab.table_widget_ground.rowCount() == 1

    # Verificación de eliminación de un archivo
    tab.delete_single_file("Darks", files["dark_1.png"])
    assert len(tab.darks_list) == 0
    assert tab.table_widget_darks.rowCount() == 0


def test_stacker_quality_culling_badge_display(qapp, tmp_path):
    """Verifica que el resultado de cribado óptico se proyecta en la columna Calidad."""
    tab = StackerTab()

    p1 = str(tmp_path / "light_ok.png")
    p2 = str(tmp_path / "light_mov.png")
    cv2.imwrite(p1, np.full((30, 40, 3), 50, dtype=np.uint8))
    cv2.imwrite(p2, np.full((30, 40, 3), 50, dtype=np.uint8))

    tab.add_files_to_tab("Lights", [p1, p2])

    res1 = FrameQualityResult(
        filepath=p1,
        filename=os.path.basename(p1),
        fwhm=2.3,
        eccentricity=0.25,
        star_count=120,
        score=95.0,
        status="EXCELLENT",
        status_label="Excelente",
        defect_reason="",
        is_recommended=True
    )
    res2 = FrameQualityResult(
        filepath=p2,
        filename=os.path.basename(p2),
        fwhm=5.8,
        eccentricity=0.82,
        star_count=45,
        score=52.0,
        status="DEFECTIVE",
        status_label="Movida",
        defect_reason="Estrellas alargadas por racha de viento",
        is_recommended=False
    )

    tab._on_culling_finished([res1, res2])

    col_q = tab.table_widget_lights.col_quality
    idx1 = tab.lights_list.index(p1)
    idx2 = tab.lights_list.index(p2)
    item1 = tab.table_widget_lights.table.item(idx1, col_q)
    item2 = tab.table_widget_lights.table.item(idx2, col_q)

    assert item1 is not None and "95%" in item1.text()
    assert item2 is not None and "Mov" in item2.text()
    assert "viento" in item2.toolTip()

    # Probar auto-descarte de tomas defectuosas
    tab.auto_discard_defective_frames()
    assert p2 in tab.excluded_lights
    assert p1 not in tab.excluded_lights

    # Probar fijación automática de mejor referencia
    tab.auto_select_best_reference()
    assert tab.current_ref_path == p1
    assert tab.table_widget_lights.get_reference_file() == p1


def test_stacker_reset_session(qapp, tmp_path):
    """Verifica que reset_session limpia las tablas y referencias."""
    tab = StackerTab()
    p = str(tmp_path / "light_x.png")
    cv2.imwrite(p, np.full((30, 40, 3), 50, dtype=np.uint8))
    tab.add_files_to_tab("Lights", [p])
    assert len(tab.lights_list) == 1

    tab.reset_session()
    assert len(tab.lights_list) == 0
    assert tab.table_widget_lights.rowCount() == 0
    assert tab.current_ref_path is None


def test_stacker_ground_double_click(qapp, tmp_path):
    """Verifica que el doble clic en tomas de suelo cargue la imagen al lienzo."""
    tab = StackerTab()
    p_gnd = str(tmp_path / "ground_test.png")
    cv2.imwrite(p_gnd, np.full((40, 50, 3), 70, dtype=np.uint8))

    tab.add_files_to_tab("Suelo", [p_gnd])

    # Simular doble clic en fila de suelo
    tab.table_widget_ground.file_double_clicked.emit(0, p_gnd)
    assert tab.current_ref_path == p_gnd


def test_stacker_session_save_and_restore_metadata(qapp, tmp_path, monkeypatch):
    """Verifica que la sesión de Stacker guarda y restaura metadatos y cribado sin re-escanear."""
    tab = StackerTab()

    # Silenciar diálogos de QMessageBox
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: QMessageBox.Ok)

    p1 = str(tmp_path / "light_sess_1.png")
    p2 = str(tmp_path / "light_sess_2.png")
    cv2.imwrite(p1, np.full((30, 40, 3), 50, dtype=np.uint8))
    cv2.imwrite(p2, np.full((30, 40, 3), 50, dtype=np.uint8))

    tab.add_files_to_tab("Lights", [p1, p2])

    # Inyectar metadatos simulados en la caché
    fake_meta = {
        p1: {"time_str": "23:15:00", "exp_str": "15s", "iso_str": "1600", "aperture_str": "f/2.8", "timestamp": 1000.0},
        p2: {"time_str": "23:15:30", "exp_str": "15s", "iso_str": "1600", "aperture_str": "f/2.8", "timestamp": 1030.0},
    }
    tab.table_widget_lights.set_metadata_cache(fake_meta)
    tab.table_widget_lights._refresh_all_rows()

    # Inyectar resultado de culling
    res = FrameQualityResult(
        filepath=p1,
        filename=os.path.basename(p1),
        fwhm=2.1,
        eccentricity=0.2,
        star_count=150,
        score=96.0,
        status="EXCELLENT",
        status_label="Excelente",
        defect_reason="",
        is_recommended=True
    )
    tab._on_culling_finished([res])

    # Guardar sesión en archivo
    sess_file = str(tmp_path / "test_project.mwstack")
    tab._do_save(sess_file)
    assert os.path.exists(sess_file)

    # Crear una pestaña nueva y cargar el proyecto
    tab2 = StackerTab()
    data, _ = tab2.project_mgr.load(sess_file)
    assert "metadata_cache" in data
    assert "culling_results" in data
    assert p1 in data["metadata_cache"]
    assert p1 in data["culling_results"]

    # Simular la carga del proyecto en tab2
    # Monkeypatch QFileDialog para que retorne sess_file
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (sess_file, "Astro Session (*.mwstack)"))
    tab2.open_project()

    # Verificar que las tomas y metadatos están restaurados instantáneamente
    assert len(tab2.lights_list) == 2
    assert tab2.table_widget_lights.rowCount() == 2
    assert p1 in tab2.culling_results
    assert tab2.culling_results[p1].score == 96.0
    col_q = tab2.table_widget_lights.col_quality
    item_q = tab2.table_widget_lights.table.item(tab2.lights_list.index(p1), col_q)
    assert item_q is not None and "96%" in item_q.text()


def test_stacker_open_blink_passes_metadata_cache(qapp, tmp_path, monkeypatch):
    """Verifica que al abrir el visor Blink en el apilador se pasa la caché de metadatos existente."""
    tab = StackerTab()
    p1 = str(tmp_path / "light_blink_1.png")
    cv2.imwrite(p1, np.full((30, 40, 3), 50, dtype=np.uint8))
    tab.add_files_to_tab("Lights", [p1])
    fake_meta = {
        p1: {"time_str": "22:00:00", "exp_str": "20s", "iso_str": "6400", "timestamp": 12345.0}
    }
    tab.table_widget_lights.set_metadata_cache(fake_meta)

    passed_kwargs = {}

    class DummyBlinkDialog:
        def __init__(self, **kwargs):
            passed_kwargs.update(kwargs)
            self.file_list = kwargs.get("file_list", [])
            self.exclusion_changed = type("Signal", (), {"connect": lambda self, f: None})()
            self.selection_applied = type("Signal", (), {"connect": lambda self, f: None})()
            self.order_changed = type("Signal", (), {"connect": lambda self, f: None})()

        def exec(self):
            return 0

    monkeypatch.setattr("gui.dialog_blink.BlinkDialog", DummyBlinkDialog)
    tab.open_blink_viewer()

    assert passed_kwargs.get("metadata_cache") is not None
    assert p1 in passed_kwargs["metadata_cache"]
    assert passed_kwargs["metadata_cache"][p1]["exp_str"] == "20s"
    assert passed_kwargs["metadata_cache"][p1]["iso_str"] == "6400"


def test_stacker_cancel_keeps_send_to_developer_disabled(qapp, tmp_path):
    """Regresión: cancelar un apilado no debe activar el botón 'Enviar al Revelador' aunque exista un fichero previo."""
    tab = StackerTab()
    prev_out = tmp_path / "resultado_previo.tiff"
    prev_out.write_bytes(b"dummy")

    # Simular que había un resultado previo y comienza/cancela un apilado
    tab.last_stacked_output_path = str(prev_out)
    tab._set_ui_busy(True)
    assert not tab.btn_send_to_dev.isEnabled()

    tab.on_stack_cancelled()
    assert tab.last_stacked_output_path is None
    assert not tab.btn_send_to_dev.isEnabled()

    # Solo tras completarse con éxito debe habilitarse si el fichero existe
    tab.on_stack_success(str(prev_out))
    assert tab.last_stacked_output_path == str(prev_out)
    assert tab.btn_send_to_dev.isEnabled()

