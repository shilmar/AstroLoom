import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import numpy as np
from core.eclipse_collage import (
    render_flat_collage,
    LayerPlacement,
    EclipseFrameMetadata,
    analyze_eclipse_frame,
)


def test_render_flat_collage_with_captions():
    f = EclipseFrameMetadata(
        filepath="dummy.jpg",
        filename="dummy.jpg",
        timestamp=0.0,
        time_str="12:34:56",
        exp_time=0.001,
        iso=100,
        center_x=50.0,
        center_y=50.0,
        radius=20.0,
        sharpness_score=10.0,
        is_trepidated=False,
        obscuration_pct=10.0,
        is_ingress=True,
        phase_label="C1",
        is_recommended=True,
    )
    tile_rgb = np.zeros((100, 100, 3), dtype=np.float32)
    tile_alpha = np.ones((100, 100), dtype=np.float32)
    p = LayerPlacement(f, 10, 10, 100, 100, 1.0, tile_rgb, tile_alpha)

    # Must not raise OpenCV (-215:Assertion failed) img.depth() == CV_8U
    canvas = render_flat_collage(300, 200, [p], bg_color=(0.0, 0.0, 0.0), draw_captions=True)
    assert isinstance(canvas, np.ndarray)
    assert canvas.shape == (200, 300, 3)
    assert canvas.dtype == np.float32


from unittest.mock import patch, MagicMock
from PySide6.QtWidgets import QApplication, QSplitter, QSizePolicy
from core.log_hub import log_hub
from gui.tab_eclipse_collage import EclipseCollageTab


def test_analyze_eclipse_frame_missing_file_raises_filenotfound():
    with pytest.raises(FileNotFoundError) as exc_info:
        analyze_eclipse_frame("non_existent_file_path_12345.nef")
    assert "Archivo no encontrado" in str(exc_info.value)


def test_eclipse_collage_tab_ui_and_logging():
    app = QApplication.instance() or QApplication([])

    tab = EclipseCollageTab()

    # 1. Splitter vertical y sección de ingesta redimensionable
    assert hasattr(tab, "left_v_splitter")
    assert isinstance(tab.left_v_splitter, QSplitter)
    assert tab.left_v_splitter.count() == 2
    assert tab.table_files.sizePolicy().verticalPolicy() == QSizePolicy.Expanding

    # 2. Sin selector de hilos en la UI (gestionado globalmente)
    assert not hasattr(tab, "spin_analysis_workers")
    workers = tab._get_configured_workers()
    assert isinstance(workers, int) and workers >= 1

    # 3. Botón unificado de guardado
    assert hasattr(tab, "btn_save_image")
    assert tab.btn_export_flat is tab.btn_save_image
    assert tab.btn_export_psd is tab.btn_save_image

    # 4. Rastro en LogHub
    history_before = len(log_hub.get_history())
    tab.log_message("Prueba de registro de actividad en eclipse collage")
    history_after = len(log_hub.get_history())
    assert history_after > history_before
    ts, mod, msg = log_hub.get_history()[-1]
    assert mod == "Eclipses"
    assert "Prueba de registro" in msg

    # 5. Ingesta de fotos informa en la barra de progreso sin diálogos
    tab._load_filepaths(["/fake/path/img1.tif", "/fake/path/img2.tif"])
    assert len(tab.frames_meta) == 2
    assert not tab.progress_bar.isHidden()
    assert "Cargadas 2 fotos" in tab.progress_bar.format()

    # 6. Carga de sesión informa en la barra de progreso sin QMessageBox.information
    with patch("gui.tab_eclipse_collage.load_eclipse_collage_session") as mock_load, \
         patch("gui.tab_eclipse_collage.QFileDialog.getOpenFileName", return_value=("test.ecollage", "")), \
         patch("gui.tab_eclipse_collage.QMessageBox.information") as mock_info:
        fake_frame = EclipseFrameMetadata(
            filepath="img1.tif", filename="img1.tif", timestamp=0.0, time_str="12:00:00",
            exp_time=0.01, iso=100, center_x=50.0, center_y=50.0, radius=25.0,
            sharpness_score=85.0, is_trepidated=False, obscuration_pct=50.0,
            is_ingress=True, phase_label="Parcial", is_recommended=True
        )
        mock_load.return_value = ([fake_frame], {"target_count_idx": 1}, "solar")
        tab._on_load_session_clicked()

        # Debe actualizar la barra de progreso
        assert not tab.progress_bar.isHidden()
        assert "Sesión cargada" in tab.progress_bar.format()
        # No debe haber llamado a QMessageBox.information
        mock_info.assert_not_called()

    # 7. Diálogo unificado de guardado por extensión
    with patch("gui.tab_eclipse_collage.QFileDialog.getSaveFileName", return_value=("test_out.psd", "PSD Multicapa (*.psd)")), \
         patch.object(tab, "_do_export_psd") as mock_psd:
        tab._on_save_collage_clicked()
        mock_psd.assert_called_once()
        assert mock_psd.call_args[0][0].endswith("test_out.psd")

    with patch("gui.tab_eclipse_collage.QFileDialog.getSaveFileName", return_value=("test_out.tif", "TIFF 16-bit (*.tif *.tiff)")), \
         patch.object(tab, "_do_export_flat") as mock_flat:
        tab._on_save_collage_clicked()
        mock_flat.assert_called_once()
        assert mock_flat.call_args[0][0].endswith("test_out.tif")
