"""Pruebas de protección de proyecto abierto al enviar imágenes al Revelador."""
from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QMessageBox

from tests.conftest import close_widget


def _write_rgb_tiff(path: str, value: float = 0.25, h: int = 32, w: int = 40) -> str:
    img = np.full((h, w, 3), value, dtype=np.float32)
    tifffile.imwrite(path, img, photometric="rgb")
    return path


def test_saved_project_replaced_silently_as_new_unsaved_project(qapp, tmp_path):
    """Un proyecto ya guardado se reemplaza sin preguntar y la nueva imagen queda sin nombre y dirty."""
    from gui.main_window import MainWindow

    img1 = _write_rgb_tiff(str(tmp_path / "orig.tif"), 0.2)
    img2 = _write_rgb_tiff(str(tmp_path / "eclipse.tif"), 0.6)

    win = MainWindow()
    try:
        dev = win.tab_developer
        dev.load_image_direct(img1, auto_stretch=False)
        dev.current_project_path = str(tmp_path / "mi_proyecto.devloom")
        dev._is_dirty = False
        dev._update_project_ui_status()

        with patch("gui.developer.history_presets.QMessageBox.question") as mock_q:
            win._on_eclipse_exported(img2)

        mock_q.assert_not_called()
        assert dev.active_filepath == img2
        assert dev.current_project_path is None
        assert dev._is_dirty is True
        assert "Sin guardar *" in dev.lbl_project_title.text()
        assert win.tab_widget.currentIndex() == 1
    finally:
        close_widget(win, qapp)


def test_dirty_project_cancel_and_discard_on_external_transfer(qapp, tmp_path):
    """Con cambios sin guardar, Cancelar conserva el proyecto y Descartar carga la imagen como nuevo proyecto."""
    from gui.main_window import MainWindow

    img1 = _write_rgb_tiff(str(tmp_path / "orig.tif"), 0.2)
    img2 = _write_rgb_tiff(str(tmp_path / "meteor.tif"), 0.7)
    proj_path = str(tmp_path / "abierto.devloom")

    win = MainWindow()
    try:
        dev = win.tab_developer
        dev.load_image_direct(img1, auto_stretch=False)
        dev.current_project_path = proj_path
        dev._is_dirty = True
        dev._update_project_ui_status()
        win.tab_widget.setCurrentIndex(0)

        # Cancelar: no reemplaza ni cambia de pestaña
        with patch("gui.developer.history_presets.QMessageBox.question", return_value=QMessageBox.Cancel) as mock_q:
            win._on_meteor_exported(img2)
        mock_q.assert_called_once()
        assert dev.active_filepath == img1
        assert dev.current_project_path == proj_path
        assert dev._is_dirty is True
        assert win.tab_widget.currentIndex() == 0

        # Descartar: reemplaza, desvincula ruta y marca como nuevo sin guardar
        with patch("gui.developer.history_presets.QMessageBox.question", return_value=QMessageBox.Discard) as mock_q:
            win._on_startrail_exported(img2)
        mock_q.assert_called_once()
        assert dev.active_filepath == img2
        assert dev.current_project_path is None
        assert dev._is_dirty is True
        assert win.tab_widget.currentIndex() == 1
    finally:
        close_widget(win, qapp)


def test_eclipse_sender_cancel_skips_disk_write_and_discard_prompts_once(qapp, tmp_path, monkeypatch):
    """El emisor de Eclipse no machaca el TIFF fijo al cancelar y solo pregunta una vez al descartar."""
    from gui.main_window import MainWindow

    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "exportaciones"
    out_dir.mkdir()
    fixed_tif = out_dir / "eclipse_processed_32bit.tif"
    _write_rgb_tiff(str(fixed_tif), 0.1)
    mtime_before = os.path.getmtime(fixed_tif)

    win = MainWindow()
    try:
        dev = win.tab_developer
        dev.load_image_direct(str(fixed_tif), auto_stretch=False)
        dev.current_project_path = str(tmp_path / "eclipse_guardado.devloom")
        dev._is_dirty = True
        dev._update_project_ui_status()

        eclipse = win.tab_eclipse
        eclipse.fused_hdr_img = np.full((32, 40, 3), 0.8, dtype=np.float32)

        with patch("gui.developer.history_presets.QMessageBox.question", return_value=QMessageBox.Cancel) as mock_q, \
             patch("gui.eclipse.processing.save_tiff_with_icc") as mock_save:
            eclipse._on_send_to_developer_clicked()
        mock_q.assert_called_once()
        mock_save.assert_not_called()
        assert os.path.getmtime(fixed_tif) == mtime_before
        assert dev.current_project_path == str(tmp_path / "eclipse_guardado.devloom")

        with patch("gui.developer.history_presets.QMessageBox.question", return_value=QMessageBox.Discard) as mock_q:
            eclipse._on_send_to_developer_clicked()
        assert mock_q.call_count == 1
        assert dev.current_project_path is None
        assert dev._is_dirty is True
        assert win.tab_widget.currentIndex() == 1
    finally:
        close_widget(win, qapp)


def test_coronal_stack_and_clear_session_project_status(qapp, tmp_path):
    """El envío multicapa coronal crea proyecto nuevo dirty y clear_session actualiza la etiqueta."""
    from core.mask_layers import BLEND_MODE_SCREEN
    from gui.main_window import MainWindow

    img1 = _write_rgb_tiff(str(tmp_path / "orig.tif"), 0.2)
    base = _write_rgb_tiff(str(tmp_path / "corona_base.tif"), 0.5)

    win = MainWindow()
    try:
        dev = win.tab_developer
        dev.load_image_direct(img1, auto_stretch=False)
        dev.current_project_path = str(tmp_path / "previo.devloom")
        dev._is_dirty = False
        dev._update_project_ui_status()

        raster_layers = [{
            "name": "01 - NRGF",
            "image_data": np.full((32, 40, 3), 0.3, dtype=np.float32),
            "blend_mode": BLEND_MODE_SCREEN,
            "opacity": 0.2,
        }]
        win._on_eclipse_coronal_stack_exported(base, raster_layers)
        assert dev.current_project_path is None
        assert dev._is_dirty is True
        assert "Sin guardar *" in dev.lbl_project_title.text()

        dev.clear_session()
        assert dev.current_project_path is None
        assert dev._is_dirty is False
        assert dev.lbl_project_title.text() == "Proyecto: Sin guardar"
    finally:
        close_widget(win, qapp)
