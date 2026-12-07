# tests/test_blink_dialog_phase1.py
"""Pruebas unitarias para las mejoras de BlinkCanvas y BlinkDialog (Fase 1)."""
import pytest
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPointF, QPoint
from PySide6.QtGui import QWheelEvent, QMouseEvent

from gui.dialog_blink import BlinkCanvas, BlinkDialog


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_blink_canvas_initial_state(qapp):
    canvas = BlinkCanvas()
    assert canvas._fit_mode is True
    assert canvas._zoom_scale == 1.0
    assert canvas._pan_offset == QPointF(0.0, 0.0)


def test_blink_canvas_set_image(qapp):
    canvas = BlinkCanvas()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    canvas.set_image(img)
    assert canvas._pixmap is not None
    assert canvas._pixmap.width() == 100
    assert canvas._pixmap.height() == 100


def test_blink_canvas_double_click_toggle_1to1(qapp):
    canvas = BlinkCanvas()
    canvas.resize(500, 500)
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    canvas.set_image(img)

    # Simular doble clic en el centro (250, 250)
    evt = QMouseEvent(
        QMouseEvent.MouseButtonDblClick,
        QPointF(250.0, 250.0),
        QPointF(250.0, 250.0),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier
    )
    canvas.mouseDoubleClickEvent(evt)
    # Debe pasar a modo 1:1
    assert canvas._fit_mode is False
    assert canvas._zoom_scale == 1.0

    # Segundo doble clic debe volver a Fit mode
    canvas.mouseDoubleClickEvent(evt)
    assert canvas._fit_mode is True
    assert canvas._zoom_scale == 1.0
    assert canvas._pan_offset == QPointF(0.0, 0.0)


def test_blink_dialog_phase1_components(qapp, tmp_path):
    # Crear un par de archivos dummy
    f1 = tmp_path / "frame_001.fits"
    f2 = tmp_path / "frame_002.fits"
    f3 = tmp_path / "frame_003.fits"
    f1.write_text("dummy")
    f2.write_text("dummy")
    f3.write_text("dummy")

    file_list = [str(f1), str(f2), str(f3)]
    meta_cache = {
        str(f1): {"exp_str": "1/500s", "iso_str": "400"},
        str(f2): {"exp_str": "1/250s", "iso_str": "400"},
        str(f3): {"exp_str": "1/1000s", "iso_str": "400"},
    }

    dlg = BlinkDialog(
        file_list=file_list,
        metadata_cache=meta_cache,
        mode="eclipse"
    )

    # 1. Verificar existencia de botón píldora interactivo
    assert hasattr(dlg, "btn_status_badge")
    assert "EN COLLAGE" in dlg.btn_status_badge.text()

    # 2. Toggle in place con _toggle_current_frame_status
    dlg._toggle_current_frame_status()
    assert str(f1) in dlg.excluded_files
    assert "DISPONIBLE" in dlg.btn_status_badge.text()
    assert dlg.current_idx == 0  # No debe avanzar

    # Volver a activar
    dlg._toggle_current_frame_status()
    assert str(f1) not in dlg.excluded_files
    assert "EN COLLAGE" in dlg.btn_status_badge.text()

    # 3. Badge EXIF destacado
    assert hasattr(dlg, "lbl_exif_badge")
    assert not dlg.lbl_exif_badge.isHidden()
    assert "1/500s" in dlg.lbl_exif_badge.text()
    assert "ISO 400" in dlg.lbl_exif_badge.text()

    # 4. Checkbox de reproducción filtrada
    assert hasattr(dlg, "chk_play_filtered")
    dlg.chk_play_filtered.setChecked(True)

    # Excluir f2: [f1, f3] quedan incluidos
    dlg.excluded_files.add(str(f2))
    dlg.set_current_index(0)

    # next_frame con filtro activo debe saltar directamente a f3 (idx 2), saltándose f2 (idx 1)
    dlg.next_frame()
    assert dlg.current_idx == 2

    # prev_frame debe volver a f1 (idx 0)
    dlg.prev_frame()
    assert dlg.current_idx == 0

    dlg.accept()
