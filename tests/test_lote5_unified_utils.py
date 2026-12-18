# tests/test_lote5_unified_utils.py
"""Tests unitarios para el Lote 5 (utilidades unificadas de E/S, RAW, PSD y Unicode)."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from core.io_utils import (
    RAW_EXTENSIONS,
    RAW_GLOB_PATTERN,
    imread_unicode,
    imwrite_unicode,
    is_raw_file,
    load_raw_half_size,
)
from core.psd_export import normalize_psd_blend_mode, write_psd_layers


def test_raw_extensions_unified_across_modules():
    from core import exif_utils, stacking, viewer_io
    from gui.widgets.drop_widgets import SUPPORTED_IMAGE_EXTENSIONS

    expected = {".nef", ".cr2", ".cr3", ".arw", ".dng", ".raw", ".raf", ".orf", ".rw2", ".pef", ".srw"}
    assert RAW_EXTENSIONS == expected
    assert stacking.RAW_EXTENSIONS == RAW_EXTENSIONS
    assert exif_utils._RAW_EXTS == RAW_EXTENSIONS
    assert viewer_io.RAW_EXTENSIONS == RAW_EXTENSIONS
    assert RAW_EXTENSIONS.issubset(SUPPORTED_IMAGE_EXTENSIONS)
    for ext in expected:
        assert is_raw_file(f"C:/fotos/Vía_Láctea/toma_01{ext.upper()}")
        assert f"*{ext}" in RAW_GLOB_PATTERN
    assert not is_raw_file("foto.jpg")
    assert not is_raw_file("")


def test_imread_and_imwrite_unicode_windows_paths(tmp_path):
    unicode_dir = tmp_path / "Vía_Láctea_España_ñ"
    png_path = str(unicode_dir / "máscara_16bit_ñ.png")
    jpg_path = str(unicode_dir / "noche_estrellada_áéíóú.jpg")
    tmp_jpg = str(unicode_dir / "export_temporal_ñ.tmp")

    # 16-bit grayscale PNG roundtrip
    mask_u16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape((64, 64))
    assert imwrite_unicode(png_path, mask_u16, [cv2.IMWRITE_PNG_COMPRESSION, 6]) is True
    loaded_u16 = imread_unicode(png_path, cv2.IMREAD_UNCHANGED)
    assert loaded_u16 is not None
    assert loaded_u16.dtype == np.uint16
    assert np.array_equal(loaded_u16, mask_u16)

    # 8-bit BGR JPEG roundtrip + explicit ext on .tmp
    bgr_u8 = np.full((32, 48, 3), (40, 120, 210), dtype=np.uint8)
    assert imwrite_unicode(jpg_path, bgr_u8, [cv2.IMWRITE_JPEG_QUALITY, 96]) is True
    loaded_jpg = imread_unicode(jpg_path, cv2.IMREAD_COLOR)
    assert loaded_jpg is not None
    assert loaded_jpg.shape == (32, 48, 3)

    assert imwrite_unicode(tmp_jpg, bgr_u8, [cv2.IMWRITE_JPEG_QUALITY, 95], ext=".jpg") is True
    loaded_tmp = imread_unicode(tmp_jpg, cv2.IMREAD_COLOR)
    assert loaded_tmp is not None
    assert loaded_tmp.shape == (32, 48, 3)

    # Non-existent file returns None cleanly (same contract as cv2.imread)
    assert imread_unicode(str(unicode_dir / "no_existe_ñ.png")) is None


def test_load_raw_half_size_forwards_postprocess_options():
    fake_rgb = np.zeros((16, 24, 3), dtype=np.uint8)
    fake_raw = MagicMock()
    fake_raw.postprocess.return_value = fake_rgb
    fake_cm = MagicMock()
    fake_cm.__enter__.return_value = fake_raw
    fake_cm.__exit__.return_value = False

    with patch("rawpy.imread", return_value=fake_cm) as mock_imread:
        out = load_raw_half_size(
            "Vía_Láctea/DSC_0001.RAF",
            output_bps=8,
            gamma=(2.222, 4.5),
            adjust_maximum_thr=0.0,
        )

    assert out is fake_rgb
    mock_imread.assert_called_once_with("Vía_Láctea/DSC_0001.RAF")
    fake_raw.postprocess.assert_called_once_with(
        half_size=True,
        use_camera_wb=True,
        no_auto_bright=True,
        output_bps=8,
        gamma=(2.222, 4.5),
        adjust_maximum_thr=0.0,
    )


def test_normalize_psd_blend_mode_and_write_psd_layers(tmp_path):
    assert normalize_psd_blend_mode("mul") == "mul "
    assert normalize_psd_blend_mode("multiply") == "mul "
    assert normalize_psd_blend_mode("sftl") == "sLit"
    assert normalize_psd_blend_mode("sftL") == "sLit"
    assert normalize_psd_blend_mode("soft_light") == "sLit"
    assert normalize_psd_blend_mode("screen") == "scrn"
    assert normalize_psd_blend_mode("add") == "lddg"
    assert normalize_psd_blend_mode("unknown_mode") == "norm"
    assert normalize_psd_blend_mode(None) == "norm"

    psd_path = str(tmp_path / "salida_ñ" / "test_unified.psd")
    # Pass non-contiguous views intentionally to verify write_psd_layers makes them contiguous
    comp = np.full((16, 16, 3), 0.5, dtype=np.float32)[::2, ::2, :]
    layers = [
        {
            "name": "MultLayer",
            "top": 0, "left": 0, "bottom": 8, "right": 8,
            "blend_mode": "mul",
            "opacity": 255,
            "visible": True,
            "rgb": comp,
        },
        {
            "name": "SoftLayer",
            "top": 0, "left": 0, "bottom": 8, "right": 8,
            "blend_mode": "soft_light",
            "opacity": 200,
            "visible": True,
            "rgb": comp,
        },
    ]
    write_psd_layers(psd_path, 8, 8, 8, comp, layers)
    assert os.path.isfile(psd_path)
    raw = open(psd_path, "rb").read()
    assert b"8BIMmul " in raw
    assert b"8BIMsLit" in raw


def test_blink_dialog_buttons_have_no_duplicate_unicode_arrows():
    import sys
    from PySide6.QtWidgets import QApplication
    from gui.dialog_blink import BlinkDialog

    app = QApplication.instance() or QApplication(sys.argv)
    dlg = BlinkDialog([], mode="stacker")
    try:
        for btn in (dlg.btn_prev, dlg.btn_play, dlg.btn_next, dlg.btn_prev_gap, dlg.btn_next_gap):
            txt = btn.text()
            for glyph in ("◀", "◄", "▶", "⏸"):
                assert glyph not in txt, f"Duplicated arrow glyph {glyph!r} in button {txt!r}"
    finally:
        dlg.close()


def test_web_export_dialog_cancel_while_calculating_does_not_crash():
    import gc
    import sys
    import threading
    from PySide6.QtWidgets import QApplication
    from gui.dialog_web_export import WebExportDialog, _DETACHED_WEB_WORKERS

    app = QApplication.instance() or QApplication(sys.argv)
    started = threading.Event()
    release = threading.Event()

    def slow_render():
        started.set()
        release.wait(timeout=5.0)
        return np.zeros((16, 16, 3), dtype=np.float32)

    dlg = WebExportDialog(render_fn=slow_render)
    assert started.wait(timeout=3.0), "WebExportWorker did not start"

    # Cancelar y destruir el diálogo mientras el hilo sigue calculando
    dlg.reject()
    dlg.deleteLater()
    del dlg
    app.processEvents()
    gc.collect()

    assert len(_DETACHED_WEB_WORKERS) >= 1
    release.set()

    # Esperar a que el worker detached termine y se limpie
    for w in list(_DETACHED_WEB_WORKERS):
        w.wait(3000)
    app.processEvents()
    assert len(_DETACHED_WEB_WORKERS) == 0


def test_canvas_footer_set_progress_exits_indeterminate_mode():
    import sys
    from PySide6.QtWidgets import QApplication
    from gui.widgets.viewer_toolbar import CanvasFooterBar

    app = QApplication.instance() or QApplication(sys.argv)
    footer = CanvasFooterBar()
    footer.progress_bar.setRange(0, 0)
    assert footer.progress_bar.maximum() == 0

    footer.set_progress(100, "PSD exportado (15 capas)")
    assert footer.progress_bar.maximum() == 100
    assert footer.progress_bar.value() == 100


