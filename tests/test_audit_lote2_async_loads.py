"""Tests para Lote 2 (#27 diferido: cargas async con run_latest_wins) y endurecimiento de cierre en BlinkDialog."""

from __future__ import annotations

import os
import time

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from conftest import close_widget, wait_until


def test_blink_dialog_shutdown_hardening_churn(qapp, monkeypatch):
    """Abrir/cerrar BlinkDialog rápidamente con escaneo EXIF lento no debe crashear ni emitir tras cierre."""
    import core.startrails
    from gui.dialog_blink import BlinkDialog

    def _slow_exif(_path: str):
        time.sleep(0.03)
        return {"exp": 1.0, "exp_str": "1.0s", "iso": 400, "iso_str": "400"}

    monkeypatch.setattr(core.startrails, "extract_shot_exif", _slow_exif)

    files = [f"d:/photos/churn_{i:02d}.jpg" for i in range(4)]
    for _ in range(10):
        dlg = BlinkDialog(file_list=files, metadata_cache=None)
        qapp.processEvents()
        close_widget(dlg, qapp)
        assert dlg._shutdown_event.is_set()
        assert dlg._is_shutting_down is True


def test_startrails_preview_loads_async_latest_wins(qapp, monkeypatch, tmp_path):
    """Verifica que StartrailsTab._load_frame_preview_async descarta lecturas obsoletas."""
    import gui.tab_startrails as mod

    img_a = np.full((32, 32, 3), 0.2, dtype=np.float32)
    img_b = np.full((32, 32, 3), 0.8, dtype=np.float32)
    pa = str(tmp_path / "a.tif")
    pb = str(tmp_path / "b.tif")

    def _fake_load(path: str):
        if path == pa:
            time.sleep(0.08)
            return img_a
        return img_b

    monkeypatch.setattr(mod, "load_image_as_float32", _fake_load)

    tab = mod.StartrailsTab()
    try:
        shown: list[float] = []
        monkeypatch.setattr(tab, "_display_image_in_canvas", lambda arr: shown.append(float(arr.mean())))
        tab._load_frame_preview_async(pa)
        tab._load_frame_preview_async(pb)
        assert wait_until(lambda: len(shown) == 1, timeout_s=3.0, app=qapp)
        time.sleep(0.12)
        qapp.processEvents()
        assert len(shown) == 1
        assert abs(shown[0] - 0.8) < 1e-4
    finally:
        close_widget(tab, qapp)


def test_meteors_preview_frame_async_latest_wins(qapp, monkeypatch, tmp_path):
    """Verifica que MeteorTab._preview_frame carga fuera del hilo UI y gana el último clic."""
    import gui.tab_meteors as mod

    pa = str(tmp_path / "m0.tif")
    pb = str(tmp_path / "m1.tif")
    img_a = np.full((32, 32, 3), 0.15, dtype=np.float32)
    img_b = np.full((32, 32, 3), 0.75, dtype=np.float32)

    def _fake_load(path: str):
        if path == pa:
            time.sleep(0.08)
            return img_a
        return img_b

    monkeypatch.setattr(mod, "load_image_as_float32", _fake_load)

    tab = mod.MeteorTab()
    try:
        tab.files_list = [pa, pb]
        tab.ref_idx = 0
        shown: list[float] = []
        monkeypatch.setattr(tab, "_display_image_in_canvas", lambda arr: shown.append(float(arr.mean())))
        tab._preview_frame(0)
        tab._preview_frame(1)
        assert wait_until(lambda: len(shown) == 1, timeout_s=3.0, app=qapp)
        time.sleep(0.12)
        qapp.processEvents()
        assert len(shown) == 1
        assert abs(shown[0] - 0.75) < 1e-4
        assert tab._current_preview_idx == 1
    finally:
        close_widget(tab, qapp)
