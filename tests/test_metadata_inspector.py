# tests/test_metadata_inspector.py
"""Pruebas para mejoras de metadatos en core/viewer_io.py y MetadataInspectorDialog (punto #8)."""
import json
import zipfile

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from core.viewer_io import extract_file_metadata, extract_metadata_summary
from gui.dialog_blink import BlinkDialog
from gui.dialog_metadata_inspector import MetadataInspectorDialog
from tests.conftest import close_widget


def _write_fits(path, cards_h0, cards_h1=None):
    def _pack(cards):
        buf = bytearray(b" " * 2880)
        for i, c in enumerate(cards):
            raw = c.encode("ascii")[:80]
            buf[i * 80:i * 80 + len(raw)] = raw
        return bytes(buf)

    payload = _pack(cards_h0)
    if cards_h1 is not None:
        payload += _pack(cards_h1)
        data = np.zeros((4, 4), dtype=">i2").tobytes()
        payload += data + b"\x00" * ((2880 - (len(data) % 2880)) % 2880)
    path.write_bytes(payload)


def _write_devloom(path, pipeline_version=2):
    manifest = {
        "version": "1.0",
        "pipeline_version": pipeline_version,
        "source_image": {"filename": "M42.fits", "absolute_path": str(path.parent / "M42.fits")},
        "has_starnet": True,
        "mask_layers": [{"id": "a"}],
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("project.json", json.dumps(manifest))


def test_fits_hierarch_continue_and_escaped_quotes(tmp_path):
    fits_path = tmp_path / "astro_edges.fits"
    _write_fits(
        fits_path,
        [
            "SIMPLE  =                    T / standard FITS",
            "BITPIX  =                   16 / 16-bit",
            "NAXIS   =                    0 / empty primary",
            "EXTEND  =                    T / extensions",
            "DATE-OBS= '2026-12-20T22:15:30' / UTC",
            "EXPTIME =                180.0 / exposure",
            "GAIN    =                  100 / gain",
            "CCD-TEMP=                -10.0 / C",
            "FILTER  = 'Ha 3nm'             / narrowband",
            "RA      = '05:35:17.3'         / J2000",
            "DEC     = '-05:23:28'          / J2000",
            "TELESCOP= 'Askar FRA400'       / scope",
            "INSTRUME= 'ASI2600MM Pro'      / cam",
            "OBSERVER= 'O''Brien'           / escaped quote",
            "HIERARCH ESO DET GAIN = 1.25   / hierarch",
            "OBJLONG = 'alpha_&'",
            "CONTINUE  'beta_&'",
            "CONTINUE  'gamma'",
            "END",
        ],
        [
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    4",
            "END",
        ],
    )

    rows = extract_file_metadata(str(fits_path))
    kv = {k: v for _, k, v in rows}
    assert kv["OBSERVER"] == "O'Brien"
    assert kv["ESO DET GAIN"] == "1.25"
    assert kv["OBJLONG"] == "alpha_beta_gamma"
    assert kv["NAXIS1"] == "4"

    summary = dict(extract_metadata_summary(rows))
    assert summary["Exp."] == "180.0"
    assert summary["Gain"] == "100"
    assert summary["Temp."] == "-10.0"
    assert summary["Filtro"] == "Ha 3nm"
    assert summary["UTC"] == "2026-12-20T22:15:30"
    assert summary["RA"] == "05:35:17.3"
    assert summary["DEC"] == "-05:23:28"


def test_devloom_pipeline_version_and_dialog(qapp, tmp_path):
    fits_path = tmp_path / "m42.fits"
    dev_path = tmp_path / "proj.devloom"
    _write_fits(
        fits_path,
        [
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                    4",
            "NAXIS2  =                    4",
            "EXPTIME =                 60.0",
            "FILTER  = 'OIII'",
            "END",
        ],
    )
    _write_devloom(dev_path, pipeline_version=2)

    dev_rows = extract_file_metadata(str(dev_path))
    assert ("Proyecto .devloom", "Versión pipeline", "v2") in dev_rows

    dlg = MetadataInspectorDialog()
    try:
        from PySide6.QtCore import QThreadPool

        def _flush():
            QThreadPool.globalInstance().waitForDone(3000)
            qapp.processEvents()

        dlg.set_sources(
            [("Imagen origen", str(fits_path)), ("Proyecto .devloom", str(dev_path))],
            active_index=0,
        )
        _flush()
        assert dlg.combo_source.isHidden() is False
        assert dlg.summary_frame.isHidden() is False
        assert "OIII" in dlg.lbl_summary.text()

        dlg.edit_filter.setText("EXPTIME")
        assert dlg.table_meta.rowCount() == 1
        dlg._copy_to_clipboard()
        assert "EXPTIME" in QApplication.clipboard().text()

        dlg.table_meta.selectRow(0)
        dlg._copy_to_clipboard()
        assert QApplication.clipboard().text() == "EXPTIME: 60.0"

        # Cambiar al manifiesto .devloom
        dlg.edit_filter.setText("")
        dlg.combo_source.setCurrentIndex(1)
        _flush()
        assert "v2" in dlg.lbl_summary.text()

        # Archivo inexistente no lanza excepción
        dlg.set_filepath(str(tmp_path / "no_existe.fits"))
        _flush()
        assert dlg.table_meta.rowCount() == 0
        assert dlg.summary_frame.isHidden() is True
    finally:
        close_widget(dlg, qapp)


def test_metadata_inspector_async_off_ui_thread_and_latest_wins(qapp, tmp_path, monkeypatch):
    import threading
    import time
    from PySide6.QtCore import QThreadPool
    import gui.dialog_metadata_inspector as mod

    f_slow = tmp_path / "slow.fits"
    f_fast = tmp_path / "fast.fits"
    f_slow.write_bytes(b"0")
    f_fast.write_bytes(b"0")

    ui_tid = threading.get_ident()
    worker_tids = []

    def _fake_extract(path):
        worker_tids.append(threading.get_ident())
        if path == str(f_slow):
            time.sleep(0.08)
            return [("FITS", "FILTER", "SLOW_STALE")]
        return [("FITS", "FILTER", "FAST_LATEST")]

    monkeypatch.setattr(mod, "extract_file_metadata", _fake_extract)

    dlg = MetadataInspectorDialog()
    try:
        dlg.set_filepath(str(f_slow))
        dlg.set_filepath(str(f_fast))
        QThreadPool.globalInstance().waitForDone(3000)
        qapp.processEvents()

        assert worker_tids and all(tid != ui_tid for tid in worker_tids)
        assert dlg.table_meta.rowCount() == 1
        assert dlg.table_meta.item(0, 2).text() == "FAST_LATEST"
    finally:
        close_widget(dlg, qapp)


def test_blink_dialog_metadata_inspector_sync_and_shortcut(qapp, tmp_path):
    from PySide6.QtCore import QThreadPool

    f1 = tmp_path / "sub1.fits"
    f2 = tmp_path / "sub2.fits"
    _write_fits(f1, ["SIMPLE  =                    T", "BITPIX  =                   16", "NAXIS   =                    0", "FILTER  = 'Ha'", "END"])
    _write_fits(f2, ["SIMPLE  =                    T", "BITPIX  =                   16", "NAXIS   =                    0", "FILTER  = 'SII'", "END"])

    dlg = BlinkDialog(file_list=[str(f1), str(f2)], current_index=0)
    try:
        ev_i = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_I, Qt.NoModifier)
        dlg.keyPressEvent(ev_i)
        meta_dlg = getattr(dlg, "_meta_inspector_dlg", None)
        assert meta_dlg is not None
        assert meta_dlg.isVisible()
        QThreadPool.globalInstance().waitForDone(3000)
        qapp.processEvents()
        assert "Ha" in meta_dlg.lbl_summary.text()

        dlg.next_frame()
        QThreadPool.globalInstance().waitForDone(3000)
        qapp.processEvents()
        assert "SII" in meta_dlg.lbl_summary.text()

        dlg._shutdown_executor()
        assert not meta_dlg.isVisible()
    finally:
        close_widget(dlg, qapp)


def test_developer_and_stacker_inspector_hooks(qapp, tmp_path):
    from PySide6.QtCore import QThreadPool
    from gui.tab_developer import DeveloperTab
    from gui.tab_stacker import StackerTab

    f_light = tmp_path / "light.fits"
    f_dark = tmp_path / "dark.fits"
    f_dev = tmp_path / "session.devloom"
    _write_fits(f_light, ["SIMPLE  =                    T", "BITPIX  =                   16", "NAXIS   =                    0", "EXPTIME =                120.0", "END"])
    _write_fits(f_dark, ["SIMPLE  =                    T", "BITPIX  =                   16", "NAXIS   =                    0", "EXPTIME =                300.0", "END"])
    _write_devloom(f_dev, pipeline_version=2)

    dev = DeveloperTab()
    try:
        assert dev.shortcut_meta_inspector.key().toString() == "Alt+I"
        dev.active_filepath = str(f_light)
        dev.current_project_path = str(f_dev)
        dev.btn_meta_inspector.click()
        meta_dlg = dev._meta_inspector_dlg
        assert meta_dlg.isVisible()
        assert meta_dlg.combo_source.count() == 2
        QThreadPool.globalInstance().waitForDone(3000)
        qapp.processEvents()
        assert "120.0" in meta_dlg.lbl_summary.text()
    finally:
        close_widget(dev, qapp)

    stacker = StackerTab()
    try:
        stacker.table_widget_lights.set_files([str(f_light)])
        stacker.table_widget_darks.set_files([str(f_dark)])
        stacker.tabs_files.setCurrentIndex(0)
        stacker.btn_inspect_metadata.click()
        meta_dlg = stacker._meta_inspector_dlg
        assert meta_dlg.isVisible()
        QThreadPool.globalInstance().waitForDone(3000)
        qapp.processEvents()
        assert "120.0" in meta_dlg.lbl_summary.text()

        # Al cambiar a pestaña Darks, el inspector sigue la tabla activa
        stacker.tabs_files.setCurrentIndex(1)
        QThreadPool.globalInstance().waitForDone(3000)
        qapp.processEvents()
        assert "300.0" in meta_dlg.lbl_summary.text()
    finally:
        close_widget(stacker, qapp)
