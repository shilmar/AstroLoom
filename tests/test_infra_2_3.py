"""Pruebas del bloque 2.3: desacoplo de Qt en core, puente de trazas Rust, CI y AppImage."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_core_i18n_and_log_hub_do_not_import_pyside6():
    """Importar y usar core.i18n y core.log_hub en un proceso limpio no debe cargar PySide6."""
    code = (
        "import sys; "
        "from core.i18n import get_i18n, tr; "
        "from core.log_hub import log_hub; "
        "events = []; "
        "get_i18n().language_changed.connect(events.append); "
        "log_hub.message_logged.connect(lambda ts, m, msg: events.append((m, msg))); "
        "log_hub.log('Headless', 'sin qt'); "
        "assert tr('app.ready', 'Listo'); "
        "assert ('Headless', 'sin qt') in events; "
        "loaded = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.')]; "
        "assert not loaded, f'PySide6 cargado indebidamente: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_activity_log_receives_cross_thread_messages(qapp):
    """El puente Qt de ActivityLogDialog entrega mensajes emitidos desde hilos secundarios."""
    from core.log_hub import log_hub
    from gui.dialog_activity_log import ActivityLogDialog

    log_hub.clear()
    dlg = ActivityLogDialog()
    try:
        marker = "evento-hilo-secundario-2-3"
        t = threading.Thread(target=lambda: log_hub.log("Worker", marker))
        t.start()
        t.join(timeout=2.0)

        deadline = time.monotonic() + 2.0
        while marker not in dlg.txt_view.toPlainText() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert marker in dlg.txt_view.toPlainText()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_rust_log_bridge_forwards_to_log_hub_and_file(tmp_path):
    """Las trazas de astroloom_rs se reenvían a log_hub y a astroloom.log (flush y puente)."""
    import logging
    from logging.handlers import RotatingFileHandler

    import astroloom_rs
    from core.log_hub import flush_rust_logs, log_hub, start_rust_log_bridge, stop_rust_log_bridge

    stop_rust_log_bridge()
    log_hub.clear()

    # Redirigir temporalmente el manejador de archivo de log_hub a un log limpio en tmp_path
    orig_handler = log_hub._file_handler
    tmp_log = tmp_path / "astroloom.log"
    tmp_handler = RotatingFileHandler(str(tmp_log), maxBytes=1024 * 1024, backupCount=1, encoding="utf-8")
    tmp_handler.setFormatter(logging.Formatter("%(message)s"))
    log_hub._file_handler = tmp_handler
    try:
        # 1. Drenaje síncrono
        astroloom_rs.emit_rust_log_rs("error", "Rust.WGPU", "uncaptured test fault 1")
        flushed = flush_rust_logs()
        assert flushed >= 1
        assert any(
            mod == "Rust.WGPU" and "[ERROR]" in msg and "uncaptured test fault 1" in msg
            for _, mod, msg in log_hub.get_history()
        )

        # 2. Hilo puente reactivo (Condvar)
        assert start_rust_log_bridge(poll_timeout_ms=50) is True
        astroloom_rs.emit_rust_log_rs("warning", "Rust.Shader", "fallback cache warning 2")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if any("fallback cache warning 2" in msg for _, _, msg in log_hub.get_history()):
                break
            time.sleep(0.02)
        assert any(
            mod == "Rust.Shader" and "[WARN]" in msg and "fallback cache warning 2" in msg
            for _, mod, msg in log_hub.get_history()
        )

        content = tmp_log.read_text(encoding="utf-8")
        assert "uncaptured test fault 1" in content
        assert "fallback cache warning 2" in content
    finally:
        stop_rust_log_bridge()
        log_hub._file_handler = orig_handler
        tmp_handler.close()


def test_config_manager_readonly_app_root_fallback(tmp_path, monkeypatch):
    """Cuando APP_ROOT no es escribible (p. ej. AppImage), config.json cae a carpeta de usuario."""
    import core.config_manager as cm

    monkeypatch.delenv("ASTROLOOM_CONFIG_FILE", raising=False)
    fake_user_cfg = tmp_path / "xdg_cfg" / "AstroLoom"
    monkeypatch.setattr(cm, "_user_config_dir", lambda: str(fake_user_cfg))

    missing_root = tmp_path / "nonexistent_readonly_mount"
    resolved = cm._resolve_config_file(str(missing_root))
    assert Path(resolved) == fake_user_cfg / "config.json"

    override_path = tmp_path / "custom" / "override.json"
    monkeypatch.setenv("ASTROLOOM_CONFIG_FILE", str(override_path))
    assert Path(cm._resolve_config_file(str(missing_root))) == override_path


def test_ci_and_linux_appimage_packaging_files():
    """Comprueba configuración CI (ruff + local_data) y activos AppImage con finales LF."""
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "ruff check" in ci_text
    assert '-m "not local_data"' in ci_text

    script_bytes = (REPO_ROOT / "packaging" / "linux" / "build_appimage.sh").read_bytes()
    assert b"\r\n" not in script_bytes, "build_appimage.sh debe usar finales de línea LF"
    assert b"appimagetool" in script_bytes
    assert (REPO_ROOT / "packaging" / "linux" / "astroloom.desktop").is_file()
    assert (REPO_ROOT / "packaging" / "linux" / "astroloom.svg").is_file()
