# tests/test_activity_log.py
"""
Pruebas unitarias para el sistema de Registro de Actividad centralizado (LogHub)
y la ventana flotante de telemetría de AstroLoom.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import logging
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings

from core.log_hub import log_hub
from gui.dialog_activity_log import ActivityLogDialog
from gui.main_window import MainWindow


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_log_hub_basic():
    """Verifica el funcionamiento del búfer circular y emisión de eventos en LogHub."""
    log_hub.clear()
    assert len(log_hub.get_history()) == 0

    received = []
    def on_logged(ts, mod, msg):
        received.append((ts, mod, msg))

    log_hub.message_logged.connect(on_logged)
    try:
        log_hub.log("Apilador", "Test mensaje 1")
        assert len(received) == 1
        assert received[0][1] == "Apilador"
        assert received[0][2] == "Test mensaje 1"

        history = log_hub.get_history()
        assert len(history) == 1
        assert history[0][1] == "Apilador"
        assert history[0][2] == "Test mensaje 1"
    finally:
        log_hub.message_logged.disconnect(on_logged)


def test_log_hub_python_logging_integration():
    """Verifica que logging.getLogger('AstroLoom') se encamine automáticamente a log_hub."""
    log_hub.clear()
    logger = logging.getLogger("AstroLoom.ONNX")
    logger.info("Modelo de inferencia cargado en 14 ms")

    history = log_hub.get_history()
    assert any("Modelo de inferencia cargado en 14 ms" in h[2] for h in history)


def test_activity_log_dialog(qapp):
    """Verifica la apertura, filtrado y cierre de la ventana flotante de logs."""
    log_hub.clear()
    log_hub.log("Apilador", "[INFO] Alineación finalizada en 1.2 s")
    log_hub.log("Revelador", "[ERROR] Fallo al leer archivo corrupto")
    log_hub.log("Startrails", "[COMPLETADO] 50 tomas compuestas")

    dialog = ActivityLogDialog()
    try:
        # Verificar carga inicial
        plain = dialog.txt_view.toPlainText()
        assert "Alineación finalizada" in plain
        assert "Fallo al leer archivo corrupto" in plain

        # Probar filtro por módulo
        dialog.combo_module.setCurrentIndex(1)  # Apilador
        plain_mod = dialog.txt_view.toPlainText()
        assert "Alineación finalizada" in plain_mod
        assert "Fallo al leer archivo corrupto" not in plain_mod

        # Probar filtro por nivel (Solo errores)
        dialog.combo_module.setCurrentIndex(0)  # Todos los módulos
        dialog.combo_level.setCurrentIndex(1)   # Solo errores / avisos
        plain_lvl = dialog.txt_view.toPlainText()
        assert "Fallo al leer archivo corrupto" in plain_lvl
        assert "Alineación finalizada" not in plain_lvl

        # Probar buscador de texto
        dialog.combo_level.setCurrentIndex(0)
        dialog.txt_search.setText("Startrails")
        plain_search = dialog.txt_view.toPlainText()
        assert "50 tomas compuestas" in plain_search
        assert "Alineación finalizada" not in plain_search

        # Probar limpiar
        dialog.btn_clear.click()
        assert dialog.txt_view.toPlainText() == ""
        assert len(log_hub.get_history()) == 0
    finally:
        dialog.close()


def test_main_window_log_button_and_tab_delegation(qapp):
    """Verifica la existencia del botón de log en MainWindow y que las pestañas deleguen sin error."""
    win = MainWindow()
    try:
        # El botón debe existir en la esquina superior
        assert hasattr(win, "btn_activity_log")
        assert win.btn_activity_log is not None

        # Verificar que ninguna pestaña retenga la caja multilínea txt_log
        assert not hasattr(win.tab_stacker, "txt_log")
        assert not hasattr(win.tab_developer, "txt_log")
        assert not hasattr(win.tab_startrails, "txt_log")
        assert not hasattr(win.tab_eclipse, "txt_log")
        assert not hasattr(win.tab_meteors, "txt_log")

        # Probar delegación transparente desde cada pestaña
        log_hub.clear()
        win.tab_stacker.log_message("Mensaje Stacker")
        win.tab_developer.log_message("Mensaje Developer")
        win.tab_startrails.log("Mensaje Startrails")
        win.tab_eclipse.log("Mensaje Eclipse")
        win.tab_meteors.log("Mensaje Meteors")

        history = log_hub.get_history()
        assert len(history) == 5
        modules = [h[1] for h in history]
        assert "Apilador" in modules
        assert "Revelador" in modules
        assert "Startrails" in modules
        assert "Eclipses" in modules
        assert "Meteoros" in modules

        # Verificar apertura de la ventana de log
        win.btn_activity_log.click()
        assert hasattr(win, "_dialog_activity_log")
        assert win._dialog_activity_log.isVisible()
        win._dialog_activity_log.close()
    finally:
        win.close()


def test_activity_log_color_formatting_and_plain_export(qapp):
    """Verifica que el formateo HTML coloree los segmentos y toPlainText() devuelva texto limpio sin etiquetas."""
    from gui.theme import TEXT_MUTED, STATUS_INFO, STATUS_ERROR, STATUS_SUCCESS, STATUS_WARNING, TEXT_PRIMARY
    dialog = ActivityLogDialog()
    try:
        html_out = dialog._format_entry_html("12:00:00", "Apilador", "[ERROR] Fallo de memoria")
        assert TEXT_MUTED in html_out    # Timestamp gris apagado
        assert STATUS_INFO in html_out   # Módulo info
        assert STATUS_ERROR in html_out  # Error coral

        html_succ = dialog._format_entry_html("12:00:01", "Revelador", "✓ Proceso COMPLETADO")
        assert STATUS_SUCCESS in html_succ  # Verde esmeralda éxito

        html_warn = dialog._format_entry_html("12:00:02", "Sistema", "[AVISO] Fallback CPU")
        assert STATUS_WARNING in html_warn  # Ámbar advertencia

        html_info = dialog._format_entry_html("12:00:03", "Startrails", "Procesando 10 tomas")
        assert TEXT_PRIMARY in html_info  # Gris neutro base
    finally:
        dialog.close()


def test_dark_palette_and_popup_qss(qapp):
    """Verifica que apply_theme aplique QPalette oscura completa y reglas QSS de diálogos."""
    from PySide6.QtGui import QPalette
    from gui.theme import apply_theme, BG_WINDOW, BG_INPUT, TEXT_PRIMARY, get_application_stylesheet

    apply_theme(qapp)
    pal = qapp.palette()
    assert pal.color(QPalette.Window).name().lower() == BG_WINDOW.lower()
    assert pal.color(QPalette.Base).name().lower() == BG_INPUT.lower()
    assert pal.color(QPalette.Text).name().lower() == TEXT_PRIMARY.lower()

    qss = get_application_stylesheet()
    for selector in ("QDialog", "QMessageBox", "QProgressDialog", "QComboBox QAbstractItemView", "QToolTip", "QMenu"):
        assert selector in qss


def test_debug_mode_and_writable_logs_dir(tmp_path, monkeypatch, qapp):
    """Verifica ruta escribible de logs, conmutación de modo debug y controles en SettingsTab."""
    from core.log_hub import get_logs_dir, is_debug_enabled, set_debug_enabled, get_environment_summary
    from gui.tab_settings import SettingsTab

    custom_logs = tmp_path / "user_logs"
    monkeypatch.setenv("ASTROLOOM_LOGS_DIR", str(custom_logs))
    resolved = get_logs_dir()
    assert os.path.normpath(resolved) == os.path.normpath(str(custom_logs))
    assert os.path.isdir(resolved)

    prev = is_debug_enabled()
    try:
        set_debug_enabled(True)
        assert is_debug_enabled() is True
        assert logging.getLogger("AstroLoom").level == logging.DEBUG
        summary = get_environment_summary()
        assert "AstroLoom v" in summary

        tab = SettingsTab()
        try:
            assert hasattr(tab, "chk_debug_mode")
            assert hasattr(tab, "btn_open_logs")
            assert tab.chk_debug_mode.isChecked() is True
        finally:
            tab.close()
    finally:
        set_debug_enabled(prev)


