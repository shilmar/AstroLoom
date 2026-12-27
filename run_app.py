# run_app.py
"""
run_app.py - Punto de entrada principal para el inicio de AstroLoom.
"""
import multiprocessing
import os
import sys
import threading
import traceback
from datetime import datetime
import faulthandler

ROOT_DIR = (
    os.path.dirname(sys.executable)
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Modo CLI headless sin inicializar PySide6 / QApplication
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("export", "--cli", "-h", "--help"):
    multiprocessing.freeze_support()
    from core.headless_cli import run_cli
    sys.exit(run_cli(sys.argv[1:]))

from core.log_hub import (
    get_environment_summary,
    get_logs_dir,
    is_debug_enabled,
    log_hub,
    set_debug_enabled,
    start_rust_log_bridge,
)

start_rust_log_bridge()

try:
    from core.config_manager import load_config
    if load_config().get("debug_mode", False):
        set_debug_enabled(True)
except Exception:
    pass

# Inicialización de faulthandler para capturar caídas nativas C/C++/Rust en ruta escribible
_logs_dir = get_logs_dir()
_crash_log_path = os.path.join(_logs_dir, "crash.log")
try:
    if os.path.exists(_crash_log_path) and os.path.getsize(_crash_log_path) > 5 * 1024 * 1024:
        _old_crash = _crash_log_path + ".1"
        if os.path.exists(_old_crash):
            os.remove(_old_crash)
        os.rename(_crash_log_path, _old_crash)
    _crash_file = open(_crash_log_path, "a", encoding="utf-8")
    _crash_file.write(f"\n--- Sesion iniciada: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (PID: {os.getpid()}) ---\n")
    if is_debug_enabled():
        env_info = get_environment_summary()
        _crash_file.write(f"[DEBUG_ENV] {env_info}\n")
        log_hub.log("Debug", env_info)
    _crash_file.flush()
    faulthandler.enable(file=_crash_file, all_threads=True)
except Exception:
    _crash_file = None


def _write_crash_entry(tag: str, tb_text: str, summary: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{ts}] [{tag}]\n{tb_text}\n"
    try:
        with open(_crash_log_path, "a", encoding="utf-8") as f:
            f.write(msg)
            f.flush()
    except Exception:
        pass
    try:
        log_hub.log("CRASH", summary)
    except Exception:
        pass


def _handle_uncaught_exception(exc_type, exc_value, exc_tb):
    """Captura excepciones no controladas de Python y las persiste en crash.log y log_hub."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    _write_crash_entry("CRITICAL_UNCAUGHT_EXCEPTION", tb, f"Excepcion no controlada: {exc_value}")
    sys.__excepthook__(exc_type, exc_value, exc_tb)


def _handle_thread_exception(args: threading.ExceptHookArgs) -> None:
    """Captura excepciones no controladas en hilos secundarios."""
    if issubclass(args.exc_type, SystemExit):
        return
    tb = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    t_name = args.thread.name if args.thread else "unknown"
    _write_crash_entry(f"THREAD_EXCEPTION:{t_name}", tb, f"Excepcion en hilo '{t_name}': {args.exc_value}")


sys.excepthook = _handle_uncaught_exception
threading.excepthook = _handle_thread_exception

from PySide6.QtCore import Qt, qInstallMessageHandler, QtMsgType
from PySide6.QtWidgets import QApplication


def _qt_message_handler(mode, context, message):
    """Captura avisos internos y errores fatales de Qt en el registro de caídas."""
    if mode == QtMsgType.QtDebugMsg and not is_debug_enabled():
        return
    levels = {
        QtMsgType.QtDebugMsg: "QtDebug",
        QtMsgType.QtInfoMsg: "QtInfo",
        QtMsgType.QtWarningMsg: "QtWarning",
        QtMsgType.QtCriticalMsg: "QtCritical",
        QtMsgType.QtFatalMsg: "QtFatal",
    }
    lvl = levels.get(mode, "Qt")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{lvl}] {message}\n"
    try:
        with open(_crash_log_path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
    except Exception:
        pass


qInstallMessageHandler(_qt_message_handler)

if __name__ == "__main__":
    multiprocessing.freeze_support()

    # Soporte para pantallas HiDPI (monitores 2K, 4K y escalado de Windows)
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    from gui.theme import apply_theme
    apply_theme(app)

    # Pantalla de carga visual inmediata (< 80 ms)
    from gui.splash import AstroSplashScreen
    splash = AstroSplashScreen()
    splash.show()
    splash.set_status("Iniciando módulos y motor de procesado...", 10)

    from gui.main_window import MainWindow
    win = MainWindow(splash=splash)
    splash.set_status("Listo", 100)
    win.show()
    splash.finish(win)

    startup_paths = [
        os.path.abspath(arg)
        for arg in sys.argv[1:]
        if arg and not arg.startswith("-") and os.path.exists(arg)
    ]
    if startup_paths:
        from PySide6.QtCore import QTimer
        QTimer.singleShot(50, lambda paths=startup_paths: win.open_startup_paths(paths))

    sys.exit(app.exec())
