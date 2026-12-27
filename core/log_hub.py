# core/log_hub.py
"""
core/log_hub.py - Hub centralizado de eventos y registro de actividad para AstroLoom.

Canaliza mensajes de estado, eventos de telemetría, avisos y errores desde
todos los módulos y procesos hacia la interfaz gráfica de forma segura para hilos.
"""
import atexit
import logging
from logging.handlers import RotatingFileHandler
import os
import platform
import sys
import tempfile
import threading
from collections import deque
from datetime import datetime
from typing import Any, Callable, Deque, List, Optional, Tuple

_MAX_LOG_SIZE = 5 * 1024 * 1024  # 5 MB por archivo
_BACKUP_COUNT = 3


def _user_logs_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "AstroLoom", "logs")
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library", "Logs", "AstroLoom")
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "AstroLoom", "logs")


def get_logs_dir() -> str:
    """Devuelve `logs/` junto a la aplicación si es escribible, o la ruta de usuario como respaldo."""
    from core.config_manager import get_app_root

    app_logs = os.path.join(get_app_root(), "logs")
    override = os.environ.get("ASTROLOOM_LOGS_DIR", "").strip()
    candidates = [os.path.abspath(override)] if override else []
    candidates.extend([app_logs, _user_logs_dir()])

    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            if os.path.isdir(path):
                # Verifica escritura real por si logs/ ya existe en una ruta de solo lectura
                with tempfile.TemporaryFile(dir=path):
                    pass
                return path
        except OSError:
            continue
    return candidates[-1]


_debug_enabled: bool = (
    "--debug" in sys.argv[1:]
    or os.environ.get("ASTROLOOM_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
)


def is_debug_enabled() -> bool:
    """Indica si el modo debug detallado está activo."""
    return _debug_enabled


def set_debug_enabled(enabled: bool) -> None:
    """Activa o desactiva el nivel DEBUG en el logger principal."""
    global _debug_enabled
    _debug_enabled = bool(enabled)
    _logger.setLevel(logging.DEBUG if _debug_enabled else logging.INFO)


def get_environment_summary() -> str:
    """Genera un resumen compacto del entorno para diagnóstico y modo debug."""
    try:
        from core import APP_VERSION
    except Exception:
        APP_VERSION = "?"
    try:
        import astroloom_rs  # noqa: F401
        rust_ok = True
    except Exception:
        rust_ok = False
    try:
        import onnxruntime as ort
        ort_providers = ", ".join(ort.get_available_providers())
    except Exception:
        ort_providers = "no disponible"

    try:
        from core.system_info import get_system_memory
        ram_str = f"{round(get_system_memory().total / (1024 ** 3), 1)} GB"
    except Exception:
        ram_str = "N/D"
    mode = "frozen" if getattr(sys, "frozen", False) else "source"
    return (
        f"AstroLoom v{APP_VERSION} ({mode}) | OS={platform.platform()} | "
        f"Python={platform.python_version()} | CPUs={os.cpu_count() or '?'} | "
        f"RAM={ram_str} | astroloom_rs={rust_ok} | ORT=[{ort_providers}]"
    )


class _CallbackSignal:
    """Señal ligera en Python puro (sin PySide6) compatible con .connect/.disconnect/.emit."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._listeners: List[Callable[..., Any]] = []

    def connect(self, callback: Callable[..., Any]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def disconnect(self, callback: Optional[Callable[..., Any]] = None) -> None:
        with self._lock:
            if callback is None:
                self._listeners.clear()
            else:
                try:
                    self._listeners.remove(callback)
                except ValueError:
                    pass

    def emit(self, *args: Any) -> None:
        with self._lock:
            listeners = list(self._listeners)
        dead: List[Callable[..., Any]] = []
        for cb in listeners:
            try:
                cb(*args)
            except RuntimeError as exc:
                if "deleted" in str(exc).lower():
                    dead.append(cb)
            except Exception:
                pass
        if dead:
            with self._lock:
                for cb in dead:
                    try:
                        self._listeners.remove(cb)
                    except ValueError:
                        pass


class _LogHub:
    """
    Despachador central de eventos de registro (independiente de Qt).
    Notifica a suscriptores thread-safe y persiste el flujo de eventos en disco
    con rotación automática.
    """

    def __init__(self, maxlen: int = 3000):
        self.message_logged = _CallbackSignal()  # (timestamp_str, module, message)
        self._history: Deque[Tuple[str, str, str]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._file_handler: Optional[RotatingFileHandler] = None
        self._init_file()

    def _init_file(self) -> None:
        try:
            log_file = os.path.join(get_logs_dir(), "astroloom.log")
            handler = RotatingFileHandler(
                log_file,
                maxBytes=_MAX_LOG_SIZE,
                backupCount=_BACKUP_COUNT,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._file_handler = handler
        except Exception:
            self._file_handler = None

    def log(self, module: str, message: str) -> None:
        """Registra un mensaje de forma thread-safe en el búfer circular, emite la señal y escribe a disco."""
        now = datetime.now()
        ts = now.strftime("%H:%M:%S")
        self._history.append((ts, module, message))
        self.message_logged.emit(ts, module, message)

        if self._file_handler is not None:
            with self._lock:
                try:
                    full_ts = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    record = logging.LogRecord(
                        name="AstroLoom",
                        level=logging.INFO,
                        pathname="",
                        lineno=0,
                        msg=f"[{full_ts}] [{module}] {message}",
                        args=(),
                        exc_info=None,
                    )
                    self._file_handler.emit(record)
                    self._file_handler.flush()
                except Exception:
                    pass

    def get_history(self) -> List[Tuple[str, str, str]]:
        """Devuelve una instantánea de todas las entradas almacenadas."""
        return list(self._history)

    def clear(self) -> None:
        """Limpia el historial en memoria."""
        self._history.clear()


# Instancia única singleton del sistema
log_hub = _LogHub()


class _QtLogHandler(logging.Handler):
    """Redirige logs de la librería estándar 'logging' bajo el espacio 'AstroLoom' hacia log_hub."""
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            mod_name = record.name.replace("AstroLoom.", "").replace("AstroLoom", "Sistema")
            log_hub.log(mod_name, msg)
        except Exception:
            pass


_handler = _QtLogHandler()
_handler.setFormatter(logging.Formatter("%(message)s"))
_logger = logging.getLogger("AstroLoom")
_logger.setLevel(logging.DEBUG if _debug_enabled else logging.INFO)
_logger.addHandler(_handler)


_RUST_BRIDGE_LOCK = threading.Lock()
_RUST_BRIDGE_THREAD: Optional[threading.Thread] = None
_RUST_BRIDGE_STOP = threading.Event()
_RUST_ATEXIT_REGISTERED = False


def _dispatch_rust_entries(entries: List[Tuple[str, str, str]]) -> int:
    """Enruta entradas `(level, target, message)` de `astroloom_rs` hacia `AstroLoom.*` -> `astroloom.log`."""
    count = 0
    for level, target, message in entries:
        lvl = (level or "INFO").upper()
        tgt = (target or "Rust").strip()
        if tgt.startswith("AstroLoom."):
            logger_name = tgt
        else:
            logger_name = f"AstroLoom.{tgt}"
        rust_logger = logging.getLogger(logger_name)
        text = str(message)
        if lvl == "ERROR":
            if "[ERROR]" not in text.upper():
                text = f"[ERROR] {text}"
            rust_logger.error(text)
        elif lvl in ("WARNING", "WARN"):
            if "[WARN" not in text.upper() and "[AVISO" not in text.upper():
                text = f"[WARN] {text}"
            rust_logger.warning(text)
        elif lvl == "DEBUG":
            rust_logger.debug(text)
        else:
            rust_logger.info(text)
        count += 1
    return count


def flush_rust_logs() -> int:
    """Drena de forma síncrona y no bloqueante las trazas pendientes de `astroloom_rs`."""
    try:
        import astroloom_rs
        drain = getattr(astroloom_rs, "drain_rust_logs_rs", None)
        if drain is None:
            return 0
        entries = drain()
        return _dispatch_rust_entries(entries) if entries else 0
    except Exception:
        return 0


def start_rust_log_bridge(poll_timeout_ms: int = 250) -> bool:
    """Inicia un hilo demonio ligero que reenvía trazas de `astroloom_rs` a `astroloom.log`."""
    global _RUST_BRIDGE_THREAD, _RUST_ATEXIT_REGISTERED
    with _RUST_BRIDGE_LOCK:
        if _RUST_BRIDGE_THREAD is not None and _RUST_BRIDGE_THREAD.is_alive():
            return True
        try:
            import astroloom_rs
            wait_fn = getattr(astroloom_rs, "wait_rust_logs_rs", None)
            if wait_fn is None:
                return False
        except Exception:
            return False

        _RUST_BRIDGE_STOP.clear()

        def _worker() -> None:
            while not _RUST_BRIDGE_STOP.is_set():
                try:
                    entries = wait_fn(poll_timeout_ms)
                    if entries:
                        _dispatch_rust_entries(entries)
                except Exception:
                    # Evita bucles apretados si el intérprete está en fase de cierre
                    if _RUST_BRIDGE_STOP.wait(0.25):
                        break

        t = threading.Thread(target=_worker, name="AstroLoom-RustLogBridge", daemon=True)
        t.start()
        _RUST_BRIDGE_THREAD = t
        if not _RUST_ATEXIT_REGISTERED:
            atexit.register(flush_rust_logs)
            _RUST_ATEXIT_REGISTERED = True
        return True


def stop_rust_log_bridge(timeout: float = 1.0) -> None:
    """Detiene el hilo puente de trazas Rust y vacía las pendientes (útil en tests/cierre)."""
    global _RUST_BRIDGE_THREAD
    with _RUST_BRIDGE_LOCK:
        _RUST_BRIDGE_STOP.set()
        t = _RUST_BRIDGE_THREAD
        _RUST_BRIDGE_THREAD = None
    if t is not None and t.is_alive():
        t.join(timeout=timeout)
    flush_rust_logs()
