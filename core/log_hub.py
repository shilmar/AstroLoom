# core/log_hub.py
"""
core/log_hub.py - Hub centralizado de eventos y registro de actividad para AstroLoom.

Canaliza mensajes de estado, eventos de telemetría, avisos y errores desde
todos los módulos y procesos hacia la interfaz gráfica de forma segura para hilos.
"""
import logging
from logging.handlers import RotatingFileHandler
import os
import platform
import sys
import threading
from collections import deque
from datetime import datetime
from typing import Deque, List, Optional, Tuple
from PySide6.QtCore import QObject, Signal

_MAX_LOG_SIZE = 5 * 1024 * 1024  # 5 MB por archivo
_BACKUP_COUNT = 3


def _get_app_root() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _is_portable_mode(app_root: str) -> bool:
    env_flag = os.environ.get("ASTROLOOM_PORTABLE", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if env_flag in ("0", "false", "no", "off"):
        return False
    return os.path.isfile(os.path.join(app_root, "portable.flag"))


def get_logs_dir() -> str:
    """Devuelve una ruta escribible por el usuario para los logs (o junto al ejecutable en modo portable)."""
    app_root = _get_app_root()
    override = os.environ.get("ASTROLOOM_LOGS_DIR", "").strip()
    if override:
        candidates = [os.path.abspath(override)]
    elif _is_portable_mode(app_root):
        candidates = [os.path.join(app_root, "logs")]
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        candidates = [os.path.join(base, "AstroLoom", "logs")]
    elif sys.platform == "darwin":
        candidates = [os.path.join(os.path.expanduser("~"), "Library", "Logs", "AstroLoom")]
    else:
        base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
        candidates = [os.path.join(base, "AstroLoom", "logs")]

    candidates.append(os.path.join(app_root, "logs"))
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            if os.path.isdir(path):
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


def _get_total_ram_gb() -> Optional[float]:
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 1)
    except Exception:
        pass
    return None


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

    ram = _get_total_ram_gb()
    ram_str = f"{ram} GB" if ram is not None else "N/D"
    mode = "frozen" if getattr(sys, "frozen", False) else "source"
    return (
        f"AstroLoom v{APP_VERSION} ({mode}) | OS={platform.platform()} | "
        f"Python={platform.python_version()} | CPUs={os.cpu_count() or '?'} | "
        f"RAM={ram_str} | astroloom_rs={rust_ok} | ORT=[{ort_providers}]"
    )


class _LogHub(QObject):
    """
    Despachador central de eventos de registro.
    Emite una señal Qt segura para subprocesos (QueuedConnection cruzando hilos)
    y persiste el flujo de eventos en disco con rotación automática.
    """
    message_logged = Signal(str, str, str)  # (timestamp_str, module, message)

    def __init__(self, maxlen: int = 3000):
        super().__init__()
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
