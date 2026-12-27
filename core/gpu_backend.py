# core/gpu_backend.py
"""
core/gpu_backend.py - Detección e inicialización de aceleración GPU mediante wgpu (Vulkan/DX12/Metal en astroloom_rs).
Proporciona aceleración opcional con tolerancia total a fallos, respaldo automático en CPU
y protección contra cuelgues de driver mediante el patrón Crash Sentinel.
"""
import logging
import os
import threading
import time
from typing import Dict, Any, Tuple

logger = logging.getLogger("AstroLoom.GPU")

_WGPU_AVAILABLE = False
_WGPU_INFO: Dict[str, Any] = {}
_WGPU_SESSION = None
_GPU_DEVICE_NAME = ""
_USE_GPU = False
_CRASH_SENTINEL_TRIGGERED = False
_WGPU_STATE_LOCK = threading.RLock()
_WGPU_RETRY_USED = False
_OOM_BACKOFF_INITIAL_S = 30.0
_OOM_BACKOFF_MAX_S = 300.0
_OOM_BACKOFF_ENTRIES: Dict[int, Tuple[float, float]] = {}


def get_gpu_marker_path() -> str:
    """Retorna la ruta al archivo centinela de inicialización GPU (Crash Sentinel)."""
    appdata = os.environ.get("APPDATA")
    if appdata and os.path.isdir(appdata):
        marker_dir = os.path.join(appdata, "AstroLoom")
    else:
        marker_dir = os.path.join(os.path.expanduser("~"), ".astroloom")
    try:
        os.makedirs(marker_dir, exist_ok=True)
        return os.path.join(marker_dir, "gpu-init.marker")
    except Exception:
        fallback_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(fallback_root, "gpu-init.marker")


def _init_gpu_backends(force: bool = False) -> None:
    """
    Inicializa el backend wgpu con protección por Crash Sentinel.
    Si ocurre un cuelgue irrecuperable a nivel de driver en un arranque previo, el centinela permanece
    y este método desactiva la GPU automáticamente, arrancando de forma segura en modo CPU.
    """
    global _WGPU_AVAILABLE, _WGPU_INFO, _GPU_DEVICE_NAME, _USE_GPU, _CRASH_SENTINEL_TRIGGERED

    marker_path = get_gpu_marker_path()

    # Si no se fuerza el reintento y el marcador existe, hubo cuelgue previo de driver
    if not force and os.path.isfile(marker_path):
        _CRASH_SENTINEL_TRIGGERED = True
        logger.warning(
            f"[Crash Sentinel] Se detectó un fallo crítico previo en driver GPU (marcador {marker_path}). "
            "Aceleración GPU desactivada por seguridad para prevenir cuelgues del proceso. Fallback seguro a CPU."
        )
        _WGPU_AVAILABLE = False
        _WGPU_INFO = {}
        _USE_GPU = False
        _GPU_DEVICE_NAME = "CPU (Fallback seguro tras cuelgue de driver GPU)"
        return

    # Escribir archivo marcador antes de sondear el backend nativo
    try:
        with open(marker_path, "w", encoding="utf-8") as f:
            f.write("gpu-init-in-progress\n")
    except Exception as e:
        logger.debug(f"[Crash Sentinel] No se pudo escribir marcador: {e}")

    try:
        _CRASH_SENTINEL_TRIGGERED = False
        _WGPU_AVAILABLE = False
        _WGPU_INFO = {}
        _GPU_DEVICE_NAME = ""

        disable_wgpu = os.environ.get("ASTROLOOM_DISABLE_WGPU", "").strip().lower() in ("1", "true", "yes")
        if not disable_wgpu:
            try:
                import astroloom_rs
                from core.log_hub import start_rust_log_bridge
                start_rust_log_bridge()
                if hasattr(astroloom_rs, "init_wgpu_rs"):
                    budget_mb = int(os.environ.get("ASTROLOOM_WGPU_BUDGET_MB", "1536"))
                    backend_pref = os.environ.get("ASTROLOOM_WGPU_BACKEND") or None
                    info = astroloom_rs.init_wgpu_rs(vram_budget_mb=budget_mb, backend=backend_pref)
                    _WGPU_AVAILABLE = True
                    _WGPU_INFO = dict(info)
                    _GPU_DEVICE_NAME = f"{info.get('name', 'wgpu GPU')} ({info.get('backend', 'wgpu')})"
            except Exception as e:
                logger.debug(f"[wgpu] Inicialización omitida, fallback CPU: {e}")
                _WGPU_AVAILABLE = False
                _WGPU_INFO = {}

        _USE_GPU = _WGPU_AVAILABLE

    finally:
        # Si la inicialización terminó sin que el proceso colapsara a nivel nativo, eliminar centinela
        try:
            if os.path.isfile(marker_path):
                os.remove(marker_path)
        except Exception:
            pass


def is_wgpu_available() -> bool:
    """Indica si el backend Rust wgpu (Vulkan/DX12/Metal) está disponible y activo."""
    return _WGPU_AVAILABLE


def get_wgpu_info() -> Dict[str, Any]:
    """Retorna metadatos y límites del adaptador wgpu activo."""
    return dict(_WGPU_INFO)


def get_wgpu_pool_stats() -> Dict[str, Any]:
    """Retorna estadísticas del pool VRAM reciclado de wgpu."""
    with _WGPU_STATE_LOCK:
        if not _WGPU_AVAILABLE:
            return {}
    try:
        import astroloom_rs
        return dict(astroloom_rs.wgpu_pool_stats_rs())
    except Exception:
        return {}


def get_wgpu_session():
    """Devuelve la sesión residente WgpuSessionRs compartida o None si wgpu no está activo."""
    global _WGPU_SESSION
    with _WGPU_STATE_LOCK:
        if not _WGPU_AVAILABLE:
            return None
        if _WGPU_SESSION is not None:
            return _WGPU_SESSION
        try:
            import astroloom_rs
            if hasattr(astroloom_rs, "WgpuSessionRs"):
                budget_mb = int(os.environ.get("ASTROLOOM_WGPU_BUDGET_MB", "1536"))
                backend_pref = os.environ.get("ASTROLOOM_WGPU_BACKEND") or None
                _WGPU_SESSION = astroloom_rs.WgpuSessionRs(vram_budget_mb=budget_mb, backend=backend_pref)
                return _WGPU_SESSION
        except Exception as e:
            logger.debug(f"[wgpu] No se pudo crear WgpuSessionRs: {e}")
        return None


def clear_wgpu_pool() -> None:
    """Libera los buffers cacheados en el pool VRAM de wgpu."""
    global _WGPU_SESSION
    with _WGPU_STATE_LOCK:
        _WGPU_SESSION = None
        if not _WGPU_AVAILABLE:
            return
    try:
        from core.mask_layers.cache import clear_vram_token_map
        clear_vram_token_map()
    except Exception:
        pass
    try:
        import astroloom_rs
        if hasattr(astroloom_rs, "wgpu_clear_pool_rs"):
            astroloom_rs.wgpu_clear_pool_rs()
    except Exception:
        pass


def is_wgpu_backed_off(pixels: int) -> bool:
    """True si imágenes de tamaño >= pixels están en ventana de backoff tras OOM en GPU."""
    if pixels <= 0:
        return False
    now = time.monotonic()
    with _WGPU_STATE_LOCK:
        expired = [k for k, (exp, _) in _OOM_BACKOFF_ENTRIES.items() if now >= exp]
        for k in expired:
            _OOM_BACKOFF_ENTRIES.pop(k, None)
        return any(threshold <= pixels for threshold in _OOM_BACKOFF_ENTRIES)


def record_wgpu_oom(pixels: int, stage: str = "") -> float:
    """Registra OOM por número de píxeles (30 s inicial, duplicando hasta 5 min) sin desactivar la sesión."""
    key = max(1, int(pixels))
    now = time.monotonic()
    with _WGPU_STATE_LOCK:
        prev = _OOM_BACKOFF_ENTRIES.get(key)
        duration = min(_OOM_BACKOFF_MAX_S, prev[1] * 2.0) if prev is not None else _OOM_BACKOFF_INITIAL_S
        _OOM_BACKOFF_ENTRIES[key] = (now + duration, duration)
    tag = f" ({stage})" if stage else ""
    logger.warning(
        f"[wgpu] OutOfMemory{tag} para {key:,} px: fallback CPU solo en esta etapa; "
        f"backoff GPU de {duration:.0f} s para imágenes >= {key:,} px."
    )
    return duration


def handle_wgpu_error(err: BaseException, *, pixels: int = 0, stage: str = "") -> str:
    """Distingue OOM (backoff por resolución, mantiene GPU) de fallos de dispositivo (desactiva sesión)."""
    if isinstance(err, MemoryError):
        record_wgpu_oom(pixels, stage)
        return "oom"
    reason = f"{stage}: {err}" if stage else str(err)
    disable_wgpu_runtime(reason)
    return "disabled"


def can_retry_wgpu() -> bool:
    """True si wgpu está desactivado y aún queda permitido el único reintento de sesión."""
    with _WGPU_STATE_LOCK:
        return (not _WGPU_AVAILABLE) and (not _WGPU_RETRY_USED)


def retry_wgpu_runtime() -> bool:
    """Permite un único reintento manual de inicialización GPU tras caída a CPU."""
    global _WGPU_RETRY_USED, _WGPU_SESSION
    with _WGPU_STATE_LOCK:
        if _WGPU_RETRY_USED:
            return False
        _WGPU_RETRY_USED = True
        _WGPU_SESSION = None
        _OOM_BACKOFF_ENTRIES.clear()
        _init_gpu_backends(force=True)
        ok = _WGPU_AVAILABLE
    if ok:
        logger.info("[wgpu] Recuperación GPU completada tras reintento manual.")
    else:
        logger.warning("[wgpu] El reintento manual de GPU falló; se mantiene CPU de forma segura.")
    return ok


def disable_wgpu_runtime(reason: str = "") -> None:
    """Deshabilita wgpu en caliente tras un fallo de driver/dispositivo y mantiene CPU segura."""
    global _WGPU_AVAILABLE, _USE_GPU, _WGPU_SESSION
    with _WGPU_STATE_LOCK:
        _WGPU_AVAILABLE = False
        _WGPU_SESSION = None
        _USE_GPU = False
    msg = reason or "Fallo de dispositivo wgpu"
    if reason:
        logger.warning(f"[wgpu] Deshabilitado en sesión actual (fallback a CPU Rayon): {reason}")
    try:
        from core.onnx_runtime import notify_gpu_fallback
        notify_gpu_fallback(msg)
    except Exception:
        pass


def is_gpu_available() -> bool:
    """Indica si el backend de aceleración GPU (wgpu) está activo."""
    return _WGPU_AVAILABLE


def get_gpu_name() -> str:
    """Retorna el nombre comercial del dispositivo acelerador detectado."""
    return _GPU_DEVICE_NAME if _GPU_DEVICE_NAME else "CPU (Sin aceleración GPU detectada)"


def is_gpu_enabled() -> bool:
    """Comprueba si el pipeline debe utilizar aceleración GPU."""
    return _USE_GPU


# Ejecutar inicialización protegida al importar el módulo
_init_gpu_backends()
