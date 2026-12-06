# core/gpu_backend.py
"""
core/gpu_backend.py - Detección e inicialización de aceleración GPU (CuPy/CUDA, PyTorch CUDA y OpenCV OpenCL/UMat).
Proporciona aceleración opcional con tolerancia total a fallos, respaldo automático en CPU
y protección contra cuelgues de driver mediante el patrón Crash Sentinel.
"""
import logging
import os
import threading
from typing import Optional, Tuple, Dict, Any
import numpy as np
import cv2

logger = logging.getLogger("AstroLoom.GPU")

_CUPY_AVAILABLE = False
_TORCH_CUDA_AVAILABLE = False
_OPENCL_AVAILABLE = False
_WGPU_AVAILABLE = False
_WGPU_INFO: Dict[str, Any] = {}
_WGPU_SESSION = None
_GPU_DEVICE_NAME = ""
_cp = None
_torch = None
_USE_GPU = False
_CRASH_SENTINEL_TRIGGERED = False
_WGPU_STATE_LOCK = threading.RLock()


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
    Inicializa la detección de aceleración GPU con protección por Crash Sentinel.
    Si ocurre un cuelgue irrecuperable a nivel de driver en un arranque previo, el centinela permanece
    y este método desactiva la GPU automáticamente, arrancando de forma segura en modo CPU.
    """
    global _CUPY_AVAILABLE, _TORCH_CUDA_AVAILABLE, _OPENCL_AVAILABLE, _WGPU_AVAILABLE, _WGPU_INFO
    global _GPU_DEVICE_NAME, _cp, _torch, _USE_GPU, _CRASH_SENTINEL_TRIGGERED

    marker_path = get_gpu_marker_path()

    # Si no se fuerza el reintento y el marcador existe, hubo cuelgue previo de driver
    if not force and os.path.isfile(marker_path):
        _CRASH_SENTINEL_TRIGGERED = True
        logger.warning(
            f"[Crash Sentinel] Se detectó un fallo crítico previo en driver GPU (marcador {marker_path}). "
            "Aceleración GPU desactivada por seguridad para prevenir cuelgues del proceso. Fallback seguro a CPU."
        )
        _CUPY_AVAILABLE = False
        _TORCH_CUDA_AVAILABLE = False
        _OPENCL_AVAILABLE = False
        _WGPU_AVAILABLE = False
        _WGPU_INFO = {}
        _USE_GPU = False
        _GPU_DEVICE_NAME = "CPU (Fallback seguro tras cuelgue de driver GPU)"
        return

    # Escribir archivo marcador antes de sondear backends nativos
    try:
        with open(marker_path, "w", encoding="utf-8") as f:
            f.write("gpu-init-in-progress\n")
    except Exception as e:
        logger.debug(f"[Crash Sentinel] No se pudo escribir marcador: {e}")

    try:
        _CRASH_SENTINEL_TRIGGERED = False

        # 1. Detección de CuPy (CUDA nativo)
        try:
            import cupy as cp_mod
            num_devices = cp_mod.cuda.runtime.getDeviceCount()
            if num_devices > 0:
                props = cp_mod.cuda.runtime.getDeviceProperties(0)
                gpu_raw_name = props.get("name", b"GPU NVIDIA")
                if isinstance(gpu_raw_name, bytes):
                    _GPU_DEVICE_NAME = gpu_raw_name.decode("utf-8", errors="ignore")
                else:
                    _GPU_DEVICE_NAME = str(gpu_raw_name)
                _CUPY_AVAILABLE = True
                _cp = cp_mod
        except Exception:
            _CUPY_AVAILABLE = False
            _cp = None

        # 2. Detección de PyTorch (CUDA / ROCm)
        try:
            import torch as torch_mod
            if torch_mod.cuda.is_available():
                _TORCH_CUDA_AVAILABLE = True
                _torch = torch_mod
                if not _GPU_DEVICE_NAME:
                    _GPU_DEVICE_NAME = torch_mod.cuda.get_device_name(0)
        except Exception:
            _TORCH_CUDA_AVAILABLE = False
            _torch = None

        # 3. Detección de OpenCV OpenCL (Transparent API / UMat)
        try:
            if cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(True)
                if cv2.ocl.useOpenCL():
                    _OPENCL_AVAILABLE = True
                    if not _GPU_DEVICE_NAME:
                        dev = cv2.ocl.Device.getDefault()
                        _GPU_DEVICE_NAME = dev.name() if dev else "OpenCL GPU"
        except Exception:
            _OPENCL_AVAILABLE = False

        # 4. Detección de wgpu (Vulkan / DX12 / Metal en astroloom_rs)
        _WGPU_AVAILABLE = False
        _WGPU_INFO = {}
        disable_wgpu = os.environ.get("ASTROLOOM_DISABLE_WGPU", "").strip().lower() in ("1", "true", "yes")
        if not disable_wgpu:
            try:
                import astroloom_rs
                if hasattr(astroloom_rs, "init_wgpu_rs"):
                    budget_mb = int(os.environ.get("ASTROLOOM_WGPU_BUDGET_MB", "1536"))
                    backend_pref = os.environ.get("ASTROLOOM_WGPU_BACKEND") or None
                    info = astroloom_rs.init_wgpu_rs(vram_budget_mb=budget_mb, backend=backend_pref)
                    _WGPU_AVAILABLE = True
                    _WGPU_INFO = dict(info)
                    if not _GPU_DEVICE_NAME:
                        _GPU_DEVICE_NAME = f"{info.get('name', 'wgpu GPU')} ({info.get('backend', 'wgpu')})"
            except Exception as e:
                logger.debug(f"[wgpu] Inicialización omitida, fallback CPU: {e}")
                _WGPU_AVAILABLE = False
                _WGPU_INFO = {}

        _USE_GPU = _WGPU_AVAILABLE or _CUPY_AVAILABLE or _TORCH_CUDA_AVAILABLE or _OPENCL_AVAILABLE

    finally:
        # Si la inicialización terminó sin que el proceso colapsara a nivel nativo C/C++, eliminar centinela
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
        import astroloom_rs
        if hasattr(astroloom_rs, "wgpu_clear_pool_rs"):
            astroloom_rs.wgpu_clear_pool_rs()
    except Exception:
        pass


def disable_wgpu_runtime(reason: str = "") -> None:
    """Deshabilita wgpu en caliente tras un fallo de driver/dispositivo y mantiene CPU segura."""
    global _WGPU_AVAILABLE, _USE_GPU, _WGPU_SESSION
    with _WGPU_STATE_LOCK:
        _WGPU_AVAILABLE = False
        _WGPU_SESSION = None
        _USE_GPU = _CUPY_AVAILABLE or _TORCH_CUDA_AVAILABLE or _OPENCL_AVAILABLE
    if reason:
        logger.warning(f"[wgpu] Deshabilitado en sesión actual (fallback a CPU Rayon): {reason}")


def is_opencl_available() -> bool:
    """Indica si OpenCV OpenCL (Transparent API) está disponible y activo."""
    return _OPENCL_AVAILABLE and cv2.ocl.useOpenCL()


def is_gpu_available() -> bool:
    """Indica si hay al menos un backend de aceleración GPU activo (wgpu, CuPy, PyTorch o OpenCL)."""
    return _WGPU_AVAILABLE or _CUPY_AVAILABLE or _TORCH_CUDA_AVAILABLE or _OPENCL_AVAILABLE


def get_gpu_name() -> str:
    """Retorna el nombre comercial del dispositivo acelerador detectado."""
    return _GPU_DEVICE_NAME if _GPU_DEVICE_NAME else "CPU (Sin aceleración GPU detectada)"


def is_gpu_enabled() -> bool:
    """Comprueba si el pipeline debe utilizar aceleración GPU."""
    return _USE_GPU


def get_array_module(arr=None):
    """
    Retorna el módulo matemático correspondiente (cupy si la GPU está activa,
    o numpy en caso contrario). Si arr se suministra, puede inspeccionarse su tipo.
    """
    if _USE_GPU and _cp is not None:
        if arr is not None:
            return _cp.get_array_module(arr)
        return _cp
    return np


# Ejecutar inicialización protegida al importar el módulo
_init_gpu_backends()
