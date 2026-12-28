# core/io_utils.py
"""
core/io_utils.py - Utilidades unificadas de E/S de imágenes:
  - Fuente única de extensiones RAW soportadas (RAW_EXTENSIONS, is_raw_file)
  - Lectura/escritura OpenCV compatible con rutas Unicode en Windows (tildes/ñ)
  - Cargador RAW rápido en binning 2x2 (half_size=True)
"""
from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import cv2
import numpy as np


RAW_EXTENSIONS: frozenset[str] = frozenset({
    ".nef", ".cr2", ".cr3", ".arw", ".dng", ".raw",
    ".raf", ".orf", ".rw2", ".pef", ".srw",
})

RAW_GLOB_PATTERN: str = " ".join(f"*{ext}" for ext in sorted(RAW_EXTENSIONS))


def is_raw_file(filepath: str) -> bool:
    """Indica si la ruta corresponde a un archivo RAW de cámara soportado."""
    if not filepath:
        return False
    return os.path.splitext(filepath)[1].lower() in RAW_EXTENSIONS


def imread_unicode(filepath: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """
    Lee una imagen mediante OpenCV soportando rutas Unicode (tildes, ñ, espacios) en Windows.
    Mantiene el mismo contrato de retorno que `cv2.imread` (ndarray o None si falla).
    """
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(
    filepath: str,
    img: np.ndarray,
    params: Optional[Sequence[int]] = None,
    ext: Optional[str] = None,
) -> bool:
    """
    Escribe una imagen mediante OpenCV soportando rutas Unicode (tildes, ñ, espacios) en Windows.
    Mantiene el mismo contrato de retorno que `cv2.imwrite` (True/False).
    """
    if not filepath or img is None:
        return False
    fmt_ext = ext or os.path.splitext(filepath)[1]
    if not fmt_ext:
        fmt_ext = ".png"
    if not fmt_ext.startswith("."):
        fmt_ext = "." + fmt_ext
    try:
        if params is not None:
            ok, encoded = cv2.imencode(fmt_ext, img, list(params))
        else:
            ok, encoded = cv2.imencode(fmt_ext, img)
        if not ok or encoded is None:
            return False
        parent = os.path.dirname(os.path.abspath(filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        encoded.tofile(filepath)
        return True
    except Exception:
        return False


def load_raw_half_size(
    filepath: str,
    output_bps: int = 8,
    use_camera_wb: bool = True,
    no_auto_bright: bool = True,
    **postprocess_kwargs: Any,
) -> np.ndarray:
    """
    Decodifica un archivo RAW en modo rápido half_size=True (binning 2x2 de LibRaw).
    Devuelve un array RGB (uint8 si output_bps=8, uint16 si output_bps=16).
    """
    import rawpy

    kwargs: dict[str, Any] = {
        "half_size": True,
        "use_camera_wb": use_camera_wb,
        "no_auto_bright": no_auto_bright,
        "output_bps": output_bps,
    }
    kwargs.update(postprocess_kwargs)
    with rawpy.imread(filepath) as raw:
        return raw.postprocess(**kwargs)


def sanitize_finite_f32(
    arr: np.ndarray,
    *,
    nan: float = 0.0,
    posinf: float = 1.0,
    neginf: float = 0.0,
) -> np.ndarray:
    """Garantiza un array float32 sin NaN/Inf evitando copias cuando ya es finito."""
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, copy=True, nan=nan, posinf=posinf, neginf=neginf)
    return arr


def read_zip_entry_limited(zf, entry_name: str, max_bytes: int) -> bytes:
    """Lee una entrada ZIP acotando el tamaño descomprimido para evitar zip bombs."""
    info = zf.getinfo(entry_name)
    if info.file_size > max_bytes:
        raise ValueError(
            f"La entrada ZIP '{entry_name}' excede el tamaño máximo permitido ({max_bytes} bytes)."
        )
    with zf.open(info, "r") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(
            f"La entrada ZIP '{entry_name}' excede el tamaño máximo descomprimido ({max_bytes} bytes)."
        )
    return data


class AsyncVideoFrameWriter:
    """Escritor asíncrono con cola acotada para solapar codificación MP4/JPEG con el cómputo de frames."""

    def __init__(self, video_writer: Any, maxsize: int = 4, jpeg_quality: int = 95) -> None:
        import queue
        import threading

        self._vw = video_writer
        self._jpeg_quality = int(jpeg_quality)
        self._q: "queue.Queue[Optional[tuple[np.ndarray, Optional[str]]]]" = queue.Queue(maxsize=max(1, int(maxsize)))
        self._err: Optional[BaseException] = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="AstroLoomVideoWriter", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                bgr_u8, jpg_path = item
                self._vw.write(bgr_u8)
                if jpg_path:
                    imwrite_unicode(jpg_path, bgr_u8, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        except BaseException as exc:
            self._err = exc

    def write(self, bgr_u8: np.ndarray, jpg_path: Optional[str] = None) -> None:
        if self._err is not None:
            raise self._err
        self._q.put((bgr_u8, jpg_path))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        self._thread.join()
        if self._err is not None:
            raise self._err
