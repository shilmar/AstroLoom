# gui/export_utils.py
"""
gui/export_utils.py - Utilidades compartidas de diálogo y guardado de imágenes
(TIFF 16/32-bit con ICC, PNG 16-bit, JPEG 8-bit) para todas las pestañas de AstroLoom.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QWidget

from core.icc_manager import save_tiff_with_icc
from gui.base_worker import BaseCancelableWorker


def ask_export_path(
    parent: QWidget,
    title: str,
    default_base: str,
    force_format: Optional[str] = None,
    psd_label: str = "PSD (*.psd)",
    default_dir: Optional[str] = None,
    default_format: str = "tiff16",
) -> Optional[Tuple[str, str]]:
    """
    Muestra el diálogo unificado de guardado y resuelve (ruta_normalizada, formato)
    donde formato es uno de: 'psd', 'png', 'jpg', 'tiff32', 'tiff16'.
    Devuelve None si el usuario cancela.
    """
    filtros = (
        "TIFF 16-bit (*.tif *.tiff);;"
        "TIFF 32-bit Float (*.tif *.tiff);;"
        f"{psd_label};;"
        "PNG (*.png);;"
        "JPEG (*.jpg *.jpeg)"
    )

    fmt_init = (force_format or default_format).lower()
    if fmt_init == "psd":
        default_filter = psd_label
        default_name = f"{default_base}.psd"
    elif fmt_init == "tiff32":
        default_filter = "TIFF 32-bit Float (*.tif *.tiff)"
        default_name = f"{default_base}_32bit.tif"
    elif fmt_init == "png":
        default_filter = "PNG (*.png)"
        default_name = f"{default_base}.png"
    elif fmt_init in ("jpg", "jpeg"):
        default_filter = "JPEG (*.jpg *.jpeg)"
        default_name = f"{default_base}.jpg"
    else:
        default_filter = "TIFF 16-bit (*.tif *.tiff)"
        default_name = f"{default_base}_16bit.tif"

    if default_dir:
        os.makedirs(default_dir, exist_ok=True)
        initial_path = os.path.join(default_dir, default_name)
    else:
        initial_path = default_name

    path, selected_filter = QFileDialog.getSaveFileName(
        parent,
        title,
        initial_path,
        filtros,
        selectedFilter=default_filter,
    )
    if not path:
        return None

    path = os.path.abspath(os.path.normpath(str(path).strip()))
    ext = os.path.splitext(path)[1].lower()
    if not ext:
        if "PSD" in selected_filter or "*.psd" in selected_filter:
            ext = ".psd"
        elif "PNG" in selected_filter or "*.png" in selected_filter:
            ext = ".png"
        elif "JPEG" in selected_filter or "*.jpg" in selected_filter:
            ext = ".jpg"
        else:
            ext = ".tif"
        path += ext

    if ext == ".psd" or ("PSD" in selected_filter and ext not in (".tif", ".tiff", ".jpg", ".jpeg", ".png")):
        fmt = "psd"
    elif ext == ".png" or "PNG" in selected_filter:
        fmt = "png"
    elif ext in (".jpg", ".jpeg") or ("JPEG" in selected_filter and ext not in (".tif", ".tiff")):
        fmt = "jpg"
    elif "32-bit" in selected_filter or (ext in (".tif", ".tiff") and "32-bit" in path):
        fmt = "tiff32"
    else:
        fmt = "tiff16"

    return path, fmt


def save_flat_image(path: str, img: np.ndarray, fmt: str) -> str:
    """
    Guarda una imagen float32 [0, 1] (RGB o monocroma) en disco en el formato indicado
    ('tiff16', 'tiff32', 'png', 'jpg') y devuelve una descripción legible del formato.
    """
    photometric = "minisblack" if img.ndim == 2 else "rgb"

    if fmt == "jpg":
        from core.io_utils import imwrite_unicode
        u8 = np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR) if u8.ndim == 3 else cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
        imwrite_unicode(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
        return "JPEG 8-bit (Calidad 96)"

    if fmt == "png":
        from core.io_utils import imwrite_unicode
        u16 = np.ascontiguousarray(np.clip(img * 65535.0 + 0.5, 0.0, 65535.0), dtype=np.uint16)
        bgr16 = cv2.cvtColor(u16, cv2.COLOR_RGB2BGR) if img.ndim == 3 else u16
        imwrite_unicode(path, bgr16, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        return "PNG 16-bit"

    if fmt == "tiff32":
        out32 = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
        save_tiff_with_icc(path, out32, compression="zlib", photometric=photometric)
        return "TIFF 32-bit float (HDR)"

    out16 = np.ascontiguousarray(np.clip(img * 65535.0 + 0.5, 0.0, 65535.0), dtype=np.uint16)
    save_tiff_with_icc(path, out16, compression="zlib", photometric=photometric)
    return "TIFF 16-bit entero"


class ExportTaskWorker(BaseCancelableWorker):
    """Worker reutilizable para ejecutar exportaciones pesadas (TIFF/PSD/PNG/JPG) fuera del hilo UI."""

    task_finished = Signal(object)
    failed = Signal(str)

    def __init__(self, task_fn: Callable[[], Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._task_fn = task_fn

    def run(self) -> None:
        try:
            result = self._task_fn()
            if not self.is_cancelled():
                self.task_finished.emit(result)
        except Exception as exc:
            if not self.is_cancelled():
                self.failed.emit(str(exc))


def run_async_export(
    owner: QWidget,
    task_fn: Callable[[], Any],
    on_success: Callable[[Any], None],
    on_error: Callable[[str], None],
    status_msg: str = "Guardando imagen...",
) -> Optional[ExportTaskWorker]:
    """Lanza una exportación en `ExportTaskWorker` evitando bloquear la interfaz Qt."""
    existing = getattr(owner, "_export_worker", None)
    if existing is not None and existing.isRunning():
        if hasattr(owner, "canvas_footer"):
            owner.canvas_footer.show_notice("Ya hay una exportación en curso...")
        return None

    if hasattr(owner, "canvas_footer"):
        owner.canvas_footer.set_progress(-1, status_msg)

    worker = ExportTaskWorker(task_fn, parent=owner)
    owner._export_worker = worker

    def _on_ok(res: Any) -> None:
        on_success(res)

    def _on_err(err_msg: str) -> None:
        if hasattr(owner, "canvas_footer"):
            owner.canvas_footer.hide_progress()
        on_error(err_msg)

    def _on_end() -> None:
        if getattr(owner, "_export_worker", None) is worker:
            owner._export_worker = None
        try:
            worker.setParent(None)
            worker.deleteLater()
        except RuntimeError:
            pass

    worker.task_finished.connect(_on_ok)
    worker.failed.connect(_on_err)
    worker.finished.connect(_on_end)
    worker.start()
    return worker
