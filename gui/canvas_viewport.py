# gui/canvas_viewport.py
"""
gui/canvas_viewport.py - Superficies de renderizado desacopladas para MaskCanvas.
Separa el backend de pintado (CPU QWidget vs GPU QOpenGLWidget) de la lógica
de interacción y herramientas del lienzo, con validación de initializeGL() y
respaldo automático al backend CPU/Rust si no hay soporte OpenGL hardware.
"""
import logging
import os
from typing import Callable, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QOpenGLContext, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

try:
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    HAS_QOPENGL_WIDGET = True
except ImportError:
    QOpenGLWidget = None  # type: ignore[assignment,misc]
    HAS_QOPENGL_WIDGET = False

from core.config_manager import get_config_val

logger = logging.getLogger(__name__)

_SOFTWARE_GL_MARKERS = (
    "gdi generic",
    "llvmpipe",
    "softpipe",
    "swiftshader",
    "microsoft basic render driver",
    "mesa offscreen",
)


def is_software_gl_renderer(renderer_name: str) -> bool:
    """Devuelve True si el renderer OpenGL corresponde a emulación por software."""
    low = (renderer_name or "").strip().lower()
    if not low:
        return False
    return any(marker in low for marker in _SOFTWARE_GL_MARKERS)


def resolve_use_gpu_viewport(explicit: Optional[bool] = None) -> bool:
    """
    Determina si se debe intentar usar el viewport GPU.
    Prioridad: argumento explícito > variable ASTROLOOM_VIEWPORT_BACKEND > config.json.
    """
    if explicit is not None:
        return bool(explicit)

    env_val = os.environ.get("ASTROLOOM_VIEWPORT_BACKEND", "").strip().lower()
    if env_val in ("cpu", "0", "false", "off"):
        return False
    if env_val in ("gpu", "opengl", "1", "true", "on"):
        return True

    return bool(get_config_val("use_gpu_viewport", True))


def validate_gl_context(
    ctx: Optional[QOpenGLContext],
    functions=None,
    min_version: Tuple[int, int] = (3, 3),
) -> Tuple[bool, str]:
    """
    Valida que el contexto OpenGL activo soporte la versión mínima requerida
    y no esté respaldado por un renderizador por software lento o roto.
    """
    if ctx is None or not ctx.isValid():
        return False, "Contexto OpenGL inválido o nulo"

    fmt = ctx.format()
    version = (fmt.majorVersion(), fmt.minorVersion())
    if version < min_version:
        return False, f"Versión OpenGL insuficiente: {version[0]}.{version[1]} < {min_version[0]}.{min_version[1]}"

    funcs = functions if functions is not None else ctx.functions()
    if funcs is None:
        return False, "No se pudieron obtener las funciones OpenGL del contexto"

    # GL_VENDOR = 0x1F00, GL_RENDERER = 0x1F01
    try:
        vendor_raw = funcs.glGetString(0x1F00)
        renderer_raw = funcs.glGetString(0x1F01)
    except Exception as exc:
        return False, f"Error consultando GL_VENDOR/GL_RENDERER: {exc}"

    vendor = vendor_raw.decode("utf-8", "replace") if isinstance(vendor_raw, (bytes, bytearray)) else str(vendor_raw or "")
    renderer = renderer_raw.decode("utf-8", "replace") if isinstance(renderer_raw, (bytes, bytearray)) else str(renderer_raw or "")

    if is_software_gl_renderer(renderer):
        return False, f"Renderizador OpenGL por software detectado ({renderer})"

    info = f"OpenGL {version[0]}.{version[1]} ({vendor} / {renderer})".strip()
    return True, info


class CpuViewportSurface(QWidget):
    """Superficie de renderizado clásica en CPU (QPainter sobre QWidget)."""

    backend_name = "cpu"

    def __init__(self, paint_callback: Callable[[QPainter], None], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._paint_callback = paint_callback
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            self._paint_callback(painter)
        finally:
            painter.end()


if HAS_QOPENGL_WIDGET:
    class GpuViewportSurface(QOpenGLWidget):
        """
        Superficie de renderizado GPU basada en QOpenGLWidget.
        Valida el contexto en initializeGL() y emite gl_init_failed(reason) si
        el hardware/driver no cumple requisitos, permitiendo fallback inmediato a CPU.
        """

        backend_name = "gpu"
        gl_init_failed = Signal(str)
        gl_initialized = Signal(str)

        def __init__(
            self,
            paint_callback: Callable[[QPainter], None],
            parent: Optional[QWidget] = None,
            min_version: Tuple[int, int] = (3, 3),
        ):
            super().__init__(parent)
            self._paint_callback = paint_callback
            self._min_version = min_version
            self._gl_ready = False
            self._init_error: Optional[str] = None
            self._gl_info: str = ""
            self._force_fail_reason: Optional[str] = None
            self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self.setFocusPolicy(Qt.NoFocus)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        def initializeGL(self) -> None:
            try:
                if self._force_fail_reason:
                    raise RuntimeError(self._force_fail_reason)
                ctx = self.context()
                ok, info = validate_gl_context(ctx, min_version=self._min_version)
                if not ok:
                    self._gl_ready = False
                    self._init_error = info
                    logger.warning("[Viewport] Fallo en initializeGL(): %s. Activando fallback CPU.", info)
                    self.gl_init_failed.emit(info)
                    return

                self._gl_ready = True
                self._init_error = None
                self._gl_info = info
                logger.info("[Viewport] GPU inicializada: %s", info)
                self.gl_initialized.emit(info)
            except Exception as exc:
                self._gl_ready = False
                self._init_error = str(exc)
                logger.warning("[Viewport] Excepción en initializeGL(): %s. Activando fallback CPU.", exc)
                self.gl_init_failed.emit(str(exc))

        def paintGL(self) -> None:
            if not self._gl_ready:
                return
            ctx = self.context()
            if ctx is not None and ctx.isValid():
                funcs = ctx.functions()
                # Fondo #0a0a0b antes de delegar el pintado/overlays
                funcs.glClearColor(10.0 / 255.0, 10.0 / 255.0, 11.0 / 255.0, 1.0)
                funcs.glClear(0x00004000)  # GL_COLOR_BUFFER_BIT

            painter = QPainter(self)
            try:
                self._paint_callback(painter)
            finally:
                painter.end()
else:
    GpuViewportSurface = None  # type: ignore[assignment,misc]
