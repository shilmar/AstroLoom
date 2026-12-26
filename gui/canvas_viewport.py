# gui/canvas_viewport.py
"""
gui/canvas_viewport.py - Superficies de renderizado desacopladas para MaskCanvas.
Separa el backend de pintado (CPU QWidget vs GPU QOpenGLWidget con shaders GLSL)
de la lógica de interacción y herramientas del lienzo, con validación de initializeGL()
y respaldo automático al backend CPU/Rust si no hay soporte OpenGL hardware.
"""
import logging
import math
import os
from typing import Callable, Optional, Tuple

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QGuiApplication, QMatrix4x4, QOpenGLContext, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

try:
    from PySide6.QtOpenGL import (
        QOpenGLBuffer,
        QOpenGLPixelTransferOptions,
        QOpenGLShader,
        QOpenGLShaderProgram,
        QOpenGLTexture,
        QOpenGLVertexArrayObject,
    )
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

_VERT_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

uniform mat4 u_mvp;
uniform vec4 u_uv_rect; // (u0, v0, du, dv)

out vec2 v_uv;

void main() {
    gl_Position = u_mvp * vec4(a_pos, 0.0, 1.0);
    v_uv = u_uv_rect.xy + a_uv * u_uv_rect.zw;
}
"""

_FRAG_SHADER_SRC = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_tex_after;
uniform sampler2D u_tex_before;
uniform sampler2D u_tex_lut_after;
uniform sampler2D u_tex_lut_before;

uniform int u_use_lut_after;
uniform int u_use_lut_before;
uniform int u_has_before;

uniform int u_show_shadows;
uniform int u_show_highlights;
uniform int u_show_focus_peaking;
uniform float u_focus_peaking_threshold;

uniform int u_split_enabled;
uniform int u_split_horiz;
uniform float u_split_pos;
uniform vec4 u_target_rect;   // (x, y, w, h) en píxeles de widget (origen arriba-izquierda)
uniform float u_viewport_h;

vec3 apply_lut16(sampler2D lut_tex, vec3 c) {
    ivec3 idx = clamp(ivec3(round(c * 65535.0)), 0, 65535);
    float r = texelFetch(lut_tex, ivec2(idx.r & 255, idx.r >> 8), 0).r;
    float g = texelFetch(lut_tex, ivec2(idx.g & 255, idx.g >> 8), 0).r;
    float b = texelFetch(lut_tex, ivec2(idx.b & 255, idx.b >> 8), 0).r;
    return vec3(r, g, b);
}

float sample_after_luma(vec2 uv) {
    vec3 c = texture(u_tex_after, uv).rgb;
    if (u_use_lut_after == 1) {
        c = apply_lut16(u_tex_lut_after, c);
    }
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
    bool use_before = false;
    if (u_split_enabled == 1 && u_has_before == 1) {
        // gl_FragCoord.y tiene origen abajo-izquierda; convertir a arriba-izquierda
        float px = gl_FragCoord.x;
        float py = u_viewport_h - gl_FragCoord.y;
        if (u_split_horiz == 1) {
            float split_y = u_target_rect.y + u_target_rect.w * u_split_pos;
            use_before = (py < split_y);
        } else {
            float split_x = u_target_rect.x + u_target_rect.z * u_split_pos;
            use_before = (px < split_x);
        }
    }

    vec3 rgb;
    if (use_before) {
        rgb = texture(u_tex_before, v_uv).rgb;
        if (u_use_lut_before == 1) {
            rgb = apply_lut16(u_tex_lut_before, rgb);
        }
    } else {
        rgb = texture(u_tex_after, v_uv).rgb;
        if (u_use_lut_after == 1) {
            rgb = apply_lut16(u_tex_lut_after, rgb);
        }
        if (u_show_focus_peaking == 1) {
            vec2 texel = 1.0 / vec2(max(textureSize(u_tex_after, 0), ivec2(1)));
            float gx = sample_after_luma(v_uv + vec2(texel.x, 0.0)) - sample_after_luma(v_uv - vec2(texel.x, 0.0));
            float gy = sample_after_luma(v_uv + vec2(0.0, texel.y)) - sample_after_luma(v_uv - vec2(0.0, texel.y));
            float mag = length(vec2(gx, gy)) * 0.5;
            if (mag > u_focus_peaking_threshold) {
                float alpha = clamp((mag - u_focus_peaking_threshold) * 3.0, 0.45, 0.90);
                rgb = mix(rgb, vec3(0.0, 0.949, 0.451), alpha);
            }
        }
        if (u_show_shadows == 1 && (rgb.r <= 0.0 || rgb.g <= 0.0 || rgb.b <= 0.0)) {
            rgb = vec3(0.0, 0.47, 1.0);
        } else if (u_show_highlights == 1 && (rgb.r >= 1.0 || rgb.g >= 1.0 || rgb.b >= 1.0)) {
            rgb = vec3(1.0, 0.16, 0.16);
        }
    }

    fragColor = vec4(rgb, 1.0);
}
"""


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

    app = QGuiApplication.instance()
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen" or (
        app is not None and app.platformName().lower() == "offscreen"
    ):
        return False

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


def _normalize_rgb_array(arr: np.ndarray) -> np.ndarray:
    """Normaliza un array 2D/3D (uint8, uint16 o float32) a RGB contiguo (H, W, 3) uint8/uint16."""
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]

    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    u8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(u8, dtype=np.uint8)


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
        Superficie de renderizado GPU basada en QOpenGLWidget + GLSL 330 core.
        Sube la imagen a VRAM una sola vez y ejecuta en shader: STF 16-bit por LUT,
        clipping overlay, split-view y transformaciones de zoom/pan/rotación.
        """

        backend_name = "gpu"
        gl_init_failed = Signal(str)
        gl_initialized = Signal(str)

        def __init__(
            self,
            paint_callback: Callable[[QPainter], None],
            parent: Optional[QWidget] = None,
            min_version: Tuple[int, int] = (3, 3),
            geometry_provider: Optional[Callable[[], dict]] = None,
        ):
            super().__init__(parent)
            self._paint_callback = paint_callback
            self._geometry_provider = geometry_provider
            self._min_version = min_version
            self._gl_ready = False
            self._init_error: Optional[str] = None
            self._gl_info: str = ""
            self._force_fail_reason: Optional[str] = None

            self._program: Optional[QOpenGLShaderProgram] = None
            self._vao: Optional[QOpenGLVertexArrayObject] = None
            self._vbo: Optional[QOpenGLBuffer] = None

            # Estado de texturas pendientes / en VRAM
            self._tex_after: Optional[QOpenGLTexture] = None
            self._tex_before: Optional[QOpenGLTexture] = None
            self._tex_lut_after: Optional[QOpenGLTexture] = None
            self._tex_lut_before: Optional[QOpenGLTexture] = None

            self._after_arr: Optional[np.ndarray] = None
            self._after_key: Optional[Tuple[int, int, int, str]] = None
            self._after_dirty: bool = False

            self._before_arr: Optional[np.ndarray] = None
            self._before_key: Optional[Tuple[int, int, int, str]] = None
            self._before_dirty: bool = False

            self._lut_after_arr: Optional[np.ndarray] = None
            self._lut_after_dirty: bool = False
            self._use_lut_after: bool = False

            self._lut_before_arr: Optional[np.ndarray] = None
            self._lut_before_dirty: bool = False
            self._use_lut_before: bool = False

            self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self.setFocusPolicy(Qt.NoFocus)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        def set_after_image(self, arr: Optional[np.ndarray], lut_u8: Optional[np.ndarray] = None) -> None:
            if arr is None:
                self._after_arr = None
                self._after_key = None
                self._after_dirty = True
                self._use_lut_after = False
                return

            key = (id(arr), arr.shape[0], arr.shape[1], str(arr.dtype))
            # Only reuse the cached texture when a LUT is supplied (immutable u16 scrubbing);
            # direct u8 frames (e.g. tiled 1:1 mosaic, scrub buffers) are updated in-place.
            if lut_u8 is None or self._after_key != key:
                self._after_arr = _normalize_rgb_array(arr)
                self._after_key = (id(arr), self._after_arr.shape[0], self._after_arr.shape[1], str(self._after_arr.dtype))
                self._after_dirty = True

            if lut_u8 is not None:
                self.set_after_lut(lut_u8)
            else:
                self._use_lut_after = False

        def set_after_lut(self, lut_u8: Optional[np.ndarray]) -> None:
            if lut_u8 is None:
                self._use_lut_after = False
                self._lut_after_arr = None
                return
            self._lut_after_arr = np.ascontiguousarray(lut_u8, dtype=np.uint8).reshape(256, 256)
            self._lut_after_dirty = True
            self._use_lut_after = True

        def set_before_image(self, arr: Optional[np.ndarray], lut_u8: Optional[np.ndarray] = None) -> None:
            if arr is None:
                self._before_arr = None
                self._before_key = None
                self._before_dirty = True
                self._use_lut_before = False
                return

            key = (id(arr), arr.shape[0], arr.shape[1], str(arr.dtype))
            if lut_u8 is None or self._before_key != key:
                self._before_arr = _normalize_rgb_array(arr)
                self._before_key = (id(arr), self._before_arr.shape[0], self._before_arr.shape[1], str(self._before_arr.dtype))
                self._before_dirty = True

            if lut_u8 is not None:
                self.set_before_lut(lut_u8)
            else:
                self._use_lut_before = False

        def set_before_lut(self, lut_u8: Optional[np.ndarray]) -> None:
            if lut_u8 is None:
                self._use_lut_before = False
                self._lut_before_arr = None
                return
            self._lut_before_arr = np.ascontiguousarray(lut_u8, dtype=np.uint8).reshape(256, 256)
            self._lut_before_dirty = True
            self._use_lut_before = True

        def has_after_texture(self) -> bool:
            return self._after_arr is not None

        def _init_gl_pipeline(self) -> None:
            prog = QOpenGLShaderProgram(self)
            if not prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _VERT_SHADER_SRC):
                raise RuntimeError(f"Error compilando vertex shader: {prog.log()}")
            if not prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _FRAG_SHADER_SRC):
                raise RuntimeError(f"Error compilando fragment shader: {prog.log()}")
            if not prog.link():
                raise RuntimeError(f"Error enlazando shader program: {prog.log()}")

            vao = QOpenGLVertexArrayObject(self)
            if not vao.create():
                raise RuntimeError("No se pudo crear QOpenGLVertexArrayObject")
            vao.bind()

            # Quad unitario [0..1] x [0..1] (pos x, y + uv u, v)
            quad = np.array([
                0.0, 0.0, 0.0, 0.0,
                1.0, 0.0, 1.0, 0.0,
                0.0, 1.0, 0.0, 1.0,
                1.0, 1.0, 1.0, 1.0,
            ], dtype=np.float32)
            vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            if not vbo.create():
                raise RuntimeError("No se pudo crear QOpenGLBuffer")
            vbo.bind()
            vbo.allocate(quad.tobytes(), quad.nbytes)

            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, 0x1406, 0, 2, 16)       # GL_FLOAT
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, 0x1406, 8, 2, 16)       # GL_FLOAT
            prog.release()
            vbo.release()
            vao.release()

            self._program = prog
            self._vao = vao
            self._vbo = vbo

        def _upload_rgb_texture(
            self,
            tex: Optional[QOpenGLTexture],
            arr: Optional[np.ndarray],
        ) -> Optional[QOpenGLTexture]:
            if arr is None:
                if tex is not None:
                    tex.destroy()
                return None

            h, w = arr.shape[:2]
            is_u16 = (arr.dtype == np.uint16)
            fmt = QOpenGLTexture.RGB16_UNorm if is_u16 else QOpenGLTexture.RGB8_UNorm
            pix_type = QOpenGLTexture.UInt16 if is_u16 else QOpenGLTexture.UInt8

            if tex is None or tex.width() != w or tex.height() != h or tex.format() != fmt:
                if tex is not None:
                    tex.destroy()
                tex = QOpenGLTexture(QOpenGLTexture.Target2D)
                tex.setSize(w, h)
                tex.setFormat(fmt)
                tex.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
                tex.setWrapMode(QOpenGLTexture.ClampToEdge)
                tex.allocateStorage()

            opts = QOpenGLPixelTransferOptions()
            opts.setAlignment(1)
            tex.setData(QOpenGLTexture.RGB, pix_type, arr.data, opts)
            return tex

        def _upload_lut_texture(
            self,
            tex: Optional[QOpenGLTexture],
            arr: Optional[np.ndarray],
        ) -> Optional[QOpenGLTexture]:
            if arr is None:
                return tex
            if tex is None:
                tex = QOpenGLTexture(QOpenGLTexture.Target2D)
                tex.setSize(256, 256)
                tex.setFormat(QOpenGLTexture.R8_UNorm)
                tex.setMinMagFilters(QOpenGLTexture.Nearest, QOpenGLTexture.Nearest)
                tex.setWrapMode(QOpenGLTexture.ClampToEdge)
                tex.allocateStorage()

            opts = QOpenGLPixelTransferOptions()
            opts.setAlignment(1)
            tex.setData(QOpenGLTexture.Red, QOpenGLTexture.UInt8, arr.data, opts)
            return tex

        def _release_gl_resources(self) -> None:
            for attr in ("_tex_after", "_tex_before", "_tex_lut_after", "_tex_lut_before"):
                tex = getattr(self, attr, None)
                if tex is not None:
                    tex.destroy()
                    setattr(self, attr, None)
            if self._vbo is not None:
                self._vbo.destroy()
                self._vbo = None
            if self._vao is not None:
                self._vao.destroy()
                self._vao = None
            self._program = None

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

                self._init_gl_pipeline()
                ctx.aboutToBeDestroyed.connect(self._release_gl_resources)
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

        def _flush_dirty_textures(self) -> None:
            if self._after_dirty:
                self._tex_after = self._upload_rgb_texture(self._tex_after, self._after_arr)
                self._after_dirty = False
            if self._before_dirty:
                self._tex_before = self._upload_rgb_texture(self._tex_before, self._before_arr)
                self._before_dirty = False
            if self._lut_after_dirty:
                self._tex_lut_after = self._upload_lut_texture(self._tex_lut_after, self._lut_after_arr)
                self._lut_after_dirty = False
            if self._lut_before_dirty:
                self._tex_lut_before = self._upload_lut_texture(self._tex_lut_before, self._lut_before_arr)
                self._lut_before_dirty = False

        def paintGL(self) -> None:
            if not self._gl_ready:
                return

            ctx = self.context()
            if ctx is not None and ctx.isValid():
                funcs = ctx.functions()
                funcs.glClearColor(10.0 / 255.0, 10.0 / 255.0, 11.0 / 255.0, 1.0)
                funcs.glClear(0x00004000)  # GL_COLOR_BUFFER_BIT

                self._flush_dirty_textures()
                state = self._geometry_provider() if self._geometry_provider else None
                if (
                    state is not None
                    and state.get("draw_gl_base", False)
                    and self._tex_after is not None
                    and self._program is not None
                    and self._vao is not None
                ):
                    self._draw_gl_base_quad(funcs, state)

            painter = QPainter(self)
            try:
                self._paint_callback(painter)
            finally:
                painter.end()

        def _draw_gl_base_quad(self, funcs, state: dict) -> None:
            w_widget = max(1.0, float(self.width()))
            h_widget = max(1.0, float(self.height()))
            dpr = float(self.devicePixelRatioF())

            target: QRectF = state["target_rect"]
            source: QRectF = state["source_rect"]
            img_w = max(1.0, float(state["img_w"]))
            img_h = max(1.0, float(state["img_h"]))
            crop_angle = float(state.get("crop_angle", 0.0))

            # Matriz ortográfica en coordenadas lógicas del widget (arriba-izquierda = (0, 0))
            mvp = QMatrix4x4()
            mvp.ortho(0.0, w_widget, h_widget, 0.0, -1.0, 1.0)
            if abs(crop_angle) > 1e-3:
                cx = target.center().x()
                cy = target.center().y()
                mvp.translate(cx, cy, 0.0)
                mvp.rotate(crop_angle, 0.0, 0.0, 1.0)
                mvp.translate(-cx, -cy, 0.0)
            mvp.translate(target.x(), target.y(), 0.0)
            mvp.scale(target.width(), target.height(), 1.0)

            u0 = source.x() / img_w
            v0 = source.y() / img_h
            du = source.width() / img_w
            dv = source.height() / img_h

            self._program.bind()
            self._vao.bind()
            prog = self._program

            prog.setUniformValue(prog.uniformLocation("u_mvp"), mvp)
            funcs.glUniform4f(prog.uniformLocation("u_uv_rect"), float(u0), float(v0), float(du), float(dv))

            self._tex_after.bind(0)
            funcs.glUniform1i(prog.uniformLocation("u_tex_after"), 0)

            has_before = self._tex_before is not None
            if has_before:
                self._tex_before.bind(1)
            else:
                self._tex_after.bind(1)
            funcs.glUniform1i(prog.uniformLocation("u_tex_before"), 1)
            funcs.glUniform1i(prog.uniformLocation("u_has_before"), 1 if has_before else 0)

            use_lut_a = self._use_lut_after and self._tex_lut_after is not None
            if use_lut_a:
                self._tex_lut_after.bind(2)
            funcs.glUniform1i(prog.uniformLocation("u_tex_lut_after"), 2)
            funcs.glUniform1i(prog.uniformLocation("u_use_lut_after"), 1 if use_lut_a else 0)

            use_lut_b = self._use_lut_before and self._tex_lut_before is not None
            if use_lut_b:
                self._tex_lut_before.bind(3)
            funcs.glUniform1i(prog.uniformLocation("u_tex_lut_before"), 3)
            funcs.glUniform1i(prog.uniformLocation("u_use_lut_before"), 1 if use_lut_b else 0)

            funcs.glUniform1i(prog.uniformLocation("u_show_shadows"), 1 if state.get("show_shadows", False) else 0)
            funcs.glUniform1i(prog.uniformLocation("u_show_highlights"), 1 if state.get("show_highlights", False) else 0)
            funcs.glUniform1i(prog.uniformLocation("u_show_focus_peaking"), 1 if state.get("show_focus_peaking", False) else 0)
            funcs.glUniform1f(prog.uniformLocation("u_focus_peaking_threshold"), float(state.get("focus_peaking_threshold", 0.14)))

            split_on = bool(state.get("split_enabled", False)) and has_before
            funcs.glUniform1i(prog.uniformLocation("u_split_enabled"), 1 if split_on else 0)
            funcs.glUniform1i(prog.uniformLocation("u_split_horiz"), 1 if state.get("split_horiz", False) else 0)
            funcs.glUniform1f(prog.uniformLocation("u_split_pos"), float(state.get("split_pos", 0.5)))
            funcs.glUniform4f(
                prog.uniformLocation("u_target_rect"),
                float(target.x() * dpr),
                float(target.y() * dpr),
                float(target.width() * dpr),
                float(target.height() * dpr),
            )
            funcs.glUniform1f(prog.uniformLocation("u_viewport_h"), float(h_widget * dpr))

            funcs.glDrawArrays(0x0005, 0, 4)  # GL_TRIANGLE_STRIP

            self._vao.release()
            self._program.release()
            funcs.glActiveTexture(0x84C0)  # GL_TEXTURE0
else:
    GpuViewportSurface = None  # type: ignore[assignment,misc]
