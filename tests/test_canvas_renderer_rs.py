# tests/test_fase12_renderer.py
"""
Pruebas de verificación de la Fase 12 / Prioridad 12 (Etapa 3):
- Puente de renderizado nativo en Rust (astroloom_rs::renderer::render_canvas_frame_rs).
- Generación directa de búfer BGRA8888 compatible con QImage.Format_RGB32 / Format_ARGB32.
- Alertas de clipping integradas (sombras empastadas #0070ff, luces quemadas #ff1744).
- Modo comparador Antes/Después con cortina divisoria vertical y horizontal.
- Soporte para Look-Up Tables (LUT) 1D y búferes preasignados sin asignación en memoria.
- Integración en MaskCanvas (gui/canvas.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import astroloom_rs
from gui.canvas import MaskCanvas
from tests.conftest import close_widget


def test_render_canvas_frame_basic():
    """Comprueba la conversión estándar de float32 a buffer BGRA8888."""
    h, w = 20, 30
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = [0.2, 0.4, 0.6]

    buf = astroloom_rs.render_canvas_frame_rs(img, show_clipping=False)
    assert len(buf) == h * w * 4, f"Longitud de búfer esperada {h * w * 4}, obtenida {len(buf)}"

    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
    # BGRA: arr[..., 0] es B, arr[..., 1] es G, arr[..., 2] es R, arr[..., 3] es A
    assert arr[0, 0, 3] == 255, "El canal alfa debe ser opaco (255)"
    assert abs(int(arr[0, 0, 0]) - int(round(0.6 * 255))) <= 1, "Canal Azul incorrecto"
    assert abs(int(arr[0, 0, 1]) - int(round(0.4 * 255))) <= 1, "Canal Verde incorrecto"
    assert abs(int(arr[0, 0, 2]) - int(round(0.2 * 255))) <= 1, "Canal Rojo incorrecto"


def test_render_canvas_clipping_alerts():
    """Comprueba el pintado de sombras empastadas (#0070ff) y luces quemadas (#ff1744)."""
    h, w = 10, 10
    img = np.full((h, w, 3), 0.5, dtype=np.float32)
    # Píxel (0, 0) sombra empastada (todos en 0)
    img[0, 0] = [0.0, 0.0, 0.0]
    # Píxel (0, 1) luz quemada (saturado en al menos un canal)
    img[0, 1] = [1.0, 0.2, 0.2]
    # Píxel (0, 2) normal
    img[0, 2] = [0.5, 0.5, 0.5]

    # 1. Con clipping activado
    buf = astroloom_rs.render_canvas_frame_rs(img, show_clipping=True)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))

    # Sombras empastadas: #0070ff -> R=0, G=112, B=255 -> en BGRA: [255, 112, 0, 255]
    assert list(arr[0, 0]) == [255, 112, 0, 255], f"Sombra empastada esperada [255, 112, 0, 255], obtenida {list(arr[0, 0])}"

    # Luces quemadas: #ff1744 -> R=255, G=23, B=68 -> en BGRA: [68, 23, 255, 255]
    assert list(arr[0, 1]) == [68, 23, 255, 255], f"Luz quemada esperada [68, 23, 255, 255], obtenida {list(arr[0, 1])}"

    # Píxel normal
    assert arr[0, 2, 0] == 128 and arr[0, 2, 1] == 128 and arr[0, 2, 2] == 128

    # 2. Con clipping desactivado
    buf_off = astroloom_rs.render_canvas_frame_rs(img, show_clipping=False)
    arr_off = np.frombuffer(buf_off, dtype=np.uint8).reshape((h, w, 4))
    assert list(arr_off[0, 0]) == [0, 0, 0, 255], "Con clipping=False sombra debe ser negro [0, 0, 0, 255]"
    assert arr_off[0, 1, 2] == 255, "Con clipping=False rojo saturado debe ser 255 sin colorear alerta"


def test_render_canvas_split_view():
    """Comprueba el comparador Antes/Después con cortina vertical y horizontal."""
    h, w = 20, 20
    primary = np.full((h, w, 3), 0.8, dtype=np.float32)
    secondary = np.full((h, w, 3), 0.2, dtype=np.float32)

    # 1. Cortina Vertical al 50%
    buf_v = astroloom_rs.render_canvas_frame_rs(
        primary,
        secondary_img=secondary,
        split_position=0.5,
        split_orientation="vertical"
    )
    arr_v = np.frombuffer(buf_v, dtype=np.uint8).reshape((h, w, 4))
    # Mitad izquierda (< 10) debe ser 'secondary' (0.2 -> 51)
    assert abs(int(arr_v[10, 2, 0]) - 51) <= 2, f"Lado izquierdo inesperado: {arr_v[10, 2, 0]}"
    # Mitad derecha (>= 10) debe ser 'primary' (0.8 -> 204)
    assert abs(int(arr_v[10, 15, 0]) - 204) <= 2, f"Lado derecho inesperado: {arr_v[10, 15, 0]}"

    # 2. Cortina Horizontal al 50%
    buf_h = astroloom_rs.render_canvas_frame_rs(
        primary,
        secondary_img=secondary,
        split_position=0.5,
        split_orientation="horizontal"
    )
    arr_h = np.frombuffer(buf_h, dtype=np.uint8).reshape((h, w, 4))
    # Mitad superior (< 10) debe ser 'secondary' (0.2 -> 51)
    assert abs(int(arr_h[2, 10, 0]) - 51) <= 2, f"Mitad superior inesperada: {arr_h[2, 10, 0]}"
    # Mitad inferior (>= 10) debe ser 'primary' (0.8 -> 204)
    assert abs(int(arr_h[15, 10, 0]) - 204) <= 2, f"Mitad inferior inesperada: {arr_h[15, 10, 0]}"


def test_render_canvas_lut_and_preallocated():
    """Comprueba la aplicación de LUT 1D de estirado y el uso de búfer preasignado."""
    h, w = 15, 15
    img = np.full((h, w, 3), 0.5, dtype=np.float32)

    # Inversor de curva LUT (65536 entradas)
    lut = np.linspace(255, 0, 65536, dtype=np.uint8)

    # Búfer preasignado de 15 * 15 * 4 bytes
    out_buf = bytearray(h * w * 4)
    ret_buf = astroloom_rs.render_canvas_frame_rs(img, lut=lut, out=out_buf)

    assert ret_buf is out_buf, "Debe mutar y retornar el mismo objeto bytearray"
    arr = np.frombuffer(out_buf, dtype=np.uint8).reshape((h, w, 4))
    # Con LUT invertida, 0.5 (medio rango) debe mapear a ~127
    assert abs(int(arr[0, 0, 0]) - 127) <= 2


def test_canvas_widget_integration(qapp):
    """Comprueba la integración de render_canvas_frame_rs directamente en MaskCanvas."""
    canvas = MaskCanvas(use_gpu_viewport=False)
    try:
        img_f32 = np.full((100, 100, 3), 0.7, dtype=np.float32)

        canvas.load_image(img_f32, display_stretched=img_f32)
        assert canvas.base_pixmap is not None
        assert canvas.base_pixmap.width() == 100
        assert canvas.base_pixmap.height() == 100
        assert abs(canvas.base_pixmap.toImage().pixelColor(50, 50).red() - int(round(0.7 * 255))) <= 2

        # Imagen con sombras empastadas (0.0) y luces quemadas (1.0) para validar colores de alerta
        clipped = img_f32.copy()
        clipped[10, 10] = 0.0
        clipped[20, 20] = 1.0
        canvas.load_image(clipped, display_stretched=clipped)
        canvas.set_clipping_state(True, True)
        qimg = canvas.base_pixmap.toImage()
        c_sh = qimg.pixelColor(10, 10)
        c_hi = qimg.pixelColor(20, 20)
        assert c_sh.blue() > c_sh.red() + 100, f"Sombra empastada no pintada azul: {c_sh.getRgb()}"
        assert c_hi.red() > c_hi.blue() + 100, f"Alta luz quemada no pintada rojo: {c_hi.getRgb()}"

        u8_frame = np.full((100, 100, 3), 128, dtype=np.uint8)
        canvas.update_display_u8(u8_frame)
        assert canvas.base_pixmap is not None
        assert canvas.base_pixmap.toImage().pixelColor(50, 50).red() == 128

        canvas.set_split_view_enabled(True)
        before_f32 = np.full((100, 100, 3), 0.3, dtype=np.float32)
        canvas.set_before_image(before_f32)
        assert canvas.before_pixmap is not None
        assert abs(canvas.before_pixmap.toImage().pixelColor(50, 50).red() - int(round(0.3 * 255))) <= 2

        assert canvas._render_buf is not None
        assert canvas._before_render_buf is not None
        assert len(canvas._render_buf) == 100 * 100 * 4
        assert len(canvas._before_render_buf) == 100 * 100 * 4

        canvas.set_before_image(None)
        assert canvas.before_pixmap is None
    finally:
        close_widget(canvas, qapp)


def test_render_canvas_zoom_rect_and_is_vertical():
    """Comprueba el renderizado directo de recortes 1:1 (zoom_rect) y el flag is_vertical."""
    h, w = 50, 60
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Rellenar una región específica con color identificable
    img[10:30, 20:50] = [0.1, 0.5, 0.9]

    # 1. zoom_rect sin split: recortar exactamente 30x20 desde (x=20, y=10)
    buf_crop = astroloom_rs.render_canvas_frame_rs(img, zoom_rect=(20, 10, 30, 20))
    assert len(buf_crop) == 30 * 20 * 4
    arr_crop = np.frombuffer(buf_crop, dtype=np.uint8).reshape((20, 30, 4))
    # BGRA: R=0.1 -> ~26, G=0.5 -> ~128, B=0.9 -> ~230
    assert abs(int(arr_crop[0, 0, 0]) - int(round(0.9 * 255))) <= 1
    assert abs(int(arr_crop[0, 0, 1]) - int(round(0.5 * 255))) <= 1
    assert abs(int(arr_crop[0, 0, 2]) - int(round(0.1 * 255))) <= 1

    # 2. zoom_rect con is_vertical=True y secondary_img
    sec = np.full((h, w, 3), 0.2, dtype=np.float32)
    buf_split_zoom = astroloom_rs.render_canvas_frame_rs(
        img,
        secondary_img=sec,
        split_position=0.5,  # split a x = 30
        is_vertical=True,
        zoom_rect=(20, 10, 30, 20),
    )
    assert len(buf_split_zoom) == 30 * 20 * 4
    arr_sz = np.frombuffer(buf_split_zoom, dtype=np.uint8).reshape((20, 30, 4))
    # Para x_rel = 0 (global x = 20 < 30) debe ser secondary (0.2 -> ~51)
    assert arr_sz[5, 0, 0] < 100
    # Para x_rel = 20 (global x = 40 >= 30) debe ser primary (0.9 -> ~230)
    assert arr_sz[5, 20, 0] > 180

