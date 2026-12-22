"""Lecturas RGB/L ancladas (Pinned Readouts) sobre el lienzo del Revelador."""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPen


def sample_readout_pixel(
    img: Optional[np.ndarray],
    u: float,
    v: float,
    radius: int = 1,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Muestrea un parche pequeño alrededor de (u, v) en [0, 1] y devuelve (r, g, b, luma)
    del píxel más cercano a la media del parche (Rec.709), evitando readbacks extra de GPU.
    """
    if img is None or not isinstance(img, np.ndarray) or img.size == 0 or img.ndim < 2:
        return None
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None

    cx = int(round(max(0.0, min(1.0, float(u))) * max(0, w - 1)))
    cy = int(round(max(0.0, min(1.0, float(v))) * max(0, h - 1)))
    x1 = max(0, cx - radius)
    x2 = min(w, cx + radius + 1)
    y1 = max(0, cy - radius)
    y2 = min(h, cy + radius + 1)

    patch = img[y1:y2, x1:x2]
    if patch.dtype == np.uint8:
        pf = patch.astype(np.float32) * (1.0 / 255.0)
    elif patch.dtype == np.uint16:
        pf = patch.astype(np.float32) * (1.0 / 65535.0)
    else:
        pf = np.clip(patch.astype(np.float32, copy=False), 0.0, 1.0)

    if pf.ndim == 2:
        rgb = np.repeat(pf[..., np.newaxis], 3, axis=2)
    elif pf.shape[2] == 1:
        rgb = np.repeat(pf, 3, axis=2)
    else:
        rgb = pf[..., :3]

    flat = rgb.reshape(-1, 3)
    mean_rgb = flat.mean(axis=0)
    dists = np.sum((flat - mean_rgb) ** 2, axis=1)
    nearest = flat[int(np.argmin(dists))]
    r, g, b = float(nearest[0]), float(nearest[1]), float(nearest[2])
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (r, g, b, luma)


def norm_img_to_widget(canvas, u: float, v: float) -> Optional[QPointF]:
    """Convierte coordenada normalizada [0, 1] de imagen completa a posición del widget."""
    if not canvas.base_pixmap or canvas.base_pixmap.isNull():
        return None
    target_rect, source_rect, scale = canvas.get_render_geometry()
    if scale <= 0:
        return None

    if (
        canvas.is_zoomed
        and canvas.external_zoom_handler
        and canvas.external_crop_rect is not None
        and canvas.external_full_shape is not None
    ):
        x1, y1, _, _ = canvas.external_crop_rect
        fh, fw = canvas.external_full_shape
        px_x = float(u) * float(fw) - float(x1)
        px_y = float(v) * float(fh) - float(y1)
    else:
        px_x = float(u) * float(canvas.base_pixmap.width())
        px_y = float(v) * float(canvas.base_pixmap.height())

    sx = target_rect.x() + (px_x - source_rect.x()) * scale
    sy = target_rect.y() + (px_y - source_rect.y()) * scale
    return QPointF(sx, sy)


def is_in_before_half(canvas, pt: QPointF) -> bool:
    """Indica si `pt` cae en la mitad 'Antes' cuando split view está activo."""
    if not getattr(canvas, "split_view_enabled", False):
        return False
    target_rect, _, _ = canvas.get_render_geometry()
    if target_rect.isEmpty():
        return False
    helper = getattr(canvas, "_split_helper", None)
    if helper is None:
        return False
    if helper.orientation == "horizontal":
        split_y = target_rect.top() + target_rect.height() * helper.position
        return pt.y() < split_y
    split_x = target_rect.left() + target_rect.width() * helper.position
    return pt.x() < split_x


def readout_card_rect(pt: QPointF, mode: str) -> QRectF:
    w = 54.0 if mode == "l" else (136.0 if mode == "lin" else 118.0)
    h = 20.0
    return QRectF(pt.x() + 10.0, pt.y() - 24.0, w, h)


def hit_test_readout(canvas, pt: QPointF) -> Optional[int]:
    """Devuelve el índice del readout bajo `pt` (cruceta o tarjeta), o None."""
    readouts = getattr(canvas, "_pinned_readouts", None)
    if not readouts:
        return None
    mode = getattr(canvas, "_readout_display_mode", "rgb_l")
    for idx in range(len(readouts) - 1, -1, -1):
        ro = readouts[idx]
        wpt = norm_img_to_widget(canvas, ro["u"], ro["v"])
        if wpt is None or is_in_before_half(canvas, wpt):
            continue
        if (wpt - pt).manhattanLength() <= 10.0:
            return idx
        if readout_card_rect(wpt, mode).contains(pt):
            return idx
    return None


def format_readout_text(sample: Tuple[float, float, float, float], mode: str, idx: int) -> str:
    r, g, b, luma = sample
    if mode == "l":
        return f"#{idx + 1} L:{int(round(luma * 255))}"
    if mode == "lin":
        return f"#{idx + 1} {r:.3f} {g:.3f} {b:.3f}"
    return (
        f"#{idx + 1} R:{int(round(r * 255))} "
        f"G:{int(round(g * 255))} B:{int(round(b * 255))} L:{int(round(luma * 255))}"
    )


def draw_pinned_readouts(canvas, painter) -> None:
    readouts = getattr(canvas, "_pinned_readouts", None)
    if not readouts:
        return
    mode = getattr(canvas, "_readout_display_mode", "rgb_l")
    src_img = (
        getattr(canvas, "_readout_linear_img", None)
        if mode == "lin"
        else None
    )
    if src_img is None:
        src_img = getattr(canvas, "_cached_display_u8", None)
    if src_img is None:
        src_img = getattr(canvas, "orig_rgb", None)
    if src_img is None:
        return

    font = QFont()
    font.setPixelSize(10)
    painter.save()
    painter.setFont(font)

    for idx, ro in enumerate(readouts):
        wpt = norm_img_to_widget(canvas, ro["u"], ro["v"])
        if wpt is None or is_in_before_half(canvas, wpt):
            continue
        sample = sample_readout_pixel(src_img, ro["u"], ro["v"])
        if sample is None:
            continue

        # Cruceta con doble trazo para contraste sobre estrellas y sombras.
        painter.setPen(QPen(QColor(0, 0, 0, 200), 2.5))
        painter.drawEllipse(wpt, 5.0, 5.0)
        painter.drawLine(QPointF(wpt.x() - 8, wpt.y()), QPointF(wpt.x() + 8, wpt.y()))
        painter.drawLine(QPointF(wpt.x(), wpt.y() - 8), QPointF(wpt.x(), wpt.y() + 8))

        painter.setPen(QPen(QColor(250, 204, 21, 240), 1.2))
        painter.drawEllipse(wpt, 5.0, 5.0)
        painter.drawLine(QPointF(wpt.x() - 8, wpt.y()), QPointF(wpt.x() + 8, wpt.y()))
        painter.drawLine(QPointF(wpt.x(), wpt.y() - 8), QPointF(wpt.x(), wpt.y() + 8))

        txt = format_readout_text(sample, mode, idx)
        fm = painter.fontMetrics()
        card_w = max(readout_card_rect(wpt, mode).width(), float(fm.horizontalAdvance(txt)) + 10.0)
        rect = QRectF(wpt.x() + 10.0, wpt.y() - 24.0, card_w, 19.0)
        if rect.right() > canvas.width() - 4:
            rect.moveRight(wpt.x() - 10.0)
        if rect.top() < 4:
            rect.moveTop(wpt.y() + 8.0)

        painter.setBrush(QBrush(QColor(15, 23, 42, 220)))
        painter.setPen(QPen(QColor(250, 204, 21, 180), 1.0))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(rect, Qt.AlignCenter, txt)

    painter.restore()
