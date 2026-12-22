# gui/widgets/live_histogram.py
"""
gui/widgets/live_histogram.py - Histograma RGB y Scopes en Tiempo Real (Waveform, Parade, Vectorscopio).
Soporta compresión logarítmica, ponderación por máscara activa ("Máscara") e indicadores
interactivos de recorte de sombras y altas luces.
"""
from typing import Optional
import numpy as np

from core.histogram import compute_scopes
from core.i18n import translate_text

from PySide6.QtCore import Qt, QRect, QRectF, Signal
from PySide6.QtGui import (
    QPainter, QPainterPath, QColor, QPen, QBrush, QImage,
)
from PySide6.QtWidgets import QWidget, QSizePolicy
from gui.theme import (
    ACCENT_COBALT, BG_CARD, BG_CARD_HEADER, BG_HOVER, BG_PANEL,
    OVERLAY_ACTIVE, STATUS_ERROR, STATUS_INFO, TEXT_MUTED, TEXT_PRIMARY,
)

_SCOPE_BUTTONS = (
    ("rgb", "RGB"),
    ("waveform", "Wave"),
    ("parade", "Parade"),
    ("vectorscope", "Vect"),
)


def _build_vectorscope_backdrop(size: int) -> np.ndarray:
    """Mapa RGB (size x size x 3) con el color cromático real de cada celda Cb/Cr a luma media."""
    coords = (np.arange(size, dtype=np.float32) / float(max(1, size - 1))) - 0.5
    cb = coords[np.newaxis, :]
    cr = -coords[:, np.newaxis]
    y = 0.55
    r = np.broadcast_to(np.clip(y + 1.5748 * cr, 0.0, 1.0), (size, size))
    g = np.clip(y - 0.187324 * cb - 0.468124 * cr, 0.0, 1.0)
    b = np.broadcast_to(np.clip(y + 1.8556 * cb, 0.0, 1.0), (size, size))
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _scale_trace_995(arr: np.ndarray) -> np.ndarray:
    nz = arr[arr > 0.0]
    if nz.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    peak = float(np.percentile(nz, 99.5))
    if peak <= 1e-5:
        peak = float(nz.max())
    return np.clip(arr / max(peak, 1e-5), 0.0, 1.0).astype(np.float32)


class LiveRGBHistogramWidget(QWidget):
    """
    Widget de Histograma RGB / Waveform / Parade / Vectorscopio en vivo.
    Permite ponderar los bins por la máscara de capa activa ("Máscara").
    """
    clippingChanged = Signal(bool, bool)  # (shadows_active, highlights_active)
    scopeChanged = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(220, 138)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(142)
        self.setMouseTracking(True)

        self._scope_mode: str = "rgb"  # "rgb" | "waveform" | "parade" | "vectorscope"
        self._mask_weighted: bool = False
        self._mask_available: bool = False

        # Datos normalizados (256 elementos cada uno, 0.0 a 1.0)
        self._hist_r: Optional[np.ndarray] = None
        self._hist_g: Optional[np.ndarray] = None
        self._hist_b: Optional[np.ndarray] = None
        self._hist_lum: Optional[np.ndarray] = None
        self._waveform: Optional[np.ndarray] = None
        self._vectorscope: Optional[np.ndarray] = None
        self._vec_backdrop = _build_vectorscope_backdrop(208)

        # Estado de recorte
        self._has_shadow_clip: bool = False
        self._has_highlight_clip: bool = False
        self._clip_shadows_active: bool = False
        self._clip_highlights_active: bool = False

        # Modo de canal heredado para compatibilidad
        self._active_channel_mode: str = "rgb"
        self._btn_rects: list[tuple[str, QRect]] = []
        self._mask_btn_rect = QRect()

    def scope_mode(self) -> str:
        return self._scope_mode

    def is_mask_weighted(self) -> bool:
        return self._mask_weighted

    def set_mask_available(self, available: bool) -> None:
        avail = bool(available)
        if self._mask_available != avail:
            self._mask_available = avail
            self.update()

    def set_scope_mode(self, mode: str) -> None:
        if mode not in ("rgb", "waveform", "parade", "vectorscope"):
            return
        if self._scope_mode != mode:
            self._scope_mode = mode
            self.setFixedHeight(208 if mode == "vectorscope" else (160 if mode in ("waveform", "parade") else 142))
            self.scopeChanged.emit()
            self.update()

    def set_mask_weighted(self, weighted: bool) -> None:
        w = bool(weighted)
        if self._mask_weighted != w:
            self._mask_weighted = w
            self.scopeChanged.emit()
            self.update()

    def update_from_image(
        self,
        img_rgb: Optional[np.ndarray],
        mask: Optional[np.ndarray] = None,
        mask_available: Optional[bool] = None,
    ) -> None:
        """Actualiza histograma y el scope activo (opcionalmente ponderado por `mask`)."""
        if mask_available is not None:
            self._mask_available = bool(mask_available)
        eff_mask = mask if (self._mask_weighted and mask is not None) else None
        data = compute_scopes(img_rgb, mode=self._scope_mode, mask=eff_mask)
        self._hist_r = data["hist_r"]
        self._hist_g = data["hist_g"]
        self._hist_b = data["hist_b"]
        self._hist_lum = data["hist_lum"]
        self._waveform = data["waveform"]
        self._vectorscope = data["vectorscope"]
        self._has_shadow_clip = data["has_shadow_clip"]
        self._has_highlight_clip = data["has_highlight_clip"]
        self.update()

    def set_clipping_states(self, shadows: bool, highlights: bool) -> None:
        self._clip_shadows_active = shadows
        self._clip_highlights_active = highlights
        self.update()

    def toggle_shadow_clipping(self) -> None:
        self._clip_shadows_active = not self._clip_shadows_active
        self.clippingChanged.emit(self._clip_shadows_active, self._clip_highlights_active)
        self.update()

    def toggle_highlight_clipping(self) -> None:
        self._clip_highlights_active = not self._clip_highlights_active
        self.clippingChanged.emit(self._clip_shadows_active, self._clip_highlights_active)
        self.update()

    def _layout_header(self, margin_x: int, inner_w: int) -> None:
        y = 4
        h = 18
        mask_w = 54
        btns_total_w = max(80, inner_w - mask_w - 6)
        bw = btns_total_w // len(_SCOPE_BUTTONS)
        self._btn_rects = []
        x = margin_x
        for key, _label in _SCOPE_BUTTONS:
            self._btn_rects.append((key, QRect(x, y, bw - 2, h)))
            x += bw
        self._mask_btn_rect = QRect(margin_x + inner_w - mask_w, y, mask_w, h)

    def _draw_header(self, painter: QPainter) -> None:
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        labels = dict(_SCOPE_BUTTONS)
        for key, rect in self._btn_rects:
            active = (self._scope_mode == key)
            painter.setBrush(QBrush(QColor(ACCENT_COBALT) if active else QColor(BG_CARD_HEADER)))
            painter.setPen(QPen(QColor(ACCENT_COBALT) if active else QColor(BG_CARD), 1.0))
            painter.drawRoundedRect(rect, 3.0, 3.0)
            painter.setPen(QColor("#ffffff") if active else QColor(TEXT_MUTED))
            painter.drawText(rect, Qt.AlignCenter, labels[key])

        mr = self._mask_btn_rect
        active_m = self._mask_weighted and self._mask_available
        painter.setBrush(QBrush(QColor(ACCENT_COBALT) if active_m else QColor(BG_CARD_HEADER)))
        painter.setPen(QPen(QColor(ACCENT_COBALT) if active_m else QColor(BG_CARD), 1.0))
        painter.drawRoundedRect(mr, 3.0, 3.0)
        if not self._mask_available:
            painter.setPen(QColor(BG_HOVER))
        else:
            painter.setPen(QColor("#ffffff") if active_m else QColor(TEXT_PRIMARY))
        painter.drawText(mr, Qt.AlignCenter, translate_text("Máscara"))

    def _draw_waveform_or_parade(self, painter: QPainter, card_rect: QRectF, parade: bool) -> None:
        wf = self._waveform
        if wf is None:
            return
        # wf shape: (3, wave_bins, 256) -> imagen (256 alto x W ancho).
        r_s = _scale_trace_995(wf[0].T[::-1, :])
        g_s = _scale_trace_995(wf[1].T[::-1, :])
        b_s = _scale_trace_995(wf[2].T[::-1, :])

        if not parade:
            gain = 0.85
            rgb = np.stack([
                np.clip(r_s * gain, 0.0, 1.0),
                np.clip(g_s * gain, 0.0, 1.0),
                np.clip(b_s * gain, 0.0, 1.0),
            ], axis=-1)
        else:
            # 3 paneles lado a lado con leve separación oscura.
            h_wf, w_wf = r_s.shape
            sep = 4
            out_w = w_wf * 3 + sep * 2
            rgb = np.zeros((h_wf, out_w, 3), dtype=np.float32)
            rgb[:, 0:w_wf, 0] = r_s
            rgb[:, w_wf + sep:w_wf * 2 + sep, 1] = g_s
            rgb[:, w_wf * 2 + sep * 2:w_wf * 3 + sep * 2, 2] = b_s

        u8 = np.ascontiguousarray(np.rint(rgb * 255.0).astype(np.uint8))
        ih, iw = u8.shape[:2]
        qimg = QImage(u8.data, iw, ih, iw * 3, QImage.Format_RGB888).copy()
        painter.drawImage(card_rect.adjusted(2, 2, -2, -2), qimg)

    def _draw_vectorscope(self, painter: QPainter, card_rect: QRectF) -> None:
        vs = self._vectorscope
        if vs is None:
            return
        side = min(card_rect.width(), card_rect.height()) - 6.0
        sq = QRectF(
            card_rect.center().x() - side * 0.5,
            card_rect.center().y() - side * 0.5,
            side,
            side,
        )
        vs_log = np.log1p(np.maximum(vs, 0.0))
        peak = max(float(vs_log.max()), 1e-5)
        intensity = (vs_log / peak)[..., np.newaxis]
        rgb = np.clip(self._vec_backdrop * (intensity * 1.35), 0.0, 1.0)
        u8 = np.ascontiguousarray(np.rint(rgb * 255.0).astype(np.uint8))
        ih, iw = u8.shape[:2]
        qimg = QImage(u8.data, iw, ih, iw * 3, QImage.Format_RGB888).copy()
        painter.drawImage(sq, qimg)

        # Graticula: anillos 25%/50%, ejes y línea de tono piel (123° desde +Cb).
        c = sq.center()
        rad = sq.width() * 0.5
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 45), 1.0))
        painter.drawEllipse(c, rad * 0.25, rad * 0.25)
        painter.drawEllipse(c, rad * 0.50, rad * 0.50)
        painter.drawLine(int(sq.left()), int(c.y()), int(sq.right()), int(c.y()))
        painter.drawLine(int(c.x()), int(sq.top()), int(c.x()), int(sq.bottom()))

        ang = np.deg2rad(123.0)
        dx = float(np.cos(ang)) * rad * 0.85
        dy = -float(np.sin(ang)) * rad * 0.85
        painter.setPen(QPen(QColor(251, 191, 36, 95), 1.0, Qt.DashLine))
        painter.drawLine(int(c.x()), int(c.y()), int(c.x() + dx), int(c.y() + dy))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()

        margin_x = 8
        margin_top = 26
        margin_bottom = 8

        inner_w = max(1, w - 2 * margin_x)
        inner_h = max(1, h - margin_top - margin_bottom)

        self._layout_header(margin_x, inner_w)
        self._draw_header(painter)

        # 1. Fondo de tarjeta oscura en relieve
        card_rect = QRectF(margin_x, margin_top, inner_w, inner_h)
        painter.setBrush(QBrush(QColor(BG_CARD_HEADER)))
        painter.setPen(QPen(QColor(BG_CARD), 1.0))
        painter.drawRoundedRect(card_rect, 6.0, 6.0)

        # 2. Rejilla sutil
        if self._scope_mode in ("rgb", "waveform", "parade"):
            painter.setPen(QPen(QColor(BG_PANEL), 1.0, Qt.DotLine))
            for pct in (0.25, 0.50, 0.75):
                gx = margin_x + inner_w * pct
                painter.drawLine(int(gx), margin_top, int(gx), margin_top + inner_h)

        # 3. Contenido según scope activo
        if self._hist_r is None:
            painter.setPen(QColor(TEXT_MUTED))
            font = painter.font()
            font.setPixelSize(11)
            painter.setFont(font)
            painter.drawText(card_rect, Qt.AlignCenter, translate_text("Sin datos de imagen"))
        elif self._scope_mode == "waveform":
            self._draw_waveform_or_parade(painter, card_rect, parade=False)
        elif self._scope_mode == "parade":
            self._draw_waveform_or_parade(painter, card_rect, parade=True)
        elif self._scope_mode == "vectorscope":
            self._draw_vectorscope(painter, card_rect)
        else:
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)

            def make_hist_path(data: np.ndarray) -> QPainterPath:
                path = QPainterPath()
                base_y = margin_top + inner_h - 1
                path.moveTo(margin_x, base_y)
                for i in range(256):
                    px = margin_x + (i / 255.0) * inner_w
                    py = base_y - (data[i] * (inner_h - 4))
                    path.lineTo(px, py)
                path.lineTo(margin_x + inner_w, base_y)
                path.closeSubpath()
                return path

            if self._active_channel_mode in ("rgb", "b"):
                painter.setBrush(QBrush(QColor(59, 130, 246, 50)))
                painter.setPen(QPen(QColor(59, 130, 246, 180), 1.2))
                painter.drawPath(make_hist_path(self._hist_b))
            if self._active_channel_mode in ("rgb", "g"):
                painter.setBrush(QBrush(QColor(34, 197, 94, 50)))
                painter.setPen(QPen(QColor(34, 197, 94, 180), 1.2))
                painter.drawPath(make_hist_path(self._hist_g))
            if self._active_channel_mode in ("rgb", "r"):
                painter.setBrush(QBrush(QColor(239, 68, 68, 50)))
                painter.setPen(QPen(QColor(239, 68, 68, 180), 1.2))
                painter.drawPath(make_hist_path(self._hist_r))
            if self._active_channel_mode in ("rgb", "lum"):
                path_l = QPainterPath()
                base_y = margin_top + inner_h - 1
                path_l.moveTo(margin_x, base_y - (self._hist_lum[0] * (inner_h - 4)))
                for i in range(1, 256):
                    px = margin_x + (i / 255.0) * inner_w
                    py = base_y - (self._hist_lum[i] * (inner_h - 4))
                    path_l.lineTo(px, py)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(241, 245, 249, 160), 1.2))
                painter.drawPath(path_l)

        # 4. Indicadores de recorte triangulares en las esquinas
        tl_box = QRectF(margin_x + 3, margin_top + 3, 16, 16)
        color_shadow = QColor(OVERLAY_ACTIVE) if self._clip_shadows_active else (
            QColor(STATUS_INFO) if self._has_shadow_clip else QColor(BG_HOVER)
        )
        painter.setBrush(QBrush(color_shadow))
        painter.setPen(Qt.NoPen)
        tri_sh = QPainterPath()
        tri_sh.moveTo(tl_box.left() + 8, tl_box.top() + 3)
        tri_sh.lineTo(tl_box.left() + 3, tl_box.top() + 12)
        tri_sh.lineTo(tl_box.left() + 13, tl_box.top() + 12)
        tri_sh.closeSubpath()
        painter.drawPath(tri_sh)

        tr_box = QRectF(margin_x + inner_w - 19, margin_top + 3, 16, 16)
        color_hl = QColor(STATUS_ERROR) if self._clip_highlights_active else (
            QColor("#fb7185") if self._has_highlight_clip else QColor(BG_HOVER)
        )
        painter.setBrush(QBrush(color_hl))
        painter.setPen(Qt.NoPen)
        tri_hl = QPainterPath()
        tri_hl.moveTo(tr_box.left() + 8, tr_box.top() + 3)
        tri_hl.lineTo(tr_box.left() + 3, tr_box.top() + 12)
        tri_hl.lineTo(tr_box.left() + 13, tr_box.top() + 12)
        tri_hl.closeSubpath()
        painter.drawPath(tri_hl)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            margin_x = 8
            margin_top = 26
            w = self.width()
            inner_w = max(1, w - 2 * margin_x)
            pos = event.position().toPoint()
            if not self._btn_rects:
                self._layout_header(margin_x, inner_w)

            for key, rect in self._btn_rects:
                if rect.contains(pos):
                    self.set_scope_mode(key)
                    return
            if self._mask_btn_rect.contains(pos):
                if self._mask_available or self._mask_weighted:
                    self.set_mask_weighted(not self._mask_weighted)
                return

            tl_rect = QRect(margin_x + 1, margin_top + 1, 20, 20)
            tr_rect = QRect(margin_x + inner_w - 21, margin_top + 1, 20, 20)
            if tl_rect.contains(pos):
                self.toggle_shadow_clipping()
                return
            elif tr_rect.contains(pos):
                self.toggle_highlight_clipping()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        margin_x = 8
        margin_top = 26
        w = self.width()
        inner_w = max(1, w - 2 * margin_x)
        pos = event.position().toPoint()
        if not self._btn_rects:
            self._layout_header(margin_x, inner_w)

        if any(rect.contains(pos) for _, rect in self._btn_rects):
            self.setToolTip(translate_text("Cambiar modo de scope (RGB / Waveform / Parade / Vectorscopio)"))
            self.setCursor(Qt.PointingHandCursor)
            super().mouseMoveEvent(event)
            return
        if self._mask_btn_rect.contains(pos):
            self.setToolTip(
                translate_text("Ponderar scopes por la máscara seleccionada (Solo selección)")
                if self._mask_available
                else translate_text("No hay máscara activa para ponderar los scopes")
            )
            self.setCursor(Qt.PointingHandCursor if self._mask_available else Qt.ArrowCursor)
            super().mouseMoveEvent(event)
            return

        tl_rect = QRect(margin_x + 1, margin_top + 1, 20, 20)
        tr_rect = QRect(margin_x + inner_w - 21, margin_top + 1, 20, 20)
        if tl_rect.contains(pos):
            status = " [Activo]" if self._clip_shadows_active else " [Inactivo]"
            detect = " (Hay sombras a 0.0)" if self._has_shadow_clip else ""
            self.setToolTip(f"Alerta de Recorte de Sombras (Azul){status}{detect}\nHaz clic para alternar (Atajo: J)")
            self.setCursor(Qt.PointingHandCursor)
        elif tr_rect.contains(pos):
            status = " [Activo]" if self._clip_highlights_active else " [Inactivo]"
            detect = " (Hay luces a 1.0)" if self._has_highlight_clip else ""
            self.setToolTip(f"Alerta de Recorte de Altas Luces (Rojo){status}{detect}\nHaz clic para alternar (Atajo: J)")
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.setToolTip("Scopes en tiempo real (Histograma / Waveform / Parade / Vectorscopio)")
            self.setCursor(Qt.ArrowCursor)

        super().mouseMoveEvent(event)
