# gui/widgets/toast.py
"""
gui/widgets/toast.py - Notificaciones flotantes discretas (toasts) por ranura.
Reemplaza mensajes repetidos de la misma categoría (slot) en lugar de apilarlos
y es transparente al ratón para no interferir con el lienzo.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from gui.theme import (
    BG_CARD,
    STATUS_ERROR,
    STATUS_INFO,
    STATUS_SUCCESS,
    STATUS_WARNING,
    TEXT_PRIMARY,
)

_LEVEL_COLORS: Dict[str, str] = {
    "info": STATUS_INFO,
    "success": STATUS_SUCCESS,
    "warning": STATUS_WARNING,
    "error": STATUS_ERROR,
}

_LEVEL_DURATIONS_MS: Dict[str, int] = {
    "info": 4000,
    "success": 4000,
    "warning": 8000,
    "error": 8000,
}


class ToastManager(QWidget):
    """Superposición inferior-centrada que gestiona toasts agrupados por ranura (slot)."""

    BOTTOM_MARGIN = 16

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_StyledBackground, False)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._layout.setAlignment(Qt.AlignHCenter | Qt.AlignBottom)

        self._slots: Dict[str, Tuple[QLabel, QTimer]] = {}
        self._messages: Dict[str, str] = {}

        if parent is not None:
            parent.installEventFilter(self)
        self.hide()

    def show_toast(
        self,
        message: str,
        slot: str = "general",
        level: str = "info",
        duration_ms: Optional[int] = None,
    ) -> None:
        """Muestra o reemplaza el toast de la ranura indicada y reinicia su temporizador."""
        norm_level = level if level in _LEVEL_COLORS else "info"
        accent = _LEVEL_COLORS[norm_level]
        timeout = _LEVEL_DURATIONS_MS[norm_level] if duration_ms is None else max(0, int(duration_ms))

        if slot in self._slots:
            lbl, timer = self._slots[slot]
        else:
            lbl = QLabel(self)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setWordWrap(True)
            lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda s=slot: self.dismiss(s))
            self._layout.addWidget(lbl, 0, Qt.AlignHCenter)
            self._slots[slot] = (lbl, timer)

        lbl.setText(str(message))
        lbl.setStyleSheet(
            f"QLabel {{"
            f"  background-color: {BG_CARD};"
            f"  color: {TEXT_PRIMARY};"
            f"  border: 1px solid {accent};"
            f"  border-left: 3px solid {accent};"
            f"  border-radius: 6px;"
            f"  padding: 6px 14px;"
            f"  font-size: 12px;"
            f"  font-weight: 600;"
            f"}}"
        )
        parent = self.parentWidget()
        if parent is not None and parent.width() > 80:
            lbl.setMaximumWidth(max(220, int(parent.width() * 0.72)))
        lbl.show()
        self._messages[slot] = str(message)

        timer.stop()
        if timeout > 0:
            timer.start(timeout)

        self._reposition()
        self.show()
        self.raise_()

    def dismiss(self, slot: str) -> None:
        """Oculta y elimina el toast de una ranura concreta."""
        entry = self._slots.pop(slot, None)
        self._messages.pop(slot, None)
        if entry is None:
            return
        lbl, timer = entry
        timer.stop()
        self._layout.removeWidget(lbl)
        lbl.deleteLater()
        if not self._slots:
            self.hide()
        else:
            self._reposition()

    def clear(self) -> None:
        """Elimina todos los toasts activos y detiene sus temporizadores."""
        for slot in list(self._slots.keys()):
            self.dismiss(slot)

    def stop_timers(self) -> None:
        """Detiene todos los temporizadores activos (para cierre limpio)."""
        for _, timer in self._slots.values():
            timer.stop()

    def active_messages(self) -> Dict[str, str]:
        """Devuelve un diccionario {slot: mensaje} de los toasts visibles."""
        return dict(self._messages)

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        hint = self.sizeHint()
        max_w = max(220, parent.width() - 32)
        w = min(hint.width(), max_w)
        h = hint.height()
        x = max(0, (parent.width() - w) // 2)
        y = max(0, parent.height() - h - self.BOTTOM_MARGIN)
        self.setGeometry(x, y, w, h)

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() == QEvent.Resize and self._slots:
            self._reposition()
        return super().eventFilter(obj, event)
