# gui/developer/panels/panel_history.py
from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.i18n import tr
from gui.icons import get_icon
from gui.theme import (
    ACCENT_COBALT,
    STYLE_SECONDARY_BTN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


class HistoryPanel(QWidget):
    """Panel compacto de historial lineal Undo/Redo con salto multi-paso."""

    jump_requested = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_idx: int = 0
        self._entries: List[Tuple[str, str]] = []
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.list_history = QListWidget()
        self.list_history.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_history.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list_history.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_history.setMinimumHeight(110)
        self.list_history.setMaximumHeight(180)
        self.list_history.currentRowChanged.connect(self._update_action_button)
        self.list_history.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.list_history)

        self.btn_jump_to = QPushButton(tr("developer.history.current_state", "Estado actual"))
        self.btn_jump_to.setIcon(get_icon("history", color=TEXT_SECONDARY, size=13))
        self.btn_jump_to.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_jump_to.setCursor(Qt.PointingHandCursor)
        self.btn_jump_to.setEnabled(False)
        self.btn_jump_to.clicked.connect(self._on_jump_clicked)
        layout.addWidget(self.btn_jump_to)

    def refresh_entries(self, entries: List[Tuple[str, str]], current_idx: int) -> None:
        """
        Reconstruye la lista de pasos del historial.
        entries: lista ordenada de (etiqueta, kind) donde kind in {"origin", "past", "current", "future"}.
        """
        self._entries = list(entries)
        self._current_idx = max(0, min(current_idx, max(0, len(entries) - 1)))

        self.list_history.blockSignals(True)
        try:
            self.list_history.clear()
            for idx, (label, kind) in enumerate(entries):
                prefix = "● " if kind == "current" else f"{idx}. "
                item = QListWidgetItem(f"{prefix}{label}")
                item.setToolTip(label)
                font = item.font()
                if kind == "current":
                    font.setBold(True)
                    item.setForeground(QColor(ACCENT_COBALT))
                elif kind == "future":
                    font.setItalic(True)
                    item.setForeground(QColor(TEXT_MUTED))
                elif kind == "origin":
                    item.setForeground(QColor(TEXT_SECONDARY))
                else:
                    item.setForeground(QColor(TEXT_PRIMARY))
                item.setFont(font)
                self.list_history.addItem(item)

            if entries:
                self.list_history.setCurrentRow(self._current_idx)
                cur_item = self.list_history.item(self._current_idx)
                if cur_item is not None:
                    self.list_history.scrollToItem(cur_item, QAbstractItemView.PositionAtCenter)
        finally:
            self.list_history.blockSignals(False)

        self._update_action_button(self.list_history.currentRow())

    def _update_action_button(self, row: int) -> None:
        if row < 0 or row >= len(self._entries) or row == self._current_idx:
            self.btn_jump_to.setEnabled(False)
            self.btn_jump_to.setText(tr("developer.history.current_state", "Estado actual"))
            self.btn_jump_to.setIcon(get_icon("history", color=TEXT_MUTED, size=13))
            self.btn_jump_to.setToolTip(
                tr("developer.history.tip_select", "Selecciona un paso anterior o futuro y pulsa aquí (o doble clic) para saltar.")
            )
            return

        if row < self._current_idx:
            n = self._current_idx - row
            step_word = tr("developer.history.step_singular", "paso") if n == 1 else tr("developer.history.step_plural", "pasos")
            self.btn_jump_to.setText(
                tr("developer.history.undo_to", "Deshacer {n} {unit} hasta aquí").format(n=n, unit=step_word)
            )
            self.btn_jump_to.setIcon(get_icon("undo", color=TEXT_PRIMARY, size=13))
            self.btn_jump_to.setToolTip(
                tr("developer.history.tip_undo_to", "Deshace {n} {unit} hasta: {label}").format(
                    n=n, unit=step_word, label=self._entries[row][0]
                )
            )
        else:
            n = row - self._current_idx
            step_word = tr("developer.history.step_singular", "paso") if n == 1 else tr("developer.history.step_plural", "pasos")
            self.btn_jump_to.setText(
                tr("developer.history.redo_to", "Rehacer {n} {unit} hasta aquí").format(n=n, unit=step_word)
            )
            self.btn_jump_to.setIcon(get_icon("redo", color=TEXT_PRIMARY, size=13))
            self.btn_jump_to.setToolTip(
                tr("developer.history.tip_redo_to", "Rehace {n} {unit} hasta: {label}").format(
                    n=n, unit=step_word, label=self._entries[row][0]
                )
            )
        self.btn_jump_to.setEnabled(True)

    def _on_jump_clicked(self) -> None:
        row = self.list_history.currentRow()
        if 0 <= row < len(self._entries) and row != self._current_idx:
            self.jump_requested.emit(row)

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        row = self.list_history.row(item)
        if 0 <= row < len(self._entries) and row != self._current_idx:
            self.jump_requested.emit(row)

    def retranslate_ui(self) -> None:
        self._update_action_button(self.list_history.currentRow())
