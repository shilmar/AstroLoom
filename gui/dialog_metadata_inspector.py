# gui/dialog_metadata_inspector.py
"""
Diálogo flotante ligero y de solo lectura para inspeccionar metadatos
FITS / EXIF / XISF / TIFF / RAW / .devloom sin decodificar la imagen.
"""
from __future__ import annotations

import html
import os
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.i18n import translate_text
from core.viewer_io import extract_file_metadata, extract_metadata_summary
from gui.icons import get_icon
from gui.theme import (
    BG_CARD,
    BG_INPUT,
    BG_PANEL,
    BORDER_BASE,
    STATUS_INFO,
    STYLE_SECONDARY_BTN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


class MetadataInspectorDialog(QDialog):
    """Inspector flotante no modal de cabeceras y metadatos con resumen superior y filtro en vivo."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(translate_text("Inspector de Metadatos (FITS / EXIF)"))
        self.resize(620, 520)
        self.setStyleSheet(f"background-color: {BG_PANEL}; color: {TEXT_PRIMARY};")

        self._sources: List[Tuple[str, str]] = []
        self._rows: List[Tuple[str, str, str]] = []
        self._filtered_rows: List[Tuple[str, str, str]] = []
        self._current_path: str = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Cabecera: archivo, selector opcional (Imagen origen / .devloom) y copiar
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(6)

        self.lbl_file = QLabel("Sin archivo seleccionado")
        self.lbl_file.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700; font-size: 13px;")
        self.lbl_file.setWordWrap(True)
        hdr_row.addWidget(self.lbl_file, 1)

        self.combo_source = QComboBox()
        self.combo_source.setVisible(False)
        self.combo_source.currentIndexChanged.connect(self._on_source_changed)
        hdr_row.addWidget(self.combo_source)

        self.btn_copy = QPushButton("Copiar")
        self.btn_copy.setIcon(get_icon("copy", size=13, color=TEXT_SECONDARY))
        self.btn_copy.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_copy.setToolTip("Copia la fila seleccionada, o toda la tabla filtrada si no hay selección")
        self.btn_copy.clicked.connect(self._copy_to_clipboard)
        hdr_row.addWidget(self.btn_copy)

        root.addLayout(hdr_row)

        # Tira superior de resumen con claves astro / EXIF principales
        self.summary_frame = QFrame()
        self.summary_frame.setStyleSheet(
            f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 6px; }}"
        )
        sum_lay = QVBoxLayout(self.summary_frame)
        sum_lay.setContentsMargins(8, 6, 8, 6)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextFormat(Qt.RichText)
        self.lbl_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_summary.setStyleSheet("border: none; background: transparent; font-size: 12px;")
        sum_lay.addWidget(self.lbl_summary)
        self.summary_frame.setVisible(False)
        root.addWidget(self.summary_frame)

        # Buscador / filtro en vivo
        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("Filtrar EXIF / FITS (ej. EXPTIME, GAIN, CCD-TEMP, FILTER, ISO)...")
        self.edit_filter.setClearButtonEnabled(True)
        self.edit_filter.setStyleSheet(
            f"background-color: {BG_INPUT}; border: 1px solid {BORDER_BASE}; border-radius: 4px; padding: 5px 8px;"
        )
        self.edit_filter.textChanged.connect(self._apply_filter)
        root.addWidget(self.edit_filter)

        # Tabla de 3 columnas reutilizando el esquema de ViewerTab
        self.table_meta = QTableWidget(0, 3)
        self.table_meta.setHorizontalHeaderLabels(["Grupo", "Campo", "Valor"])
        self.table_meta.verticalHeader().setVisible(False)
        self.table_meta.verticalHeader().setDefaultSectionSize(22)
        self.table_meta.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_meta.setSelectionBehavior(QTableWidget.SelectRows)
        hdr = self.table_meta.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table_meta.setColumnWidth(1, 165)
        root.addWidget(self.table_meta, 1)

        self.lbl_count = QLabel("")
        self.lbl_count.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        root.addWidget(self.lbl_count)

        self._sc_close = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._sc_close.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_close.activated.connect(self.close)

    def set_filepath(self, filepath: str, label: str = "") -> None:
        """Carga los metadatos de un único archivo."""
        if not filepath:
            self.set_sources([])
            return
        self.set_sources([(label or os.path.basename(filepath), filepath)], active_index=0)

    def set_sources(self, sources: List[Tuple[str, str]], active_index: int = 0) -> None:
        """Configura una o varias fuentes (p. ej. imagen origen y proyecto .devloom)."""
        valid = [(lbl, path) for lbl, path in sources if path and os.path.exists(path)]
        self._sources = valid

        self.combo_source.blockSignals(True)
        self.combo_source.clear()
        for lbl, _ in valid:
            self.combo_source.addItem(lbl)
        if valid:
            idx = max(0, min(active_index, len(valid) - 1))
            self.combo_source.setCurrentIndex(idx)
        self.combo_source.setVisible(len(valid) > 1)
        self.combo_source.blockSignals(False)

        if valid:
            self._load_source_index(self.combo_source.currentIndex())
        else:
            self._current_path = ""
            self._rows = []
            self.lbl_file.setText("Sin archivo disponible")
            self.lbl_file.setToolTip("")
            self.summary_frame.setVisible(False)
            self._apply_filter()

    def _on_source_changed(self, idx: int) -> None:
        if 0 <= idx < len(self._sources):
            self._load_source_index(idx)

    def _load_source_index(self, idx: int) -> None:
        _, path = self._sources[idx]
        if path == self._current_path and self._rows:
            return
        self._current_path = path
        self.lbl_file.setText(os.path.basename(path))
        self.lbl_file.setToolTip(path)
        self.setWindowTitle(f"Inspector de Metadatos — {os.path.basename(path)}")

        self._rows = []
        self.summary_frame.setVisible(False)
        self.table_meta.setRowCount(0)
        self.lbl_count.setText("Cargando metadatos...")

        from gui.base_worker import run_latest_wins

        def _on_loaded(rows: List[Tuple[str, str, str]]) -> None:
            if path != self._current_path:
                return
            self._rows = rows
            self._update_summary_strip()
            self._apply_filter()

        def _on_err(_msg: str) -> None:
            if path != self._current_path:
                return
            self._rows = []
            self.summary_frame.setVisible(False)
            self._apply_filter()

        run_latest_wins(
            self,
            "metadata_inspector",
            lambda: extract_file_metadata(path),
            _on_loaded,
            _on_err,
        )

    def _update_summary_strip(self) -> None:
        summary = extract_metadata_summary(self._rows)
        if not summary:
            self.summary_frame.setVisible(False)
            return
        chunks = [
            f"<span style='color:{TEXT_SECONDARY};'>{html.escape(k)}:</span> "
            f"<span style='color:{STATUS_INFO}; font-weight:600;'>{html.escape(v)}</span>"
            for k, v in summary
        ]
        self.lbl_summary.setText(" &nbsp;&nbsp;•&nbsp;&nbsp; ".join(chunks))
        self.summary_frame.setVisible(True)

    def _apply_filter(self) -> None:
        needle = self.edit_filter.text().strip().lower()
        if needle:
            filtered = [
                r for r in self._rows
                if needle in r[0].lower() or needle in r[1].lower() or needle in r[2].lower()
            ]
        else:
            filtered = list(self._rows)
        self._filtered_rows = filtered

        self.table_meta.setRowCount(len(filtered))
        for r_idx, (cat, key, val) in enumerate(filtered):
            self.table_meta.setItem(r_idx, 0, QTableWidgetItem(cat))
            self.table_meta.setItem(r_idx, 1, QTableWidgetItem(key))
            self.table_meta.setItem(r_idx, 2, QTableWidgetItem(val))

        total = len(self._rows)
        shown = len(filtered)
        if needle:
            self.lbl_count.setText(f"{shown} / {total} campos coinciden")
        else:
            self.lbl_count.setText(f"{total} campos")

    def _copy_to_clipboard(self) -> None:
        selected = self.table_meta.selectionModel().selectedRows()
        if selected:
            lines = []
            for idx in selected:
                r = idx.row()
                if 0 <= r < len(self._filtered_rows):
                    _, key, val = self._filtered_rows[r]
                    lines.append(f"{key}: {val}")
            text = "\n".join(lines)
        else:
            text = "\n".join(f"{cat}\t{key}\t{val}" for cat, key, val in self._filtered_rows)
        if text:
            QApplication.clipboard().setText(text)
