# gui/ui_translator.py
"""
gui/ui_translator.py - Retraducción en vivo del árbol de widgets Qt usando core/i18n.py.

Preserva los textos originales en propiedades dinámicas de Qt para permitir
alternar idiomas (ES <-> EN) en tiempo de ejecución sin reiniciar la aplicación,
cubriendo pestañas perezosas, subpaneles, diálogos modales y QMessageBox.
"""
from __future__ import annotations

from typing import Callable, Optional
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDialog,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QTabWidget,
    QTableWidget,
    QTextEdit,
    QWidget,
)

from core.i18n import get_i18n, translate_text

_ITEM_ORIG_ROLE = Qt.UserRole + 77
_ITEM_LAST_ROLE = Qt.UserRole + 78


def _sync_prop_text(
    obj: QObject,
    prop_key: str,
    getter: Callable[[], str],
    setter: Callable[[str], None],
) -> None:
    """Sincroniza una propiedad textual conservando su origen en español."""
    curr = getter() or ""
    src_name = f"_i18n_src_{prop_key}"
    last_name = f"_i18n_last_{prop_key}"

    prev_src = obj.property(src_name)
    prev_last = obj.property(last_name)

    if prev_src is None:
        src = curr
        obj.setProperty(src_name, src)
    elif prev_last is not None and curr != prev_last:
        # El código actualizó el texto dinámicamente después de la última traducción
        src = curr
        obj.setProperty(src_name, src)
    else:
        src = str(prev_src)

    translated = translate_text(src)
    obj.setProperty(last_name, translated)
    if translated != curr:
        setter(translated)


def _translate_single_object(obj: QObject) -> None:
    if isinstance(obj, QAction):
        _sync_prop_text(obj, "text", obj.text, obj.setText)
        _sync_prop_text(obj, "tip", obj.toolTip, obj.setToolTip)
        _sync_prop_text(obj, "stip", obj.statusTip, obj.setStatusTip)
        return

    if not isinstance(obj, QWidget):
        return

    if obj.isWindow() or isinstance(obj, QDialog):
        _sync_prop_text(obj, "wtitle", obj.windowTitle, obj.setWindowTitle)

    _sync_prop_text(obj, "tip", obj.toolTip, obj.setToolTip)
    _sync_prop_text(obj, "stip", obj.statusTip, obj.setStatusTip)

    if obj.metaObject().className() == "PrecisionSpinBox" or hasattr(obj, "specialValueText"):
        try:
            _sync_prop_text(obj, "svt", obj.specialValueText, obj.setSpecialValueText)
            _sync_prop_text(obj, "suf", obj.suffix, obj.setSuffix)
        except Exception:
            pass
        return

    if isinstance(obj, QMessageBox):
        _sync_prop_text(obj, "mb_text", obj.text, obj.setText)
        _sync_prop_text(obj, "mb_info", obj.informativeText, obj.setInformativeText)
        _sync_prop_text(obj, "mb_det", obj.detailedText, obj.setDetailedText)
        return

    if isinstance(obj, QLabel):
        txt = obj.text()
        if txt not in ("●", "○", "✓", ""):
            _sync_prop_text(obj, "text", obj.text, obj.setText)
    elif isinstance(obj, QAbstractButton):
        if obj.objectName() != "SectionSwitch" and obj.text() != "●":
            _sync_prop_text(obj, "text", obj.text, obj.setText)
    elif isinstance(obj, QGroupBox):
        _sync_prop_text(obj, "title", obj.title, obj.setTitle)
    elif isinstance(obj, (QLineEdit, QTextEdit, QPlainTextEdit)):
        _sync_prop_text(obj, "ph", obj.placeholderText, obj.setPlaceholderText)
    elif isinstance(obj, QComboBox):
        for i in range(obj.count()):
            curr = obj.itemText(i)
            src = obj.itemData(i, _ITEM_ORIG_ROLE)
            last = obj.itemData(i, _ITEM_LAST_ROLE)
            if src is None or (last is not None and curr != last):
                src = curr
                obj.setItemData(i, src, _ITEM_ORIG_ROLE)
            translated = translate_text(str(src))
            obj.setItemData(i, translated, _ITEM_LAST_ROLE)
            if translated != curr:
                obj.setItemText(i, translated)
    elif isinstance(obj, QTabWidget):
        for i in range(obj.count()):
            _sync_prop_text(
                obj,
                f"tab_{i}",
                lambda idx=i: obj.tabText(idx),
                lambda val, idx=i: obj.setTabText(idx, val),
            )
            _sync_prop_text(
                obj,
                f"tabtip_{i}",
                lambda idx=i: obj.tabToolTip(idx),
                lambda val, idx=i: obj.setTabToolTip(idx, val),
            )
    elif isinstance(obj, QTableWidget):
        for c in range(obj.columnCount()):
            item = obj.horizontalHeaderItem(c)
            if item is not None:
                src = item.data(_ITEM_ORIG_ROLE)
                curr = item.text()
                if src is None:
                    src = curr
                    item.setData(_ITEM_ORIG_ROLE, src)
                tr_txt = translate_text(str(src))
                if tr_txt != curr:
                    item.setText(tr_txt)
        for r in range(obj.rowCount()):
            item = obj.verticalHeaderItem(r)
            if item is not None:
                src = item.data(_ITEM_ORIG_ROLE)
                curr = item.text()
                if src is None:
                    src = curr
                    item.setData(_ITEM_ORIG_ROLE, src)
                tr_txt = translate_text(str(src))
                if tr_txt != curr:
                    item.setText(tr_txt)

    for act in obj.actions():
        _translate_single_object(act)


def retranslate_widget_tree(root: Optional[QObject]) -> None:
    """Recorre `root` y sus descendientes aplicando las traducciones del idioma activo."""
    if root is None:
        return
    _translate_single_object(root)
    for child in root.findChildren(QObject):
        if isinstance(child, (QWidget, QAction)):
            _translate_single_object(child)


class _GlobalUiI18nFilter(QObject):
    """Traduce automáticamente diálogos, menús, paneles dinámicos, combos y QMessageBox al mostrarse."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Show and isinstance(watched, QWidget):
            if get_i18n().get_current_language() != "es":
                parent = watched.parentWidget()
                if isinstance(parent, QComboBox):
                    retranslate_widget_tree(parent)
                elif (
                    watched.isWindow()
                    or isinstance(watched, (QDialog, QMenu, QMessageBox, QGroupBox))
                    or hasattr(watched, "set_status_badge")
                ):
                    retranslate_widget_tree(watched)
        return False


_GLOBAL_FILTER: Optional[_GlobalUiI18nFilter] = None


def install_global_ui_translator(app: Optional[QApplication]) -> None:
    """Instala de forma idempotente el filtro global de traducción sobre QApplication."""
    global _GLOBAL_FILTER
    if app is None:
        return
    if _GLOBAL_FILTER is None:
        _GLOBAL_FILTER = _GlobalUiI18nFilter()
        app.installEventFilter(_GLOBAL_FILTER)
