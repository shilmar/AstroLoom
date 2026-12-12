# gui/widgets/mask_layers/common.py
"""
Utilidades compartidas para los paneles de capas de máscaras.
"""
from typing import Callable, Optional
from PySide6.QtCore import Qt, QObject, QEvent
from PySide6.QtWidgets import QLabel, QPushButton, QGroupBox
from core.i18n import translate_text
from gui.icons import get_icon
from gui.theme import (
    BG_CARD, BG_CARD_HEADER, BG_HOVER, BG_INPUT, BORDER_BASE, BORDER_HOVER, TEXT_PRIMARY, TEXT_SECONDARY
)


class _GroupBoxResetPositioner(QObject):
    """Mantiene el botón de reinicio alineado en la esquina superior derecha del QGroupBox."""
    def __init__(self, box: QGroupBox, btn: QPushButton):
        super().__init__(box)
        self._box = box
        self._btn = btn

    def eventFilter(self, obj, event):
        box = getattr(self, "_box", None)
        btn = getattr(self, "_btn", None)
        if box is None or btn is None:
            return False
        try:
            if obj is box and event.type() in (QEvent.Resize, QEvent.Show):
                btn.move(max(0, box.width() - btn.width() - 10), 0)
                btn.raise_()
            return super().eventFilter(obj, event)
        except RuntimeError:
            return False


def attach_groupbox_reset_button(
    box: QGroupBox,
    tooltip: str,
    *slots: Callable[[], None],
) -> QPushButton:
    """Crea un botón circular de reinicio junto al título del QGroupBox sin ocupar fila inferior."""
    btn = QPushButton("", box)
    btn.setIcon(get_icon("rotate_ccw", color=TEXT_SECONDARY, hover_color=TEXT_PRIMARY, size=12))
    btn.setFixedSize(20, 20)
    btn.setCursor(Qt.PointingHandCursor)
    btn.setToolTip(tooltip)
    btn.setStyleSheet(f"""
        QPushButton {{
            background-color: {BG_CARD_HEADER};
            border: 1px solid {BORDER_BASE};
            border-radius: 10px;
            padding: 0px;
        }}
        QPushButton:hover {{
            background-color: {BG_INPUT};
            border-color: {BORDER_HOVER};
        }}
        QPushButton:pressed {{
            background-color: {BG_HOVER};
        }}
    """)
    for slot in slots:
        btn.clicked.connect(slot)
    pos = _GroupBoxResetPositioner(box, btn)
    box.installEventFilter(pos)
    btn.move(max(0, box.width() - btn.width() - 10), 0)
    btn.raise_()
    return btn


def make_resettable_label(lbl: QLabel, reset_action: Callable[[], None], default_desc: str = "") -> QLabel:
    """Asigna comportamiento de doble clic para restablecer el control asociado."""
    lbl.setCursor(Qt.PointingHandCursor)
    tt = f"Doble clic para restablecer a {default_desc}" if default_desc else "Doble clic para restablecer"
    lbl.setToolTip(tt)
    lbl.mouseDoubleClickEvent = lambda e: reset_action()
    return lbl


def make_box_qss(obj_name: str, border_col: str, title_col: str, bg_col: str) -> str:
    """Genera la hoja de estilos QSS para los QGroupBox tematizados de capas (Neutral Studio 60-30-10)."""
    return f"""
        QGroupBox#{obj_name} {{
            font-weight: bold;
            border: 1px solid {BORDER_BASE};
            border-radius: 6px;
            margin-top: 8px;
            padding-top: 8px;
            background-color: {BG_CARD};
            color: {TEXT_PRIMARY};
        }}
        QGroupBox#{obj_name}::title {{
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 10px;
            top: 1px;
            padding: 1px 6px;
            background-color: {BG_CARD_HEADER};
            border: 1px solid {BORDER_BASE};
            border-radius: 4px;
            color: {title_col};
            font-weight: bold;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
    """


def apply_themed_box_title(
    box: QGroupBox,
    obj_name: str,
    border_col: str,
    title_col: str,
    bg_col: str,
    title: str,
) -> None:
    """Aplica estilo y título traducido conservando la clave fuente para cambio de idioma."""
    box.setStyleSheet(make_box_qss(obj_name, border_col, title_col, bg_col))
    tr_title = translate_text(title)
    box.setProperty("_i18n_src_title", title)
    box.setProperty("_i18n_last_title", tr_title)
    box.setTitle(tr_title)
