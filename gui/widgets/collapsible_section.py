# gui/widgets/collapsible_section.py
"""
gui/widgets/collapsible_section.py - Sección Plegable (Acordeón) Pro para AstroLoom.

Proporciona un contenedor colapsable reutilizable con cabecera interactiva,
iconografía vectorial SVG integrada (chevron, icono temático de sección y reset),
título limpio de alta legibilidad, badge de estado flotante tipo píldora
y superficies de tarjeta elevadas acordes a AstroLoom Studio Pro.
"""

import re
from typing import Optional, Callable
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame, QSizePolicy
)
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QCursor, QFont

from core.i18n import translate_text
from gui.icons import get_svg_pixmap, get_icon, ICON_COLOR_DEFAULT, ICON_COLOR_ACTIVE, ICON_COLOR_MUTED
from gui.theme import (
    ACCENT_COBALT, BG_CARD, BG_CARD_HEADER, BG_HOVER, BG_INPUT, BORDER_BASE, BORDER_HOVER, DOMAIN_AI, DOMAIN_GROUND, DOMAIN_SKY, ON_PRIMARY, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY
)

# Micro-acentos semánticos por dominio fotográfico
COLOR_DOMAIN_SKY     = DOMAIN_SKY
COLOR_DOMAIN_GROUND  = DOMAIN_GROUND
COLOR_DOMAIN_AI      = DOMAIN_AI
COLOR_DOMAIN_NEUTRAL = TEXT_SECONDARY

# Mapeo inteligente de palabras clave del título a iconos vectoriales SVG
SECTION_ICON_KEYWORDS = {
    "preset": "sliders",
    "estilo": "sliders",
    "style": "sliders",
    "calibracion": "sparkles",
    "calibración": "sparkles",
    "gradiente": "sparkles",
    "gradient": "sparkles",
    "estirado": "chart",
    "stretch": "chart",
    "curva": "curve",
    "curve": "curve",
    "starnet": "star",
    "estrella": "star",
    "star": "star",
    "deconv": "microscope",
    "enfoque": "microscope",
    "sharp": "microscope",
    "balance": "thermometer",
    "wb": "thermometer",
    "color": "palette",
    "saturacion": "palette",
    "saturación": "palette",
    "suelo": "mountain",
    "ground": "mountain",
    "paisaje": "mountain",
    "mascara": "layers",
    "máscara": "layers",
    "mask": "layers",
    "capa": "layers",
    "layer": "layers",
}


class CollapsibleSection(QWidget):
    """
    Contenedor de sección plegable estilo acordeón con iconografía SVG.
    Permite expandir y contraer su contenido al hacer clic en la cabecera.
    """
    toggled = Signal(bool)  # Emite True si se expande, False si se contrae
    switchToggled = Signal(bool)  # Emite el estado On/Off del switch de cabecera

    def __init__(
        self,
        title: str,
        is_expanded: bool = True,
        on_reset: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
        icon_name: Optional[str] = None,
        icon: Optional[str] = None,
        domain: Optional[str] = None
    ) -> None:
        super().__init__(parent)
        self._is_expanded: bool = is_expanded
        self._on_reset_callback: Optional[Callable[[], None]] = on_reset
        self._explicit_icon: Optional[str] = icon or icon_name
        self._explicit_domain: Optional[str] = domain

        clean_title, detected_icon = self._clean_title_and_detect_icon(title, self._explicit_icon)
        self._title_text: str = clean_title
        self._icon_name: Optional[str] = detected_icon
        self._domain_color: str = self._detect_domain_color(title, self._explicit_domain)

        self._setup_ui()
        self.set_expanded(self._is_expanded)

    @classmethod
    def _detect_domain_color(cls, raw_title: str, explicit_domain: Optional[str] = None) -> str:
        """Determina el micro-acento semántico (Azul Cielo, Ámbar Suelo o Violeta IA)."""
        if explicit_domain:
            low_d = explicit_domain.lower()
            if low_d in ("sky", "stars", "cielo", "estrellas"):
                return COLOR_DOMAIN_SKY
            elif low_d in ("ground", "suelo", "paisaje"):
                return COLOR_DOMAIN_GROUND
            elif low_d in ("ai", "ia"):
                return COLOR_DOMAIN_AI

        low = raw_title.lower()
        if any(w in low for w in ("starnet", "astro-reveal", "reveal", "nafnet")):
            return COLOR_DOMAIN_AI
        elif any(w in low for w in ("suelo", "paisaje", "ground", "horizonte")):
            return COLOR_DOMAIN_GROUND
        elif any(w in low for w in ("cielo", "sky", "estrella", "star", "gradiente", "gradient", "estirado", "stretch", "curva", "curve", "nebular", "dualband", "astro")):
            return COLOR_DOMAIN_SKY
        return COLOR_DOMAIN_NEUTRAL

    @classmethod
    def _clean_title_and_detect_icon(
        cls,
        raw_title: str,
        explicit_icon: Optional[str] = None
    ) -> tuple[str, Optional[str]]:
        """
        Limpia emojis hardcodeados del título y determina el icono vectorial correspondiente.
        """
        icon = explicit_icon
        if not icon:
            low = raw_title.lower()
            for kw, ic in SECTION_ICON_KEYWORDS.items():
                if kw in low:
                    icon = ic
                    break

        # Limpiar emojis o símbolos decorativos iniciales
        cleaned = re.sub(r'^[^\w\s\(\)\-\.]+', '', raw_title).strip()
        if not cleaned:
            cleaned = raw_title.strip()

        return cleaned, icon

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 1, 0, 2)
        main_layout.setSpacing(0)

        # 1. Cabecera interactiva
        self.header = QFrame(self)
        self.header.setFixedHeight(26)
        self.header.setCursor(Qt.PointingHandCursor)
        self.header.setObjectName("CollapsibleHeader")

        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(10, 0, 8, 0)
        header_layout.setSpacing(7)

        # Flecha indicadora vectorial SVG
        self.lbl_arrow = QLabel(self.header)
        self.lbl_arrow.setFixedSize(14, 14)
        self.lbl_arrow.setAlignment(Qt.AlignCenter)
        self._update_arrow_pixmap()
        header_layout.addWidget(self.lbl_arrow)

        # Icono temático de sección vectorial SVG con micro-acento semántico
        self.lbl_icon = QLabel(self.header)
        self.lbl_icon.setFixedSize(16, 16)
        self.lbl_icon.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(self.lbl_icon)

        if self._icon_name:
            self.lbl_icon.setPixmap(get_svg_pixmap(self._icon_name, color=self._domain_color, size=15))
            self.lbl_icon.setVisible(True)
        else:
            self.lbl_icon.setVisible(False)

        # Título de la sección
        self.lbl_title = QLabel(self._title_text)
        self.lbl_title.setStyleSheet(f"font-weight: 600; color: {TEXT_PRIMARY}; font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;")
        self.lbl_title.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        header_layout.addWidget(self.lbl_title)

        header_layout.addStretch(1)

        # Badge / Indicador de estado flotante (ej: '● ON', '● Separadas')
        self.lbl_badge_icon = QLabel("")
        self.lbl_badge_icon.setFixedSize(12, 12)
        self.lbl_badge_icon.setAlignment(Qt.AlignCenter)
        self.lbl_badge_icon.setVisible(False)
        header_layout.addWidget(self.lbl_badge_icon)

        self.lbl_badge = QLabel("")
        self.lbl_badge.setMaximumWidth(135)
        self.lbl_badge.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        self.lbl_badge.setStyleSheet(
            f"background-color: {BG_CARD_HEADER}; border: 1px solid {BORDER_BASE}; border-radius: 4px; "
            f"padding: 2px 6px; font-size: 12px; font-weight: bold; color: {self._domain_color}; margin-right: 4px;"
        )
        self.lbl_badge.setVisible(False)
        header_layout.addWidget(self.lbl_badge)

        # Botón de reinicio rápido en cabecera con icono SVG vectorial
        self.btn_reset = QPushButton()
        self.btn_reset.setFixedSize(20, 20)
        self.btn_reset.setCursor(Qt.PointingHandCursor)
        self.btn_reset.setToolTip("Restablecer controles de esta sección")
        self.btn_reset.setIcon(get_icon("refresh", color=TEXT_MUTED, hover_color=TEXT_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.btn_reset.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: none;
                border-radius: 11px;
                padding: 0px;
            }}
            QPushButton:hover {{
                background: {BG_INPUT};
            }}
            QPushButton:pressed {{
                background: {BG_HOVER};
            }}
        """)
        self.btn_reset.clicked.connect(self._on_reset_clicked)
        if not self._on_reset_callback:
            self.btn_reset.setVisible(False)
        header_layout.addWidget(self.btn_reset)

        # Switch deslizante On/Off en cabecera
        self.btn_switch = QPushButton()
        self.btn_switch.setObjectName("SectionSwitch")
        self.btn_switch.setCheckable(True)
        self.btn_switch.setChecked(True)
        self.btn_switch.setFixedSize(30, 16)
        self.btn_switch.setCursor(Qt.PointingHandCursor)
        self.btn_switch.setText("●")
        self.btn_switch.setStyleSheet(f"""
            QPushButton#SectionSwitch {{
                background-color: {ACCENT_COBALT};
                border: 1px solid {ACCENT_COBALT};
                border-radius: 8px;
                color: {ON_PRIMARY};
                font-size: 12px;
                text-align: right;
                padding-right: 3px;
                padding-bottom: 1px;
            }}
            QPushButton#SectionSwitch:!checked {{
                background-color: {BG_INPUT};
                border: 1px solid {BORDER_BASE};
                border-radius: 8px;
                color: {TEXT_MUTED};
                text-align: left;
                padding-left: 3px;
                padding-bottom: 1px;
            }}
        """)
        self.btn_switch.toggled.connect(self._on_switch_toggled)
        self.btn_switch.setVisible(False)
        header_layout.addWidget(self.btn_switch)

        main_layout.addWidget(self.header)

        # 2. Contenedor del contenido (cuerpo)
        self.content_area = QWidget()
        self.content_area.setObjectName("CollapsibleContentArea")
        self.content_layout = QVBoxLayout(self.content_area)
        self.content_layout.setContentsMargins(4, 3, 4, 4)
        self.content_layout.setSpacing(4)
        main_layout.addWidget(self.content_area)

        # Evento de clic en toda la cabecera
        self.header.mousePressEvent = self._on_header_clicked
        self._update_styles()

    def _update_arrow_pixmap(self) -> None:
        """Actualiza el chevron SVG según el estado desplegado/colapsado."""
        if self._is_expanded:
            self.lbl_arrow.setPixmap(get_svg_pixmap("chevron_down", color=TEXT_SECONDARY, size=11))
        else:
            self.lbl_arrow.setPixmap(get_svg_pixmap("chevron_right", color=TEXT_MUTED, size=11))

    def _update_styles(self) -> None:
        """Aplica estilos con profundidad y relieve visual."""
        header_bg = BG_CARD_HEADER
        card_body_bg = BG_CARD
        border_col = BORDER_BASE
        border_radius = "6px 6px 0px 0px" if self._is_expanded else "6px"

        self.header.setStyleSheet(f"""
            QFrame#CollapsibleHeader {{
                background-color: {header_bg};
                border: 1px solid {border_col};
                border-radius: {border_radius};
            }}
            QFrame#CollapsibleHeader:hover {{
                background-color: {BG_CARD};
                border-color: {BORDER_HOVER};
            }}
        """)

        self.content_area.setStyleSheet(f"""
            QWidget#CollapsibleContentArea {{
                background-color: {card_body_bg};
                border-left: 1px solid {border_col};
                border-right: 1px solid {border_col};
                border-bottom: 1px solid {border_col};
                border-top: none;
                border-radius: 0px 0px 6px 6px;
            }}
        """)

    def _on_header_clicked(self, event) -> None:
        """Manejador al hacer clic sobre la cabecera para alternar expansión."""
        if event.button() == Qt.LeftButton:
            self.toggle()
            event.accept()
        else:
            super(QFrame, self.header).mousePressEvent(event)

    def _on_reset_clicked(self) -> None:
        """Dispara el callback de reinicio si está configurado."""
        if self._on_reset_callback:
            self._on_reset_callback()

    # =========================================================================
    # MÉTODOS PÚBLICOS
    # =========================================================================

    def set_content_widget(self, widget: QWidget) -> None:
        """Asigna el widget principal de contenido dentro del área colapsable."""
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
        self.content_layout.addWidget(widget)

    def add_widget(self, widget: QWidget) -> None:
        """Añade un widget directamente al layout del contenido."""
        self.content_layout.addWidget(widget)

    def set_expanded(self, expanded: bool) -> None:
        """Fuerza la expansión o el colapso del contenido."""
        self._is_expanded = expanded
        self._update_arrow_pixmap()
        self.content_area.setVisible(expanded)
        self._update_styles()
        self.toggled.emit(expanded)

    def expand(self) -> None:
        """Expande la sección."""
        if not self._is_expanded:
            self.set_expanded(True)

    def toggle(self) -> None:
        """Alterna el estado de expansión de la sección."""
        self.set_expanded(not self._is_expanded)

    def is_expanded(self) -> bool:
        """Devuelve True si la sección está desplegada."""
        return self._is_expanded

    def set_title(self, title: str) -> None:
        """Actualiza el texto del título en la cabecera, limpiando emojis y actualizando icono."""
        clean_title, detected_icon = self._clean_title_and_detect_icon(title, self._explicit_icon)
        self._title_text = clean_title
        tr_title = translate_text(clean_title)
        self.lbl_title.setProperty("_i18n_src_text", clean_title)
        self.lbl_title.setProperty("_i18n_last_text", tr_title)
        self.lbl_title.setText(tr_title)
        self._domain_color = self._detect_domain_color(title, self._explicit_domain)

        if detected_icon:
            self._icon_name = detected_icon
            self.lbl_icon.setPixmap(get_svg_pixmap(detected_icon, color=self._domain_color, size=15))
            self.lbl_icon.setVisible(True)

    def set_status_badge(self, text: str, color: Optional[str] = None, icon_name: Optional[str] = None) -> None:
        """Muestra u oculta una insignia de estado en la cabecera con micro-acento semántico."""
        if text:
            badge_color = color if color is not None else self._domain_color
            if icon_name:
                self.lbl_badge_icon.setPixmap(get_svg_pixmap(icon_name, color=badge_color, size=11))
                self.lbl_badge_icon.setVisible(True)
            else:
                self.lbl_badge_icon.setVisible(False)
            tr_text = translate_text(text)
            fm = self.lbl_badge.fontMetrics()
            elided = fm.elidedText(tr_text, Qt.ElideRight, 125)
            self.lbl_badge.setProperty("_i18n_src_text", text)
            self.lbl_badge.setProperty("_i18n_last_text", elided)
            self.lbl_badge.setText(elided)
            self.lbl_badge.setProperty("_i18n_src_tip", text)
            self.lbl_badge.setProperty("_i18n_last_tip", tr_text)
            self.lbl_badge.setToolTip(tr_text)
            self.lbl_badge.setStyleSheet(
                f"background-color: {BG_CARD_HEADER}; border: 1px solid {BORDER_BASE}; border-radius: 4px; "
                f"padding: 2px 6px; font-size: 12px; font-weight: bold; color: {badge_color}; margin-right: 4px;"
            )
            self.lbl_badge.setVisible(True)
        else:
            self.lbl_badge_icon.setVisible(False)
            self.lbl_badge.setText("")
            self.lbl_badge.setToolTip("")
            self.lbl_badge.setVisible(False)

    def setContentLayout(self, layout) -> None:
        if layout is not None and hasattr(layout, 'parentWidget'):
            pw = layout.parentWidget()
            if pw is not None and pw is not self.content_area:
                self.set_content_widget(pw)
                return
        self.content_layout.addLayout(layout)

    def addWidget(self, widget) -> None:
        self.content_layout.addWidget(widget)

    def addLayout(self, layout) -> None:
        self.content_layout.addLayout(layout)

    def _on_switch_toggled(self, checked: bool) -> None:
        """Emite la señal al alternar el switch."""
        self.switchToggled.emit(checked)

    def minimumSizeHint(self) -> QSize:
        """Permite que la sección se adapte con total fluidez a columnas estrechas sin desbordamiento."""
        return QSize(250, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:
        """Tamaño sugerido por defecto para la sección."""
        return QSize(350, super().sizeHint().height())
