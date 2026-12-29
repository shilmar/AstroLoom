# gui/dialog_presets.py
"""
gui/dialog_presets.py - Diálogos interactivos para guardar, importar, exportar y gestionar
los ajustes preestablecidos (Presets) de revelado en AstroLoom Studio Pro 2.0.
Diseño homogéneo con iconografía vectorial SVG, sin emojis y acabado Slate/Charcoal.
"""
import os
import numpy as np
import cv2
from typing import Optional, Dict, Any, List
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPixmap, QPainter
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QTextEdit,
    QComboBox, QPushButton,
    QMessageBox, QFileDialog, QRadioButton, QButtonGroup,
    QSplitter, QWidget, QFrame, QSizePolicy, QScrollArea, QGridLayout,
    QSlider, QCheckBox
)

from core.developer_presets import (
    DeveloperPreset, get_builtin_presets, load_user_presets,
    save_user_preset, delete_user_preset, export_preset_file, import_preset_file,
    interpolate_preset_params, serialize_mask_layer_for_preset,
    PARAM_KEYS_TONE, PARAM_KEYS_COLOR, PARAM_KEYS_DETAILS,
    SCOPE_ALL, SCOPE_TONE, SCOPE_COLOR, SCOPE_DETAILS
)
from core.stretch import calculate_mtf_params
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.theme import (
    STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_TRANSFER_BTN, STYLE_STATUS_PILL,
    BG_CANVAS, BG_WINDOW, BG_PANEL, BG_CARD, BG_INPUT, BG_HOVER,
    BORDER_BASE, BORDER_HOVER, BORDER_FOCUS,
    TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, TEXT_CYAN,
    ACCENT_COBALT, ACCENT_COBALT_HOVER, ACCENT_GREEN, ACCENT_RED, ON_PRIMARY,
    STATUS_SUCCESS, STATUS_WARNING, STATUS_ERROR, STATUS_INFO,
    DOMAIN_AI, DOMAIN_GROUND, DOMAIN_SKY
)
from gui.icons import get_icon, get_svg_pixmap


class SavePresetDialog(QDialog):
    """Diálogo modal para guardar los ajustes actuales del revelador como un nuevo preset."""

    def __init__(
        self,
        current_params: Dict[str, Any],
        existing_categories: List[str],
        parent: Optional[QWidget] = None,
        mask_layers: Optional[List[Any]] = None,
        has_sky_mask: bool = False,
        has_starnet: bool = False,
    ):
        super().__init__(parent)
        self.current_params = {k: v for k, v in current_params.items() if k not in ("mask_layers", "dust_spots")}
        self.existing_categories = existing_categories
        self.has_sky_mask = bool(has_sky_mask)
        self.has_starnet = bool(has_starnet)
        self._compatible_layers: List[Dict[str, Any]] = []
        for layer in (mask_layers or []):
            serialized = serialize_mask_layer_for_preset(layer)
            if serialized is not None:
                self._compatible_layers.append(serialized)
        self._layer_checkboxes: List[QCheckBox] = []
        self.created_preset: Optional[DeveloperPreset] = None

        self.setWindowTitle("Guardar Ajustes Actuales como Preset")
        self.resize(540, 600)
        self.setModal(True)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        # Encabezado con icono SVG
        header_row = QHBoxLayout()
        header_row.setSpacing(10)
        lbl_icon = QLabel()
        lbl_icon.setPixmap(get_svg_pixmap("save", color=ACCENT_COBALT, size=20))
        header_row.addWidget(lbl_icon)

        title_box = QVBoxLayout()
        lbl_header = QLabel("Guardar Nuevo Ajuste Preestablecido")
        lbl_header.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {TEXT_PRIMARY};")
        lbl_sub = QLabel("Guarda todos los deslizadores, curvas y parámetros actuales para aplicarlos en otras imágenes.")
        lbl_sub.setWordWrap(True)
        lbl_sub.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        title_box.addWidget(lbl_header)
        title_box.addWidget(lbl_sub)
        header_row.addLayout(title_box)
        header_row.addStretch()
        layout.addLayout(header_row)

        # Formulario dentro de una tarjeta moderna
        form_card = QFrame()
        form_card.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 8px; }}")
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(14, 14, 14, 14)
        form_layout.setSpacing(10)

        # Nombre
        lbl_n = QLabel("Nombre del Preset:*")
        lbl_n.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        form_layout.addWidget(lbl_n)
        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText("Ej: Vía Láctea - Verano Contraste Alto")
        form_layout.addWidget(self.txt_name)

        # Categoría
        lbl_c = QLabel("Categoría:")
        lbl_c.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        form_layout.addWidget(lbl_c)
        self.combo_category = QComboBox()
        self.combo_category.setEditable(True)
        categories = sorted(list(set(self.existing_categories + ["Vía Láctea", "Paisaje Nocturno", "Cielo Profundo", "Usuario", "Especial"])))
        self.combo_category.addItems(categories)
        self.combo_category.setCurrentText("Usuario")
        form_layout.addWidget(self.combo_category)

        # Autor
        lbl_a = QLabel("Autor:")
        lbl_a.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        form_layout.addWidget(lbl_a)
        self.txt_author = QLineEdit()
        self.txt_author.setPlaceholderText("Tu nombre o alias")
        self.txt_author.setText("Usuario")
        form_layout.addWidget(self.txt_author)

        # Descripción
        lbl_d = QLabel("Descripción / Notas (Opcional):")
        lbl_d.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        form_layout.addWidget(lbl_d)
        self.txt_desc = QTextEdit()
        self.txt_desc.setPlaceholderText("Describe el tipo de lente, cámara, cielo o propósito para el que está pensado este preset...")
        self.txt_desc.setMaximumHeight(70)
        form_layout.addWidget(self.txt_desc)

        layout.addWidget(form_card)

        # Sección de contenido y capas preparadas (v1.2)
        content_card = QFrame()
        content_card.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 8px; }}")
        content_layout = QVBoxLayout(content_card)
        content_layout.setContentsMargins(14, 12, 14, 12)
        content_layout.setSpacing(8)

        lbl_content = QLabel("Contenido a incluir en el preset:")
        lbl_content.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        content_layout.addWidget(lbl_content)

        blocks_row = QHBoxLayout()
        self.chk_scope_tone = QCheckBox("Tono y Suelo")
        self.chk_scope_tone.setChecked(True)
        self.chk_scope_color = QCheckBox("Color")
        self.chk_scope_color.setChecked(True)
        self.chk_scope_details = QCheckBox("Estrellas y Detalles")
        self.chk_scope_details.setChecked(True)
        for cb in (self.chk_scope_tone, self.chk_scope_color, self.chk_scope_details):
            blocks_row.addWidget(cb)
        blocks_row.addStretch()
        content_layout.addLayout(blocks_row)

        flags_row = QHBoxLayout()
        self.chk_auto_mtf = QCheckBox("Auto-MTF si es lineal")
        self.chk_auto_mtf.setChecked(False)
        self.chk_req_sky = QCheckBox("Máscara IA Cielo")
        self.chk_req_sky.setChecked(self.has_sky_mask)
        self.chk_req_starnet = QCheckBox("Ejecutar StarNet++")
        self.chk_req_starnet.setChecked(self.has_starnet)
        for cb in (self.chk_auto_mtf, self.chk_req_sky, self.chk_req_starnet):
            flags_row.addWidget(cb)
        flags_row.addStretch()
        content_layout.addLayout(flags_row)

        if self._compatible_layers:
            lbl_layers = QLabel("Capas compatibles del proyecto (sin máscaras ráster de pincel):")
            lbl_layers.setStyleSheet(f"font-weight: 600; font-size: 12px; color: {STATUS_INFO}; margin-top: 4px; border: none; background: transparent;")
            content_layout.addWidget(lbl_layers)

            layers_scroll = QScrollArea()
            layers_scroll.setWidgetResizable(True)
            layers_scroll.setMaximumHeight(110)
            layers_scroll.setStyleSheet(f"QScrollArea {{ border: 1px solid {BORDER_BASE}; border-radius: 5px; background: {BG_WINDOW}; }}")
            layers_host = QWidget()
            layers_vbox = QVBoxLayout(layers_host)
            layers_vbox.setContentsMargins(8, 6, 8, 6)
            layers_vbox.setSpacing(4)

            for l_def in self._compatible_layers:
                l_name = l_def.get("name", "Capa")
                l_type = l_def.get("mask_type", "")
                l_scope = l_def.get("target_scope", "all")
                cb = QCheckBox(f"{l_name}  [{l_type} · {l_scope}]")
                cb.setChecked(True)
                cb.setProperty("layer_def", l_def)
                layers_vbox.addWidget(cb)
                self._layer_checkboxes.append(cb)
            layers_vbox.addStretch()
            layers_scroll.setWidget(layers_host)
            content_layout.addWidget(layers_scroll)
        else:
            lbl_no_layers = QLabel("No hay capas vectoriales o de IA compatibles en este proyecto.")
            lbl_no_layers.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; font-style: italic; border: none; background: transparent;")
            content_layout.addWidget(lbl_no_layers)

        layout.addWidget(content_card)

        # Botones inferiores
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)
        btn_layout.addStretch()

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_cancel)

        self.btn_save = QPushButton("Guardar Preset")
        self.btn_save.setIcon(get_icon("save", color=ON_PRIMARY, size=14))
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_save.clicked.connect(self._on_save_clicked)
        btn_layout.addWidget(self.btn_save)

        layout.addLayout(btn_layout)

    def _on_save_clicked(self):
        name = self.txt_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Campo Obligatorio", "Por favor, introduce un nombre para el preset.")
            self.txt_name.setFocus()
            return

        category = self.combo_category.currentText().strip() or "Usuario"
        author = self.txt_author.text().strip() or "Usuario"
        description = self.txt_desc.toPlainText().strip()

        allowed_keys = set()
        if self.chk_scope_tone.isChecked():
            allowed_keys |= PARAM_KEYS_TONE
        if self.chk_scope_color.isChecked():
            allowed_keys |= PARAM_KEYS_COLOR
        if self.chk_scope_details.isChecked():
            allowed_keys |= PARAM_KEYS_DETAILS

        if self.chk_scope_tone.isChecked() and self.chk_scope_color.isChecked() and self.chk_scope_details.isChecked():
            filtered_params = dict(self.current_params)
        else:
            filtered_params = {k: v for k, v in self.current_params.items() if k in allowed_keys}

        selected_layers = [
            cb.property("layer_def") for cb in self._layer_checkboxes if cb.isChecked()
        ]

        try:
            self.created_preset = save_user_preset(
                name=name,
                params=filtered_params,
                description=description,
                category=category,
                author=author,
                prepared_layers=selected_layers,
                auto_mtf=self.chk_auto_mtf.isChecked(),
                requires_sky_mask=self.chk_req_sky.isChecked(),
                requires_starnet=self.chk_req_starnet.isChecked(),
            )
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Error al Guardar", f"No se pudo guardar el archivo del preset:\n{e}")


def numpy_to_qpixmap(arr: Optional[np.ndarray], width: int = 216, height: int = 115) -> QPixmap:
    """Convierte un array float32 [0..1] RGB a QPixmap con escalado nítido."""
    if arr is None:
        pix = QPixmap(width, height)
        pix.fill(QColor(BG_CANVAS))
        return pix

    arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr_u8.ndim == 2:
        arr_u8 = np.repeat(arr_u8[..., np.newaxis], 3, axis=2)
    elif arr_u8.ndim == 3 and arr_u8.shape[2] == 1:
        arr_u8 = np.repeat(arr_u8[..., np.newaxis], 3, axis=2)

    arr_u8 = np.ascontiguousarray(arr_u8)
    h, w, ch = arr_u8.shape
    bytes_per_line = ch * w
    qimg = QImage(arr_u8.data, w, h, bytes_per_line, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(width, height, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)


def create_fallback_thumbnail(width: int = 216, height: int = 115, title: str = "") -> QPixmap:
    """Genera una miniatura gráfica decorativa cuando no hay imagen activa en el revelador."""
    pix = QPixmap(width, height)
    pix.fill(QColor(BG_CANVAS))
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    rng = np.random.RandomState(abs(hash(title)) % 10000)
    for _ in range(25):
        sx = int(rng.uniform(5, width - 5))
        sy = int(rng.uniform(5, height - 5))
        r = float(rng.uniform(0.8, 2.2))
        alpha = int(rng.uniform(100, 240))
        p.setBrush(QColor(226, 232, 240, alpha))
        p.setPen(Qt.NoPen)
        p.drawEllipse(sx, sy, int(r), int(r))
    p.end()
    return pix


class PresetCardWidget(QFrame):
    """Tarjeta interactiva para visualización de presets con miniatura gráfica y distintivos."""
    clicked = Signal(object)
    double_clicked = Signal(object)
    hovered = Signal(object)
    unhovered = Signal(object)

    def __init__(self, preset: DeveloperPreset, thumb_pixmap: Optional[QPixmap] = None, parent=None):
        super().__init__(parent)
        self.preset = preset
        self._is_selected = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedWidth(230)
        self.setFixedHeight(215)
        self._setup_ui(thumb_pixmap)
        self._update_style()

    def _setup_ui(self, thumb_pixmap: Optional[QPixmap]):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 7, 7, 7)
        layout.setSpacing(5)

        # 1. Contenedor de la miniatura
        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedHeight(115)
        self.lbl_thumb.setAlignment(Qt.AlignCenter)
        self.lbl_thumb.setStyleSheet(f"background-color: {BG_CANVAS}; border-radius: 5px;")
        if thumb_pixmap and not thumb_pixmap.isNull():
            self.lbl_thumb.setPixmap(thumb_pixmap)
        else:
            self.lbl_thumb.setPixmap(create_fallback_thumbnail(216, 115, self.preset.name))
        layout.addWidget(self.lbl_thumb)

        # 2. Badges de Requisitos y Origen
        row_badges = QHBoxLayout()
        row_badges.setSpacing(4)

        lbl_req = QLabel()
        if getattr(self.preset, "requires_starnet", False):
            lbl_req.setText("StarNet")
            lbl_req.setStyleSheet(f"""
                background-color: rgba(251, 191, 36, 0.12);
                color: {STATUS_WARNING};
                border: 1px solid rgba(251, 191, 36, 0.35);
                border-radius: 3px;
                padding: 1px 5px;
                font-size: 12px;
                font-weight: 700;
            """)
        elif getattr(self.preset, "requires_sky_mask", False):
            lbl_req.setText("Auto-Suelo")
            lbl_req.setStyleSheet(f"""
                background-color: rgba(74, 222, 128, 0.12);
                color: {STATUS_SUCCESS};
                border: 1px solid rgba(74, 222, 128, 0.35);
                border-radius: 3px;
                padding: 1px 5px;
                font-size: 12px;
                font-weight: 700;
            """)
        else:
            lbl_req.setText("Directo")
            lbl_req.setStyleSheet(f"""
                background-color: rgba(47, 129, 247, 0.12);
                color: {STATUS_INFO};
                border: 1px solid rgba(47, 129, 247, 0.35);
                border-radius: 3px;
                padding: 1px 5px;
                font-size: 12px;
                font-weight: 700;
            """)
        row_badges.addWidget(lbl_req)

        prepared_layers = getattr(self.preset, "prepared_layers", None) or []
        if prepared_layers:
            lbl_layers_badge = QLabel(f"{len(prepared_layers)} {'capa' if len(prepared_layers) == 1 else 'capas'}")
            lbl_layers_badge.setStyleSheet(f"""
                background-color: rgba(139, 92, 246, 0.14);
                color: {DOMAIN_AI};
                border: 1px solid rgba(139, 92, 246, 0.35);
                border-radius: 3px;
                padding: 1px 5px;
                font-size: 12px;
                font-weight: 700;
            """)
            row_badges.addWidget(lbl_layers_badge)

        lbl_orig = QLabel("Fábrica" if self.preset.is_builtin else "Usuario")
        orig_color = TEXT_SECONDARY if self.preset.is_builtin else DOMAIN_AI
        lbl_orig.setStyleSheet(f"""
            background-color: {BG_PANEL};
            color: {orig_color};
            border: 1px solid {BORDER_BASE};
            border-radius: 3px;
            padding: 1px 5px;
            font-size: 12px;
            font-weight: 600;
        """)
        row_badges.addWidget(lbl_orig)
        row_badges.addStretch()
        layout.addLayout(row_badges)

        # 3. Título del Preset
        self.lbl_title = QLabel(self.preset.name)
        self.lbl_title.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {TEXT_PRIMARY};")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setMaximumHeight(34)
        layout.addWidget(self.lbl_title)

        # 4. Categoría
        lbl_cat = QLabel(self.preset.category)
        lbl_cat.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        layout.addWidget(lbl_cat)
        layout.addStretch()

    def set_selected(self, selected: bool):
        self._is_selected = selected
        self._update_style()

    def _update_style(self):
        if self._is_selected:
            self.setStyleSheet(f"""
                PresetCardWidget {{
                    background-color: {BG_INPUT};
                    border: 2px solid {ACCENT_COBALT};
                    border-radius: 8px;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                PresetCardWidget {{
                    background-color: {BG_CARD};
                    border: 1px solid {BORDER_BASE};
                    border-radius: 8px;
                }}
                PresetCardWidget:hover {{
                    background-color: {BG_HOVER};
                    border: 1px solid {ACCENT_COBALT};
                }}
            """)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.preset)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self.preset)
        super().mouseDoubleClickEvent(event)

    def enterEvent(self, event):
        self.hovered.emit(self.preset)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.unhovered.emit(self.preset)
        super().leaveEvent(event)


class PresetManagerDialog(QDialog):
    """Diálogo visual completo de galería, administración, importación y exportación de presets."""

    # Señal emitida cuando el usuario decide aplicar un preset: (preset, scope, intensity_pct)
    apply_preset_requested = Signal(object, str, float)
    # Señal de previsualización temporal en el lienzo principal
    preview_preset_requested = Signal(object, str, float)
    # Señal de cancelación de previsualización (restaura estado original)
    preview_cancelled = Signal()

    def __init__(self, current_params: Dict[str, Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.current_params = current_params
        self.all_presets: List[DeveloperPreset] = []
        self.selected_preset: Optional[DeveloperPreset] = None
        self.card_widgets: List[PresetCardWidget] = []
        self._hovered_preset: Optional[DeveloperPreset] = None
        self._pending_hover_preset: Optional[DeveloperPreset] = None
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(120)
        self._hover_timer.timeout.connect(self._apply_hover_preview)

        self.setWindowTitle("Galería y Gestor de Presets de Revelado")
        self.resize(1000, 660)
        self.setModal(True)

        # Preparación de datos de miniatura basados en la imagen real del usuario
        self.raw_thumb_base = None
        self.thumb_mask = None
        self.thumb_starless = None
        self.thumb_stars = None
        self.thumb_bp = 0.0
        self.thumb_mtf = 0.5
        self._init_thumbnail_data()

        self._setup_ui()
        self._refresh_presets()

    def _init_thumbnail_data(self):
        parent_tab = self.parent()
        if parent_tab is None:
            return

        target_img = getattr(parent_tab, 'preview_proxy', None)
        if target_img is None:
            target_img = getattr(parent_tab, 'image_32bit', None)

        if target_img is None:
            return

        try:
            h, w = target_img.shape[:2]
            tw = 220
            th = max(60, int(h * (220.0 / float(w))))
            self.raw_thumb_base = cv2.resize(target_img, (tw, th), interpolation=cv2.INTER_AREA)

            curr_mask = getattr(parent_tab, 'current_mask', None)
            if curr_mask is not None:
                self.thumb_mask = cv2.resize(curr_mask, (tw, th), interpolation=cv2.INTER_LINEAR)

            curr_sl = getattr(parent_tab, 'image_starless', None)
            if curr_sl is not None:
                self.thumb_starless = cv2.resize(curr_sl, (tw, th), interpolation=cv2.INTER_AREA)

            curr_st = getattr(parent_tab, 'image_stars', None)
            if curr_st is not None:
                self.thumb_stars = cv2.resize(curr_st, (tw, th), interpolation=cv2.INTER_AREA)

            params = self.current_params if isinstance(self.current_params, dict) else {}
            st_obj = getattr(parent_tab, 'state', None)
            raw_mtf = params.get('mtf_val')
            if raw_mtf is None:
                raw_mtf = getattr(st_obj, 'mtf_val', getattr(parent_tab, 'mtf_val', 0.5))
            raw_bp = params.get('bp_val')
            if raw_bp is None:
                raw_bp = getattr(st_obj, 'bp_val', getattr(parent_tab, 'bp_val', 0.0))
            st_mtf = float(0.5 if raw_mtf is None else raw_mtf)
            st_bp = float(0.0 if raw_bp is None else raw_bp)
            stretch_mode = str(params.get('stretch_mode') or getattr(st_obj, 'stretch_mode', 'mtf'))
            if stretch_mode == 'mtf' and st_mtf >= 0.499 and st_bp == 0.0:
                bp_calc, m_calc = calculate_mtf_params(self.raw_thumb_base, target_background=0.20)
                self.thumb_bp = bp_calc
                self.thumb_mtf = m_calc
            else:
                self.thumb_bp = st_bp
                self.thumb_mtf = st_mtf
        except Exception as e:
            print(f"[PresetManagerDialog] Error preparando base de miniaturas: {e}")

    def _generate_thumbnail_for_preset(self, preset: DeveloperPreset) -> QPixmap:
        if self.raw_thumb_base is None:
            return create_fallback_thumbnail(216, 115, preset.name)

        try:
            st = DeveloperState()
            for k, v in self.current_params.items():
                if hasattr(st, k):
                    setattr(st, k, v)
            for k, v in preset.params.items():
                if hasattr(st, k):
                    setattr(st, k, v)

            st.bp_val = self.thumb_bp
            st.mtf_val = self.thumb_mtf

            res = apply_developer_pipeline(
                self.raw_thumb_base,
                st,
                precomputed_mask=self.thumb_mask,
                image_starless=self.thumb_starless,
                image_stars=self.thumb_stars,
                is_preview=True
            )
            return numpy_to_qpixmap(res, 216, 115)
        except Exception:
            return create_fallback_thumbnail(216, 115, preset.name)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # Encabezado con icono SVG
        header_layout = QHBoxLayout()
        header_layout.setSpacing(10)
        lbl_icon = QLabel()
        lbl_icon.setPixmap(get_svg_pixmap("sparkles", color=ACCENT_COBALT, size=24))
        header_layout.addWidget(lbl_icon)

        title_box = QVBoxLayout()
        lbl_header = QLabel("Galería Visual y Gestor de Presets")
        lbl_header.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {TEXT_PRIMARY};")
        lbl_sub = QLabel("Explora miniaturas sobre tu imagen, modula la intensidad del estilo y previsualiza en tiempo real")
        lbl_sub.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        title_box.addWidget(lbl_header)
        title_box.addWidget(lbl_sub)
        header_layout.addLayout(title_box)
        header_layout.addStretch()
        layout.addLayout(header_layout)

        # Divisor principal horizontal
        splitter = QSplitter(Qt.Horizontal)

        # --- LADO IZQUIERDO: Catálogo y Vistas (Tarjetas / Tabla) ---
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(8)

        # Barra de Filtros y Conmutador de Vista
        filter_layout = QHBoxLayout()
        filter_layout.setSpacing(8)

        self.txt_filter = QLineEdit()
        self.txt_filter.setClearButtonEnabled(True)
        self.txt_filter.setPlaceholderText("Buscar preset por nombre...")
        self.txt_filter.textChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.txt_filter, 1)

        self.combo_cat_filter = QComboBox()
        self.combo_cat_filter.addItem("Todas las categorías")
        self.combo_cat_filter.currentTextChanged.connect(self._apply_filter)
        filter_layout.addWidget(self.combo_cat_filter)

        left_layout.addLayout(filter_layout)

        # Galería de Tarjetas con Miniaturas
        self.scroll_cards = QScrollArea()
        self.scroll_cards.setWidgetResizable(True)
        self.scroll_cards.setStyleSheet(f"""
            QScrollArea {{
                background-color: {BG_WINDOW};
                border: 1px solid {BORDER_BASE};
                border-radius: 6px;
            }}
        """)
        self.w_cards_container = QWidget()
        self.w_cards_container.setStyleSheet("background-color: transparent;")
        self.grid_cards = QGridLayout(self.w_cards_container)
        self.grid_cards.setContentsMargins(10, 10, 10, 10)
        self.grid_cards.setSpacing(12)
        self.scroll_cards.setWidget(self.w_cards_container)
        left_layout.addWidget(self.scroll_cards, 1)

        # Botones bajo el catálogo
        tbl_btn_layout = QHBoxLayout()
        tbl_btn_layout.setSpacing(8)

        self.btn_import = QPushButton("Importar...")
        self.btn_import.setIcon(get_icon("upload", color=TEXT_SECONDARY, hover_color=ACCENT_COBALT, size=13))
        self.btn_import.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_import.setToolTip("Carga un archivo .json de preset desde tu disco")
        self.btn_import.clicked.connect(self._on_import_clicked)
        tbl_btn_layout.addWidget(self.btn_import)

        self.btn_export = QPushButton("Exportar...")
        self.btn_export.setIcon(get_icon("download", color=TEXT_SECONDARY, hover_color=ACCENT_COBALT, size=13))
        self.btn_export.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_export.setEnabled(False)
        self.btn_export.setToolTip("Exporta el preset seleccionado a un archivo .json para compartirlo")
        self.btn_export.clicked.connect(self._on_export_clicked)
        tbl_btn_layout.addWidget(self.btn_export)

        self.btn_delete = QPushButton("Eliminar")
        self.btn_delete.setIcon(get_icon("trash", color=STATUS_ERROR, size=13))
        self.btn_delete.setEnabled(False)
        self.btn_delete.setStyleSheet(f"""
            QPushButton {{
                background: rgba(218, 54, 51, 0.10);
                border: 1px solid rgba(218, 54, 51, 0.35);
                border-radius: 4px;
                padding: 5px 12px;
                color: {STATUS_ERROR};
                font-size: 12px;
            }}
            QPushButton:hover {{
                background: rgba(218, 54, 51, 0.22);
                border-color: {STATUS_ERROR};
            }}
            QPushButton:disabled {{
                background: transparent;
                border-color: {BORDER_BASE};
                color: {TEXT_MUTED};
            }}
        """)
        self.btn_delete.setToolTip("Elimina permanentemente el preset de usuario seleccionado")
        self.btn_delete.clicked.connect(self._on_delete_clicked)
        tbl_btn_layout.addWidget(self.btn_delete)

        left_layout.addLayout(tbl_btn_layout)
        splitter.addWidget(left_widget)

        # --- LADO DERECHO: Detalle, Intensidad y Aplicación ---
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(10)

        # Tarjeta 1: Detalles del Preset
        card_detail = QFrame()
        card_detail.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 8px; }}")
        detail_layout = QVBoxLayout(card_detail)
        detail_layout.setContentsMargins(12, 12, 12, 12)
        detail_layout.setSpacing(8)

        lbl_sec_detail = QLabel("DETALLES DEL PRESET")
        lbl_sec_detail.setStyleSheet(f"font-weight: 700; font-size: 12px; color: {TEXT_SECONDARY}; letter-spacing: 0.6px; border: none; background: transparent;")
        detail_layout.addWidget(lbl_sec_detail)

        self.lbl_detail_name = QLabel("Selecciona un preset")
        self.lbl_detail_name.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        self.lbl_detail_name.setWordWrap(True)
        detail_layout.addWidget(self.lbl_detail_name)

        self.lbl_detail_badge = QLabel("")
        self.lbl_detail_badge.setStyleSheet(f"""
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_BASE};
            border-radius: 4px;
            padding: 3px 8px;
            font-size: 12px;
            font-weight: 600;
            color: {STATUS_INFO};
        """)
        detail_layout.addWidget(self.lbl_detail_badge)

        self.lbl_detail_desc = QLabel("Elige un preset de la lista para ver su descripción y modular su intensidad.")
        self.lbl_detail_desc.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; line-height: 1.3; border: none; background: transparent;")
        self.lbl_detail_desc.setWordWrap(True)
        detail_layout.addWidget(self.lbl_detail_desc)

        # Tarjeta 1b: Requisitos de Capas del Preset
        self.card_reqs = QFrame()
        self.card_reqs.setStyleSheet(f"background-color: {BG_PANEL}; border: 1px solid {BORDER_BASE}; border-radius: 6px; padding: 6px;")
        reqs_layout = QVBoxLayout(self.card_reqs)
        reqs_layout.setContentsMargins(6, 6, 6, 6)
        reqs_layout.setSpacing(4)

        lbl_reqs_title = QLabel("REQUISITOS DE CAPAS")
        lbl_reqs_title.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {TEXT_MUTED}; letter-spacing: 0.5px; border: none; background: transparent;")
        reqs_layout.addWidget(lbl_reqs_title)

        self.lbl_req_sky = QLabel("● Cielo/Suelo: No requerida")
        self.lbl_req_sky.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY}; border: none; background: transparent;")
        reqs_layout.addWidget(self.lbl_req_sky)

        self.lbl_req_starnet = QLabel("● StarNet AI: No requerida")
        self.lbl_req_starnet.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY}; border: none; background: transparent;")
        reqs_layout.addWidget(self.lbl_req_starnet)

        self.lbl_req_layers = QLabel("● Capas Preparadas: Ninguna")
        self.lbl_req_layers.setWordWrap(True)
        self.lbl_req_layers.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY}; border: none; background: transparent;")
        reqs_layout.addWidget(self.lbl_req_layers)

        detail_layout.addWidget(self.card_reqs)
        right_layout.addWidget(card_detail)

        # Tarjeta 2: Control de Intensidad del Preset
        card_intensity = QFrame()
        card_intensity.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 8px; }}")
        int_layout = QVBoxLayout(card_intensity)
        int_layout.setContentsMargins(12, 10, 12, 10)
        int_layout.setSpacing(6)

        lbl_sec_int = QLabel("INTENSIDAD DEL PRESET")
        lbl_sec_int.setStyleSheet(f"font-weight: 700; font-size: 12px; color: {TEXT_SECONDARY}; letter-spacing: 0.6px; border: none; background: transparent;")
        int_layout.addWidget(lbl_sec_int)

        row_int_hdr = QHBoxLayout()
        lbl_int_title = QLabel("Escala Global:")
        lbl_int_title.setStyleSheet(f"font-size: 12px; color: {TEXT_PRIMARY}; border: none; background: transparent;")
        row_int_hdr.addWidget(lbl_int_title)

        self.lbl_intensity_val = QLabel("100%")
        self.lbl_intensity_val.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {STATUS_INFO}; border: none; background: transparent;")
        row_int_hdr.addWidget(self.lbl_intensity_val)
        row_int_hdr.addStretch()

        self.btn_reset_int = QPushButton("100%")
        self.btn_reset_int.setCursor(Qt.PointingHandCursor)
        self.btn_reset_int.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_reset_int.clicked.connect(lambda: self.slider_intensity.setValue(100))
        row_int_hdr.addWidget(self.btn_reset_int)
        int_layout.addLayout(row_int_hdr)

        self.slider_intensity = QSlider(Qt.Horizontal)
        self.slider_intensity.setRange(0, 150)
        self.slider_intensity.setValue(100)
        self.slider_intensity.valueChanged.connect(self._on_intensity_slider_changed)
        int_layout.addWidget(self.slider_intensity)

        right_layout.addWidget(card_intensity)

        # Tarjeta 3: Modo de Aplicación
        card_scope = QFrame()
        card_scope.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 8px; }}")
        scope_layout = QVBoxLayout(card_scope)
        scope_layout.setContentsMargins(12, 10, 12, 10)
        scope_layout.setSpacing(5)

        lbl_sec_scope = QLabel("MODO DE APLICACIÓN")
        lbl_sec_scope.setStyleSheet(f"font-weight: 700; font-size: 12px; color: {TEXT_SECONDARY}; letter-spacing: 0.6px; border: none; background: transparent;")
        scope_layout.addWidget(lbl_sec_scope)

        self.scope_group = QButtonGroup(self)
        self.rad_all = QRadioButton("Todo (Sin alterar estirado MTF ni punto negro)")
        self.rad_all.setChecked(True)
        self.rad_tone = QRadioButton("Solo Contraste y Suelo (Contraste, EV y sombras)")
        self.rad_color = QRadioButton("Solo Color y WB (Temp, Tinte, Sat, Vibración)")
        self.rad_details = QRadioButton("Solo Estrellas y Detalles (Claridad, Dehaze, StarNet)")

        self.scope_group.addButton(self.rad_all, 0)
        self.scope_group.addButton(self.rad_tone, 1)
        self.scope_group.addButton(self.rad_color, 2)
        self.scope_group.addButton(self.rad_details, 3)
        self.scope_group.idClicked.connect(lambda: self._emit_preview())

        scope_layout.addWidget(self.rad_all)
        scope_layout.addWidget(self.rad_tone)
        scope_layout.addWidget(self.rad_color)
        scope_layout.addWidget(self.rad_details)

        right_layout.addWidget(card_scope)

        # Checkbox de Previsualización en Vivo
        self.chk_live_preview = QCheckBox("Previsualizar en el lienzo principal en tiempo real")
        self.chk_live_preview.setChecked(True)
        self.chk_live_preview.setStyleSheet(f"QCheckBox {{ color: {STATUS_INFO}; font-size: 12px; font-weight: 600; }}")
        self.chk_live_preview.toggled.connect(self._on_live_preview_toggled)
        right_layout.addWidget(self.chk_live_preview)

        # Botón Aplicar Preset Pro
        self.btn_apply = QPushButton("Aplicar Preset a la Imagen")
        self.btn_apply.setIcon(get_icon("sparkles", color=ON_PRIMARY, size=15))
        self.btn_apply.setEnabled(False)
        self.btn_apply.setFixedHeight(38)
        self.btn_apply.setCursor(Qt.PointingHandCursor)
        self.btn_apply.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_apply.clicked.connect(self._on_apply_clicked)
        right_layout.addWidget(self.btn_apply)

        splitter.addWidget(right_widget)
        splitter.setSizes([600, 380])
        layout.addWidget(splitter, 1)

        # Barra inferior de cierre
        close_layout = QHBoxLayout()
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
        close_layout.addWidget(self.lbl_status)
        close_layout.addStretch()
        self.btn_close = QPushButton("Cerrar / Cancelar")
        self.btn_close.setCursor(Qt.PointingHandCursor)
        self.btn_close.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_close.clicked.connect(self.reject)
        close_layout.addWidget(self.btn_close)
        layout.addLayout(close_layout)

    def _refresh_presets(self):
        """Recarga la lista de presets, genera miniaturas y sincroniza las vistas."""
        builtins = get_builtin_presets()
        user_presets = load_user_presets()
        self.all_presets = builtins + user_presets

        # Limpiar tarjetas anteriores
        self._reset_hover_preview()
        for card in self.card_widgets:
            card.deleteLater()
        self.card_widgets.clear()

        # Actualizar filtro de categorías
        current_cat = self.combo_cat_filter.currentText()
        self.combo_cat_filter.blockSignals(True)
        self.combo_cat_filter.clear()
        self.combo_cat_filter.addItem("Todas las categorías")
        categories = sorted(list(set(p.category for p in self.all_presets)))
        for cat in categories:
            self.combo_cat_filter.addItem(cat)
        if current_cat in categories:
            self.combo_cat_filter.setCurrentText(current_cat)
        self.combo_cat_filter.blockSignals(False)

        # Construir cuadrícula de tarjetas de inmediato con marcador ligero;
        # las miniaturas reales se renderizan incrementalmente sin bloquear la apertura.
        self._thumb_gen_token = getattr(self, "_thumb_gen_token", 0) + 1
        cols = 2
        for idx, preset in enumerate(self.all_presets):
            card = PresetCardWidget(preset, thumb_pixmap=None, parent=self.w_cards_container)
            card.clicked.connect(self._on_card_clicked)
            card.double_clicked.connect(self._on_card_double_clicked)
            card.hovered.connect(self._on_card_hovered)
            card.unhovered.connect(self._on_card_unhovered)
            r, c = divmod(idx, cols)
            self.grid_cards.addWidget(card, r, c)
            self.card_widgets.append(card)

        self._apply_filter()
        if self.raw_thumb_base is not None and self.card_widgets:
            self._schedule_next_preset_thumb(0, self._thumb_gen_token)

    def _schedule_next_preset_thumb(self, idx: int, token: int) -> None:
        if token != getattr(self, "_thumb_gen_token", 0) or idx >= len(self.card_widgets):
            return
        QTimer.singleShot(0, self, lambda i=idx, t=token: self._render_preset_thumb_step(i, t))

    def _render_preset_thumb_step(self, idx: int, token: int) -> None:
        if token != getattr(self, "_thumb_gen_token", 0) or idx >= len(self.card_widgets):
            return
        card = self.card_widgets[idx]
        pix = self._generate_thumbnail_for_preset(card.preset)
        if pix is not None and not pix.isNull():
            card.lbl_thumb.setPixmap(pix)
        self._schedule_next_preset_thumb(idx + 1, token)

    def _apply_filter(self):
        """Filtra las tarjetas visuales según búsqueda y categoría."""
        search = self.txt_filter.text().strip().lower()
        cat_filter = self.combo_cat_filter.currentText()

        cols = 2
        visible_cards = []
        visible_idx = 0
        for card in self.card_widgets:
            p = card.preset
            match = True
            if cat_filter != "Todas las categorías" and p.category != cat_filter:
                match = False
            elif search and search not in p.name.lower() and search not in p.description.lower():
                match = False

            card.setVisible(match)
            if match:
                self.grid_cards.removeWidget(card)
                r, c = divmod(visible_idx, cols)
                self.grid_cards.addWidget(card, r, c)
                visible_idx += 1
                visible_cards.append(card)

        # Seleccionar el preset actualmente seleccionado si sigue visible, o el primero visible
        if visible_cards:
            if self.selected_preset and any(c.preset.id == self.selected_preset.id for c in visible_cards):
                self._select_preset(self.selected_preset)
            else:
                self._select_preset(visible_cards[0].preset)
        else:
            self._clear_selection()

    def _on_card_clicked(self, preset: DeveloperPreset):
        self._reset_hover_preview()
        self._select_preset(preset)

    def _on_card_double_clicked(self, preset: DeveloperPreset):
        self._reset_hover_preview()
        self._select_preset(preset)
        self._on_apply_clicked()

    def _reset_hover_preview(self) -> None:
        self._hover_timer.stop()
        self._pending_hover_preset = None
        self._hovered_preset = None

    def _on_card_hovered(self, preset: DeveloperPreset) -> None:
        if not getattr(self, "chk_live_preview", None) or not self.chk_live_preview.isChecked():
            return
        if self.selected_preset is not None and preset.id == self.selected_preset.id:
            self._hover_timer.stop()
            self._pending_hover_preset = None
            if self._hovered_preset is not None:
                self._hovered_preset = None
                self._emit_preview()
            return
        self._pending_hover_preset = preset
        self._hover_timer.start()

    def _apply_hover_preview(self) -> None:
        preset = self._pending_hover_preset
        self._pending_hover_preset = None
        if preset is None or not getattr(self, "chk_live_preview", None) or not self.chk_live_preview.isChecked():
            return
        self._hovered_preset = preset
        self._emit_preview(preset_override=preset)

    def _on_card_unhovered(self, preset: DeveloperPreset) -> None:
        if self._pending_hover_preset is not None and self._pending_hover_preset.id == preset.id:
            self._hover_timer.stop()
            self._pending_hover_preset = None
        if self._hovered_preset is not None and self._hovered_preset.id == preset.id:
            self._hovered_preset = None
            if self.selected_preset is not None:
                self._emit_preview()
            elif getattr(self, "chk_live_preview", None) and self.chk_live_preview.isChecked():
                self.preview_cancelled.emit()

    def _select_preset(self, preset: DeveloperPreset, sync_table: bool = True):
        self.selected_preset = preset

        # Sincronizar tarjetas
        for card in self.card_widgets:
            card.set_selected(card.preset.id == preset.id)

        # Actualizar panel de detalles
        self.lbl_detail_name.setText(preset.name)
        origin_text = "Oficial de Fábrica" if preset.is_builtin else f"Usuario ({preset.author})"
        self.lbl_detail_badge.setText(f"{preset.category}  ·  {origin_text}")
        self.lbl_detail_badge.setVisible(True)
        self.lbl_detail_desc.setText(preset.description or "Sin descripción proporcionada.")

        # Requisitos de procesamiento
        parent_tab = self.parent()
        has_ground_mask = getattr(parent_tab, 'current_mask', None) is not None if parent_tab else False
        has_starnet = getattr(parent_tab, 'image_starless', None) is not None if parent_tab else False

        if getattr(preset, "requires_sky_mask", False):
            if has_ground_mask:
                self.lbl_req_sky.setText("● Cielo/Suelo: Máscara activa detectada")
                self.lbl_req_sky.setStyleSheet(f"font-size: 12px; color: {STATUS_SUCCESS}; font-weight: 600; border: none; background: transparent;")
            else:
                self.lbl_req_sky.setText("● Cielo/Suelo: Se auto-detectará con IA (<0.5s)")
                self.lbl_req_sky.setStyleSheet(f"font-size: 12px; color: {STATUS_INFO}; font-weight: 600; border: none; background: transparent;")
        else:
            self.lbl_req_sky.setText("● Cielo/Suelo: No requerida")
            self.lbl_req_sky.setStyleSheet(f"font-size: 12px; color: {TEXT_MUTED}; border: none; background: transparent;")

        if getattr(preset, "requires_starnet", False):
            if has_starnet:
                self.lbl_req_starnet.setText("● StarNet AI: Capas listas")
                self.lbl_req_starnet.setStyleSheet(f"font-size: 12px; color: {STATUS_SUCCESS}; font-weight: 600; border: none; background: transparent;")
            else:
                self.lbl_req_starnet.setText("● StarNet AI: Se ejecutará automáticamente (~15s)")
                self.lbl_req_starnet.setStyleSheet(f"font-size: 12px; color: {STATUS_WARNING}; font-weight: 600; border: none; background: transparent;")
        else:
            self.lbl_req_starnet.setText("● StarNet AI: No requerida")
            self.lbl_req_starnet.setStyleSheet(f"font-size: 12px; color: {TEXT_MUTED}; border: none; background: transparent;")

        prepared_layers = getattr(preset, "prepared_layers", None) or []
        if prepared_layers:
            names = ", ".join(
                f"{l.get('name', 'Capa')} ({l.get('mask_type', '')})"
                for l in prepared_layers[:3]
            )
            extra = f" +{len(prepared_layers) - 3}" if len(prepared_layers) > 3 else ""
            mtf_note = " · Auto-MTF" if getattr(preset, "auto_mtf", False) else ""
            self.lbl_req_layers.setText(f"● Capas Preparadas ({len(prepared_layers)}{mtf_note}): {names}{extra}")
            self.lbl_req_layers.setStyleSheet(f"font-size: 12px; color: {DOMAIN_AI}; font-weight: 600; border: none; background: transparent;")
        else:
            self.lbl_req_layers.setText("● Capas Preparadas: Ninguna")
            self.lbl_req_layers.setStyleSheet(f"font-size: 12px; color: {TEXT_MUTED}; border: none; background: transparent;")

        self.btn_export.setEnabled(True)
        self.btn_delete.setEnabled(not preset.is_builtin)
        self.btn_apply.setEnabled(True)

        self._emit_preview()

    def _clear_selection(self):
        self._reset_hover_preview()
        self.selected_preset = None
        self.lbl_detail_name.setText("Ningún preset seleccionado")
        self.lbl_detail_badge.setVisible(False)
        self.lbl_detail_desc.setText("Elige un preset de la lista o cuadrícula.")
        self.lbl_req_sky.setText("● Cielo/Suelo: -")
        self.lbl_req_starnet.setText("● StarNet AI: -")
        self.lbl_req_layers.setText("● Capas Preparadas: -")
        self.btn_export.setEnabled(False)
        self.btn_delete.setEnabled(False)
        self.btn_apply.setEnabled(False)
        self.preview_cancelled.emit()

    def _on_intensity_slider_changed(self, val: int):
        self.lbl_intensity_val.setText(f"{val}%")
        self._emit_preview()

    def _on_live_preview_toggled(self, checked: bool):
        if checked:
            self._emit_preview()
        else:
            self._reset_hover_preview()
            self.preview_cancelled.emit()

    def _emit_preview(self, preset_override: Optional[DeveloperPreset] = None):
        target = preset_override if preset_override is not None else self.selected_preset
        if not target or not getattr(self, "chk_live_preview", None):
            return
        if not self.chk_live_preview.isChecked():
            return
        scope = self._get_current_scope()
        intensity = float(self.slider_intensity.value())
        self.preview_preset_requested.emit(target, scope, intensity)

    def _get_current_scope(self) -> str:
        btn_id = self.scope_group.checkedId()
        if btn_id == 1:
            return SCOPE_TONE
        elif btn_id == 2:
            return SCOPE_COLOR
        elif btn_id == 3:
            return SCOPE_DETAILS
        return SCOPE_ALL

    def _on_apply_clicked(self):
        if not self.selected_preset:
            return
        scope = self._get_current_scope()
        intensity = float(self.slider_intensity.value())
        self.apply_preset_requested.emit(self.selected_preset, scope, intensity)
        self.accept()

    def reject(self):
        self._reset_hover_preview()
        self._thumb_gen_token = getattr(self, "_thumb_gen_token", 0) + 1
        self.preview_cancelled.emit()
        super().reject()

    def done(self, result: int):
        self._reset_hover_preview()
        self._thumb_gen_token = getattr(self, "_thumb_gen_token", 0) + 1
        super().done(result)

    def closeEvent(self, event):
        self._reset_hover_preview()
        self._thumb_gen_token = getattr(self, "_thumb_gen_token", 0) + 1
        super().closeEvent(event)

    def _on_export_clicked(self):
        if not self.selected_preset:
            return
        safe_name = "".join(c for c in self.selected_preset.name if c.isalnum() or c in (" ", "_", "-")).strip()
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Preset de Revelado",
            f"{safe_name}.json",
            "Archivos JSON (*.json)"
        )
        if filename:
            try:
                export_preset_file(self.selected_preset, filename)
                msg = f"Preset exportado: {os.path.basename(filename)}"
                self.lbl_status.setText(msg)
                parent = self.parent()
                if parent is not None and hasattr(parent, "show_toast"):
                    parent.show_toast(msg, slot="preset", level="success")
                elif parent is not None and hasattr(parent, "canvas_footer"):
                    parent.canvas_footer.set_progress(100, msg)
            except Exception as e:
                QMessageBox.critical(self, "Error al Exportar", f"No se pudo exportar el preset:\n{e}")

    def _on_import_clicked(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Importar Preset de Revelado",
            "",
            "Archivos JSON (*.json)"
        )
        if filename:
            try:
                imported = import_preset_file(filename)
                msg = f"Preset importado: {imported.name}"
                self.lbl_status.setText(msg)
                parent = self.parent()
                if parent is not None and hasattr(parent, "show_toast"):
                    parent.show_toast(msg, slot="preset", level="success")
                elif parent is not None and hasattr(parent, "canvas_footer"):
                    parent.canvas_footer.set_progress(100, msg)
                self._refresh_presets()
            except Exception as e:
                QMessageBox.critical(self, "Error al Importar", f"No se pudo importar el archivo:\n{e}")

    def _on_delete_clicked(self):
        if not self.selected_preset or self.selected_preset.is_builtin:
            return
        ans = QMessageBox.question(
            self,
            "Confirmar Eliminación",
            f"¿Estás seguro de que deseas eliminar permanentemente el preset '{self.selected_preset.name}'?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if ans == QMessageBox.Yes:
            delete_user_preset(self.selected_preset.id)
            self._refresh_presets()
