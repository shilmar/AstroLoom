# gui/developer/canvas_tools.py
from __future__ import annotations
import os
import time
import cv2
import numpy as np
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QFileDialog,
    QMessageBox,
    QSlider,
    QDoubleSpinBox,
    QLineEdit,
    QSpinBox,
    QFrame,
    QButtonGroup,
    QProgressDialog,
    QMenu,
    QPlainTextEdit,
    QTextEdit,
)

from gui.icons import get_icon
from gui.theme import (
    ACCENT_COBALT_PRESSED,
    ACCENT_RED,
    BG_CARD_ALT,
    BG_HOVER,
    BG_INPUT,
    BG_PANEL,
    BORDER_BASE,
    BORDER_HOVER,
    DOMAIN_GROUND,
    ON_PRIMARY,
    OVERLAY_GUIDE,
    STATUS_ERROR,
    STATUS_INFO,
    STATUS_SUCCESS,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from gui.developer.async_worker import CallableTaskWorker
from core.i18n import translate_text
from core.config_manager import load_config
from core.stacking import load_image_as_float32
from core.masking import refine_mask_guided
from core.mask_layers import MASK_TYPE_IMAGE_GROUND, MASK_TYPE_GROUND




class MaskToolsController:
    """Sub-mixin mask_tools para herramientas del lienzo del revelador."""

    def __init__(self, tab):
        self.tab = tab

    def _create_mask_toolbar(self) -> QWidget:
        """Crea la barra de herramientas interactiva para dibujar semillas y refinar la máscara de suelo."""
        toolbar = QWidget()
        toolbar.setObjectName("mask_toolbar")
        toolbar.setFixedHeight(40)

        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(10, 3, 10, 3)
        tb_layout.setSpacing(8)

        # 1. Título / Icono
        self.tab.lbl_mask_tb_title = QLabel("Máscara:")
        self.tab.lbl_mask_tb_title.setStyleSheet(f"font-weight: bold; color: {STATUS_INFO}; font-size: 12px;")
        tb_layout.addWidget(self.tab.lbl_mask_tb_title)

        # 2. Selector de Clase de Pincel (Cielo vs Suelo)
        self.tab.btn_brush_sky = QPushButton("● Cielo")
        self.tab.btn_brush_sky.setCheckable(True)
        self.tab.btn_brush_sky.setChecked(True)
        self.tab.btn_brush_sky.setCursor(Qt.PointingHandCursor)
        self.tab.btn_brush_sky.setStyleSheet(f"""
            QPushButton {{
                background-color: #1a2e22;
                color: {STATUS_SUCCESS};
                border: 1px solid #2e7d32;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton:checked {{
                background-color: #2e7d32;
                color: {ON_PRIMARY};
                border-color: {STATUS_SUCCESS};
            }}
        """)
        self.tab.btn_brush_sky.setToolTip("Pinta semillas de CIELO (trazo verde)")
        tb_layout.addWidget(self.tab.btn_brush_sky)

        self.tab.btn_brush_gnd = QPushButton("● Suelo")
        self.tab.btn_brush_gnd.setCheckable(True)
        self.tab.btn_brush_gnd.setCursor(Qt.PointingHandCursor)
        self.tab.btn_brush_gnd.setStyleSheet(f"""
            QPushButton {{
                background-color: #2e1a1a;
                color: #ef9a9a;
                border: 1px solid {ACCENT_RED};
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton:checked {{
                background-color: {ACCENT_RED};
                color: {ON_PRIMARY};
                border-color: {STATUS_ERROR};
            }}
        """)
        self.tab.btn_brush_gnd.setToolTip("Pinta semillas de SUELO (trazo rojo)")
        tb_layout.addWidget(self.tab.btn_brush_gnd)

        # Grupo exclusivo para los botones de pincel
        self.tab.brush_group = QButtonGroup(self.tab)
        self.tab.brush_group.addButton(self.tab.btn_brush_sky, 2)
        self.tab.brush_group.addButton(self.tab.btn_brush_gnd, 1)
        self.tab.brush_group.idClicked.connect(self._on_brush_mode_changed)

        # Separador vertical
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setFrameShadow(QFrame.Sunken)
        sep1.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep1)

        # 3. Radio del pincel
        lbl_r = self.tab._make_resettable_label(QLabel("Pincel:"), lambda: self.tab.slider_mask_brush.setValue(20), "20 px")
        lbl_r.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        tb_layout.addWidget(lbl_r)

        self.tab.slider_mask_brush = QSlider(Qt.Horizontal)
        self.tab.slider_mask_brush.setRange(5, 120)
        self.tab.slider_mask_brush.setValue(20)
        self.tab.slider_mask_brush.setFixedWidth(90)
        self.tab.slider_mask_brush.setToolTip("Tamaño del pincel en píxeles de pantalla (o usa la rueda del ratón)")
        self.tab.slider_mask_brush.valueChanged.connect(self._on_slider_brush_changed)
        tb_layout.addWidget(self.tab.slider_mask_brush)

        self.tab.lbl_mask_brush_val = QLabel("20 px")
        self.tab.lbl_mask_brush_val.setStyleSheet(f"color: {STATUS_INFO}; font-weight: bold; min-width: 38px; font-size: 12px;")
        tb_layout.addWidget(self.tab.lbl_mask_brush_val)

        # Separador vertical
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setFrameShadow(QFrame.Sunken)
        sep2.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep2)

        # 4. Parámetros de refinamiento (Feather e Iterations)
        lbl_f = QLabel("Borde:")
        lbl_f.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        tb_layout.addWidget(lbl_f)

        self.tab.spin_mask_feather = QSpinBox()
        self.tab.spin_mask_feather.setRange(1, 45)
        self.tab.spin_mask_feather.setValue(7)
        self.tab.spin_mask_feather.setSuffix(" px")
        self.tab.spin_mask_feather.setFixedWidth(66)
        self.tab.spin_mask_feather.setToolTip("Radio de suavizado / transición gaussiana en el perímetro del horizonte")
        tb_layout.addWidget(self.tab.spin_mask_feather)

        lbl_it = QLabel("Pasos:")
        lbl_it.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        tb_layout.addWidget(lbl_it)

        self.tab.spin_mask_iters = QSpinBox()
        self.tab.spin_mask_iters.setRange(1, 10)
        self.tab.spin_mask_iters.setValue(3)
        self.tab.spin_mask_iters.setFixedWidth(46)
        self.tab.spin_mask_iters.setToolTip("Número de iteraciones del algoritmo de segmentación GrabCut")
        tb_layout.addWidget(self.tab.spin_mask_iters)

        lbl_sh = QLabel("Desplazar:")
        lbl_sh.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        tb_layout.addWidget(lbl_sh)

        self.tab.spin_mask_shift = QSpinBox()
        self.tab.spin_mask_shift.setRange(-20, 20)
        self.tab.spin_mask_shift.setValue(0)
        self.tab.spin_mask_shift.setSuffix(" px")
        self.tab.spin_mask_shift.setFixedWidth(66)
        self.tab.spin_mask_shift.setToolTip("Desplaza la frontera de la máscara: negativo contrae el cielo hacia el suelo para tapar halos; positivo lo expande")
        tb_layout.addWidget(self.tab.spin_mask_shift)

        # Separador vertical
        sep3 = QFrame()
        sep3.setFrameShape(QFrame.VLine)
        sep3.setFrameShadow(QFrame.Sunken)
        sep3.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        # 5a. Detección Automática con IA Ligera
        self.tab.btn_ai_mask = QPushButton("Máscara IA")
        self.tab.btn_ai_mask.setIcon(get_icon("sparkles", color=ON_PRIMARY, size=13))
        self.tab.btn_ai_mask.setCursor(Qt.PointingHandCursor)
        self.tab.btn_ai_mask.setStyleSheet(f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6a1b9a, stop:1 #8e24aa);
                color: {ON_PRIMARY};
                font-weight: bold;
                border: 1px solid #ba68c8;
                border-radius: 4px;
                padding: 3px 12px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7b1fa2, stop:1 #9c27b0);
                border-color: #ce93d8;
            }}
            QPushButton:pressed {{
                background-color: #4a148c;
            }}
        """)
        self.tab.btn_ai_mask.setToolTip("Detecta automáticamente el horizonte y suelo mediante IA ligera U²-Net con 1 solo clic")
        self.tab.btn_ai_mask.clicked.connect(self._detect_mask_ai_from_toolbar)
        tb_layout.addWidget(self.tab.btn_ai_mask)

        # 5b. Generar Máscara desde trazos
        self.tab.btn_generate_mask = QPushButton("Generar")
        self.tab.btn_generate_mask.setIcon(get_icon("check", color=ON_PRIMARY, size=13))
        self.tab.btn_generate_mask.setCursor(Qt.PointingHandCursor)
        self.tab.btn_generate_mask.setStyleSheet(f"""
            QPushButton {{
                background-color: #00796b;
                color: {ON_PRIMARY};
                font-weight: bold;
                border: 1px solid #26a69a;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: #00897b;
                border-color: #4db6ac;
            }}
            QPushButton:pressed {{
                background-color: #004d40;
            }}
        """)
        self.tab.btn_generate_mask.setToolTip("Calcula la máscara optimizada con GrabCut asistido por luminancia y preservación de siluetas finas (Intro)")
        self.tab.btn_generate_mask.clicked.connect(self._compute_mask_from_scribbles)
        tb_layout.addWidget(self.tab.btn_generate_mask)

        # 5c. Cargar Máscara (del Apilado o desde Archivo)
        self.tab.btn_load_mask = QPushButton("Cargar...")
        self.tab.btn_load_mask.setIcon(get_icon("folder", color=STATUS_INFO, size=13))
        self.tab.btn_load_mask.setCursor(Qt.PointingHandCursor)
        self.tab.btn_load_mask.setStyleSheet(f"""
            QPushButton {{
                background-color: #1a2736;
                color: {OVERLAY_GUIDE};
                font-weight: bold;
                border: 1px solid {ACCENT_COBALT_PRESSED};
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {ACCENT_COBALT_PRESSED};
                color: {ON_PRIMARY};
            }}
            QPushButton:pressed {{
                background-color: {ACCENT_COBALT_PRESSED};
            }}
        """)
        self.tab.btn_load_mask.setToolTip("Carga una máscara generada previamente durante el apilado o desde un archivo (.png, .tif, .fits)")
        self.tab.btn_load_mask.clicked.connect(self._load_mask_from_toolbar)
        tb_layout.addWidget(self.tab.btn_load_mask)

        # 6. Ver / Ocultar Máscara Overlay
        self.tab.btn_mask_overlay_toggle = QPushButton("Ver")
        self.tab.btn_mask_overlay_toggle.setIcon(get_icon("eye", color=TEXT_SECONDARY, active_color=STATUS_SUCCESS, size=13))
        self.tab.btn_mask_overlay_toggle.setCheckable(True)
        self.tab.btn_mask_overlay_toggle.setChecked(False)
        self.tab.btn_mask_overlay_toggle.setEnabled(False)
        self.tab.btn_mask_overlay_toggle.setCursor(Qt.PointingHandCursor)
        self.tab.btn_mask_overlay_toggle.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_CARD_ALT};
                color: {TEXT_SECONDARY};
                border: 1px solid {BG_HOVER};
                border-radius: 4px;
                padding: 3px 10px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {BG_HOVER};
                border-color: {OVERLAY_GUIDE};
                color: {TEXT_PRIMARY};
            }}
            QPushButton:disabled {{
                color: {BORDER_HOVER};
                background-color: {BG_PANEL};
                border: 1px solid {BG_INPUT};
            }}
        """)
        self.tab.btn_mask_overlay_toggle.setToolTip("Muestra u oculta la superposición semitransparente (Verde=Cielo, Rojo=Suelo)")
        self.tab.btn_mask_overlay_toggle.toggled.connect(self._on_top_mask_overlay_toggled)
        tb_layout.addWidget(self.tab.btn_mask_overlay_toggle)

        # 7. Limpiar Trazos
        self.tab.btn_clear_scribbles = QPushButton("Trazos")
        self.tab.btn_clear_scribbles.setIcon(get_icon("trash", color=TEXT_SECONDARY, size=13))
        self.tab.btn_clear_scribbles.setCursor(Qt.PointingHandCursor)
        self.tab.btn_clear_scribbles.setToolTip("Borra los trazos dibujados sin eliminar la máscara actual calculada")
        self.tab.btn_clear_scribbles.clicked.connect(self._clear_scribbles)
        tb_layout.addWidget(self.tab.btn_clear_scribbles)

        # 8. Quitar / Eliminar Máscara
        self.tab.btn_delete_mask = QPushButton("Quitar")
        self.tab.btn_delete_mask.setIcon(get_icon("x", color=STATUS_ERROR, size=13))
        self.tab.btn_delete_mask.setCursor(Qt.PointingHandCursor)
        self.tab.btn_delete_mask.setToolTip("Elimina la máscara activa por completo de la imagen")
        self.tab.btn_delete_mask.clicked.connect(self._delete_mask)
        tb_layout.addWidget(self.tab.btn_delete_mask)

        tb_layout.addStretch()

        # 9. Botón Finalizar / Cerrar
        self.tab.btn_mask_done = QPushButton("Listo")
        self.tab.btn_mask_done.setIcon(get_icon("check", color=ON_PRIMARY, size=13))
        self.tab.btn_mask_done.setCursor(Qt.PointingHandCursor)
        self.tab.btn_mask_done.setStyleSheet(f"""
            QPushButton {{
                background-color: #2e7d32;
                color: {ON_PRIMARY};
                font-weight: bold;
                border: 1px solid #4caf50;
                border-radius: 4px;
                padding: 3px 12px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: #388e3c;
                border-color: {STATUS_SUCCESS};
            }}
        """)
        self.tab.btn_mask_done.setToolTip("Cierra el modo de trazado de máscara y vuelve al visor estándar (Esc)")
        self.tab.btn_mask_done.clicked.connect(lambda: self.tab.btn_mask_tool.setChecked(False))
        tb_layout.addWidget(self.tab.btn_mask_done)

        return toolbar

    def _on_toggle_mask_shortcut(self) -> None:
        """Alterna el modo de trazado de máscara con la tecla 'M' ignorando entradas de texto activas."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self.tab, 'btn_mask_tool'):
            self.tab.btn_mask_tool.toggle()

    def _on_shortcut_invert_mask(self) -> None:
        """Invierte la máscara de la capa seleccionada mediante atajo Ctrl+I."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.invert_selected_brush_mask()

    def _on_toggle_mask_tool(self, enabled: bool) -> None:
        """Activa o desactiva la barra y modo de trazado interactivo de máscara en el lienzo."""
        if enabled and self.tab.image_32bit is None:
            self.tab.btn_mask_tool.setChecked(False)
            self.tab.log_message("[AVISO] Debe cargar una imagen antes de utilizar el trazador de máscaras.")
            return

        self.tab.mask_toolbar.setVisible(enabled)

        if enabled:
            # Desactivar herramientas excluyentes si estuvieran activas
            if hasattr(self.tab, 'btn_crop') and self.tab.btn_crop.isChecked():
                self.tab.btn_crop.setChecked(False)
            if hasattr(self.tab, 'btn_pipette') and self.tab.btn_pipette.isChecked():
                self.tab.btn_pipette.setChecked(False)
            if hasattr(self.tab, 'btn_magnifier') and self.tab.btn_magnifier.isChecked():
                self.tab.btn_magnifier.setChecked(False)
            if self.tab.canvas.split_view_enabled:
                self.tab.btn_split_view.setChecked(False)

            self.tab.canvas.set_masking_enabled(True)
            self.tab.canvas.set_brush_mode(2 if self.tab.btn_brush_sky.isChecked() else 1)
            self.tab.canvas.set_brush_radius(self.tab.slider_mask_brush.value())
            self.tab.log_message("[MÁSCARA] Modo de trazado activo: dibuja trazos verdes en el CIELO y rojos en el SUELO.")
        else:
            self.tab.canvas.set_masking_enabled(False)
            self.tab.log_message("[MÁSCARA] Modo de trazado cerrado.")
        self.tab._update_canvas_info_label()

    def _on_brush_mode_changed(self, btn_id: int) -> None:
        """Actualiza la clase de semilla seleccionada (2 = Cielo, 1 = Suelo)."""
        self.tab.canvas.set_brush_mode(btn_id)

    def _on_slider_brush_changed(self, val: int) -> None:
        """Actualiza el radio del pincel al mover el deslizador."""
        self.tab.lbl_mask_brush_val.setText(f"{val} px")
        self.tab.canvas.set_brush_radius(val)

    def _on_brush_size_changed(self, val: int) -> None:
        """Actualiza el deslizador cuando el usuario cambia el tamaño con la rueda del ratón."""
        if hasattr(self.tab, 'slider_mask_brush'):
            self.tab.slider_mask_brush.blockSignals(True)
            self.tab.slider_mask_brush.setValue(val)
            self.tab.slider_mask_brush.blockSignals(False)
            self.tab.lbl_mask_brush_val.setText(f"{val} px")

    def _open_mask_tool_from_section(self) -> None:
        """Abre y activa la herramienta de máscara desde el botón de la Sección 6."""
        if hasattr(self.tab, 'btn_mask_tool'):
            if not self.tab.btn_mask_tool.isChecked():
                self.tab.btn_mask_tool.setChecked(True)
            else:
                self.tab.canvas.set_masking_enabled(True)

    def _jump_to_mask_layers(self, target_layer_type: Optional[str] = None) -> None:
        """Asegura visibilidad del panel derecho, expande la sección de capas y selecciona la capa especificada."""
        if hasattr(self.tab, 'right_container') and not self.tab.right_container.isVisible():
            self.tab.toggle_right_panel(True)
        if hasattr(self.tab, 'sec_masks'):
            self.tab.sec_masks.expand()
        if hasattr(self.tab, 'mask_layers_widget') and target_layer_type:
            found = self.tab.mask_layers_widget.select_layer_by_type(target_layer_type)
            if not found and target_layer_type == MASK_TYPE_IMAGE_GROUND:
                self.tab.mask_layers_widget.select_layer_by_type(MASK_TYPE_GROUND)

    def _compute_mask_from_scribbles(self) -> None:
        """Calcula la segmentación continua cielo/suelo mediante GrabCut y fotometría guiada."""
        if self.tab.image_32bit is None:
            self.tab.show_canvas_notice("Abre primero una toma en el revelador.")
            return
        if getattr(self.tab, "_mask_worker", None) is not None and self.tab._mask_worker.isRunning():
            return

        scribbles = self.tab.canvas.get_scribbles_matrix()
        if scribbles is None or not (np.any(scribbles == 1) and np.any(scribbles == 2)):
            self.tab.show_canvas_notice("Pinta al menos un trazo verde (Cielo) y uno rojo (Suelo).")
            return

        self.tab.log_message("[MÁSCARA] Iniciando segmentación inteligente de cielo y suelo...")
        self.tab.setCursor(Qt.WaitCursor)
        if hasattr(self.tab, "set_canvas_progress"):
            self.tab.set_canvas_progress(20, "Refinando máscara cielo/suelo...")

        old_m = self.tab.current_mask.copy() if self.tab.current_mask is not None else None
        t0 = time.perf_counter()
        img_ref = self.tab.image_32bit
        h, w = img_ref.shape[:2]
        sh, sw = scribbles.shape[:2]
        scribbles_full = cv2.resize(scribbles, (w, h), interpolation=cv2.INTER_NEAREST) if (sh, sw) != (h, w) else scribbles.copy()
        feather = self.tab.spin_mask_feather.value()
        iters = self.tab.spin_mask_iters.value()
        shift_edge = self.tab.spin_mask_shift.value() if hasattr(self.tab, 'spin_mask_shift') else 0

        worker = CallableTaskWorker(
            lambda: refine_mask_guided(img_ref, scribbles_full, feather_radius=feather, iterations=iters, shift_edge=shift_edge),
            parent=self.tab,
        )
        self.tab._mask_worker = worker

        def _on_ok(new_mask):
            self.tab._mask_worker = None
            self.tab.unsetCursor()
            self.tab.current_mask = new_mask
            self.tab._mask_source_name = "Trazos"
            self.tab._generate_preview_proxy()
            self.tab.update_stretch_preview(immediate=True, synchronous=False)
            self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
            self.tab.canvas.set_scribbles_visible(False)
            self.tab.canvas.set_mask_visible(True)
            self._set_mask_overlay_ui_state(True)
            self._update_mask_status_ui()
            self._record_mask_action(old_m, self.tab.current_mask, "Generar Máscara")
            if hasattr(self.tab, "set_canvas_progress"):
                self.tab.set_canvas_progress(100, "Máscara generada")
            elapsed = time.perf_counter() - t0
            self.tab.log_message(f"✓ [MÁSCARA FINALIZADA] Máscara cielo/suelo calculada en {elapsed:.2f} s ({w}x{h} px, Borde: {feather}px, Pasos: {iters}).")

        def _on_err(err_msg: str):
            self.tab._mask_worker = None
            self.tab.unsetCursor()
            if hasattr(self.tab, "hide_canvas_progress"):
                self.tab.hide_canvas_progress()
            self.tab.log_message(f"[ERROR MÁSCARA] Fallo al generar la máscara: {err_msg}")
            QMessageBox.critical(self.tab, "Error de Segmentación", f"No se pudo generar la máscara:\n{err_msg}")

        worker.finished_success.connect(_on_ok)
        worker.error_occurred.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _clear_scribbles(self) -> None:
        """Borra únicamente los trazos dibujados sin eliminar la máscara actual."""
        self.tab.canvas.clear_scribbles()
        self.tab.log_message("[MÁSCARA] Trazos de semillas eliminados del visor.")

    def _delete_mask(self) -> None:
        """Elimina completamente la máscara de cielo/suelo y actualiza el revelador."""
        if self.tab.current_mask is None:
            return
        old_m = self.tab.current_mask.copy()
        self.tab.current_mask = None
        self.tab._mask_source_name = ""
        self.tab.canvas.clear_scribbles()
        self.tab.canvas.set_refined_mask(None)
        self.tab.canvas.set_mask_visible(False)
        self._set_mask_overlay_ui_state(False)
        self.tab._generate_preview_proxy()
        self.tab.update_stretch_preview()
        self._update_mask_status_ui()
        self._record_mask_action(old_m, None, "Eliminar Máscara")
        self.tab.log_message("[MÁSCARA] Máscara de suelo eliminada.")

    def _set_mask_overlay_ui_state(self, visible: bool) -> None:
        """Actualiza el estado visual, textos y colores de los botones de alternancia de máscara."""
        has_mask = (self.tab.current_mask is not None)
        is_active = has_mask and visible

        qss_active = f"""
            QPushButton {{
                background-color: #2e7d32;
                color: {ON_PRIMARY};
                font-weight: bold;
                border: 1px solid {STATUS_SUCCESS};
                border-radius: 4px;
                padding: 4px 10px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: #388e3c;
                border-color: {STATUS_SUCCESS};
            }}
        """
        qss_inactive = f"""
            QPushButton {{
                background-color: {BG_CARD_ALT};
                color: {TEXT_SECONDARY};
                border: 1px solid {BG_HOVER};
                font-weight: normal;
                border-radius: 4px;
                padding: 4px 10px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {BG_HOVER};
                border-color: {OVERLAY_GUIDE};
                color: {TEXT_PRIMARY};
            }}
            QPushButton:disabled {{
                color: {BORDER_HOVER};
                background-color: {BG_PANEL};
                border: 1px solid {BG_INPUT};
            }}
        """

        if hasattr(self.tab, 'btn_mask_overlay_toggle'):
            self.tab.btn_mask_overlay_toggle.setEnabled(has_mask)
            self.tab.btn_mask_overlay_toggle.blockSignals(True)
            self.tab.btn_mask_overlay_toggle.setChecked(is_active)
            self.tab.btn_mask_overlay_toggle.blockSignals(False)
            self.tab.btn_mask_overlay_toggle.setStyleSheet(qss_active if is_active else qss_inactive)
            self.tab.btn_mask_overlay_toggle.setText("Visible" if is_active else "Ver")

        if hasattr(self.tab, 'panel_ground_sky') and hasattr(self.tab.panel_ground_sky, 'set_overlay_state'):
            self.tab.panel_ground_sky.set_overlay_state(is_active)

    def _on_top_mask_overlay_toggled(self, checked: bool) -> None:
        """Alterna la visibilidad del overlay de la máscara cielo/suelo en el visor interactivo."""
        if self.tab.current_mask is None:
            self._set_mask_overlay_ui_state(False)
            return

        if checked:
            # Desactivar previsualización de máscara de capa para evitar conflictos entre ambos modos
            if hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.is_mask_preview_active():
                self.tab.mask_layers_widget.set_mask_preview_active(False)
            self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
        self.tab.canvas.set_mask_visible(checked)
        self._set_mask_overlay_ui_state(checked)
        self.tab.log_message(f"[MÁSCARA] Visualización de máscara {'activada' if checked else 'oculta'}.")

    def _load_mask_from_toolbar(self) -> None:
        """Permite cargar una máscara de cielo/suelo previamente generada en el apilado o desde archivo."""
        if self.tab.image_32bit is None:
            self.tab.show_canvas_notice("Abre primero una toma en el revelador.")
            return

        # Comprobar si existe una máscara activa en el Apilador (Stacker) o Startrails
        stacker_mask = None
        win = self.tab.window()
        if win is not None:
            if hasattr(win, "tab_stacker") and getattr(win.tab_stacker, "computed_mask", None) is not None:
                stacker_mask = win.tab_stacker.computed_mask
            elif hasattr(win, "tab_startrails") and getattr(win.tab_startrails, "current_mask", None) is not None:
                stacker_mask = win.tab_startrails.current_mask

        menu = QMenu(self.tab)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: {BG_PANEL};
                color: {TEXT_PRIMARY};
                border: 1px solid {BG_HOVER};
                padding: 4px;
            }}
            QMenu::item {{
                padding: 6px 20px 6px 10px;
                border-radius: 4px;
            }}
            QMenu::item:selected {{
                background-color: {ACCENT_COBALT_PRESSED};
                color: {ON_PRIMARY};
            }}
        """)
        act_ai = menu.addAction("Auto-Detectar Suelo con IA (1-Click)")
        act_ai.setIcon(get_icon("sparkles", color=ON_PRIMARY, size=14))
        act_stacker = None
        if stacker_mask is not None:
            act_stacker = menu.addAction("Usar Máscara generada en el Apilado")
            act_stacker.setIcon(get_icon("layers", color=STATUS_INFO, size=14))
        act_file = menu.addAction("Cargar Archivo de Máscara (.png, .tif, .fits)...")
        act_file.setIcon(get_icon("folder", color=STATUS_INFO, size=14))

        pos = self.tab.btn_load_mask.mapToGlobal(self.tab.btn_load_mask.rect().bottomLeft())
        selected = menu.exec(pos)
        if selected == act_ai:
            self._detect_mask_ai_from_toolbar()
        elif act_stacker and selected == act_stacker:
            self._apply_loaded_mask(stacker_mask, source_desc="Apilador")
        elif selected == act_file:
            self._load_mask_from_file()

    def _detect_mask_ai_from_toolbar(self) -> None:
        """Calcula la máscara de suelo/cielo con IA ligera directamente desde el visor del revelador."""
        if self.tab.image_32bit is None:
            return

        from core.ai_horizon import is_ai_model_available
        if not is_ai_model_available():
            msg = QMessageBox(self.tab)
            msg.setWindowTitle("Modelo de IA no encontrado")
            msg.setText(
                "El modelo de IA para detección semántica precisa de suelo (skyseg.onnx, ~167 MB) no se encuentra en la carpeta 'models/'.\n\n"
                "¿Deseas descargarlo ahora automáticamente o prefieres usar el método algorítmico rápido?"
            )
            btn_download = msg.addButton("Descargar IA (~167 MB)", QMessageBox.AcceptRole)
            btn_algo = msg.addButton("Usar Algorítmico", QMessageBox.ActionRole)
            btn_cancel = msg.addButton("Cancelar", QMessageBox.RejectRole)
            msg.setDefaultButton(btn_download)
            msg.exec()

            clicked = msg.clickedButton()
            if clicked == btn_download:
                self._start_model_download_developer()
                return
            elif clicked == btn_algo:
                self._run_horizon_developer(force_algorithmic=True)
                return
            else:
                return

        self._run_horizon_developer(force_algorithmic=False)

    def _start_model_download_developer(self):
        """Descarga asistida del modelo ONNX con diálogo de progreso para el revelador."""
        progress = QProgressDialog("Conectando con el servidor de modelos...", "Cancelar", 0, 100, self.tab)
        progress.setWindowTitle("Descarga de Modelo IA (AstroLoom)")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setAutoClose(True)

        from gui.ai_workers import ModelDownloadWorker
        self.tab.download_worker = ModelDownloadWorker(parent=self.tab)

        def on_prog(pct, d_mb, t_mb):
            progress.setValue(pct)
            progress.setLabelText(f"Descargando modelo de IA (skyseg.onnx)...\n{d_mb:.1f} MB de {t_mb:.1f} MB ({pct}%)")

        def on_finished(path):
            progress.close()
            self.tab.log_message(f"✓ [IA HORIZONTE] Modelo descargado e instalado en: {os.path.basename(path)}")
            self._run_horizon_developer(force_algorithmic=False)

        def on_error(err):
            progress.close()
            self.tab.log_message(f"[ERROR DESCARGA] {err}")
            QMessageBox.warning(self.tab, "Error en Descarga", f"No se pudo descargar el modelo:\n{err}\n\nSe usará el método algorítmico.")
            self._run_horizon_developer(force_algorithmic=True)

        def on_cancel():
            self.tab.download_worker.cancel()
            self.tab.log_message("[IA HORIZONTE] Descarga cancelada por el usuario.")

        self.tab.download_worker.progress_changed.connect(on_prog)
        self.tab.download_worker.finished_success.connect(on_finished)
        self.tab.download_worker.error_occurred.connect(on_error)
        progress.canceled.connect(on_cancel)

        self.tab.download_worker.start()

    def _run_horizon_developer(self, force_algorithmic: bool = False):
        if self.tab.image_32bit is None:
            return
        if getattr(self.tab, "_horizon_worker", None) is not None and self.tab._horizon_worker.isRunning():
            return

        self.tab.setCursor(Qt.WaitCursor)
        self.tab.log_message("[IA HORIZONTE] Ejecutando detección de cielo/suelo...")
        if hasattr(self.tab, "set_canvas_progress"):
            self.tab.set_canvas_progress(20, "Detectando horizonte con IA...")

        img_ref = self.tab.image_32bit

        def _task():
            from core.ai_horizon import auto_detect_sky_mask
            return auto_detect_sky_mask(img_ref, force_algorithmic=force_algorithmic)

        worker = CallableTaskWorker(_task, parent=self.tab)
        self.tab._horizon_worker = worker

        def _on_ok(res):
            self.tab._horizon_worker = None
            self.tab.unsetCursor()
            mask, method = res
            self._apply_loaded_mask(mask, source_desc=f"Auto-Detección {method}")
            if hasattr(self.tab, "set_canvas_progress"):
                self.tab.set_canvas_progress(100, "Horizonte detectado")

        def _on_err(err_msg: str):
            self.tab._horizon_worker = None
            self.tab.unsetCursor()
            if hasattr(self.tab, "hide_canvas_progress"):
                self.tab.hide_canvas_progress()
            self.tab.log_message(f"[ERROR IA HORIZONTE] Falló la detección: {err_msg}")
            QMessageBox.critical(self.tab, "Error Detección IA", f"No se pudo completar la segmentación automática:\n{err_msg}")

        worker.finished_success.connect(_on_ok)
        worker.error_occurred.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _load_mask_from_file(self) -> None:
        """Abre un selector de archivo para cargar una máscara desde disco."""
        cfg = load_config()
        default_dir = cfg.get("masks_dir", os.getcwd())
        filtros = "Imágenes de Máscara (*.png *.tif *.tiff *.fits *.fit);;Todos los archivos (*.*)"
        filepath, _ = QFileDialog.getOpenFileName(self.tab, "Cargar Máscara de Suelo / Cielo", default_dir, filtros)
        if not filepath:
            return

        try:
            from core.io_utils import imread_unicode
            raw = imread_unicode(filepath, cv2.IMREAD_UNCHANGED)
            if raw is None:
                raw = load_image_as_float32(filepath)
                if raw is not None and raw.ndim == 3:
                    raw = raw[..., 0]

            if raw is None:
                QMessageBox.warning(self.tab, "Error", f"No se pudo decodificar el archivo de máscara:\n{filepath}")
                return

            if raw.ndim == 3:
                raw = raw[..., 0]

            max_v = 65535.0 if raw.dtype == np.uint16 else (1.0 if raw.dtype in (np.float32, np.float64) and np.max(raw) <= 1.0 else 255.0)
            mask_float = np.clip(raw.astype(np.float32) / max_v, 0.0, 1.0)
            self._apply_loaded_mask(mask_float, source_desc=os.path.basename(filepath))
        except Exception as e:
            QMessageBox.critical(self.tab, "Error al cargar máscara", f"Fallo al procesar la máscara:\n{e}")

    def _apply_loaded_mask(self, mask: np.ndarray, source_desc: str = "") -> None:
        """Adapta y aplica una máscara cargada a la imagen actual en el Revelador."""
        if self.tab.image_32bit is None or mask is None:
            return

        h, w = self.tab.image_32bit.shape[:2]
        if mask.shape[:2] != (h, w):
            self.tab.log_message(f"[MÁSCARA] Redimensionando máscara ({mask.shape[1]}x{mask.shape[0]}) a resolución de lienzo ({w}x{h})...")
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

        old_m = self.tab.current_mask.copy() if self.tab.current_mask is not None else None
        self.tab.current_mask = np.ascontiguousarray(np.clip(mask, 0.0, 1.0), dtype=np.float32)
        self.tab._mask_source_name = source_desc
        self.tab._generate_preview_proxy()
        self.tab.update_stretch_preview()
        self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
        self.tab.canvas.set_scribbles_visible(False)
        self.tab.canvas.set_mask_visible(True)
        self._set_mask_overlay_ui_state(True)
        self._update_mask_status_ui()
        self._record_mask_action(old_m, self.tab.current_mask, f"Cargar Máscara ({source_desc})")
        self.tab.log_message(f"✓ [MÁSCARA] Máscara cargada y aplicada con éxito desde: {source_desc}.")

    def _update_mask_status_ui(self) -> None:
        """Actualiza el indicador visual de presencia de máscara en la Sección 8 y botones."""
        if hasattr(self.tab, 'sec_gnd_tone'):
            if self.tab.current_mask is not None:
                source_label = f"● Suelo ({self.tab._mask_source_name})" if self.tab._mask_source_name else "● Suelo Activo"
                self.tab.sec_gnd_tone.set_status_badge(source_label, DOMAIN_GROUND)
            else:
                self.tab.sec_gnd_tone.set_status_badge("")

        if hasattr(self.tab, 'mask_layers_widget') and self.tab.image_starless is not None and not getattr(self.tab, '_is_loading_project', False):
            self.tab.mask_layers_widget.ensure_starnet_layers(has_ground=(self.tab.current_mask is not None))

        is_mask_present = (self.tab.current_mask is not None)
        is_visible = (getattr(self.tab.canvas, 'show_mask_overlay', False) and is_mask_present)
        self._set_mask_overlay_ui_state(is_visible)

        if hasattr(self.tab, 'panel_ground_sky') and hasattr(self.tab.panel_ground_sky, 'update_mask_ui_state'):
            self.tab.panel_ground_sky.update_mask_ui_state(is_mask_present, self.tab._mask_source_name, is_visible)

        if not hasattr(self.tab, 'lbl_gnd_mask_status'):
            return
        if is_mask_present:
            desc = f"Máscara de suelo activa ({self.tab._mask_source_name})" if self.tab._mask_source_name else "Máscara de suelo activa"
            self.tab.lbl_gnd_mask_status.setText(translate_text(desc))
            self.tab.lbl_gnd_mask_status.setStyleSheet(f"color: {DOMAIN_GROUND}; font-size: 12px; font-weight: bold;")
            if hasattr(self.tab, 'btn_edit_ground_mask'):
                self.tab.btn_edit_ground_mask.setText(translate_text("Editar Máscara..."))
            if hasattr(self.tab, 'btn_delete_mask'):
                self.tab.btn_delete_mask.setEnabled(True)
        else:
            self.tab.lbl_gnd_mask_status.setText(translate_text("Sin máscara de suelo activa"))
            self.tab.lbl_gnd_mask_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
            if hasattr(self.tab, 'btn_edit_ground_mask'):
                self.tab.btn_edit_ground_mask.setText(translate_text("Crear Máscara Suelo..."))
            if hasattr(self.tab, 'btn_delete_mask'):
                self.tab.btn_delete_mask.setEnabled(False)

    def _record_mask_action(self, old_mask: Optional[np.ndarray], new_mask: Optional[np.ndarray], action_name: str = "Máscara") -> None:
        """Registra una acción de máscara en el historial de Deshacer / Rehacer."""
        if (
            self.tab._is_undoing_or_redoing
            or getattr(self.tab, '_is_applying_preset', False)
            or getattr(self.tab, '_is_previewing_preset', False)
        ):
            return
        undo_item = {
            "type": "mask",
            "name": action_name,
            "old_mask": old_mask.copy() if old_mask is not None else None,
            "new_mask": new_mask.copy() if new_mask is not None else None,
        }
        self.tab.undo_stack.append(undo_item)
        self.tab.redo_stack.clear()
        self.tab._trim_history_stacks()
        self.tab._update_undo_redo_buttons()
