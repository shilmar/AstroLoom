# gui/developer/canvas_tools.py
from __future__ import annotations
from typing import Optional

from PySide6.QtCore import Qt, QEvent
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QHBoxLayout,
    QPushButton,
    QSplitter,
    QDoubleSpinBox,
    QLineEdit,
    QSpinBox,
    QFrame,
    QPlainTextEdit,
    QTextEdit,
)

from gui.icons import get_icon
from gui.theme import (
    ACCENT_COBALT,
    BORDER_BASE,
    DOMAIN_AI,
    ON_PRIMARY,
    OVERLAY_WARN,
    STATUS_ERROR,
    STATUS_INFO,
    STATUS_SUCCESS,
    STATUS_WARNING,
    TEXT_SECONDARY,
)
from gui.widgets.viewer_toolbar import CanvasFooterBar




class CanvasToolbarController:
    """Sub-mixin toolbar para herramientas del lienzo del revelador."""

    def __init__(self, tab):
        self.tab = tab

    def _create_canvas_toolbar(self) -> QWidget:
        """Crea la barra de herramientas superior del visor interactivo."""
        toolbar = QWidget()
        toolbar.setObjectName("canvas_toolbar")
        toolbar.setFixedHeight(38)

        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(8, 3, 8, 3)
        tb_layout.setSpacing(6)

        # 0. Botón Ocultar/Mostrar Panel Izquierdo ( F7 / [)
        self.tab.btn_toggle_left_panel = QPushButton()
        self.tab.btn_toggle_left_panel.setIcon(get_icon("panel_left", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=14))
        self.tab.btn_toggle_left_panel.setCheckable(True)
        self.tab.btn_toggle_left_panel.setChecked(True)
        self.tab.btn_toggle_left_panel.setCursor(Qt.PointingHandCursor)
        self.tab.btn_toggle_left_panel.setToolTip("Ocultar / Mostrar panel lateral izquierdo de ajustes (Atajo: F7 o [)")
        self.tab.btn_toggle_left_panel.setFixedSize(30, 26)
        self.tab.btn_toggle_left_panel.toggled.connect(self.toggle_left_panel)
        tb_layout.addWidget(self.tab.btn_toggle_left_panel)

        sep_left = QFrame()
        sep_left.setFrameShape(QFrame.VLine)
        sep_left.setFrameShadow(QFrame.Sunken)
        sep_left.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep_left)

        # 0a. Botón Deshacer (Undo)
        self.tab.btn_undo = QPushButton()
        self.tab.btn_undo.setIcon(get_icon("undo", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_undo.setCursor(Qt.PointingHandCursor)
        self.tab.btn_undo.setEnabled(False)
        self.tab.btn_undo.setToolTip("Deshace el último ajuste de revelado (Atajo: Ctrl+Z)")
        self.tab.btn_undo.clicked.connect(self.tab.undo)
        tb_layout.addWidget(self.tab.btn_undo)

        # 0b. Botón Rehacer (Redo)
        self.tab.btn_redo = QPushButton()
        self.tab.btn_redo.setIcon(get_icon("redo", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_redo.setCursor(Qt.PointingHandCursor)
        self.tab.btn_redo.setEnabled(False)
        self.tab.btn_redo.setToolTip("Rehace el ajuste deshecho (Atajo: Ctrl+Y o Ctrl+Shift+Z)")
        self.tab.btn_redo.clicked.connect(self.tab.redo)
        tb_layout.addWidget(self.tab.btn_redo)

        # Separador vertical de historial
        sep_undo = QFrame()
        sep_undo.setFrameShape(QFrame.VLine)
        sep_undo.setFrameShadow(QFrame.Sunken)
        sep_undo.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep_undo)

        # 1. Botón Comparador Antes / Después
        self.tab.btn_split_view = QPushButton("Comparar")
        self.tab.btn_split_view.setIcon(get_icon("split", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_split_view.setCheckable(True)
        self.tab.btn_split_view.setCursor(Qt.PointingHandCursor)
        self.tab.btn_split_view.setToolTip(
            "Activa la cortina divisoria interactiva para comparar el estado original ('Antes')\n"
            "con el revelado actual ('Después'). Puedes arrastrar la línea con el ratón o hacer doble clic para centrar.\n"
            "Atajo de teclado: Y o \\"
        )
        self.tab.btn_split_view.toggled.connect(self.on_split_view_toggled)
        tb_layout.addWidget(self.tab.btn_split_view)

        # 1b. Botón Orientación Cortina (Vertical / Horizontal)
        self.tab.btn_split_orientation = QPushButton("Vertical")
        self.tab.btn_split_orientation.setIcon(get_icon("sliders", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_split_orientation.setCursor(Qt.PointingHandCursor)
        self.tab.btn_split_orientation.setEnabled(False)
        self.tab.btn_split_orientation.setToolTip(
            "Alterna la orientación de la cortina divisoria:\n"
            "• Vertical: Izquierda ('Antes') / Derecha ('Después')\n"
            "• Horizontal: Arriba ('Antes') / Abajo ('Después')\n"
            "Atajo de teclado: Shift+Y"
        )
        self.tab.btn_split_orientation.clicked.connect(self.on_toggle_split_orientation)
        tb_layout.addWidget(self.tab.btn_split_orientation)

        # 2. Botón Fijar como Antes (Snapshot)
        self.tab.btn_set_before = QPushButton("Fijar ref.")
        self.tab.btn_set_before.setIcon(get_icon("camera", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_set_before.setCursor(Qt.PointingHandCursor)
        self.tab.btn_set_before.setToolTip(
            "Congela el procesado actual como la nueva referencia de 'Antes'\n"
            "para evaluar cambios incrementales sucesivos."
        )
        self.tab.btn_set_before.clicked.connect(self.on_set_before_clicked)
        tb_layout.addWidget(self.tab.btn_set_before)

        # Separador vertical
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setFrameShadow(QFrame.Sunken)
        sep1.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep1)

        # 3. Botón Indicador de Recorte (Clipping)
        self.tab.btn_toggle_clipping = QPushButton("Aviso recorte")
        self.tab.btn_toggle_clipping.setIcon(get_icon("alert", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_ERROR, size=13))
        self.tab.btn_toggle_clipping.setCheckable(True)
        self.tab.btn_toggle_clipping.setCursor(Qt.PointingHandCursor)
        self.tab.btn_toggle_clipping.setToolTip(
            "Muestra en el lienzo los píxeles con recorte: Azul para negros empastados (RGB=0)\n"
            "y Rojo para luces quemadas (RGB=255).\n"
            "Atajo de teclado: J"
        )
        self.tab.btn_toggle_clipping.toggled.connect(self.on_toolbar_clipping_toggled)
        tb_layout.addWidget(self.tab.btn_toggle_clipping)

        # 3b. Botón Auto-STF no destructivo (solo pantalla)
        self.tab.btn_auto_stf = QPushButton("Auto-STF")
        self.tab.btn_auto_stf.setIcon(get_icon("sparkles", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_WARNING, size=13))
        self.tab.btn_auto_stf.setCheckable(True)
        self.tab.btn_auto_stf.setCursor(Qt.PointingHandCursor)
        self.tab.btn_auto_stf.setToolTip(
            "Previsualiza la imagen lineal con un estirado automático (MTF) solo en pantalla,\n"
            "sin modificar los deslizadores, el historial ni la exportación."
        )
        self.tab.btn_auto_stf.toggled.connect(self.on_auto_stf_toggled)
        tb_layout.addWidget(self.tab.btn_auto_stf)

        # 3c. Botón Inspector flotante de metadatos FITS / EXIF / .devloom
        self.tab.btn_meta_inspector = QPushButton("Info")
        self.tab.btn_meta_inspector.setIcon(get_icon("info", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_meta_inspector.setCursor(Qt.PointingHandCursor)
        self.tab.btn_meta_inspector.setToolTip(
            "Abre el inspector flotante de cabeceras FITS / EXIF / .devloom.\n"
            "Atajo de teclado: Alt+I"
        )
        self.tab.btn_meta_inspector.clicked.connect(self.tab.open_metadata_inspector)
        tb_layout.addWidget(self.tab.btn_meta_inspector)

        # Separador vertical
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setFrameShadow(QFrame.Sunken)
        sep2.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep2)

        # 4. Botón Zoom 1:1
        self.tab.btn_toggle_zoom = QPushButton("1:1")
        self.tab.btn_toggle_zoom.setIcon(get_icon("zoom_in", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_toggle_zoom.setCheckable(True)
        self.tab.btn_toggle_zoom.setCursor(Qt.PointingHandCursor)
        self.tab.btn_toggle_zoom.setToolTip(
            "Alterna entre vista adaptada completa y ampliación 1:1 al píxel nativo del sensor.\n"
            "También puedes hacer clic derecho directamente sobre el lienzo.\n"
            "Atajos de teclado: Ctrl+1 (1:1) / Ctrl+0 (Ajustar)"
        )
        self.tab.btn_toggle_zoom.toggled.connect(self.on_toolbar_zoom_toggled)
        tb_layout.addWidget(self.tab.btn_toggle_zoom)

        # 4b. Botón Focus Peaking (resalte de foco recomendado en 1:1)
        self.tab.btn_focus_peaking = QPushButton("Foco")
        self.tab.btn_focus_peaking.setIcon(get_icon("target", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_SUCCESS, size=13))
        self.tab.btn_focus_peaking.setCheckable(True)
        self.tab.btn_focus_peaking.setCursor(Qt.PointingHandCursor)
        self.tab.btn_focus_peaking.setToolTip(
            "Focus Peaking (recomendado en zoom 1:1): resalta en verde los bordes de máxima nitidez\n"
            "para comprobar el foco real en primer plano terrestre y estrellas.\n"
            "Atajo de teclado: Shift+F"
        )
        self.tab.btn_focus_peaking.toggled.connect(self.on_toolbar_focus_peaking_toggled)
        tb_layout.addWidget(self.tab.btn_focus_peaking)

        # Separador vertical
        sep3 = QFrame()
        sep3.setFrameShape(QFrame.VLine)
        sep3.setFrameShadow(QFrame.Sunken)
        sep3.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep3)

        # 5. Lupa de Inspección Flotante
        self.tab.btn_magnifier = QPushButton()
        self.tab.btn_magnifier.setIcon(get_icon("search", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_magnifier.setCheckable(True)
        self.tab.btn_magnifier.setCursor(Qt.PointingHandCursor)
        self.tab.btn_magnifier.setToolTip(
            "Activa la lupa de inspección flotante sobre el cursor para examinar enfoque, estrellas y ruido a nivel de píxel.\n"
            "Puedes regular el aumento usando la rueda del ratón.\n"
            "Atajo de teclado: Z"
        )
        self.tab.btn_magnifier.toggled.connect(self.tab.canvas.set_magnifier_active)
        tb_layout.addWidget(self.tab.btn_magnifier)

        # Separador vertical
        sep4 = QFrame()
        sep4.setFrameShape(QFrame.VLine)
        sep4.setFrameShadow(QFrame.Sunken)
        sep4.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep4)

        # 7. Botón Recorte Interactivo (Crop)
        self.tab.btn_crop = QPushButton()
        self.tab.btn_crop.setIcon(get_icon("crop", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_crop.setCheckable(True)
        self.tab.btn_crop.setCursor(Qt.PointingHandCursor)
        self.tab.btn_crop.setToolTip(
            "Activa la herramienta interactiva de recorte, composición y nivelación de horizonte.\n"
            "Permite ajustar proporciones (1:1, 16:9, 3:2, etc.), rotar y recomponer con guías.\n"
            "Atajo de teclado: C"
        )
        self.tab.btn_crop.toggled.connect(self.tab._on_toggle_crop)
        tb_layout.addWidget(self.tab.btn_crop)

        # Separador vertical
        sep5 = QFrame()
        sep5.setFrameShape(QFrame.VLine)
        sep5.setFrameShadow(QFrame.Sunken)
        sep5.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep5)

        # 8. Botón Máscara Suelo Interactivo
        self.tab.btn_mask_tool = QPushButton("Máscara")
        self.tab.btn_mask_tool.setIcon(get_icon("brush", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=13))
        self.tab.btn_mask_tool.setCheckable(True)
        self.tab.btn_mask_tool.setCursor(Qt.PointingHandCursor)
        self.tab.btn_mask_tool.setToolTip(
            "Activa la herramienta interactiva de trazado y segmentación inteligente de cielo y suelo.\n"
            "Dibuja trazos verdes sobre el cielo y rojos sobre el suelo para generar la máscara guiada.\n"
            "Atajo de teclado: M"
        )
        self.tab.btn_mask_tool.toggled.connect(self.tab._on_toggle_mask_tool)
        tb_layout.addWidget(self.tab.btn_mask_tool)

        # Espaciador elástico
        tb_layout.addStretch()

        # Separador vertical
        sep_right = QFrame()
        sep_right.setFrameShape(QFrame.VLine)
        sep_right.setFrameShadow(QFrame.Sunken)
        sep_right.setStyleSheet(f"color: {BORDER_BASE}; margin: 4px 2px;")
        tb_layout.addWidget(sep_right)

        # Botón Ocultar/Mostrar Panel Derecho ( F8 / ])
        self.tab.btn_toggle_right_panel = QPushButton()
        self.tab.btn_toggle_right_panel.setIcon(get_icon("panel_right", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=ACCENT_COBALT, size=14))
        self.tab.btn_toggle_right_panel.setCheckable(True)
        self.tab.btn_toggle_right_panel.setChecked(True)
        self.tab.btn_toggle_right_panel.setCursor(Qt.PointingHandCursor)
        self.tab.btn_toggle_right_panel.setToolTip("Ocultar / Mostrar panel lateral derecho de capas e histograma (Atajo: F8 o ])")
        self.tab.btn_toggle_right_panel.setFixedSize(30, 26)
        self.tab.btn_toggle_right_panel.toggled.connect(self.toggle_right_panel)
        tb_layout.addWidget(self.tab.btn_toggle_right_panel)

        return toolbar

    def _create_canvas_footer_bar(self) -> CanvasFooterBar:
        """Crea la barra inferior de estado, modo de herramienta activa, progreso y metadatos del lienzo."""
        footer = CanvasFooterBar(self.tab)
        self.tab.lbl_tool_badge = footer.lbl_tool_badge
        self.tab.lbl_canvas_zoom = footer.lbl_canvas_zoom
        self.tab.lbl_canvas_info = footer.lbl_canvas_info
        self.tab.canvas_progress = footer.progress_bar
        return footer

    def set_canvas_progress(self, percent: int, text: str = "") -> None:
        """Actualiza la barra de progreso compacta en el pie del lienzo."""
        if hasattr(self.tab, 'canvas_footer') and self.tab.canvas_footer is not None:
            self.tab.canvas_footer.set_progress(percent, text)

    def show_canvas_notice(self, text: str) -> None:
        """Muestra un aviso o precondición no bloqueante en la barra de progreso del lienzo."""
        if hasattr(self.tab, 'canvas_footer') and self.tab.canvas_footer is not None:
            self.tab.canvas_footer.show_notice(text)

    def hide_canvas_progress(self) -> None:
        """Oculta la barra de progreso compacta del lienzo."""
        if hasattr(self.tab, 'canvas_footer') and self.tab.canvas_footer is not None:
            self.tab.canvas_footer.hide_progress()

    def on_toggle_split_orientation(self) -> None:
        """Alterna entre cortina vertical y horizontal."""
        new_ori = self.tab.canvas.toggle_split_orientation()
        self._update_split_orientation_ui()
        ori_nombre = "VERTICAL (Izquierda / Derecha)" if new_ori == "vertical" else "HORIZONTAL (Arriba / Abajo)"
        self.tab.log_message(f"[CANVAS] Orientación del comparador cambiada a: {ori_nombre}")
        self._update_canvas_info_label()

    def _update_split_orientation_ui(self) -> None:
        """Actualiza el texto y estado del botón de orientación de la cortina."""
        if not hasattr(self.tab, 'btn_split_orientation'):
            return
        is_vert = (self.tab.canvas.split_orientation == "vertical")
        self.tab.btn_split_orientation.setText("⇋ Vertical" if is_vert else "⥯ Horizontal")
        self.tab.btn_split_orientation.setEnabled(self.tab.canvas.split_view_enabled)

    def _on_live_histogram_clipping_changed(self, clip_s: bool, clip_h: bool) -> None:
        """Sincroniza el lienzo y la curva tonal cuando se conmutan los triángulos de recorte del histograma."""
        if hasattr(self.tab, 'curve_widget'):
            self.tab.curve_widget.set_clipping_state(clip_s, clip_h)
        self.on_clipping_changed_sync(clip_s, clip_h)

    def on_clipping_changed_sync(self, clip_s: bool, clip_h: bool) -> None:
        """Sincroniza el lienzo y el botón de la barra superior cuando cambia el recorte."""
        self.tab.canvas.set_clipping_state(clip_s, clip_h)
        if hasattr(self.tab, 'live_histogram'):
            self.tab.live_histogram.set_clipping_states(clip_s, clip_h)
        if hasattr(self.tab, 'btn_toggle_clipping'):
            self.tab.btn_toggle_clipping.blockSignals(True)
            self.tab.btn_toggle_clipping.setChecked(clip_s or clip_h)
            self.tab.btn_toggle_clipping.blockSignals(False)

    def on_toolbar_clipping_toggled(self, checked: bool) -> None:
        """Manejador al conmutar el botón de recorte en la barra superior."""
        if hasattr(self.tab, 'curve_widget'):
            self.tab.curve_widget.set_clipping_state(checked, checked)
        if hasattr(self.tab, 'live_histogram'):
            self.tab.live_histogram.set_clipping_states(checked, checked)
        self.tab.canvas.set_clipping_state(checked, checked)
        estado = "ACTIVADOS (Azul=Negros, Rojo=Blancos)" if checked else "DESACTIVADOS"
        self.tab.log_message(f"[CANVAS] Indicadores de recorte: {estado}")

    def on_toolbar_focus_peaking_toggled(self, checked: bool) -> None:
        """Manejador al conmutar Focus Peaking en la barra superior."""
        self.tab.canvas.set_focus_peaking(checked)
        estado = "ACTIVADO (Verde=Bordes en foco)" if checked else "DESACTIVADO"
        self.tab.log_message(f"[CANVAS] Focus Peaking: {estado}")
        self._update_canvas_info_label()

    def _reset_auto_stf_ui(self) -> None:
        """Desactiva silenciosamente el modo Auto-STF de pantalla y libera su caché uint16."""
        self.tab._auto_stf_enabled = False
        self.tab._auto_stf_src_key = None
        self.tab._auto_stf_params = None
        self.tab._auto_stf_u16_cache = None
        self.tab._auto_stf_id_lut = None
        if hasattr(self.tab, 'btn_auto_stf'):
            self.tab.btn_auto_stf.blockSignals(True)
            self.tab.btn_auto_stf.setChecked(False)
            self.tab.btn_auto_stf.blockSignals(False)

    def _apply_auto_stf_display(self) -> bool:
        """Muestra la imagen lineal con Auto-MTF solo en pantalla sin tocar sliders ni exportación."""
        import numpy as np
        from core.display_transfer import compute_combined_stf_lut
        from core.stretch import calculate_mtf_params

        raw_full = getattr(self.tab, 'image_32bit', None)
        if raw_full is None or raw_full.size == 0:
            return False

        src_key = (id(raw_full), raw_full.shape)
        if getattr(self.tab, '_auto_stf_src_key', None) != src_key or getattr(self.tab, '_auto_stf_params', None) is None:
            stats_src = getattr(self.tab, 'preview_proxy', None)
            if stats_src is None or stats_src.size == 0:
                stats_src = raw_full
            bp, mtf = calculate_mtf_params(stats_src, target_background=0.20)
            self.tab._auto_stf_src_key = src_key
            self.tab._auto_stf_params = (float(bp), float(np.clip(mtf, 0.005, 0.9999)))
            self.tab._auto_stf_u16_cache = None

        bp, mtf = self.tab._auto_stf_params
        h_f, w_f = raw_full.shape[:2]
        if getattr(self.tab, 'is_zoomed_100', False):
            rx, ry = getattr(self.tab, 'zoom_rel_coords', (0.5, 0.5))
            cx, cy = rx * w_f, ry * h_f
            vw = max(100, int(self.tab.canvas.width()))
            vh = max(100, int(self.tab.canvas.height()))
            x1 = max(0, min(w_f - 1, int(round(cx - vw * 0.5))))
            y1 = max(0, min(h_f - 1, int(round(cy - vh * 0.5))))
            x2 = max(x1 + 1, min(w_f, x1 + vw))
            y2 = max(y1 + 1, min(h_f, y1 + vh))
            rect = (x1, y1, x2, y2)
            cache_tag = ("zoom", src_key, rect)
            self.tab._zoom_crop_rect = rect
            self.tab.canvas.set_external_crop(rect, (h_f, w_f), sensor_center=(cx, cy))
            src_arr = raw_full[y1:y2, x1:x2]
        else:
            proxy = getattr(self.tab, 'preview_proxy', None)
            src_arr = proxy if (proxy is not None and proxy.size > 0) else raw_full
            cache_tag = ("fit", src_key, src_arr.shape)
            self.tab.canvas.set_external_crop(None, (h_f, w_f))

        cached = getattr(self.tab, '_auto_stf_u16_cache', None)
        if cached is not None and cached[0] == cache_tag:
            src_u16 = cached[1]
        else:
            src_u16 = np.ascontiguousarray(np.clip(src_arr, 0.0, 1.0) * 65535.0, dtype=np.uint16)
            self.tab._auto_stf_u16_cache = (cache_tag, src_u16)

        lut = compute_combined_stf_lut(stretch_mode="mtf", bp=bp, mtf=mtf)
        split_on = bool(getattr(self.tab.canvas, 'split_view_enabled', False))
        lut_before = None
        if split_on:
            lut_before = getattr(self.tab, '_auto_stf_id_lut', None)
            if lut_before is None:
                lut_before = (np.arange(65536, dtype=np.uint32) >> 8).astype(np.uint8)
                self.tab._auto_stf_id_lut = lut_before

        self.tab.canvas.update_display_u16_lut(
            src_u16,
            lut,
            before_u16=(src_u16 if split_on else None),
            lut_before=lut_before,
        )
        self._update_canvas_info_label()
        return True

    def on_auto_stf_toggled(self, checked: bool) -> None:
        """Conmuta el estirado automático de pantalla (STF) sin alterar sliders ni exportación."""
        if checked and getattr(self.tab, 'image_32bit', None) is None:
            self._reset_auto_stf_ui()
            self.show_canvas_notice("No hay ninguna imagen cargada para aplicar Auto-STF.")
            return
        self.tab._auto_stf_enabled = bool(checked)
        if checked:
            if getattr(self.tab, 'async_pipeline', None) is not None:
                self.tab.async_pipeline.cancel_pending()
            if self._apply_auto_stf_display():
                bp, mtf = self.tab._auto_stf_params
                self.tab.log_message(f"[CANVAS] Auto-STF solo pantalla activado (BP={bp:.4f}, MTF={mtf:.4f}).")
        else:
            self.tab._auto_stf_u16_cache = None
            self.tab.log_message("[CANVAS] Auto-STF desactivado; restaurando vista de revelado.")
            if getattr(self.tab, 'image_32bit', None) is not None:
                if getattr(self.tab, 'canvas', None) is not None and getattr(self.tab.canvas, 'split_view_enabled', False):
                    self._generate_before_reference()
                self.tab.update_stretch_preview(immediate=True)
            else:
                self._update_canvas_info_label()

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral izquierdo de ajustes."""
        if not hasattr(self.tab, 'left_container'):
            return
        if visible is None:
            visible = not self.tab.left_container.isVisible()

        # Guardar tamaño previo antes de colapsar
        if not visible and self.tab.left_container.isVisible() and hasattr(self.tab, 'main_splitter'):
            sizes = self.tab.main_splitter.sizes()
            if len(sizes) == 3 and sizes[0] > 50:
                self.tab._last_left_panel_width = sizes[0]

        self.tab.left_container.setVisible(visible)
        if hasattr(self.tab, 'btn_toggle_left_panel'):
            self.tab.btn_toggle_left_panel.blockSignals(True)
            self.tab.btn_toggle_left_panel.setChecked(visible)
            self.tab.btn_toggle_left_panel.blockSignals(False)

        # Restaurar tamaño previo al desplegar
        if visible and hasattr(self.tab, 'main_splitter'):
            sizes = self.tab.main_splitter.sizes()
            if len(sizes) == 3 and sizes[0] < 50:
                sizes[0] = getattr(self.tab, '_last_left_panel_width', 380)
                self.tab.main_splitter.setSizes(sizes)

    def toggle_right_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral derecho de capas e histograma."""
        if not hasattr(self.tab, 'right_container'):
            return
        if visible is None:
            visible = not self.tab.right_container.isVisible()

        # Guardar tamaño previo antes de colapsar
        if not visible and self.tab.right_container.isVisible() and hasattr(self.tab, 'main_splitter'):
            sizes = self.tab.main_splitter.sizes()
            if len(sizes) == 3 and sizes[2] > 50:
                self.tab._last_right_panel_width = sizes[2]

        self.tab.right_container.setVisible(visible)
        if hasattr(self.tab, 'btn_toggle_right_panel'):
            self.tab.btn_toggle_right_panel.blockSignals(True)
            self.tab.btn_toggle_right_panel.setChecked(visible)
            self.tab.btn_toggle_right_panel.blockSignals(False)

        # Restaurar tamaño previo al desplegar
        if visible and hasattr(self.tab, 'main_splitter'):
            sizes = self.tab.main_splitter.sizes()
            if len(sizes) == 3 and sizes[2] < 50:
                sizes[2] = getattr(self.tab, '_last_right_panel_width', 360)
                self.tab.main_splitter.setSizes(sizes)

    def toggle_both_panels(self) -> None:
        """Alterna simultáneamente ambos paneles laterales (Modo Inmersivo / Cine)."""
        left_vis = self.tab.left_container.isVisible() if hasattr(self.tab, 'left_container') else False
        right_vis = self.tab.right_container.isVisible() if hasattr(self.tab, 'right_container') else False
        target_vis = not (left_vis or right_vis)
        self.toggle_left_panel(target_vis)
        self.toggle_right_panel(target_vis)

    def _on_toggle_left_wide(self) -> None:
        """Alterna el ancho del panel izquierdo entre normal (~380px) y expandido (~720px o 42% del visor)."""
        if not hasattr(self.tab, 'main_splitter') or not hasattr(self.tab, 'left_container'):
            return
        if not self.tab.left_container.isVisible():
            self.toggle_left_panel(True)
        sizes = self.tab.main_splitter.sizes()
        if len(sizes) >= 3:
            total_w = sum(sizes)
            curr_left = sizes[0]
            target_wide = min(850, max(600, int(total_w * 0.42)))
            if curr_left < 520:
                diff = target_wide - curr_left
                new_center = max(260, sizes[1] - diff)
                self.tab.main_splitter.setSizes([target_wide, new_center, sizes[2]])
            else:
                target_norm = 380
                diff = curr_left - target_norm
                new_center = sizes[1] + diff
                self.tab.main_splitter.setSizes([target_norm, new_center, sizes[2]])

    def _on_toggle_right_wide(self) -> None:
        """Alterna el ancho del panel derecho entre normal (~360px) y expandido (~720px o 42% del visor)."""
        if not hasattr(self.tab, 'main_splitter') or not hasattr(self.tab, 'right_container'):
            return
        if not self.tab.right_container.isVisible():
            self.toggle_right_panel(True)
        sizes = self.tab.main_splitter.sizes()
        if len(sizes) >= 3:
            total_w = sum(sizes)
            curr_right = sizes[2]
            target_wide = min(850, max(600, int(total_w * 0.42)))
            if curr_right < 520:
                diff = target_wide - curr_right
                new_center = max(260, sizes[1] - diff)
                self.tab.main_splitter.setSizes([sizes[0], new_center, target_wide])
            else:
                target_norm = 360
                diff = curr_right - target_norm
                new_center = sizes[1] + diff
                self.tab.main_splitter.setSizes([sizes[0], new_center, target_norm])

    def handle_event_filter(self, watched, event) -> bool:
        """Captura eventos del sistema, como doble clic en asas del QSplitter para auto-expandir paneles."""
        if event.type() == QEvent.MouseButtonDblClick:
            if hasattr(self.tab, 'main_splitter'):
                if watched == self.tab.main_splitter.handle(1):
                    self._on_toggle_left_wide()
                    return True
                elif watched == self.tab.main_splitter.handle(2):
                    self._on_toggle_right_wide()
                    return True
        return False

    def on_split_view_toggled(self, checked: bool) -> None:
        """Manejador al conmutar el modo comparador Antes / Después."""
        if checked and getattr(self.tab, '_auto_stf_enabled', False):
            self.tab.canvas.set_split_view_enabled(True)
            self._update_split_orientation_ui()
            self._apply_auto_stf_display()
            self.tab.log_message("[CANVAS] Modo Comparador Antes / Después: ACTIVADO (Lineal vs Auto-STF)")
            return
        if checked:
            size_mismatch = (
                self.tab.canvas.before_pixmap is None
                or self.tab.canvas.before_pixmap.isNull()
                or (
                    self.tab.canvas.base_pixmap is not None
                    and not self.tab.canvas.base_pixmap.isNull()
                    and self.tab.canvas.before_pixmap.size() != self.tab.canvas.base_pixmap.size()
                )
            )
            if self.tab.is_zoomed_100 or size_mismatch:
                self._generate_before_reference()
        self.tab.canvas.set_split_view_enabled(checked)
        self._update_split_orientation_ui()
        if checked and self.tab.is_zoomed_100 and (self.tab.canvas.before_pixmap is None or self.tab.canvas.before_pixmap.isNull()):
            self.tab.update_stretch_preview()
        estado = "ACTIVADO (Arrastra la línea divisoria para comparar)" if checked else "DESACTIVADO"
        self.tab.log_message(f"[CANVAS] Modo Comparador Antes / Después: {estado}")
        self._update_canvas_info_label()

    def on_set_before_clicked(self) -> None:
        """Congela el revelado actual como nueva imagen de referencia 'Antes'."""
        if hasattr(self.tab.canvas, "_ensure_base_pixmap"):
            self.tab.canvas._ensure_base_pixmap()
        if self.tab.canvas.base_pixmap and not self.tab.canvas.base_pixmap.isNull():
            self.tab.snapshot_before_pixmap = self.tab.canvas.base_pixmap.copy()
            self.tab.canvas.set_before_pixmap(self.tab.snapshot_before_pixmap)
            self.tab.initial_bp = self.tab.spin_bp.value()
            self.tab.initial_mtf = self.tab.spin_mtf.value()
            self.tab.initial_stretch_mode = getattr(self.tab, "stretch_mode", "mtf")
            self.tab.initial_ghs_sp = self.tab.spin_ghs_sp.value() if hasattr(self.tab, 'spin_ghs_sp') else 0.02
            self.tab.initial_ghs_d = self.tab.spin_ghs_d.value() if hasattr(self.tab, 'spin_ghs_d') else 5.0
            self.tab.initial_ghs_b = self.tab.spin_ghs_b.value() if hasattr(self.tab, 'spin_ghs_b') else 2.0
            self.tab.initial_ghs_hp = self.tab.spin_ghs_hp.value() if hasattr(self.tab, 'spin_ghs_hp') else 0.0
            self.tab.initial_ghs_lp = self.tab.spin_ghs_lp.value() if hasattr(self.tab, 'spin_ghs_lp') else 0.0
            self.tab.initial_ghs_bp = self.tab.spin_ghs_bp.value() if hasattr(self.tab, 'spin_ghs_bp') else 0.0
            self.tab.initial_ghs_color_mode = getattr(self.tab, "ghs_color_mode", "luma")
            self.tab.has_custom_snapshot = True
            self.tab.log_message("[CANVAS] Estado actual fijado como nueva referencia de 'Antes'.")
            if not self.tab.btn_split_view.isChecked():
                self.tab.btn_split_view.setChecked(True)
        else:
            self.tab.log_message("[AVISO] No hay ninguna imagen cargada en el lienzo para fijar.")

    def on_toolbar_zoom_toggled(self, checked: bool) -> None:
        """Manejador al conmutar el botón de zoom en la barra superior."""
        canvas_zoomed = getattr(self.tab.canvas, 'is_zoomed', False) if hasattr(self.tab, 'canvas') else checked
        if self.tab.is_zoomed_100 != checked or canvas_zoomed != checked:
            self.tab.on_canvas_zoom_toggled(checked, 0.5, 0.5)

    def _generate_before_reference(self) -> None:
        """Genera el QPixmap base de referencia 'Antes' a partir de la toma cruda original."""
        if self.tab.image_32bit is None:
            self.tab.canvas.set_before_pixmap(None)
            return

        if self.tab.has_custom_snapshot and self.tab.snapshot_before_pixmap is not None and not self.tab.is_zoomed_100:
            self.tab.canvas.set_before_pixmap(self.tab.snapshot_before_pixmap)
            return

        stretched_init = self.tab._compute_before_image()
        if stretched_init is not None:
            self.tab.canvas.set_before_image(stretched_init)

    def _update_canvas_info_label(self) -> None:
        """Actualiza la etiqueta informativa de resolución, herramienta activa y zoom en el pie del lienzo."""
        if hasattr(self.tab, 'lbl_tool_badge'):
            if getattr(self.tab.canvas, 'crop_mode', False):
                self.tab.lbl_tool_badge.setText("● Modo: Recortar y Nivelar (C)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_WARNING}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'enable_masking', False):
                self.tab.lbl_tool_badge.setText("● Modo: Máscara Suelo (M)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'layer_brush_active', False):
                self.tab.lbl_tool_badge.setText("● Modo: Pincel de Máscara")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {DOMAIN_AI}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'eyedropper_active', False):
                self.tab.lbl_tool_badge.setText("● Modo: Pipeta de Muestreo (W)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {OVERLAY_WARN}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'magnifier_active', False):
                self.tab.lbl_tool_badge.setText("● Modo: Lupa de Inspección (Z)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_INFO}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab, '_auto_stf_enabled', False):
                split_tag = " + Split" if getattr(self.tab.canvas, 'split_view_enabled', False) else ""
                self.tab.lbl_tool_badge.setText(f"● Modo: Auto-STF{split_tag} (solo pantalla)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_WARNING}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'split_view_enabled', False):
                ori_txt = "Vertical" if self.tab.canvas.split_orientation == "vertical" else "Horizontal"
                self.tab.lbl_tool_badge.setText(f"● Modo: Comparación Split ({ori_txt})")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_INFO}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'inpaint_brush_mode', False):
                self.tab.lbl_tool_badge.setText("● Modo: Pincel Borrar Trazas (Esc: salir)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_WARNING}; font-size: 12px; font-weight: 600;")
            elif getattr(self.tab.canvas, 'show_focus_peaking', False):
                self.tab.lbl_tool_badge.setText("● Modo: Focus Peaking (Shift+F)")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            else:
                self.tab.lbl_tool_badge.setText("● Modo: Vista General")
                self.tab.lbl_tool_badge.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 500;")

        if hasattr(self.tab, 'lbl_canvas_zoom'):
            zoom_txt = "Zoom 100% (1:1)" if self.tab.is_zoomed_100 else "Ajustar (Fit)"
            self.tab.lbl_canvas_zoom.setText(f"Zoom: {zoom_txt}")

        if not hasattr(self.tab, 'lbl_canvas_info'):
            return
        if self.tab.image_32bit is None:
            self.tab.lbl_canvas_info.setText("Sin imagen cargada")
            return
        h, w = self.tab.image_32bit.shape[:2]
        mp = (w * h) / 1e6
        cs_labels = {
            "srgb": "sRGB",
            "adobe": "Adobe RGB (1998)",
            "prophoto": "ProPhoto RGB"
        }
        cs_name = cs_labels.get(getattr(self.tab, 'current_color_space', 'srgb'), 'sRGB')
        self.tab.lbl_canvas_info.setText(f"{w} × {h} px ({mp:.1f} MP)  |  32-bit Float  |  {cs_name}")

    def handle_key_press_event(self, event) -> bool:
        """Captura directa de teclas rápidas 'M', 'J', 'Y', 'Shift+Y', 'C' y controles interactivos."""
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            return False

        if hasattr(self.tab, 'canvas') and getattr(self.tab.canvas, 'layer_move_active', False):
            if event.key() == Qt.Key_Escape:
                if hasattr(self.tab, 'mask_layers_widget') and hasattr(self.tab.mask_layers_widget, 'grp_transform'):
                    self.tab.mask_layers_widget.grp_transform.btn_toggle_move.setChecked(False)
                else:
                    self.tab.canvas.set_layer_move_enabled(False)
                event.accept()
                return True

        if hasattr(self.tab, 'canvas') and self.tab.canvas.enable_masking:
            if event.key() == Qt.Key_Escape:
                if hasattr(self.tab, 'btn_mask_tool'):
                    self.tab.btn_mask_tool.setChecked(False)
                event.accept()
                return True
            elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.tab._compute_mask_from_scribbles()
                event.accept()
                return True

        if self.tab.canvas.crop_mode:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.tab._apply_crop()
                event.accept()
                return True
            elif event.key() == Qt.Key_Escape:
                self.tab._cancel_crop()
                event.accept()
                return True
            elif event.key() == Qt.Key_X:
                self.tab._on_crop_flip_ratio()
                event.accept()
                return True

        if event.key() == Qt.Key_Escape:
            if hasattr(self.tab, 'canvas') and getattr(self.tab.canvas, 'inpaint_brush_mode', False):
                if hasattr(self.tab, 'panel_dust') and hasattr(self.tab.panel_dust, 'btn_inpaint_brush'):
                    self.tab.panel_dust.btn_inpaint_brush.setChecked(False)
                else:
                    self.tab.canvas.set_inpaint_brush_mode(False)
                event.accept()
                return True
            if hasattr(self.tab, 'canvas') and getattr(self.tab.canvas, 'dust_spot_mode', False):
                if hasattr(self.tab, 'panel_dust') and hasattr(self.tab.panel_dust, 'btn_manual_spot'):
                    self.tab.panel_dust.btn_manual_spot.setChecked(False)
                else:
                    self.tab.canvas.set_dust_spot_mode(False)
                event.accept()
                return True
            if getattr(self.tab, 'is_zoomed_100', False):
                self.tab.on_canvas_zoom_toggled(False, 0.5, 0.5)
                event.accept()
                return True

        if event.key() == Qt.Key_M:
            self.tab._on_toggle_mask_shortcut()
            event.accept()
            return True
        elif event.key() == Qt.Key_C:
            self.tab._on_toggle_crop_shortcut()
            event.accept()
            return True
        elif event.key() == Qt.Key_J:
            self.tab._on_toggle_clipping_shortcut()
            event.accept()
            return True
        elif event.key() == Qt.Key_Y:
            if event.modifiers() & Qt.ShiftModifier:
                self.tab._on_toggle_split_orientation_shortcut()
            else:
                self.tab._on_toggle_split_shortcut()
            event.accept()
            return True
        elif event.key() == Qt.Key_Tab:
            self.toggle_both_panels()
            event.accept()
            return True
        elif event.key() in (Qt.Key_F7, Qt.Key_BracketLeft):
            self.toggle_left_panel()
            event.accept()
            return True
        elif event.key() in (Qt.Key_F8, Qt.Key_BracketRight):
            self.toggle_right_panel()
            event.accept()
            return True
        elif event.key() == Qt.Key_F and (event.modifiers() & Qt.ShiftModifier):
            if hasattr(self.tab, 'btn_focus_peaking'):
                self.tab.btn_focus_peaking.setChecked(not self.tab.btn_focus_peaking.isChecked())
            event.accept()
            return True
        elif event.key() == Qt.Key_A:
            if hasattr(self.tab, 'panel_dust'):
                cur = self.tab.panel_dust.chk_visualize.isChecked()
                self.tab.panel_dust.chk_visualize.setChecked(not cur)
            event.accept()
            return True
        return False
