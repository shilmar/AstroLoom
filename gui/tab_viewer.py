# gui/tab_viewer.py
"""
gui/tab_viewer.py - Módulo Visor Rápido de Imágenes, .devloom, Metadatos (EXIF/FITS) y Comparador A/B.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, Qt, QThreadPool, QRunnable, QObject, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.display_transfer import compute_combined_stf_lut
from core.i18n import translate_text
from core.stretch import calculate_mtf_params
from core.viewer_io import VIEWER_IMAGE_EXTENSIONS, extract_file_metadata, load_viewer_image
from gui.canvas import MaskCanvas
from gui.theme import (
    BG_CANVAS,
    BG_CARD,
    BG_INPUT,
    BG_PANEL,
    BORDER_BASE,
    STYLE_SECONDARY_BTN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from gui.widgets.viewer_toolbar import (
    CanvasFooterBar,
    ViewerToolbar,
    bind_collapsible_left_panel,
    toggle_collapsible_left_panel,
)


_IDENTITY_LUT_U8 = (np.linspace(0.0, 1.0, 65536, dtype=np.float32) * 255.0).astype(np.uint8)


class _LoadSignals(QObject):
    progress = Signal(int, str)          # (percent, message)
    finished = Signal(str, dict, list)   # (slot "A"|"B", img_data, metadata_rows)
    failed = Signal(str, str)            # (slot, error_msg)


class _ViewerLoadTask(QRunnable):
    """Tarea en segundo plano para decodificar imagen/.devloom y extraer metadatos sin bloquear la UI."""

    def __init__(self, slot: str, filepath: str, max_dim: int = 2400, skip_meta: bool = False):
        super().__init__()
        self.slot = slot
        self.filepath = filepath
        self.max_dim = max_dim
        self.skip_meta = skip_meta
        self.signals = _LoadSignals()

    def run(self) -> None:
        try:
            data = load_viewer_image(
                self.filepath,
                max_dim=self.max_dim,
                progress_callback=lambda pct, msg: self.signals.progress.emit(pct, msg),
            )
            meta = [] if self.skip_meta else extract_file_metadata(self.filepath)
            self.signals.finished.emit(self.slot, data, meta)
        except Exception as exc:
            self.signals.failed.emit(self.slot, str(exc))


class ViewerTab(QWidget):
    """Pestaña de visor rápido multi-formato con estirado STF en GPU, tabla de metadatos y comparador A/B."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._thread_pool = QThreadPool.globalInstance()
        self._active_tasks: List[_ViewerLoadTask] = []

        self._path_a: Optional[str] = None
        self._path_b: Optional[str] = None
        self._data_a: Optional[Dict[str, Any]] = None
        self._data_b: Optional[Dict[str, Any]] = None
        self._meta_a: List[Tuple[str, str, str]] = []
        self._meta_b: List[Tuple[str, str, str]] = []

        self._auto_stf_params_a: Tuple[float, float] = (0.0, 0.5)
        self._auto_stf_params_b: Tuple[float, float] = (0.0, 0.5)
        self._loading_full_slots: set[str] = set()
        self._pending_zoom_rel: Optional[Tuple[float, float]] = None
        self._is_maximized_view: bool = False
        self._prev_left_visible: bool = True

        self._setup_ui()
        self._setup_shortcuts()

    def _setup_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(True)

        # ------------------------------------------------------------------
        # PANEL IZQUIERDO: Archivos, Estirado STF y Tabla de Metadatos
        # ------------------------------------------------------------------
        self.left_container = QWidget()
        self.left_container.setMinimumWidth(290)
        self.left_container.setMaximumWidth(460)
        self.left_container.setStyleSheet(f"background-color: {BG_PANEL};")
        left_lay = QVBoxLayout(self.left_container)
        left_lay.setContentsMargins(10, 10, 10, 10)
        left_lay.setSpacing(8)

        # Bloque 1: Carga y Comparación
        card_files = QFrame()
        card_files.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 6px; }}")
        cf_lay = QVBoxLayout(card_files)
        cf_lay.setContentsMargins(10, 8, 10, 8)
        cf_lay.setSpacing(6)

        lbl_files_hdr = QLabel("Visor y Comparador A / B")
        lbl_files_hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700; font-size: 13px; border: none;")
        cf_lay.addWidget(lbl_files_hdr)

        row_open = QHBoxLayout()
        row_open.setSpacing(6)
        self.btn_open_a = QPushButton("Abrir imagen...")
        self.btn_open_a.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_open_a.clicked.connect(lambda: self._pick_file("A"))
        row_open.addWidget(self.btn_open_a)

        self.btn_open_b = QPushButton("Comparar con...")
        self.btn_open_b.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_open_b.clicked.connect(lambda: self._pick_file("B"))
        row_open.addWidget(self.btn_open_b)
        cf_lay.addLayout(row_open)

        self.lbl_file_a = QLabel("A: Sin archivo")
        self.lbl_file_a.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        self.lbl_file_a.setWordWrap(True)
        cf_lay.addWidget(self.lbl_file_a)

        self.lbl_file_b = QLabel("B: —")
        self.lbl_file_b.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none;")
        self.lbl_file_b.setWordWrap(True)
        cf_lay.addWidget(self.lbl_file_b)

        row_cmp_ctrl = QHBoxLayout()
        row_cmp_ctrl.setSpacing(6)
        self.btn_swap_ab = QPushButton("A ↔ B")
        self.btn_swap_ab.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_swap_ab.setEnabled(False)
        self.btn_swap_ab.clicked.connect(self._swap_ab)
        row_cmp_ctrl.addWidget(self.btn_swap_ab)

        self.combo_split_orient = QComboBox()
        self.combo_split_orient.addItem("Cortina Vertical", "vertical")
        self.combo_split_orient.addItem("Cortina Horizontal", "horizontal")
        self.combo_split_orient.setEnabled(False)
        self.combo_split_orient.currentIndexChanged.connect(self._on_split_orient_changed)
        row_cmp_ctrl.addWidget(self.combo_split_orient, 1)

        self.btn_clear_b = QPushButton("✕")
        self.btn_clear_b.setFixedWidth(30)
        self.btn_clear_b.setToolTip("Cerrar imagen de comparación (B)")
        self.btn_clear_b.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_b.setEnabled(False)
        self.btn_clear_b.clicked.connect(self._clear_comparison)
        row_cmp_ctrl.addWidget(self.btn_clear_b)
        cf_lay.addLayout(row_cmp_ctrl)
        left_lay.addWidget(card_files)

        # Bloque 2: Estirado sencillo en pantalla (STF)
        card_stf = QFrame()
        card_stf.setStyleSheet(f"QFrame {{ background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 6px; }}")
        stf_lay = QVBoxLayout(card_stf)
        stf_lay.setContentsMargins(10, 8, 10, 8)
        stf_lay.setSpacing(6)

        row_stf_top = QHBoxLayout()
        self.chk_stf = QCheckBox("Estirado en pantalla (STF)")
        self.chk_stf.setChecked(False)
        self.chk_stf.toggled.connect(self._refresh_display_lut)
        row_stf_top.addWidget(self.chk_stf)
        row_stf_top.addStretch()
        self.btn_stf_reset = QPushButton("Auto")
        self.btn_stf_reset.setFixedWidth(52)
        self.btn_stf_reset.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_stf_reset.clicked.connect(self._reset_stf_to_auto)
        row_stf_top.addWidget(self.btn_stf_reset)
        stf_lay.addLayout(row_stf_top)

        row_slider = QHBoxLayout()
        lbl_mt = QLabel("Medios:")
        lbl_mt.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        row_slider.addWidget(lbl_mt)
        self.slider_stf_midtone = QSlider(Qt.Horizontal)
        self.slider_stf_midtone.setRange(1, 500)  # 0.001 a 0.500
        self.slider_stf_midtone.setValue(100)
        self.slider_stf_midtone.valueChanged.connect(self._on_stf_slider_changed)
        row_slider.addWidget(self.slider_stf_midtone, 1)
        self.lbl_stf_val = QLabel("0.100")
        self.lbl_stf_val.setFixedWidth(40)
        self.lbl_stf_val.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; border: none;")
        row_slider.addWidget(self.lbl_stf_val)
        stf_lay.addLayout(row_slider)
        left_lay.addWidget(card_stf)

        # Bloque 3: Tabla de Metadatos (EXIF / FITS / .devloom)
        row_meta_hdr = QHBoxLayout()
        lbl_meta = QLabel("Metadatos del archivo")
        lbl_meta.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700; font-size: 12px;")
        row_meta_hdr.addWidget(lbl_meta)
        row_meta_hdr.addStretch()
        self.combo_meta_source = QComboBox()
        self.combo_meta_source.addItem("Imagen A", "A")
        self.combo_meta_source.addItem("Imagen B", "B")
        self.combo_meta_source.setVisible(False)
        self.combo_meta_source.currentIndexChanged.connect(self._populate_metadata_table)
        row_meta_hdr.addWidget(self.combo_meta_source)
        left_lay.addLayout(row_meta_hdr)

        self.edit_meta_filter = QLineEdit()
        self.edit_meta_filter.setPlaceholderText("Filtrar EXIF / FITS (ej. ISO, EXPTIME, FILTER)...")
        self.edit_meta_filter.setStyleSheet(f"background-color: {BG_INPUT}; border: 1px solid {BORDER_BASE}; border-radius: 4px; padding: 4px 6px;")
        self.edit_meta_filter.textChanged.connect(self._populate_metadata_table)
        left_lay.addWidget(self.edit_meta_filter)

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
        left_lay.addWidget(self.table_meta, 1)

        self.splitter.addWidget(self.left_container)

        # ------------------------------------------------------------------
        # PANEL DERECHO: Toolbar + Canvas OpenGL + Footer
        # ------------------------------------------------------------------
        right_panel = QWidget()
        right_panel.setStyleSheet(f"background-color: {BG_CANVAS};")
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(0)

        self.toolbar = ViewerToolbar(
            self,
            show_left_toggle=True,
            show_right_toggle=False,
            show_view_mode=False,
            show_composite_btn=False,
            show_clipping=True,
            show_focus_peaking=True,
            show_zoom=True,
            show_magnifier=True,
        )
        self.toolbar.left_panel_toggled.connect(self.toggle_left_panel)

        # Botones rápidos integrados en la barra del visor
        self.btn_tb_open = QPushButton("Abrir")
        self.btn_tb_open.setFixedHeight(26)
        self.btn_tb_open.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_tb_open.clicked.connect(lambda: self._pick_file("A"))
        self.toolbar._layout.insertWidget(1, self.btn_tb_open)

        self.btn_tb_compare = QPushButton("Comparar")
        self.btn_tb_compare.setFixedHeight(26)
        self.btn_tb_compare.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_tb_compare.clicked.connect(lambda: self._pick_file("B"))
        self.toolbar._layout.insertWidget(2, self.btn_tb_compare)

        self.btn_tb_clear_b = QPushButton("Solo 1 imagen")
        self.btn_tb_clear_b.setFixedHeight(26)
        self.btn_tb_clear_b.setToolTip("Salir del modo comparador y mostrar solo la imagen principal")
        self.btn_tb_clear_b.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_tb_clear_b.setVisible(False)
        self.btn_tb_clear_b.clicked.connect(self._clear_comparison)
        self.toolbar._layout.insertWidget(3, self.btn_tb_clear_b)

        self.btn_tb_maximize = QPushButton("Max. Visor (F11)")
        self.btn_tb_maximize.setFixedHeight(26)
        self.btn_tb_maximize.setCheckable(True)
        self.btn_tb_maximize.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_tb_maximize.toggled.connect(self.set_maximized_view)
        self.toolbar._layout.addWidget(self.btn_tb_maximize)

        right_lay.addWidget(self.toolbar)

        self.canvas = MaskCanvas(self, enable_masking=False)
        self.canvas.wheel_zoom_enabled = True
        self.canvas.setAcceptDrops(True)
        self.canvas.files_dropped.connect(self._on_files_dropped)
        self.toolbar.connect_canvas(self.canvas)
        right_lay.addWidget(self.canvas, 1)

        self.canvas_footer = CanvasFooterBar(self)
        self.canvas_footer.lbl_tool_badge.setText("● Visor Rápido (Ctrl+Rueda / Rueda: Zoom)")
        right_lay.addWidget(self.canvas_footer)

        self.canvas.zoom_toggled.connect(self._on_canvas_zoom_toggled)
        self.canvas.zoom_factor_changed.connect(self._on_canvas_zoom_factor_changed)

        self.splitter.addWidget(right_panel)
        self.splitter.setSizes([340, 1000])
        bind_collapsible_left_panel(self.splitter, self.left_container, self.toolbar)

        root_layout.addWidget(self.splitter)

    def _setup_shortcuts(self) -> None:
        self._sc_open = QShortcut(QKeySequence("Ctrl+O"), self)
        self._sc_open.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_open.activated.connect(lambda: self._pick_file("A"))

        self._sc_left = QShortcut(QKeySequence(Qt.Key_F7), self)
        self._sc_left.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_left.activated.connect(lambda: self.toggle_left_panel())

        self._sc_bracket = QShortcut(QKeySequence(Qt.Key_BracketLeft), self)
        self._sc_bracket.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_bracket.activated.connect(lambda: self.toggle_left_panel())

        self._sc_max = QShortcut(QKeySequence(Qt.Key_F11), self)
        self._sc_max.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_max.activated.connect(lambda: self.set_maximized_view(not self._is_maximized_view))

        self._sc_esc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._sc_esc.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_esc.activated.connect(lambda: self.set_maximized_view(False) if self._is_maximized_view else None)

        self._sc_toggle_ab = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._sc_toggle_ab.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_toggle_ab.activated.connect(self._toggle_ab_quick)

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        if not hasattr(self, "left_container"):
            return
        toggle_collapsible_left_panel(self, self.left_container, self.splitter, self.toolbar, visible=visible)

    def set_maximized_view(self, maximized: bool) -> None:
        """Oculta panel lateral y barras para dedicar el máximo espacio posible a la imagen."""
        maximized = bool(maximized)
        if self._is_maximized_view == maximized:
            return
        self._is_maximized_view = maximized
        if hasattr(self, "btn_tb_maximize"):
            self.btn_tb_maximize.blockSignals(True)
            self.btn_tb_maximize.setChecked(maximized)
            self.btn_tb_maximize.blockSignals(False)

        if maximized:
            self._prev_left_visible = not self.left_container.isHidden()
            self.toggle_left_panel(False)
            self.toolbar.setVisible(False)
            self.canvas_footer.setVisible(False)
        else:
            self.toolbar.setVisible(True)
            self.canvas_footer.setVisible(True)
            if self._prev_left_visible:
                self.toggle_left_panel(True)

    def _pick_file(self, slot: str) -> None:
        exts = " ".join(f"*{e}" for e in VIEWER_IMAGE_EXTENSIONS)
        filt = f"Imágenes y Proyectos AstroLoom ({exts});;Proyectos Revelador (*.devloom);;FITS / XISF (*.fits *.fit *.fts *.xisf);;Todos (*.*)"
        title = "Abrir imagen en el Visor" if slot == "A" else "Seleccionar imagen para comparar (B)"
        path, _ = QFileDialog.getOpenFileName(
            self,
            translate_text(title),
            "",
            translate_text(filt),
        )
        if path:
            self.load_file(path, slot=slot)

    def _on_files_dropped(self, paths: List[str]) -> None:
        valid = [p for p in paths if os.path.splitext(p)[1].lower() in VIEWER_IMAGE_EXTENSIONS]
        if not valid:
            return
        self.load_file(valid[0], slot="A")
        if len(valid) >= 2:
            self.load_file(valid[1], slot="B")

    def load_file(self, filepath: str, slot: str = "A", max_dim: int = 2400, skip_meta: bool = False) -> None:
        """Carga asíncronamente una imagen o .devloom en el slot A (principal) o B (comparador)."""
        if not filepath or not os.path.exists(filepath):
            return
        self.canvas_footer.set_progress(10, translate_text(f"Cargando {os.path.basename(filepath)}..."))
        task = _ViewerLoadTask(slot, filepath, max_dim=max_dim, skip_meta=skip_meta)
        task.signals.progress.connect(self.canvas_footer.set_progress)
        task.signals.finished.connect(self._on_load_finished)
        task.signals.failed.connect(self._on_load_failed)

        def _release_task(*_args, _t=task):
            try:
                self._active_tasks.remove(_t)
            except ValueError:
                pass

        task.signals.finished.connect(_release_task)
        task.signals.failed.connect(_release_task)
        self._active_tasks.append(task)
        self._thread_pool.start(task)

    def _on_load_finished(self, slot: str, data: dict, meta: list) -> None:
        self._loading_full_slots.discard(slot)
        self.canvas_footer.set_progress(100, translate_text("Listo"))
        self.canvas_footer.progress_bar.setVisible(False)
        if slot == "A":
            self._data_a = data
            if meta:
                self._meta_a = meta
                name_a = next((v for g, k, v in meta if g == "Archivo" and k == "Nombre"), "")
                self._path_a = next((os.path.join(d, name_a) for g, k, d in meta if g == "Archivo" and k == "Carpeta"), name_a)
            h, w = data["full_shape"]
            dh, dw = data["display_shape"]
            res_tag = "" if (dh, dw) == (h, w) else f" [vista {dw}×{dh}]"
            self.lbl_file_a.setText(f"A: {os.path.basename(self._path_a or '')} ({w}×{h}){res_tag}")
            self.canvas_footer.set_image_info(w, h, "Lineal (STF)" if data["is_linear"] else "16-bit", "RGB")
            self._auto_stf_params_a = self._estimate_stf_params(data["image_u16"])
            # Activar Auto-STF automáticamente si es FITS/XISF lineal
            if data["is_linear"] and not self.chk_stf.isChecked():
                self.chk_stf.blockSignals(True)
                self.chk_stf.setChecked(True)
                self.chk_stf.blockSignals(False)
                self._sync_slider_to_mtf(self._auto_stf_params_a[1])
            elif not data["is_linear"] and self._data_b is None:
                self.chk_stf.blockSignals(True)
                self.chk_stf.setChecked(False)
                self.chk_stf.blockSignals(False)
        else:
            self._data_b = data
            if meta:
                self._meta_b = meta
                name_b = next((v for g, k, v in meta if g == "Archivo" and k == "Nombre"), "")
                dir_b = next((v for g, k, v in meta if g == "Archivo" and k == "Carpeta"), "")
                self._path_b = os.path.join(dir_b, name_b) if dir_b else name_b
            h, w = data["full_shape"]
            dh, dw = data["display_shape"]
            res_tag = "" if (dh, dw) == (h, w) else f" [vista {dw}×{dh}]"
            self.lbl_file_b.setText(f"B: {os.path.basename(self._path_b or '')} ({w}×{h}){res_tag}")
            self._auto_stf_params_b = self._estimate_stf_params(data["image_u16"])
            self.canvas.split_view_enabled = True
            self.btn_swap_ab.setEnabled(True)
            self.btn_clear_b.setEnabled(True)
            self.btn_tb_clear_b.setVisible(True)
            self.combo_split_orient.setEnabled(True)
            self.combo_meta_source.setVisible(True)

        self._refresh_display_lut()
        if self._pending_zoom_rel is not None and slot == "A" and data["display_shape"] == data["full_shape"]:
            rx, ry = self._pending_zoom_rel
            self._pending_zoom_rel = None
            dh, dw = data["display_shape"]
            self.canvas.zoom_center_img = QPoint(int(round(rx * dw)), int(round(ry * dh)))
            self.canvas.update()
        if meta:
            self._populate_metadata_table()

    def _on_load_failed(self, slot: str, err: str) -> None:
        self._loading_full_slots.discard(slot)
        self.canvas_footer.progress_bar.setVisible(False)
        QMessageBox.warning(self, "Error al abrir archivo", f"No se pudo cargar la imagen ({slot}):\n{err}")

    def _estimate_stf_params(self, img_u16: np.ndarray) -> Tuple[float, float]:
        sample = (img_u16[::4, ::4].astype(np.float32)) / 65535.0
        bp, mtf = calculate_mtf_params(sample, target_background=0.20)
        return float(bp), float(np.clip(mtf, 0.001, 0.5))

    def _sync_slider_to_mtf(self, mtf: float) -> None:
        val = int(round(np.clip(mtf, 0.001, 0.5) * 1000.0))
        self.slider_stf_midtone.blockSignals(True)
        self.slider_stf_midtone.setValue(val)
        self.slider_stf_midtone.blockSignals(False)
        self.lbl_stf_val.setText(f"{val / 1000.0:.3f}")

    def _reset_stf_to_auto(self) -> None:
        if self._data_a is None:
            return
        self._sync_slider_to_mtf(self._auto_stf_params_a[1])
        if not self.chk_stf.isChecked():
            self.chk_stf.setChecked(True)
        else:
            self._refresh_display_lut()

    def _on_stf_slider_changed(self, val: int) -> None:
        self.lbl_stf_val.setText(f"{val / 1000.0:.3f}")
        if self.chk_stf.isChecked():
            self._refresh_display_lut()

    def _build_lut_for_slot(self, data: Optional[Dict[str, Any]], auto_params: Tuple[float, float]) -> np.ndarray:
        if data is None or not self.chk_stf.isChecked():
            return _IDENTITY_LUT_U8
        bp = auto_params[0]
        mtf = self.slider_stf_midtone.value() / 1000.0
        return compute_combined_stf_lut(stretch_mode="mtf", bp=bp, mtf=mtf)

    def _refresh_display_lut(self) -> None:
        if self._data_a is None:
            return
        img_a = self._data_a["image_u16"]
        lut_a = self._build_lut_for_slot(self._data_a, self._auto_stf_params_a)
        img_b = self._data_b["image_u16"] if self._data_b is not None else None
        lut_b = self._build_lut_for_slot(self._data_b, self._auto_stf_params_b) if img_b is not None else None
        self.canvas.update_display_u16_lut(img_a, lut_a, before_u16=img_b, lut_before=lut_b)

    def _swap_ab(self) -> None:
        if self._data_a is None or self._data_b is None:
            return
        self._data_a, self._data_b = self._data_b, self._data_a
        self._meta_a, self._meta_b = self._meta_b, self._meta_a
        self._path_a, self._path_b = self._path_b, self._path_a
        self._auto_stf_params_a, self._auto_stf_params_b = self._auto_stf_params_b, self._auto_stf_params_a

        ha, wa = self._data_a["full_shape"]
        hb, wb = self._data_b["full_shape"]
        self.lbl_file_a.setText(f"A: {os.path.basename(self._path_a or '')} ({wa}×{ha})")
        self.lbl_file_b.setText(f"B: {os.path.basename(self._path_b or '')} ({wb}×{hb})")
        self._refresh_display_lut()
        self._populate_metadata_table()

    def _clear_comparison(self) -> None:
        self._data_b = None
        self._meta_b = []
        self._path_b = None
        self.canvas.split_view_enabled = False
        self.lbl_file_b.setText("B: —")
        self.btn_swap_ab.setEnabled(False)
        self.btn_clear_b.setEnabled(False)
        self.btn_tb_clear_b.setVisible(False)
        self.combo_split_orient.setEnabled(False)
        self.combo_meta_source.setVisible(False)
        self.combo_meta_source.setCurrentIndex(0)
        self._refresh_display_lut()
        self._populate_metadata_table()

    def _toggle_ab_quick(self) -> None:
        if self._data_b is not None:
            self._swap_ab()

    def _on_split_orient_changed(self) -> None:
        orient = self.combo_split_orient.currentData() or "vertical"
        self.canvas.set_split_orientation(orient)

    def _populate_metadata_table(self) -> None:
        src = self.combo_meta_source.currentData() if self.combo_meta_source.isVisible() else "A"
        rows = self._meta_b if src == "B" else self._meta_a
        needle = self.edit_meta_filter.text().strip().lower()
        if needle:
            rows = [r for r in rows if needle in r[0].lower() or needle in r[1].lower() or needle in r[2].lower()]

        self.table_meta.setRowCount(len(rows))
        for r_idx, (cat, key, val) in enumerate(rows):
            self.table_meta.setItem(r_idx, 0, QTableWidgetItem(cat))
            self.table_meta.setItem(r_idx, 1, QTableWidgetItem(key))
            self.table_meta.setItem(r_idx, 2, QTableWidgetItem(val))

    def _ensure_full_res_loaded(self, rel_x: float = 0.5, rel_y: float = 0.5) -> None:
        """Carga la resolución nativa completa en segundo plano cuando se solicita Zoom 1:1 o alto aumento."""
        if self._data_a is not None and self._path_a and self._data_a["display_shape"] != self._data_a["full_shape"]:
            if "A" not in self._loading_full_slots:
                self._loading_full_slots.add("A")
                self._pending_zoom_rel = (rel_x, rel_y)
                self.load_file(self._path_a, slot="A", max_dim=0, skip_meta=True)
        if self._data_b is not None and self._path_b and self._data_b["display_shape"] != self._data_b["full_shape"]:
            if "B" not in self._loading_full_slots:
                self._loading_full_slots.add("B")
                self.load_file(self._path_b, slot="B", max_dim=0, skip_meta=True)

    def _on_canvas_zoom_toggled(self, is_zoomed: bool, rel_x: float = 0.5, rel_y: float = 0.5, *_args: Any) -> None:
        if is_zoomed and self.canvas._zoom_factor is None:
            self.canvas_footer.set_zoom_text("Zoom: 100% (1:1)")
            self._ensure_full_res_loaded(rel_x, rel_y)
        elif not is_zoomed:
            self.canvas_footer.set_zoom_text("Zoom: Ajustar (Fit)")

    def _on_canvas_zoom_factor_changed(self, eff_scale: float) -> None:
        if eff_scale <= 0.0:
            self.canvas_footer.set_zoom_text("Zoom: Ajustar (Fit)")
        else:
            self.canvas_footer.set_zoom_text(f"Zoom: {eff_scale * 100.0:.0f}%")
            if eff_scale >= 0.85:
                self._ensure_full_res_loaded()

    def shutdown(self) -> None:
        pool = getattr(self, "_thread_pool", None)
        if pool is not None:
            try:
                pool.clear()
                pool.waitForDone(500)
            except RuntimeError:
                pass
        if hasattr(self, "_active_tasks"):
            self._active_tasks.clear()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
