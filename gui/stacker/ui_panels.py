# gui/tab_stacker.py
import os
from typing import Optional

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QTabWidget,
    QButtonGroup,
    QSlider,
    QComboBox,
    QSplitter,
    QSpinBox,
    QScrollArea,
    QFrame,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut, QKeySequence


from gui.canvas import MaskCanvas
from gui.widgets.viewer_toolbar import (
    ViewerToolbar, CanvasFooterBar,
    bind_collapsible_left_panel, toggle_collapsible_left_panel
)
from gui.widgets.series_table_widget import SeriesFilesTableWidget
from gui.theme import (
    ACCENT_COBALT,
    ACCENT_RED,
    BG_CANVAS,
    BG_CARD,
    BG_INPUT,
    BG_PANEL,
    BORDER_BASE,
    ON_PRIMARY,
    STATUS_ERROR,
    STATUS_SUCCESS,
    STYLE_RUN_IDLE,
    STYLE_SECONDARY_BTN,
    STYLE_SPECIAL_ACTION_BTN,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from gui.icons import get_icon
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.lens_profile_widget import LensProfileWidget



from gui.stacker.ui_settings_panel import StackerSettingsUiMixin


class StackerUiBuilderMixin(StackerSettingsUiMixin):
    """Construcción principal de UI y barra de máscara para StackerTab."""

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(True)
        self.splitter = splitter

        # 1. Lienzo Interactivo con soporte de arrastrar y soltar
        self.canvas = MaskCanvas(self, enable_masking=True)
        self.canvas.brush_size_changed.connect(self.on_canvas_brush_changed)
        self.canvas.files_dropped.connect(self._on_canvas_files_dropped)

        # 2. Panel lateral (Scrollable con Log y Ejecución Fijos Abajo)
        left_panel = QWidget()
        left_panel.setMinimumWidth(340)
        self.left_panel = left_panel
        left_panel_layout = QVBoxLayout(left_panel)
        left_panel_layout.setContentsMargins(4, 4, 4, 4)
        left_panel_layout.setSpacing(6)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.NoFrame)
        scroll_area.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        panel_content = QWidget()
        left_layout = QVBoxLayout(panel_content)
        left_layout.setContentsMargins(4, 4, 10, 4)
        left_layout.setSpacing(4)

        # SECCIÓN 1: Gestión de Sesión / Proyecto
        self.grp_project = CollapsibleSection("1. Sesión y Proyecto (.stackloom)", icon_name="save")
        proj_layout = self.grp_project.content_layout
        proj_layout.setContentsMargins(10, 8, 10, 10)
        proj_layout.setSpacing(8)
        
        self.lbl_session = QLabel("Sesión: Sin guardar")
        self.lbl_session.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: bold;")
        proj_layout.addWidget(self.lbl_session)

        btn_proj_row = QHBoxLayout()
        btn_proj_row.setSpacing(6)
        
        self.btn_new_sess = QPushButton("Nueva")
        self.btn_new_sess.setIcon(get_icon("plus", size=13, color=TEXT_SECONDARY))
        self.btn_new_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_new_sess.setToolTip("Reiniciar proyecto completo, vaciar tomas, máscaras y revelador")
        self.btn_new_sess.clicked.connect(self.on_new_session_clicked)
        btn_proj_row.addWidget(self.btn_new_sess)

        self.btn_open_sess = QPushButton("Cargar")
        self.btn_open_sess.setIcon(get_icon("folder", size=13, color=TEXT_SECONDARY))
        self.btn_open_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_open_sess.clicked.connect(self.open_project)

        self.btn_save_sess = QPushButton("Guardar")
        self.btn_save_sess.setIcon(get_icon("save", size=13, color=TEXT_SECONDARY))
        self.btn_save_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_sess.clicked.connect(self.save_project)

        self.btn_save_as_sess = QPushButton("Guardar Como...")
        self.btn_save_as_sess.setIcon(get_icon("copy", size=13, color=TEXT_SECONDARY))
        self.btn_save_as_sess.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_as_sess.clicked.connect(self.save_project_as)

        btn_proj_row.addWidget(self.btn_open_sess)
        btn_proj_row.addWidget(self.btn_save_sess)
        btn_proj_row.addWidget(self.btn_save_as_sess)
        proj_layout.addLayout(btn_proj_row)
        left_layout.addWidget(self.grp_project)

        # SECCIÓN 2: Pestañas de Archivos (Lights / Darks / Flats / Suelo)
        self.grp_files = CollapsibleSection("2. Calibración y Tomas", icon_name="camera")
        files_layout = self.grp_files.content_layout
        files_layout.setContentsMargins(10, 8, 10, 10)
        files_layout.setSpacing(8)

        btn_box = QHBoxLayout()
        btn_box.setSpacing(6)
        self.btn_add_files = QPushButton("Añadir Tomas...")
        self.btn_add_files.setIcon(get_icon("plus", size=13, color=TEXT_SECONDARY))
        self.btn_add_files.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_add_files.clicked.connect(self.add_current_tab_files)
        self.btn_clear_files = QPushButton("Limpiar Pestaña")
        self.btn_clear_files.setIcon(get_icon("trash", size=13, color=TEXT_SECONDARY))
        self.btn_clear_files.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_files.clicked.connect(self.clear_current_tab_files)
        btn_box.addWidget(self.btn_add_files)
        btn_box.addWidget(self.btn_clear_files)
        self.btn_inspect_metadata = QPushButton("Info / FITS")
        self.btn_inspect_metadata.setIcon(get_icon("info", size=13, color=TEXT_SECONDARY))
        self.btn_inspect_metadata.setCursor(Qt.PointingHandCursor)
        self.btn_inspect_metadata.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_inspect_metadata.setToolTip("Inspecciona cabeceras FITS / EXIF del archivo seleccionado en la pestaña activa")
        self.btn_inspect_metadata.clicked.connect(self.open_metadata_inspector)
        btn_box.addWidget(self.btn_inspect_metadata)
        files_layout.addLayout(btn_box)

        self.tabs_files = QTabWidget()
        self.tabs_files.setMinimumHeight(160)
        self.tabs_files.setDocumentMode(True)
        self.tabs_files.setUsesScrollButtons(False)
        self.tabs_files.tabBar().setExpanding(True)
        self.tabs_files.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 1px solid {BORDER_BASE};
                background-color: {BG_CANVAS};
                border-radius: 4px;
                top: -1px;
            }}
            QTabBar::tab {{
                background-color: {BG_PANEL};
                color: {TEXT_SECONDARY};
                padding: 6px 10px;
                border: 1px solid {BORDER_BASE};
                border-bottom: 2px solid transparent;
                font-weight: 600;
                font-size: 12px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }}
            QTabBar::tab:selected {{
                background-color: {BG_CARD};
                color: {TEXT_PRIMARY};
                border-color: {BORDER_BASE};
                border-bottom: 2px solid {ACCENT_COBALT};
            }}
            QTabBar::tab:hover:!selected {{
                background-color: {BG_INPUT};
                color: {TEXT_PRIMARY};
            }}
        """)
        
        self.table_widget_lights = SeriesFilesTableWidget(mode="lights", show_quality=True, allow_delete=True)
        self.table_widget_lights.setMinimumHeight(150)
        self.table_widget_lights.files_changed.connect(self._on_lights_files_changed)
        self.table_widget_lights.selection_changed.connect(self._on_lights_selection_changed)
        self.table_widget_lights.file_double_clicked.connect(self._on_light_file_double_clicked)
        self.table_widget_lights.reference_changed.connect(self._on_reference_changed)
        self.table_widget_lights.file_removed.connect(self._on_light_file_removed)
        self.table_widget_lights.file_selected.connect(lambda *_: self._refresh_metadata_inspector_if_open())
        self.table_widget_lights.files_dropped.connect(lambda paths: self.add_files_to_tab("Lights", paths))
        self.list_lights = self.table_widget_lights.table
        self.tabs_files.addTab(self.table_widget_lights, get_icon("star", size=14, color=TEXT_SECONDARY), "Lights")

        self.table_widget_darks = SeriesFilesTableWidget(mode="darks", allow_delete=True)
        self.table_widget_darks.setMinimumHeight(150)
        self.table_widget_darks.file_selected.connect(lambda *_: self._refresh_metadata_inspector_if_open())
        self.table_widget_darks.files_dropped.connect(lambda paths: self.add_files_to_tab("Darks", paths))
        self.table_widget_darks.file_removed.connect(lambda p: self.log_message(f"Eliminado Dark: {os.path.basename(p)}"))
        self.list_darks = self.table_widget_darks.table
        self.tabs_files.addTab(self.table_widget_darks, get_icon("moon", size=14, color=TEXT_SECONDARY), "Darks")

        self.table_widget_flats = SeriesFilesTableWidget(mode="flats", allow_delete=True)
        self.table_widget_flats.setMinimumHeight(150)
        self.table_widget_flats.file_selected.connect(lambda *_: self._refresh_metadata_inspector_if_open())
        self.table_widget_flats.files_dropped.connect(lambda paths: self.add_files_to_tab("Flats", paths))
        self.table_widget_flats.file_removed.connect(lambda p: self.log_message(f"Eliminado Flat: {os.path.basename(p)}"))
        self.list_flats = self.table_widget_flats.table
        self.tabs_files.addTab(self.table_widget_flats, get_icon("sun", size=14, color=TEXT_SECONDARY), "Flats")

        self.table_widget_bias = SeriesFilesTableWidget(mode="bias", allow_delete=True)
        self.table_widget_bias.setMinimumHeight(150)
        self.table_widget_bias.file_selected.connect(lambda *_: self._refresh_metadata_inspector_if_open())
        self.table_widget_bias.files_dropped.connect(lambda paths: self.add_files_to_tab("Bias", paths))
        self.table_widget_bias.file_removed.connect(lambda p: self.log_message(f"Eliminado Bias: {os.path.basename(p)}"))
        self.list_bias = self.table_widget_bias.table
        self.tabs_files.addTab(self.table_widget_bias, get_icon("zap", size=14, color=TEXT_SECONDARY), "Bias")

        self.table_widget_ground = SeriesFilesTableWidget(mode="ground", allow_delete=True)
        self.table_widget_ground.setMinimumHeight(150)
        self.table_widget_ground.file_selected.connect(lambda *_: self._refresh_metadata_inspector_if_open())
        self.table_widget_ground.file_double_clicked.connect(self._on_ground_file_double_clicked)
        self.table_widget_ground.files_dropped.connect(lambda paths: self.add_files_to_tab("Suelo", paths))
        self.table_widget_ground.file_removed.connect(lambda p: self.log_message(f"Eliminado Suelo: {os.path.basename(p)}"))
        self.list_ground = self.table_widget_ground.table
        self.tabs_files.addTab(self.table_widget_ground, get_icon("mountain", size=14, color=TEXT_SECONDARY), "Suelo")
        
        files_layout.addWidget(self.tabs_files)

        # Barra de Control de Calidad y Cribado (Frame Culling) para Lights
        self.culling_bar = QFrame()
        self.culling_bar.setObjectName("cullingBar")
        self.culling_bar.setStyleSheet(f"""
            QFrame#cullingBar {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_BASE};
                border-radius: 6px;
            }}
        """)
        culling_vbox = QVBoxLayout(self.culling_bar)
        culling_vbox.setContentsMargins(6, 6, 6, 6)
        culling_vbox.setSpacing(6)

        # Fila 1: Botones de Acción de Cribado
        row_cull_btns = QHBoxLayout()
        row_cull_btns.setContentsMargins(0, 0, 0, 0)
        row_cull_btns.setSpacing(6)

        self.btn_cull_analyze = QPushButton("Analizar Calidad")
        self.btn_cull_analyze.setIcon(get_icon("search", size=13, color=ACCENT_COBALT))
        self.btn_cull_analyze.setCursor(Qt.PointingHandCursor)
        self.btn_cull_analyze.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_cull_analyze.setToolTip("Analiza FWHM, redondez de estrellas (viento/deriva) y presencia de nubes en todo el lote")
        self.btn_cull_analyze.clicked.connect(self.start_culling_analysis)
        row_cull_btns.addWidget(self.btn_cull_analyze)

        self.btn_cull_discard = QPushButton("Auto-Descartar")
        self.btn_cull_discard.setIcon(get_icon("zap", size=13, color=TEXT_SECONDARY))
        self.btn_cull_discard.setCursor(Qt.PointingHandCursor)
        self.btn_cull_discard.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_cull_discard.setToolTip("Desmarca automáticamente las tomas clasificadas como defectuosas o con estrellas movidas")
        self.btn_cull_discard.clicked.connect(self.auto_discard_defective_frames)
        row_cull_btns.addWidget(self.btn_cull_discard)

        self.btn_cull_best_ref = QPushButton("Fijar Mejor Ref.")
        self.btn_cull_best_ref.setIcon(get_icon("target", size=13, color=TEXT_SECONDARY))
        self.btn_cull_best_ref.setCursor(Qt.PointingHandCursor)
        self.btn_cull_best_ref.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_cull_best_ref.setToolTip("Selecciona y fija automáticamente como base de alineación la toma con mejor FWHM y mayor calidad estelar")
        self.btn_cull_best_ref.clicked.connect(self.auto_select_best_reference)
        row_cull_btns.addWidget(self.btn_cull_best_ref)

        self.btn_blink = QPushButton("Visor Blink")
        self.btn_blink.setIcon(get_icon("eye", size=13, color=TEXT_SECONDARY))
        self.btn_blink.setCursor(Qt.PointingHandCursor)
        self.btn_blink.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_blink.setToolTip("Abre el visor interactivo Blink para revisar tomas en bucle, estirar al vuelo y descartar con teclado (X/P)")
        self.btn_blink.clicked.connect(self.open_blink_viewer)
        row_cull_btns.addWidget(self.btn_blink)

        culling_vbox.addLayout(row_cull_btns)

        # Fila 2: Criterio óptico y balance de tomas aptas
        row_cull_opts = QHBoxLayout()
        row_cull_opts.setContentsMargins(0, 0, 0, 0)
        row_cull_opts.setSpacing(6)

        lbl_cull_profile = QLabel("Perfil Óptico:")
        lbl_cull_profile.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 600;")
        lbl_cull_profile.setToolTip(
            "Criterio óptico para evaluar la redondez y calidad estelar:\n"
            "• Gran Angular: Ignora la coma/aberración natural de las esquinas y mide trepidación en el centro.\n"
            "• Equilibrado: Recomendado para focales medias (35mm-85mm).\n"
            "• Exigente: Para telescopios y monturas ecuatoriales (estricto en todo el campo)."
        )
        row_cull_opts.addWidget(lbl_cull_profile)

        self.combo_cull_profile = QComboBox()
        self.combo_cull_profile.addItem("Gran Angular (Tolerante)", "wide_angle")
        self.combo_cull_profile.addItem("Equilibrado (Estándar)", "balanced")
        self.combo_cull_profile.addItem("Exigente (Tracker/Telescopio)", "strict")
        self.combo_cull_profile.setToolTip(lbl_cull_profile.toolTip())
        row_cull_opts.addWidget(self.combo_cull_profile)
        row_cull_opts.addStretch(1)

        self.lbl_cull_summary = QLabel("")
        self.lbl_cull_summary.setStyleSheet(f"font-size: 12px; color: {ACCENT_COBALT}; font-weight: bold;")
        self.lbl_cull_summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row_cull_opts.addWidget(self.lbl_cull_summary)

        culling_vbox.addLayout(row_cull_opts)

        files_layout.addWidget(self.culling_bar)
        self.tabs_files.currentChanged.connect(self._on_files_tab_changed)

        left_layout.addWidget(self.grp_files)

        # SECCIÓN 2b: Corrección Óptica de Lente (.lcp)
        self.grp_lens = CollapsibleSection("Corrección Óptica de Lente (.lcp)", is_expanded=False, icon_name="camera")
        self.lens_widget = LensProfileWidget(show_preview_button=True)
        self.lens_widget.preview_toggled.connect(self._on_lens_preview_toggled)
        self.grp_lens.content_layout.setContentsMargins(10, 8, 10, 10)
        self.grp_lens.content_layout.addWidget(self.lens_widget)
        left_layout.addWidget(self.grp_lens)

        self._setup_integration_and_mask_sections(left_layout)

        # Cierre del scroll_area
        scroll_area.setWidget(panel_content)
        left_panel_layout.addWidget(scroll_area, stretch=1)

        # SECCIÓN INFERIOR FIJA: Botones de Ejecución y Transferencia (progreso integrado en CanvasFooterBar)
        run_row = QHBoxLayout()
        run_row.setSpacing(8)

        self.btn_run = QPushButton("INICIAR APILADO")
        self.btn_run.setIcon(get_icon("play", size=16, color=ON_PRIMARY))
        self.btn_run.setFixedHeight(44)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_run.clicked.connect(self._on_btn_run_clicked)
        run_row.addWidget(self.btn_run, 1)

        self.btn_send_to_dev = QPushButton("Enviar al Revelador")
        self.btn_send_to_dev.setIcon(get_icon("sliders", size=14, color=ON_PRIMARY))
        self.btn_send_to_dev.setFixedHeight(44)
        self.btn_send_to_dev.setCursor(Qt.PointingHandCursor)
        self.btn_send_to_dev.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_send_to_dev.setToolTip("Transfiere la imagen apilada y su máscara directamente al Revelador / Editor.")
        self.btn_send_to_dev.setEnabled(False)
        self.btn_send_to_dev.clicked.connect(self._on_send_to_developer_clicked)
        run_row.addWidget(self.btn_send_to_dev, 1)

        left_panel_layout.addLayout(run_row)

        splitter.addWidget(left_panel)

        # Contenedor derecho: Barra superior + Lienzo interactivo + Barra de pie
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.toolbar = ViewerToolbar(self, show_left_toggle=True, show_zoom=True)
        self.toolbar.left_panel_toggled.connect(self.toggle_left_panel)
        self.toolbar.connect_canvas(self.canvas)
        bind_collapsible_left_panel(self.splitter, self.left_panel, self.toolbar)
        self._setup_stacker_mask_toolbar()
        right_layout.addWidget(self.toolbar)

        right_layout.addWidget(self.canvas, 1)
        self.canvas_footer = CanvasFooterBar(self)
        self.progress_bar = self.canvas_footer.progress_bar
        right_layout.addWidget(self.canvas_footer)

        self.canvas.zoom_toggled.connect(
            lambda is_z, *_: self.canvas_footer.set_zoom_text("Zoom: 100% (1:1)" if is_z else "Zoom: Ajustar (Fit)")
        )

        splitter.addWidget(right_container)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 10)
        splitter.setSizes([520, 1400])
        layout.addWidget(splitter)

        self.shortcut_f7 = QShortcut(QKeySequence(Qt.Key_F7), self)
        self.shortcut_f7.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_f7.activated.connect(lambda: self.toggle_left_panel())

        self.shortcut_bracket = QShortcut(QKeySequence(Qt.Key_BracketLeft), self)
        self.shortcut_bracket.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_bracket.activated.connect(lambda: self.toggle_left_panel())

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral izquierdo del apilador (Atajo: F7 o [)."""
        if not hasattr(self, 'left_panel'):
            return
        toggle_collapsible_left_panel(
            self, self.left_panel, getattr(self, 'splitter', None), getattr(self, 'toolbar', None), visible, 520
        )

    def _setup_stacker_mask_toolbar(self) -> None:
        """Inserta los controles de máscara en la barra superior tras los botones de zoom."""
        self.toolbar.add_separator_before_stretch()

        self.btn_tb_brush_sky = QPushButton("● Cielo")
        self.btn_tb_brush_sky.setCheckable(True)
        self.btn_tb_brush_sky.setChecked(True)
        self.btn_tb_brush_sky.setCursor(Qt.PointingHandCursor)
        self.btn_tb_brush_sky.setStyleSheet(f"""
            QPushButton {{ background-color: #1a2e22; color: {STATUS_SUCCESS}; border: 1px solid #2e7d32; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}
            QPushButton:checked {{ background-color: #2e7d32; color: {ON_PRIMARY}; border-color: {STATUS_SUCCESS}; }}
        """)
        self.btn_tb_brush_sky.setToolTip("Pinta semillas de CIELO (trazo verde)")
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_brush_sky)

        self.btn_tb_brush_gnd = QPushButton("● Suelo")
        self.btn_tb_brush_gnd.setCheckable(True)
        self.btn_tb_brush_gnd.setCursor(Qt.PointingHandCursor)
        self.btn_tb_brush_gnd.setStyleSheet(f"""
            QPushButton {{ background-color: #2e1a1a; color: #ef9a9a; border: 1px solid {ACCENT_RED}; border-radius: 4px; padding: 3px 8px; font-weight: bold; }}
            QPushButton:checked {{ background-color: {ACCENT_RED}; color: {ON_PRIMARY}; border-color: {STATUS_ERROR}; }}
        """)
        self.btn_tb_brush_gnd.setToolTip("Pinta semillas de SUELO (trazo rojo)")
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_brush_gnd)

        self.tb_brush_group = QButtonGroup(self)
        self.tb_brush_group.setExclusive(True)
        self.tb_brush_group.addButton(self.btn_tb_brush_sky, 2)
        self.tb_brush_group.addButton(self.btn_tb_brush_gnd, 1)
        self.btn_tb_brush_sky.toggled.connect(lambda chk: self.rb_sky.setChecked(chk) if chk != self.rb_sky.isChecked() else None)
        self.btn_tb_brush_gnd.toggled.connect(lambda chk: self.rb_ground.setChecked(chk) if chk != self.rb_ground.isChecked() else None)
        self.rb_sky.toggled.connect(lambda chk: self.btn_tb_brush_sky.setChecked(chk) if chk != self.btn_tb_brush_sky.isChecked() else None)
        self.rb_ground.toggled.connect(lambda chk: self.btn_tb_brush_gnd.setChecked(chk) if chk != self.btn_tb_brush_gnd.isChecked() else None)

        self.toolbar.add_separator_before_stretch()

        lbl_r = QLabel("Pincel:")
        lbl_r.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.toolbar.insert_custom_widget_before_stretch(lbl_r)

        self.slider_tb_brush = QSlider(Qt.Horizontal)
        self.slider_tb_brush.setRange(5, 120)
        self.slider_tb_brush.setValue(self.slider_brush.value())
        self.slider_tb_brush.setFixedWidth(80)
        self.slider_tb_brush.setToolTip("Tamaño del pincel en píxeles (o rueda del ratón)")
        self.slider_tb_brush.valueChanged.connect(self.slider_brush.setValue)
        self.toolbar.insert_custom_widget_before_stretch(self.slider_tb_brush)

        self.lbl_tb_brush_val = QLabel(f"{self.slider_brush.value()} px")
        self.lbl_tb_brush_val.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: bold; min-width: 38px;")
        self.toolbar.insert_custom_widget_before_stretch(self.lbl_tb_brush_val)

        self.toolbar.add_separator_before_stretch()

        lbl_f = QLabel("Borde:")
        lbl_f.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.toolbar.insert_custom_widget_before_stretch(lbl_f)

        self.spin_tb_feather = QSpinBox()
        self.spin_tb_feather.setRange(1, 31)
        self.spin_tb_feather.setSingleStep(2)
        self.spin_tb_feather.setValue(self.spin_feather.value())
        self.spin_tb_feather.setSuffix(" px")
        self.spin_tb_feather.setFixedWidth(66)
        self.spin_tb_feather.setToolTip("Suavizado gaussiano en el borde del horizonte")
        self.spin_tb_feather.valueChanged.connect(self.spin_feather.setValue)
        self.spin_feather.valueChanged.connect(self.spin_tb_feather.setValue)
        self.toolbar.insert_custom_widget_before_stretch(self.spin_tb_feather)

        lbl_it = QLabel("Pasos:")
        lbl_it.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.toolbar.insert_custom_widget_before_stretch(lbl_it)

        self.spin_tb_iter = QSpinBox()
        self.spin_tb_iter.setRange(1, 8)
        self.spin_tb_iter.setValue(self.spin_iter.value())
        self.spin_tb_iter.setFixedWidth(46)
        self.spin_tb_iter.setToolTip("Iteraciones de segmentación GrabCut")
        self.spin_tb_iter.valueChanged.connect(self.spin_iter.setValue)
        self.spin_iter.valueChanged.connect(self.spin_tb_iter.setValue)
        self.toolbar.insert_custom_widget_before_stretch(self.spin_tb_iter)

        self.toolbar.add_separator_before_stretch()

        self.btn_tb_ai_mask = QPushButton("Máscara IA")
        self.btn_tb_ai_mask.setIcon(get_icon("sparkles", color=ACCENT_COBALT, hover_color=ON_PRIMARY, size=13))
        self.btn_tb_ai_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_ai_mask.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_tb_ai_mask.setToolTip("Detecta automáticamente el horizonte y suelo mediante IA con 1 solo clic")
        self.btn_tb_ai_mask.clicked.connect(self.start_auto_ai_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_ai_mask)

        self.btn_tb_generate_mask = QPushButton("Generar")
        self.btn_tb_generate_mask.setIcon(get_icon("check", color=ON_PRIMARY, size=13))
        self.btn_tb_generate_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_generate_mask.setToolTip("Refina la máscara usando GrabCut y los trazos dibujados")
        self.btn_tb_generate_mask.clicked.connect(self.refine_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_generate_mask)

        self.btn_tb_load_mask = QPushButton("Cargar...")
        self.btn_tb_load_mask.setIcon(get_icon("folder", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=13))
        self.btn_tb_load_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_load_mask.setToolTip("Carga una máscara desde archivo PNG")
        self.btn_tb_load_mask.clicked.connect(self.load_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_load_mask)

        self.btn_tb_mask_overlay = QPushButton("Ver")
        self.btn_tb_mask_overlay.setIcon(get_icon("eye", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_SUCCESS, size=13))
        self.btn_tb_mask_overlay.setCheckable(True)
        self.btn_tb_mask_overlay.setChecked(self.chk_show_mask.isChecked())
        self.btn_tb_mask_overlay.setCursor(Qt.PointingHandCursor)
        self.btn_tb_mask_overlay.setToolTip("Muestra u oculta la superposición de la máscara")
        self.btn_tb_mask_overlay.toggled.connect(self.chk_show_mask.setChecked)
        self.chk_show_mask.toggled.connect(self.btn_tb_mask_overlay.setChecked)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_mask_overlay)

        self.btn_tb_clear_scribbles = QPushButton("Trazos")
        self.btn_tb_clear_scribbles.setIcon(get_icon("trash", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, size=13))
        self.btn_tb_clear_scribbles.setCursor(Qt.PointingHandCursor)
        self.btn_tb_clear_scribbles.setToolTip("Borra los trazos dibujados sin eliminar la máscara calculada")
        self.btn_tb_clear_scribbles.clicked.connect(self.canvas.clear_scribbles)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_clear_scribbles)

        self.btn_tb_delete_mask = QPushButton("Quitar")
        self.btn_tb_delete_mask.setIcon(get_icon("x", color=STATUS_ERROR, size=13))
        self.btn_tb_delete_mask.setCursor(Qt.PointingHandCursor)
        self.btn_tb_delete_mask.setToolTip("Elimina la máscara activa y los trazos")
        self.btn_tb_delete_mask.clicked.connect(self.clear_mask)
        self.toolbar.insert_custom_widget_before_stretch(self.btn_tb_delete_mask)
