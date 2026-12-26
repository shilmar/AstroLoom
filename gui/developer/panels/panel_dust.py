"""gui/developer/panels/panel_dust.py - Sensor Dust Spot Detection, Spot Healing and Visualization panel."""
from __future__ import annotations

from typing import Optional, Callable, List, Dict, Any, Iterable
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QComboBox, QCheckBox, QFrame
)
from PySide6.QtCore import Qt, Signal

from gui.developer.panels.base_panel import BaseDeveloperPanel
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.precision_slider import PrecisionSliderRow
from gui.icons import get_icon
from gui.theme import (
    ACCENT_COBALT, BORDER_BASE, STYLE_RUN_IDLE, STYLE_SPECIAL_ACTION_BTN, STYLE_TRANSFER_BTN, TEXT_PRIMARY, TEXT_SECONDARY
)


class DustPanel(BaseDeveloperPanel):
    """Panel para Detección y Curación Automática de Manchas de Polvo del Sensor.

    Arquitectura clásica y no destructiva de detección y curación:
    - Búsqueda automática basada en gradiente de luminancia y supresión por textura.
    - Curación continua por aproximación de Poisson (convolución normalizada) / inpainting.
    - Modo de diagnóstico de manchas por paso alto (Visualize Spots, atajo A).
    """

    # Señales reactivas específicas (hereda parameter_changed, action_committed, interaction_started/finished)
    auto_detect_requested = Signal(int)          # sensitivity (0..100)
    visualize_toggled = Signal(bool, int)        # is_active, threshold (0..100)
    spot_mode_toggled = Signal(bool)             # modo colocación manual en canvas
    inpaint_brush_toggled = Signal(bool)         # pincel libre de inpainting no local
    inpaint_brush_radius_changed = Signal(int)   # tamaño de pincel libre (4..60)
    refresh_donor_requested = Signal()           # buscar nuevo parche donante limpio (pick_donor_source)
    clear_spots_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._sensitivity: int = 50
        self._visualize: bool = False
        self._vis_threshold: int = 50
        self._mode: str = "heal"
        self._spot_count: int = 0
        self._stroke_count: int = 0
        self._inpaint_radius: int = 12
        self._is_spot_mode_active: bool = False
        self._is_inpaint_brush_active: bool = False

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Sección colapsable
        self.sec_dust = CollapsibleSection(
            "Corrección de Manchas y Polvo",
            is_expanded=False,
            on_reset=self.reset_dust,
            icon_name="target",
        )

        w_content = QWidget()
        c_layout = QVBoxLayout(w_content)
        c_layout.setContentsMargins(6, 4, 6, 6)
        c_layout.setSpacing(8)

        # 1. Slider de Sensibilidad de Detección
        self.row_sensitivity = PrecisionSliderRow(
            "Sensibilidad:", 0, 100, 50, scale=1.0, decimals=0, label_width=110
        )
        self.slider_sens = self.row_sensitivity.slider
        self.spin_sens = self.row_sensitivity.spin
        self.lbl_sens = self.row_sensitivity.lbl_value
        self.slider_sens.setToolTip("Mayor sensibilidad detecta manchas más tenues y difusas en el cielo.")
        self.slider_sens.valueChanged.connect(self._on_sens_changed)
        self.spin_sens.valueChanged.connect(self._on_spin_sens_changed)
        self.slider_sens.sliderPressed.connect(self.interaction_started.emit)
        self.slider_sens.sliderReleased.connect(self._on_slider_released)
        c_layout.addWidget(self.row_sensitivity)

        # 2. Selector de Modo de Curación
        row_mode = QHBoxLayout()
        lbl_m = QLabel("Modo:")
        lbl_m.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_m.setFixedWidth(60)
        row_mode.addWidget(lbl_m)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems([
            "Curar (Tonal Seamless)",
            "Inpainting Puro",
            "Clonar (Directo)",
        ])
        self.combo_mode.setToolTip(
            "Curar: mezcla de gradiente tonal y textura sin costuras (Poisson).\n"
            "Inpainting: reconstrucción fluida sin parche donante.\n"
            "Clonar: copia directa de píxeles desde el parche donante."
        )
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        row_mode.addWidget(self.combo_mode)
        c_layout.addLayout(row_mode)

        # 3. Botón de Búsqueda Automática
        self.btn_auto_detect = QPushButton("Buscar Manchas de Polvo")
        self.btn_auto_detect.setIcon(get_icon("search", color=ACCENT_COBALT, size=13))
        self.btn_auto_detect.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_auto_detect.setCursor(Qt.PointingHandCursor)
        self.btn_auto_detect.setToolTip("Escanea áreas homogéneas y añade parches de curación automáticos.")
        self.btn_auto_detect.clicked.connect(self._on_auto_detect_clicked)
        c_layout.addWidget(self.btn_auto_detect)

        # Separador tenue
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        sep.setStyleSheet(f"color: {BORDER_BASE}; margin: 2px 0;")
        c_layout.addWidget(sep)

        # 4. Diagnóstico "Visualizar Manchas (A)"
        row_vis = QHBoxLayout()
        self.chk_visualize = QCheckBox("Visualizar Manchas (Paso Alto)")
        self.chk_visualize.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: bold; font-size: 12px;")
        self.chk_visualize.setToolTip("Modo de inspección en blanco y negro de alto contraste para detectar motas invisibles a simple vista.")
        self.chk_visualize.toggled.connect(self._on_visualize_toggled)
        row_vis.addWidget(self.chk_visualize)
        c_layout.addLayout(row_vis)

        # Slider de umbral de visualización
        self.row_threshold = PrecisionSliderRow(
            "Umbral Vis.:", 0, 100, 50, scale=1.0, decimals=0, label_width=110
        )
        self.slider_thresh = self.row_threshold.slider
        self.spin_thresh = self.row_threshold.spin
        self.slider_thresh.setToolTip("Ajusta el umbral de corte del filtro paso alto (valores más altos muestran motas más sutiles).")
        self.slider_thresh.valueChanged.connect(self._on_thresh_changed)
        self.spin_thresh.valueChanged.connect(self._on_spin_thresh_changed)
        self.slider_thresh.sliderPressed.connect(self.interaction_started.emit)
        self.slider_thresh.sliderReleased.connect(self._on_slider_released)
        c_layout.addWidget(self.row_threshold)

        # 5. Estado y controles de manchas
        self.lbl_status = QLabel("0 manchas en la imagen")
        self.lbl_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-style: italic;")
        c_layout.addWidget(self.lbl_status)

        row_actions = QHBoxLayout()
        self.btn_manual_spot = QPushButton("Añadir Manual")
        self.btn_manual_spot.setIcon(get_icon("plus", size=12))
        self.btn_manual_spot.setCheckable(True)
        self.btn_manual_spot.setCursor(Qt.PointingHandCursor)
        self.btn_manual_spot.setToolTip(
            "Activa el puntero en el lienzo para añadir, arrastrar o borrar manchas (Clic derecho).\n"
            "Alt+Clic sobre una mancha busca un nuevo parche donante; arrastra el círculo cian para moverlo."
        )
        self.btn_manual_spot.toggled.connect(self._on_manual_spot_toggled)
        row_actions.addWidget(self.btn_manual_spot)

        self.btn_clear_spots = QPushButton("Limpiar Todas")
        self.btn_clear_spots.setIcon(get_icon("trash", size=12))
        self.btn_clear_spots.setCursor(Qt.PointingHandCursor)
        self.btn_clear_spots.setToolTip("Elimina todas las manchas y trazos de inpainting de la imagen.")
        self.btn_clear_spots.clicked.connect(self._on_clear_clicked)
        row_actions.addWidget(self.btn_clear_spots)
        c_layout.addLayout(row_actions)

        # 6. Pincel libre de borrado no local (PatchMatch + Poisson) y control de donante
        row_inpaint = QHBoxLayout()
        self.btn_inpaint_brush = QPushButton("Pincel Trazas")
        self.btn_inpaint_brush.setIcon(get_icon("brush", size=12))
        self.btn_inpaint_brush.setCheckable(True)
        self.btn_inpaint_brush.setCursor(Qt.PointingHandCursor)
        self.btn_inpaint_brush.setToolTip(
            "Pinta trazos libres (estelas de satélites, aviones, cables) para reconstruirlos con\n"
            "PatchMatch no local + Poisson preservando el grano del cielo. Clic derecho deshace el último trazo."
        )
        self.btn_inpaint_brush.toggled.connect(self._on_inpaint_brush_toggled)
        row_inpaint.addWidget(self.btn_inpaint_brush)

        self.btn_refresh_donor = QPushButton("Nuevo Donante")
        self.btn_refresh_donor.setIcon(get_icon("refresh", size=12))
        self.btn_refresh_donor.setCursor(Qt.PointingHandCursor)
        self.btn_refresh_donor.setToolTip(
            "Busca automáticamente un parche donante limpio alternativo (pick_donor_source)\n"
            "para la mancha seleccionada (o la última añadida)."
        )
        self.btn_refresh_donor.clicked.connect(self.refresh_donor_requested.emit)
        row_inpaint.addWidget(self.btn_refresh_donor)
        c_layout.addLayout(row_inpaint)

        self.row_inpaint_radius = PrecisionSliderRow(
            "Radio Pincel:", 4, 60, 12, scale=1.0, decimals=0, label_width=110
        )
        self.slider_inpaint_radius = self.row_inpaint_radius.slider
        self.spin_inpaint_radius = self.row_inpaint_radius.spin
        self.slider_inpaint_radius.setToolTip("Grosor del pincel libre de borrado de trazas.")
        self.slider_inpaint_radius.valueChanged.connect(self._on_inpaint_radius_changed)
        self.spin_inpaint_radius.valueChanged.connect(lambda v: self.slider_inpaint_radius.setValue(int(v)))
        c_layout.addWidget(self.row_inpaint_radius)

        self.sec_dust.set_content_widget(w_content)
        layout.addWidget(self.sec_dust)

    # --- Handlers y Callbacks ---

    def _on_sens_changed(self, val: int) -> None:
        self._sensitivity = val
        self.parameter_changed.emit()

    def _on_spin_sens_changed(self, val: float) -> None:
        self.slider_sens.setValue(int(val))

    def _on_thresh_changed(self, val: int) -> None:
        self._vis_threshold = val
        if self._visualize:
            self.visualize_toggled.emit(True, self._vis_threshold)
            self.parameter_changed.emit()

    def _on_spin_thresh_changed(self, val: float) -> None:
        self.slider_thresh.setValue(int(val))

    def _on_mode_changed(self, idx: int) -> None:
        modes = ["heal", "inpaint", "clone"]
        self._mode = modes[idx] if 0 <= idx < len(modes) else "heal"
        self.parameter_changed.emit()
        self.action_committed.emit()

    def _on_auto_detect_clicked(self) -> None:
        self.auto_detect_requested.emit(self._sensitivity)

    def _on_visualize_toggled(self, checked: bool) -> None:
        self._visualize = checked
        self.visualize_toggled.emit(checked, self._vis_threshold)
        self.parameter_changed.emit()

    def _on_manual_spot_toggled(self, checked: bool) -> None:
        self._is_spot_mode_active = checked
        if checked and self.btn_inpaint_brush.isChecked():
            self.btn_inpaint_brush.setChecked(False)
        self.spot_mode_toggled.emit(checked)

    def _on_inpaint_brush_toggled(self, checked: bool) -> None:
        self._is_inpaint_brush_active = checked
        if checked and self.btn_manual_spot.isChecked():
            self.btn_manual_spot.setChecked(False)
        self.inpaint_brush_toggled.emit(checked)

    def _on_inpaint_radius_changed(self, val: int) -> None:
        self._inpaint_radius = int(val)
        self.inpaint_brush_radius_changed.emit(self._inpaint_radius)

    def _on_clear_clicked(self) -> None:
        self.clear_spots_requested.emit()

    def _on_slider_released(self) -> None:
        self.interaction_finished.emit()
        self.action_committed.emit()

    def update_spot_count(self, count: int, stroke_count: Optional[int] = None) -> None:
        """Actualiza la etiqueta con la cantidad de manchas y trazos libres curados."""
        self._spot_count = int(count)
        if stroke_count is not None:
            self._stroke_count = int(stroke_count)
        if self._spot_count == 0 and self._stroke_count == 0:
            self.lbl_status.setText("0 manchas en la imagen")
            return
        parts = []
        if self._spot_count > 0:
            parts.append("1 mancha" if self._spot_count == 1 else f"{self._spot_count} manchas")
        if self._stroke_count > 0:
            parts.append("1 trazo" if self._stroke_count == 1 else f"{self._stroke_count} trazos")
        self.lbl_status.setText(" · ".join(parts) + " curados")

    def reset_dust(self) -> None:
        """Restablece los controles a sus valores predeterminados."""
        self.slider_sens.setValue(50)
        self.slider_thresh.setValue(50)
        self.chk_visualize.setChecked(False)
        self.combo_mode.setCurrentIndex(0)
        self.btn_manual_spot.setChecked(False)
        self.btn_inpaint_brush.setChecked(False)
        self.clear_spots_requested.emit()

    @property
    def sensitivity(self) -> int:
        return self._sensitivity

    @property
    def visualize(self) -> bool:
        return self._visualize

    @property
    def visualize_threshold(self) -> int:
        return self._vis_threshold

    def _managed_widgets(self) -> Iterable[Optional[QWidget]]:
        return (
            self.slider_sens,
            self.spin_sens,
            self.slider_thresh,
            self.spin_thresh,
            self.combo_mode,
            self.chk_visualize,
        )

    def get_state(self) -> Dict[str, Any]:
        return {
            "dust_sensitivity": int(self._sensitivity),
            "dust_mode": str(self._mode),
            "dust_visualize": bool(self._visualize),
            "dust_visualize_threshold": int(self._vis_threshold),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        self.block_signals(True)
        try:
            if "dust_sensitivity" in state:
                sens = int(state["dust_sensitivity"])
                self._sensitivity = sens
                self.slider_sens.setValue(sens)
                self.spin_sens.setValue(sens)
            if "dust_mode" in state:
                mode = str(state["dust_mode"])
                modes = ["heal", "inpaint", "clone"]
                if mode in modes:
                    self._mode = mode
                    self.combo_mode.setCurrentIndex(modes.index(mode))
            if "dust_visualize" in state:
                vis = bool(state["dust_visualize"])
                self._visualize = vis
                self.chk_visualize.setChecked(vis)
            if "dust_visualize_threshold" in state:
                thr = int(state["dust_visualize_threshold"])
                self._vis_threshold = thr
                self.slider_thresh.setValue(thr)
                self.spin_thresh.setValue(thr)
        finally:
            self.block_signals(False)

    @property
    def mode(self) -> str:
        return self._mode
