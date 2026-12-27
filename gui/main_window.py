# gui/main_window.py
"""
gui/main_window.py - Ventana principal contenedora de la aplicación AstroLoom.
Coordina las pestañas principales (Apilador, Revelador, Eclipses, Startrails, Panorámicas y Ajustes).
"""
import os
import shutil
import glob
import tempfile
from typing import Optional
from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget, QLabel, QWidget, QHBoxLayout, QVBoxLayout, QPushButton

from core import APP_VERSION
from core.i18n import tr, get_i18n, translate_text
from gui.ui_translator import install_global_ui_translator, retranslate_widget_tree
from gui.theme import (
    STYLE_STATUS_PILL, BG_CARD, BG_INPUT, BORDER_BASE, BORDER_HOVER,
    ACCENT_COBALT, ACCENT_GHOST_BG, ACCENT_GHOST_HOVER, ACCENT_RED, TEXT_PRIMARY, ON_PRIMARY,
    STATUS_WARNING, STATUS_ERROR, DOMAIN_GROUND
)
from gui.icons import get_icon
from gui.tab_stacker import StackerTab


class _UpdateCheckWorker(QThread):
    """Consulta en segundo plano la última release sin bloquear la UI."""

    update_found = Signal(str, str)

    def run(self) -> None:
        try:
            from core.update_checker import check_latest_release, should_check_for_updates

            if not should_check_for_updates():
                return
            result = check_latest_release()
            if result:
                self.update_found.emit(result[0], result[1])
        except Exception:
            pass


class MainWindow(QMainWindow):
    """Ventana principal de la interfaz gráfica de AstroLoom."""

    BASE_TITLE = f"AstroLoom - Suite de Astrofotografía y Paisaje Nocturno (v{APP_VERSION})"
    gpu_fallback_signal = Signal(str)

    def __init__(self, splash: Optional[object] = None):
        super().__init__()
        self.setWindowTitle(self.BASE_TITLE)
        self.resize(1360, 880)

        self._setup_ui(splash=splash)
        self._setup_tab_bar_corner()
        self.setStatusBar(None)
        self.setAcceptDrops(True)

        # Conectar señal de degradación de hardware GPU a CPU
        self.gpu_fallback_signal.connect(self._on_gpu_fallback)
        try:
            from core.onnx_runtime import add_gpu_fallback_listener
            add_gpu_fallback_listener(self.gpu_fallback_signal.emit)
        except Exception:
            pass

        # Conectar cambio reactivo de idioma global y traductor UI
        install_global_ui_translator(QApplication.instance())
        self._i18n_cb = lambda _: self._retranslate_ui()
        get_i18n().language_changed.connect(self._i18n_cb)
        self.destroyed.connect(lambda _=None, cb=self._i18n_cb: get_i18n().language_changed.disconnect(cb))
        if get_i18n().get_current_language() != "es":
            self._retranslate_ui()

    def _on_gpu_fallback(self, reason: str) -> None:
        """Muestra la píldora naranja de aviso en la cabecera superior al degradar de GPU a CPU."""
        if hasattr(self, 'lbl_gpu_fallback'):
            self.lbl_gpu_fallback.setVisible(True)
            self.lbl_gpu_fallback.setToolTip(
                translate_text(
                    f"GPU/VRAM saturada: se continuó en CPU sin interrumpir la tarea.\n{reason}\n(Clic para ocultar)"
                )
            )
        if hasattr(self, 'btn_retry_gpu'):
            from core.gpu_backend import can_retry_wgpu
            self.btn_retry_gpu.setVisible(can_retry_wgpu())

    def _on_retry_gpu(self) -> None:
        """Reintenta inicializar wgpu una sola vez desde el aviso superior."""
        from core.gpu_backend import retry_wgpu_runtime
        from core.log_hub import log_hub
        if retry_wgpu_runtime():
            self.lbl_gpu_fallback.setVisible(False)
            self.btn_retry_gpu.setVisible(False)
            log_hub.log("GPU", "Aceleración GPU reactivada tras reintento manual.")
        else:
            self.btn_retry_gpu.setVisible(False)
            self.lbl_gpu_fallback.setToolTip(
                translate_text("No se pudo recuperar la GPU en el reintento único. Se mantiene CPU de forma segura.\n(Clic para ocultar)")
            )

    def _setup_tab_bar_corner(self) -> None:
        """Configura los indicadores de estado (versión de motor, RAM y alertas de hardware) en la esquina superior de las pestañas."""
        corner_widget = QWidget()
        corner_widget.setStyleSheet("background: transparent;")
        corner_layout = QHBoxLayout(corner_widget)
        corner_layout.setContentsMargins(0, 0, 10, 0)
        corner_layout.setSpacing(6)
        corner_layout.setAlignment(Qt.AlignVCenter | Qt.AlignRight)

        # 1. Píldora del Motor AstroLoom (versión)
        self.lbl_engine_badge = QLabel(f"● AstroLoom Engine v{APP_VERSION}")
        self.lbl_engine_badge.setStyleSheet(STYLE_STATUS_PILL)
        corner_layout.addWidget(self.lbl_engine_badge)

        # 1b. Píldora discreta de nueva versión disponible (oculta hasta detectar actualización)
        self._update_latest_version = ""
        self._update_release_url = ""
        self._update_worker: Optional[_UpdateCheckWorker] = None
        self.btn_update_pill = QPushButton("")
        self.btn_update_pill.setIcon(get_icon("download", color=ACCENT_COBALT, size=12))
        self.btn_update_pill.setStyleSheet(
            f"QPushButton {{ background-color: {ACCENT_GHOST_BG}; border: 1px solid {ACCENT_COBALT}; border-radius: 4px;"
            f" padding: 2px 8px; color: {TEXT_PRIMARY}; font-weight: bold; font-size: 12px; }}"
            f"QPushButton:hover {{ background-color: {ACCENT_GHOST_HOVER}; color: {ON_PRIMARY}; }}"
        )
        self.btn_update_pill.setVisible(False)
        self.btn_update_pill.setCursor(Qt.PointingHandCursor)
        self.btn_update_pill.clicked.connect(self._open_update_release_page)
        corner_layout.addWidget(self.btn_update_pill)

        # 2. Píldora de aviso de Fallback GPU -> CPU
        self.lbl_gpu_fallback = QPushButton(" Fallback CPU (VRAM)")
        self.lbl_gpu_fallback.setIcon(get_icon("alert", color=STATUS_WARNING, size=12))
        self.lbl_gpu_fallback.setStyleSheet(
            f"QPushButton {{ background-color: {BG_INPUT}; border: 1px solid {DOMAIN_GROUND}; border-radius: 4px;"
            f" padding: 2px 8px; color: {STATUS_WARNING}; font-weight: bold; font-size: 12px; }}"
            f"QPushButton:hover {{ background-color: {BG_CARD}; border-color: {STATUS_WARNING}; }}"
        )
        self.lbl_gpu_fallback.setToolTip("La GPU se quedó sin memoria (VRAM). Se continuó en CPU de forma segura.")
        self.lbl_gpu_fallback.setVisible(False)
        self.lbl_gpu_fallback.setCursor(Qt.PointingHandCursor)
        self.lbl_gpu_fallback.clicked.connect(lambda: self.lbl_gpu_fallback.setVisible(False))
        corner_layout.addWidget(self.lbl_gpu_fallback)

        self.btn_retry_gpu = QPushButton(tr("app.retry_gpu_btn", "Reintentar GPU"))
        self.btn_retry_gpu.setStyleSheet(
            f"QPushButton {{ background-color: {BG_INPUT}; border: 1px solid {STATUS_WARNING}; border-radius: 4px;"
            f" padding: 2px 8px; color: {TEXT_PRIMARY}; font-weight: bold; font-size: 12px; }}"
            f"QPushButton:hover {{ background-color: {BG_CARD}; border-color: {ACCENT_COBALT}; color: {ON_PRIMARY}; }}"
        )
        self.btn_retry_gpu.setToolTip(tr("app.retry_gpu_tip", "Intentar reactivar la aceleración GPU (un único reintento)"))
        self.btn_retry_gpu.setVisible(False)
        self.btn_retry_gpu.setCursor(Qt.PointingHandCursor)
        self.btn_retry_gpu.clicked.connect(self._on_retry_gpu)
        corner_layout.addWidget(self.btn_retry_gpu)

        # 3. Píldora de Monitor de Memoria RAM en tiempo real
        self.lbl_ram_monitor = QLabel("RAM: --")
        self.lbl_ram_monitor.setStyleSheet(STYLE_STATUS_PILL)
        corner_layout.addWidget(self.lbl_ram_monitor)

        # 4. Botón de Registro de Actividad y Telemetría
        self.btn_activity_log = QPushButton(tr("app.log_btn", " Registro"))
        self.btn_activity_log.setIcon(get_icon("activity", size=13))
        self.btn_activity_log.setStyleSheet(
            f"QPushButton {{"
            f"  background-color: {BG_INPUT}; border: 1px solid {BORDER_BASE}; border-radius: 4px;"
            f"  padding: 2px 8px; color: {TEXT_PRIMARY}; font-weight: bold; font-size: 12px;"
            f"}}"
            f"QPushButton:hover {{"
            f"  background-color: {BG_CARD}; border-color: {ACCENT_COBALT}; color: {ON_PRIMARY};"
            f"}}"
            f"QPushButton:pressed {{"
            f"  background-color: {BG_CARD};"
            f"}}"
        )
        self.btn_activity_log.setCursor(Qt.PointingHandCursor)
        self.btn_activity_log.setToolTip(tr("app.log_btn_tooltip", "Abrir Registro de Actividad y Telemetría"))
        self.btn_activity_log.clicked.connect(self._open_activity_log)
        corner_layout.addWidget(self.btn_activity_log)

        self.tab_widget.setCornerWidget(corner_widget, Qt.TopRightCorner)

        # Temporizador para actualizar métricas de hardware cada 2.5 segundos
        self._timer_ram = QTimer(self)
        self._timer_ram.timeout.connect(self._update_system_stats)
        self._timer_ram.start(2500)
        self._update_system_stats()

        # Comprobación discreta de actualizaciones tras el arranque
        self._timer_update_check = QTimer(self)
        self._timer_update_check.setSingleShot(True)
        self._timer_update_check.timeout.connect(self._start_update_check)
        self._timer_update_check.start(5000)

    def _start_update_check(self) -> None:
        """Lanza en segundo plano la consulta discreta de actualizaciones."""
        if self._update_worker is not None:
            return
        if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
            return
        worker = _UpdateCheckWorker()
        worker.update_found.connect(self._on_update_available)
        worker.finished.connect(self._clear_update_worker)
        self._update_worker = worker
        worker.start()

    def _clear_update_worker(self) -> None:
        worker = self._update_worker
        self._update_worker = None
        if worker is not None:
            worker.deleteLater()

    def _on_update_available(self, latest_version: str, release_url: str) -> None:
        """Muestra la píldora discreta junto a lbl_engine_badge al detectar una nueva versión."""
        self._update_latest_version = latest_version
        self._update_release_url = release_url
        self._refresh_update_pill_texts()
        if hasattr(self, "btn_update_pill"):
            self.btn_update_pill.setVisible(True)

    def _refresh_update_pill_texts(self) -> None:
        """Actualiza texto y tooltip traducidos de la píldora de actualización."""
        if not getattr(self, "_update_latest_version", "") or not hasattr(self, "btn_update_pill"):
            return
        latest = self._update_latest_version
        self.btn_update_pill.setText(tr("app.update_pill", f" Nuevo v{latest}", version=latest))
        self.btn_update_pill.setToolTip(
            tr(
                "app.update_pill_tooltip",
                f"Nueva versión disponible: v{latest} (actual: v{APP_VERSION}).\nClic para abrir la página de descarga en GitHub.",
                latest=latest,
                current=APP_VERSION,
            )
        )

    def _open_update_release_page(self) -> None:
        """Abre en el navegador la página de descarga de la nueva versión."""
        url = self._update_release_url or "https://github.com/shilmar/AstroLoom/releases/latest"
        QDesktopServices.openUrl(QUrl(url))

    def _open_activity_log(self) -> None:
        """Abre o enfoca la ventana flotante del Registro de Actividad."""
        if not hasattr(self, '_dialog_activity_log') or self._dialog_activity_log is None:
            from gui.dialog_activity_log import ActivityLogDialog
            self._dialog_activity_log = ActivityLogDialog(self)
        self._dialog_activity_log.show()
        self._dialog_activity_log.raise_()
        self._dialog_activity_log.activateWindow()

    def _retranslate_ui(self) -> None:
        """Actualiza todos los textos estáticos principales al cambiar de idioma."""
        self.setWindowTitle(tr("app.title", self.BASE_TITLE, version=APP_VERSION))
        if hasattr(self, 'lbl_engine_badge'):
            self.lbl_engine_badge.setText(tr("app.engine_badge", f"● AstroLoom Engine v{APP_VERSION}", version=APP_VERSION))
        if hasattr(self, 'btn_activity_log'):
            self.btn_activity_log.setText(tr("app.log_btn", " Registro"))
            self.btn_activity_log.setToolTip(tr("app.log_btn_tooltip", "Abrir Registro de Actividad y Telemetría"))
        if hasattr(self, 'btn_retry_gpu'):
            self.btn_retry_gpu.setText(tr("app.retry_gpu_btn", "Reintentar GPU"))
            self.btn_retry_gpu.setToolTip(tr("app.retry_gpu_tip", "Intentar reactivar la aceleración GPU (un único reintento)"))

        if hasattr(self, 'tab_widget'):
            self.tab_widget.setTabText(0, tr("app.tabs.stacker", "1. Apilador"))
            self.tab_widget.setTabText(1, tr("app.tabs.developer", "2. Revelador"))
            self.tab_widget.setTabText(2, tr("app.tabs.eclipse_hdr", "3. Eclipses (HDR)"))
            self.tab_widget.setTabText(3, tr("app.tabs.eclipse_collage", "4. Eclipses (Collage)"))
            self.tab_widget.setTabText(4, tr("app.tabs.startrails", "5. Startrails"))
            self.tab_widget.setTabText(5, tr("app.tabs.meteors", "6. Lluvias de Meteoros"))
            self.tab_widget.setTabText(6, tr("app.tabs.panorama", "7. Panorámicas "))
            self.tab_widget.setTabText(7, tr("app.tabs.viewer", "8. Visor"))
            self.tab_widget.setTabText(8, tr("app.tabs.settings", "9. Configuración"))

        if 1 in getattr(self, '_loaded_tabs', {}) and hasattr(self._loaded_tabs[1], "retranslate_ui"):
            self._loaded_tabs[1].retranslate_ui()

        retranslate_widget_tree(self)
        if getattr(self, '_dialog_activity_log', None) is not None:
            retranslate_widget_tree(self._dialog_activity_log)
        self._refresh_update_pill_texts()

    def _update_system_stats(self) -> None:
        """Actualiza el consumo de memoria RAM física del sistema."""
        try:
            from core.system_info import get_system_memory
            vm = get_system_memory()
            pct = vm.percent
            used_gb = vm.used / (1024 ** 3)
            total_gb = vm.total / (1024 ** 3)
            self.lbl_ram_monitor.setText(f"RAM: {pct:.0f}% ({used_gb:.1f} / {total_gb:.1f} GB)")
            if pct > 85:
                self.lbl_ram_monitor.setStyleSheet(
                    f"background-color: rgba(218, 54, 51, 0.22); border: 1px solid {ACCENT_RED}; border-radius: 4px; padding: 2px 8px; color: {STATUS_ERROR}; font-weight: bold; font-size: 12px;"
                )
            else:
                self.lbl_ram_monitor.setStyleSheet(STYLE_STATUS_PILL)
        except Exception:
            self.lbl_ram_monitor.setText("RAM: N/D")

    def _setup_ui(self, splash: Optional[object] = None) -> None:
        """Inicializa el contenedor de pestañas con carga perezosa (lazy) para arranque rápido."""
        self.tab_widget = QTabWidget()
        self._tab_containers: dict[int, QWidget] = {}
        self._loaded_tabs: dict[int, QWidget] = {}

        if splash and hasattr(splash, "set_status"):
            splash.set_status(tr("splash.stacker", "Cargando Apilador y motor CFA..."), 30)
        self.tab_stacker = StackerTab()
        self._loaded_tabs[0] = self.tab_stacker
        self.tab_widget.addTab(self.tab_stacker, "1. Apilador (Stacker)")

        if splash and hasattr(splash, "set_status"):
            splash.set_status(tr("splash.developer", "Cargando Revelador y capas de ajuste..."), 70)
        from gui.tab_developer import DeveloperTab
        dev_tab = DeveloperTab()
        self._loaded_tabs[1] = dev_tab
        self.tab_widget.addTab(dev_tab, "2. Revelador / Editor")

        lazy_titles = [
            (2, "3. Eclipses (HDR)"),
            (3, "4. Eclipses (Collage)"),
            (4, "5. Trazas de Estrellas (Startrails)"),
            (5, "6. Lluvias de Meteoros"),
            (6, "7. Panorámicas (Mosaicos)"),
            (7, "8. Visor"),
            (8, "9. Configuración / Ajustes"),
        ]
        for idx, title in lazy_titles:
            container = QWidget()
            lay = QVBoxLayout(container)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(0)
            self._tab_containers[idx] = container
            self.tab_widget.addTab(container, title)

        self.setCentralWidget(self.tab_widget)
        self._last_tab_idx: int = 0
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        # Conexiones del Apilador (pestaña 0, siempre cargada)
        self.tab_stacker.stacking_finished.connect(self._on_stacking_finished)
        self.tab_stacker.new_session_requested.connect(self._on_new_session_requested)
        self.tab_stacker.session_title_changed.connect(self._update_window_title)

        if splash and hasattr(splash, "set_status"):
            splash.set_status(tr("splash.pano_settings", "Interfaz lista."), 95)

        # Pestañas 0 (Apilador) y 1 (Revelador) se cargan al arrancar; pestañas 2..8 bajo demanda al hacer clic.

    def _on_tab_changed(self, idx: int) -> None:
        """Libera cachés recreables de la pestaña anterior e instancia bajo demanda la nueva."""
        prev_idx = getattr(self, "_last_tab_idx", None)
        if prev_idx is not None and prev_idx != idx:
            prev_tab = self._loaded_tabs.get(prev_idx)
            if prev_tab is not None and hasattr(prev_tab, "on_tab_deactivated"):
                try:
                    prev_tab.on_tab_deactivated()
                except Exception:
                    pass
            try:
                from core.lens_profiles import clear_lens_grid_cache
                clear_lens_grid_cache()
            except Exception:
                pass
        self._ensure_tab_loaded(idx)
        self._last_tab_idx = idx

    def open_developer_project(self, project_path: str) -> None:
        """Conmuta al Revelador y abre un proyecto .devloom/.loom."""
        self.tab_widget.setCurrentIndex(1)
        self.tab_developer._on_canvas_files_dropped([project_path])

    def _ensure_tab_loaded(self, idx: int) -> Optional[QWidget]:
        """Instancia bajo demanda la pestaña solicitada y conecta sus señales la primera vez."""
        if idx in self._loaded_tabs:
            return self._loaded_tabs[idx]

        tab: Optional[QWidget] = None
        if idx == 1:
            from gui.tab_developer import DeveloperTab
            tab = DeveloperTab()
        elif idx == 2:
            from gui.tab_eclipse import EclipseTab
            tab = EclipseTab()
            tab.export_to_developer.connect(self._on_eclipse_exported)
            tab.export_coronal_stack_to_developer.connect(self._on_eclipse_coronal_stack_exported)
        elif idx == 3:
            from gui.tab_eclipse_collage import EclipseCollageTab
            tab = EclipseCollageTab()
            tab.export_to_developer.connect(self._on_eclipse_exported)
        elif idx == 4:
            from gui.tab_startrails import StartrailsTab
            tab = StartrailsTab()
            tab.export_to_developer.connect(self._on_startrail_exported)
            tab.set_stacker_mask_provider(lambda: getattr(self.tab_stacker, "computed_mask", None))
        elif idx == 5:
            from gui.tab_meteors import MeteorTab
            tab = MeteorTab()
            tab.export_to_developer.connect(self._on_meteor_exported)
            tab.set_stacker_mask_provider(lambda: getattr(self.tab_stacker, "computed_mask", None))
        elif idx == 6:
            from gui.tab_panorama import PanoramaTab
            tab = PanoramaTab()
            tab.export_to_developer.connect(self._on_panorama_exported)
        elif idx == 7:
            from gui.tab_viewer import ViewerTab
            tab = ViewerTab()
        elif idx == 8:
            from gui.tab_settings import SettingsTab
            tab = SettingsTab()

        if tab is not None:
            self._loaded_tabs[idx] = tab
            container = self._tab_containers.get(idx)
            if container is not None and container.layout() is not None:
                container.layout().addWidget(tab)
            if get_i18n().get_current_language() != "es":
                retranslate_widget_tree(tab)
        return tab

    @property
    def tab_developer(self):
        return self._ensure_tab_loaded(1)

    @property
    def tab_eclipse(self):
        return self._ensure_tab_loaded(2)

    @property
    def tab_eclipse_collage(self):
        return self._ensure_tab_loaded(3)

    @property
    def tab_startrails(self):
        return self._ensure_tab_loaded(4)

    @property
    def tab_meteors(self):
        return self._ensure_tab_loaded(5)

    @property
    def tab_panorama(self):
        return self._ensure_tab_loaded(6)

    @property
    def tab_viewer(self):
        return self._ensure_tab_loaded(7)

    @property
    def tab_settings(self):
        return self._ensure_tab_loaded(8)

    def _on_new_session_requested(self) -> None:
        dev = self._loaded_tabs.get(1)
        if dev is not None and hasattr(dev, "clear_session"):
            dev.clear_session()

    def _update_window_title(self, session_name: str) -> None:
        """Actualiza el texto de la barra de título con el archivo de proyecto activo."""
        if session_name:
            self.setWindowTitle(f"{self.BASE_TITLE} — [{session_name}]")
        else:
            self.setWindowTitle(self.BASE_TITLE)

    def confirm_developer_replace(self) -> bool:
        """Pregunta por cambios sin guardar antes de transferir una nueva imagen al Revelador."""
        dev = self._loaded_tabs.get(1)
        if dev is None or not hasattr(dev, "_check_unsaved_changes"):
            return True
        if not dev._check_unsaved_changes():
            return False
        self._dev_replace_confirmed = True
        return True

    def cancel_developer_replace(self) -> None:
        """Limpia la confirmación pendiente si el módulo emisor aborta antes de emitir la señal."""
        self._dev_replace_confirmed = False

    def _consume_developer_replace_confirmation(self) -> bool:
        """Evita preguntar dos veces cuando el módulo emisor ya confirmó el reemplazo."""
        if getattr(self, "_dev_replace_confirmed", False):
            self._dev_replace_confirmed = False
            return True
        dev = self._loaded_tabs.get(1)
        if dev is not None and hasattr(dev, "_check_unsaved_changes"):
            return bool(dev._check_unsaved_changes())
        return True

    def _on_stacking_finished(self, output_path: str, mask: Optional[object] = None) -> None:
        """
        Transfiere el archivo 32-bit generado y su máscara calculada al Revelador,
        conmutando automáticamente a la pestaña 2.
        """
        if not self._consume_developer_replace_confirmation():
            return
        final_mask = mask if mask is not None else getattr(self.tab_stacker, "computed_mask", None)
        geom_corr = bool(getattr(self.tab_stacker, "_last_stack_geometry_corrected", False))
        lens_name = str(getattr(self.tab_stacker, "_last_stack_lens_profile_name", "") or "")
        self.tab_developer.load_image_direct(
            output_path,
            mask=final_mask,
            geometry_corrected=geom_corr,
            lens_profile_name=lens_name,
            mark_as_new_project=True,
        )
        self.tab_widget.setCurrentIndex(1)

    def _on_eclipse_exported(self, output_path: str) -> None:
        """
        Transfiere la imagen generada en el módulo de Eclipses (HDR o Collage) directamente
        al Revelador / Editor y conmuta automáticamente a la pestaña 2.
        """
        if not self._consume_developer_replace_confirmation():
            return
        self.tab_developer.load_image_direct(output_path, mask=None, mark_as_new_project=True)
        self.tab_widget.setCurrentIndex(1)

    def _on_eclipse_coronal_stack_exported(self, base_path: str, raster_layers: list) -> None:
        """
        Transfiere la composición multicapa coronal desde el módulo de Eclipses directamente
        al Revelador con sus capas ráster y modos de fusión preconfigurados.
        """
        if not self._consume_developer_replace_confirmation():
            return
        self.tab_developer.load_coronal_stack(base_path, raster_layers, mark_as_new_project=True)
        self.tab_widget.setCurrentIndex(1)

    def _on_startrail_exported(self, output_path: str) -> None:
        """
        Transfiere la imagen 32-bit generada en el módulo de Startrails directamente
        al Revelador / Editor y conmuta automáticamente a la pestaña 2.
        """
        if not self._consume_developer_replace_confirmation():
            return
        final_mask = getattr(self.tab_startrails, "current_mask", None)
        geom_corr = bool(getattr(self.tab_startrails, "_last_startrail_geometry_corrected", False))
        lens_name = str(getattr(self.tab_startrails, "_last_startrail_lens_profile_name", "") or "")
        self.tab_developer.load_image_direct(
            output_path,
            mask=final_mask,
            geometry_corrected=geom_corr,
            lens_profile_name=lens_name,
            mark_as_new_project=True,
        )
        self.tab_widget.setCurrentIndex(1)

    def _on_meteor_exported(self, output_path: str) -> None:
        """
        Transfiere el compuesto de lluvia de meteoros directamente
        al Revelador / Editor y conmuta automáticamente a la pestaña 2.
        """
        if not self._consume_developer_replace_confirmation():
            return
        final_mask = getattr(self.tab_meteors, "current_mask", None)
        self.tab_developer.load_image_direct(output_path, mask=final_mask, mark_as_new_project=True)
        self.tab_widget.setCurrentIndex(1)

    def _on_panorama_exported(self, output_path: str) -> None:
        """
        Transfiere la imagen generada en el módulo de Panorámicas directamente
        al Revelador / Editor y conmuta automáticamente a la pestaña 2.
        """
        layers = getattr(self.tab_panorama, "_pending_developer_layers", None)
        self.tab_panorama._pending_developer_layers = None
        if not self._consume_developer_replace_confirmation():
            return
        geom_corr = bool(getattr(self.tab_panorama, "_last_pano_geometry_corrected", False))
        lens_name = str(getattr(self.tab_panorama, "_last_pano_lens_profile_name", "") or "")
        if layers:
            self.tab_developer.load_coronal_stack(
                output_path,
                layers,
                geometry_corrected=geom_corr,
                lens_profile_name=lens_name,
                auto_stretch=False,
                mark_as_new_project=True,
            )
        else:
            self.tab_developer.load_image_direct(
                output_path,
                mask=None,
                geometry_corrected=geom_corr,
                lens_profile_name=lens_name,
                auto_stretch=False,
                mark_as_new_project=True,
            )
        self.tab_widget.setCurrentIndex(1)

    def closeEvent(self, event) -> None:
        """Gestiona el cierre ordenado de la aplicación, guardado de proyectos y purga de temporales."""
        # 1. Comprobar si hay cambios sin guardar en el Revelador (solo si se llegó a abrir)
        dev = self._loaded_tabs.get(1) if hasattr(self, '_loaded_tabs') else None
        if dev is not None and hasattr(dev, '_check_unsaved_changes'):
            if not dev._check_unsaved_changes():
                event.ignore()
                return

        # 2. Detener temporizadores y hilos activos en ventana principal y pestañas cargadas
        from gui.base_worker import stop_qthread_safe

        if hasattr(self, '_timer_ram') and self._timer_ram.isActive():
            self._timer_ram.stop()
        if hasattr(self, '_timer_update_check') and self._timer_update_check.isActive():
            self._timer_update_check.stop()
        stop_qthread_safe(getattr(self, '_update_worker', None), timeout_ms=500)
        for tab in list(getattr(self, '_loaded_tabs', {}).values()):
            if hasattr(tab, 'shutdown'):
                try:
                    tab.shutdown()
                except Exception:
                    pass

        # 3. Limpiar archivos temporales, pool VRAM de wgpu, caché ONNX y rejillas ópticas
        self._cleanup_temp_files()
        try:
            from core.gpu_backend import clear_wgpu_pool
            clear_wgpu_pool()
        except Exception:
            pass
        try:
            from core.onnx_runtime import clear_session_cache
            clear_session_cache()
        except Exception:
            pass
        try:
            from core.lens_profiles import clear_lens_grid_cache
            clear_lens_grid_cache()
        except Exception:
            pass

        event.accept()

    def _cleanup_temp_files(self, max_age_sec: float = 24 * 3600) -> None:
        """Elimina temporales huérfanos antiguos en %TEMP% sin tocar los de otras instancias activas."""
        import time

        base_temp = tempfile.gettempdir()
        cutoff = time.time() - max_age_sec
        patterns = [
            os.path.join(base_temp, "starnet_run_*"),
            os.path.join(base_temp, "astroloom_pano_burst_*"),
            os.path.join(base_temp, "astroloom_temp_*"),
            os.path.join(base_temp, "astroloom_spill_*"),
        ]
        for pattern in patterns:
            try:
                for match in glob.glob(pattern):
                    try:
                        if os.path.getmtime(match) >= cutoff:
                            continue
                    except OSError:
                        continue
                    if os.path.isdir(match):
                        shutil.rmtree(match, ignore_errors=True)
                    elif os.path.isfile(match):
                        try:
                            os.remove(match)
                        except OSError:
                            pass
            except Exception:
                pass

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def open_startup_paths(self, raw_paths: list[str]) -> None:
        """Abre archivos o carpetas recibidos por línea de comandos / 'Abrir con...'."""
        from gui.widgets.drop_widgets import SUPPORTED_IMAGE_EXTENSIONS

        collected: list[str] = []
        for p in raw_paths:
            norm = os.path.normpath(p)
            if os.path.isdir(norm):
                for root, _, files in os.walk(norm):
                    for fname in sorted(files):
                        if os.path.splitext(fname)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS:
                            collected.append(os.path.join(root, fname))
            elif os.path.isfile(norm):
                if os.path.splitext(norm)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    collected.append(norm)

        seen = set()
        unique_paths = [x for x in collected if not (x in seen or seen.add(x))]
        if unique_paths:
            self._route_opened_paths(unique_paths, allow_active_tab=False)

    def _route_opened_paths(self, paths: list[str], allow_active_tab: bool = True) -> None:
        """Enruta rutas de imagen/proyecto hacia el módulo correspondiente."""
        first_file = paths[0]

        # 1. Si se abre un proyecto .devloom/.loom, conmutar al Revelador y cargarlo
        if first_file.lower().endswith((".devloom", ".loom")):
            self.open_developer_project(first_file)
            return

        # 2. Si proviene de Drag & Drop sobre la pestaña activa, respetar su contexto
        if allow_active_tab:
            current_tab_idx = self.tab_widget.currentIndex()
            if current_tab_idx == 0 and hasattr(self, 'tab_stacker'):
                self.tab_stacker._on_canvas_files_dropped(paths)
                return
            if current_tab_idx == 1 and hasattr(self, 'tab_developer'):
                self.tab_developer._on_canvas_files_dropped([first_file])
                return
            if current_tab_idx == 2 and hasattr(self, 'tab_eclipse'):
                self.tab_eclipse.add_bracketing_paths(paths)
                return
            if current_tab_idx == 3 and hasattr(self, 'tab_eclipse_collage'):
                self.tab_eclipse_collage.load_filepaths(paths)
                return
            if current_tab_idx == 4 and hasattr(self, 'tab_startrails'):
                self.tab_startrails.add_series_files(paths)
                return
            if current_tab_idx == 5 and hasattr(self, 'tab_meteors'):
                self.tab_meteors.add_series_files(paths)
                return
            if current_tab_idx == 6 and hasattr(self, 'tab_panorama'):
                self.tab_panorama.load_filepaths(paths)
                return
            if current_tab_idx == 7 and hasattr(self, 'tab_viewer'):
                self.tab_viewer._on_files_dropped(paths)
                return

        if len(paths) == 1:
            self.tab_widget.setCurrentIndex(1)
            if hasattr(self, 'tab_developer'):
                self.tab_developer._on_canvas_files_dropped([first_file])
        else:
            self.tab_widget.setCurrentIndex(0)
            if hasattr(self, 'tab_stacker'):
                self.tab_stacker._on_canvas_files_dropped(paths)

    def dropEvent(self, event) -> None:
        from gui.widgets.drop_widgets import collect_image_files_from_mime
        paths = collect_image_files_from_mime(event.mimeData())
        if not paths:
            event.ignore()
            return

        event.acceptProposedAction()
        self._route_opened_paths(paths, allow_active_tab=True)
