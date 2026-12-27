# gui/tab_settings.py
"""
gui/tab_settings.py - Pestaña de configuración de hardware, rutas de trabajo, herramientas externas y parámetros generales.
Diseño moderno dividido en 2 columnas: panel de configuración técnica con acordeones profesionales y panel visual de galería con resultados reales de AstroLoom.
"""
import os
import sys
from typing import Optional
from PySide6.QtCore import Qt, QRectF, QUrl, QThread, Signal
from PySide6.QtGui import (
    QPixmap, QPainter, QPainterPath, QColor, QPen, QFont,
    QDesktopServices
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
    QLineEdit, QPushButton, QFileDialog, QMessageBox, QDoubleSpinBox,
    QSpinBox, QComboBox, QScrollArea, QSplitter, QSizePolicy, QFrame,
    QProgressDialog
)
from core import APP_VERSION
from core.config_manager import (
    export_presets_to_portable,
    get_app_root,
    get_models_dir,
    import_portable_data,
    load_config,
    save_config,
    set_config_val,
)
from core.i18n import tr, get_i18n, translate_text
from core.log_hub import get_logs_dir, is_debug_enabled, set_debug_enabled
from gui.theme import (
    ACCENT_COBALT, BG_CANVAS, BG_CARD, BG_INPUT, BG_PANEL, BORDER_BASE, ON_PRIMARY, OVERLAY_GUIDE, OVERLAY_WARN, STATUS_SUCCESS, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY
)
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.precision_slider import PrecisionSliderRow, PrecisionSpinBox
from gui.icons import (
    get_icon, get_svg_pixmap, 
    ICON_COLOR_DEFAULT, ICON_COLOR_ACCENT, ICON_COLOR_SUCCESS, 
    ICON_COLOR_WARNING, ICON_COLOR_MUTED
)

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
SHOWCASE_IMG_PATH = os.path.join(ASSETS_DIR, "showcase_milkyway.jpg")


class ShowcaseViewer(QWidget):
    """
    Visor interactivo y responsivo para mostrar la fotografía de demostración de AstroLoom.
    Mantiene la relación de aspecto original (KeepAspectRatio), escala suavemente
    y aplica bordes redondeados con renderizado antialias.
    """
    def __init__(self, image_path: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.image_path = image_path
        self._pixmap = QPixmap(image_path) if os.path.exists(image_path) else None
        self.setMinimumSize(220, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        w = self.width()
        h = self.height()

        # Fondo oscuro neutro
        painter.fillRect(0, 0, w, h, QColor(BG_CANVAS))

        if self._pixmap and not self._pixmap.isNull():
            # Escalar manteniendo aspecto
            scaled = self._pixmap.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = (w - scaled.width()) // 2
            y = (h - scaled.height()) // 2

            # Recorte con esquinas redondeadas
            path = QPainterPath()
            path.addRoundedRect(QRectF(x, y, scaled.width(), scaled.height()), 8, 8)
            painter.setClipPath(path)
            painter.drawPixmap(x, y, scaled)

            # Borde sutil acentuado
            painter.setClipping(False)
            pen = QPen(QColor(BG_CARD), 1.5)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(QRectF(x, y, scaled.width(), scaled.height()), 8, 8)
        else:
            painter.setPen(QColor(TEXT_MUTED))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, "Imagen de demostración no disponible")


class _OfflinePackWorker(QThread):
    """Hilo en segundo plano para descargar modelos IA, catálogos estelares y base Lensfun."""
    progress = Signal(int, str)
    finished_pack = Signal(list, list)  # (descargados, errores)

    def __init__(self, tasks: list[str], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.tasks = tasks
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        downloaded: list[str] = []
        errors: list[str] = []
        total_steps = max(1, len(self.tasks))

        for idx, task_id in enumerate(self.tasks):
            if self._cancelled:
                break

            def _sub_cb(pct: int, dl_mb: float, tot_mb: float, i=idx, name=task_id) -> None:
                overall = int(((i + (max(0, min(100, pct)) / 100.0)) / total_steps) * 100)
                self.progress.emit(overall, f"{name} ({dl_mb:.1f} / {tot_mb:.1f} MB)...")

            try:
                self.progress.emit(int((idx / total_steps) * 100), f"Descargando {task_id}...")
                if task_id == "StarNet v2":
                    from core.starnet_onnx import download_starnet_model
                    download_starnet_model(progress_callback=_sub_cb, cancel_check=lambda: self._cancelled)
                elif task_id == "NAFNet Denoise":
                    from core.ai_denoise import download_nafnet_model
                    download_nafnet_model(progress_callback=_sub_cb, cancel_check=lambda: self._cancelled)
                elif task_id == "SkySeg Horizon":
                    from core.ai_horizon import download_ai_model
                    download_ai_model(progress_callback=_sub_cb, cancel_check=lambda: self._cancelled)
                elif task_id == "Catálogo Astrométrico (Standard)":
                    from core.plate_solver import download_catalog
                    download_catalog("standard", progress_callback=_sub_cb, cancel_check=lambda: self._cancelled)
                elif task_id == "Base óptica Lensfun":
                    from core.lens_profiles import download_lensfun_db
                    download_lensfun_db(
                        progress_cb=lambda dl, tot, i=idx, name=task_id: self.progress.emit(
                            int(((i + (dl / tot if tot > 0 else 0.5)) / total_steps) * 100),
                            f"{name} ({dl / (1024 * 1024):.1f} MB)...",
                        )
                    )
                downloaded.append(task_id)
            except InterruptedError:
                break
            except Exception as exc:
                errors.append(f"{task_id}: {exc}")

        self.finished_pack.emit(downloaded, errors)


class SettingsTab(QWidget):
    """Pestaña moderna para la gestión de preferencias globales de AstroLoom con visor de resultados."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.cfg = load_config()
        self._setup_ui()
        self._apply_styles()
        self._verify_all_ai_models(show_dialog=False)

    def _setup_ui(self) -> None:
        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        # Divisor horizontal de 2 columnas
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # =============================================================
        # COLUMNA IZQUIERDA: Panel de Ajustes con ScrollArea
        # =============================================================
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        left_content = QWidget()
        left_layout = QVBoxLayout(left_content)
        left_layout.setContentsMargins(6, 6, 12, 16)
        left_layout.setSpacing(4)

        # Encabezado del módulo con icono SVG vectorial
        header_box = QWidget()
        header_layout = QHBoxLayout(header_box)
        header_layout.setContentsMargins(0, 0, 0, 4)
        header_layout.setSpacing(10)

        lbl_icon = QLabel()
        lbl_icon.setPixmap(get_svg_pixmap("settings", color=ICON_COLOR_ACCENT, size=24))
        header_layout.addWidget(lbl_icon)

        title_vbox = QVBoxLayout()
        title_vbox.setSpacing(2)
        lbl_title = QLabel("Configuración y Preferencias")
        lbl_title.setStyleSheet(f"font-size: 15px; font-weight: bold; color: {TEXT_PRIMARY};")
        title_vbox.addWidget(lbl_title)

        lbl_subtitle = QLabel("Gestión de directorios del proyecto, aceleración AI y parámetros de hardware.")
        lbl_subtitle.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        title_vbox.addWidget(lbl_subtitle)
        header_layout.addLayout(title_vbox)
        header_layout.addStretch()

        left_layout.addWidget(header_box)

        # -------------------------------------------------------------
        # 1. Grupo: Directorios de Trabajo por Defecto
        # -------------------------------------------------------------
        self.sec_dirs = CollapsibleSection("1. Directorios de Trabajo del Proyecto", icon="folder")
        dirs_layout = QVBoxLayout()
        dirs_layout.setContentsMargins(4, 6, 4, 6)
        dirs_layout.setSpacing(8)

        def make_dir_row(label_text: str, config_key: str, dialog_title: str):
            vbox = QVBoxLayout()
            vbox.setSpacing(3)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px; font-weight: 500;")
            vbox.addWidget(lbl)

            row = QHBoxLayout()
            row.setSpacing(6)
            txt = QLineEdit(self.cfg.get(config_key, ""))
            txt.setReadOnly(True)
            row.addWidget(txt)

            btn = QPushButton("Examinar...")
            btn.setIcon(get_icon("folder", color=TEXT_SECONDARY))
            btn.setStyleSheet(STYLE_SECONDARY_BTN)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda: self._browse_directory(txt, dialog_title))
            row.addWidget(btn)
            vbox.addLayout(row)
            return vbox, txt

        # Sesiones
        box_sess, self.txt_sessions = make_dir_row(
            "Carpeta de Sesiones (.stackloom y máscaras):", 
            "sessions_dir", 
            "Seleccionar Carpeta de Sesiones"
        )
        dirs_layout.addLayout(box_sess)

        # Imágenes apiladas
        box_stack, self.txt_stacked = make_dir_row(
            "Carpeta de Salida de Apilados (TIFF lineales 32-bit):", 
            "stacked_dir", 
            "Seleccionar Carpeta de Imágenes Apiladas"
        )
        dirs_layout.addLayout(box_stack)

        # Exportaciones finales
        box_exp, self.txt_export = make_dir_row(
            "Carpeta de Exportación de Revelados (TIFF 16-bit, PNG, JPG):", 
            "export_dir", 
            "Seleccionar Carpeta de Exportaciones"
        )
        dirs_layout.addLayout(box_exp)

        # Presets y Estilos
        box_presets, self.txt_presets = make_dir_row(
            "Carpeta de Presets de Revelado (.json):", 
            "presets_dir", 
            "Seleccionar Carpeta de Presets"
        )
        dirs_layout.addLayout(box_presets)

        # Migración y envío de presets hacia carpeta portable
        row_migrate = QHBoxLayout()
        row_migrate.setSpacing(6)
        self.btn_import_portable = QPushButton("Importar ajustes y modelos de versión anterior...")
        self.btn_import_portable.setIcon(get_icon("download", color=TEXT_SECONDARY))
        self.btn_import_portable.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_import_portable.setCursor(Qt.PointingHandCursor)
        self.btn_import_portable.setToolTip(
            "Copia config.json, modelos IA, perfiles de lente y presets desde una carpeta anterior de AstroLoom."
        )
        self.btn_import_portable.clicked.connect(self._import_from_previous_version)
        row_migrate.addWidget(self.btn_import_portable)

        self.btn_export_presets_portable = QPushButton("Enviar presets al portable...")
        self.btn_export_presets_portable.setIcon(get_icon("save", color=TEXT_SECONDARY))
        self.btn_export_presets_portable.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_export_presets_portable.setCursor(Qt.PointingHandCursor)
        self.btn_export_presets_portable.setToolTip(
            "Copia los presets del revelador (.json) hacia la carpeta presets/ de un AstroLoom portable."
        )
        self.btn_export_presets_portable.clicked.connect(self._export_presets_to_portable)
        row_migrate.addWidget(self.btn_export_presets_portable)
        row_migrate.addStretch()
        dirs_layout.addLayout(row_migrate)

        self.sec_dirs.setContentLayout(dirs_layout)
        self.grp_dirs = self.sec_dirs
        left_layout.addWidget(self.sec_dirs)

        # -------------------------------------------------------------
        # 2. Grupo: Herramientas Externas (AI)
        # -------------------------------------------------------------
        self.sec_tools = CollapsibleSection("2. Inteligencia Artificial (ONNX)", icon="cpu")
        tools_layout = QVBoxLayout()
        tools_layout.setContentsMargins(4, 6, 4, 6)
        tools_layout.setSpacing(8)

        # Panel de diagnóstico de Modelos de Inteligencia Artificial (ONNX)
        card_ai = QFrame()
        card_ai.setStyleSheet(
            f"background: {BG_PANEL}; border: 1px solid {BORDER_BASE}; border-radius: 6px; padding: 4px;"
        )
        card_ai_layout = QVBoxLayout(card_ai)
        card_ai_layout.setContentsMargins(8, 8, 8, 8)
        card_ai_layout.setSpacing(6)

        lbl_ai_title = QLabel("Diagnóstico y Modelos de Inteligencia Artificial (ONNX):")
        lbl_ai_title.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 600;")
        card_ai_layout.addWidget(lbl_ai_title)

        self.lbl_sn_status = QLabel("")
        self.lbl_sn_status.setStyleSheet("font-size: 12px;")
        card_ai_layout.addWidget(self.lbl_sn_status)

        self.lbl_nafnet_status = QLabel("")
        self.lbl_nafnet_status.setStyleSheet("font-size: 12px;")
        card_ai_layout.addWidget(self.lbl_nafnet_status)

        self.lbl_skyseg_status = QLabel("")
        self.lbl_skyseg_status.setStyleSheet("font-size: 12px;")
        card_ai_layout.addWidget(self.lbl_skyseg_status)

        self.lbl_catalog_status = QLabel("")
        self.lbl_catalog_status.setStyleSheet("font-size: 12px;")
        card_ai_layout.addWidget(self.lbl_catalog_status)

        self.lbl_lensfun_status = QLabel("")
        self.lbl_lensfun_status.setStyleSheet("font-size: 12px;")
        card_ai_layout.addWidget(self.lbl_lensfun_status)

        row_proxy = QHBoxLayout()
        row_proxy.setSpacing(6)
        lbl_proxy = QLabel("Proxy de descargas (opcional):")
        lbl_proxy.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        row_proxy.addWidget(lbl_proxy)

        self.txt_download_proxy = QLineEdit(str(self.cfg.get("download_proxy", "") or ""))
        self.txt_download_proxy.setPlaceholderText("http://usuario:clave@host:puerto  o  http://127.0.0.1:8080")
        self.txt_download_proxy.setToolTip(
            "Proxy HTTP/HTTPS opcional para descargar StarNet v2, NAFNet, SkySeg, catálogos estelares y Lensfun.\n"
            "Déjalo vacío para conexión directa o proxy del sistema."
        )
        row_proxy.addWidget(self.txt_download_proxy, stretch=1)
        card_ai_layout.addLayout(row_proxy)

        row_ai_btns = QHBoxLayout()
        row_ai_btns.setSpacing(8)

        self.btn_check_models = QPushButton("Comprobar Integridad de Modelos IA")
        self.btn_check_models.setIcon(get_icon("check", color=ACCENT_COBALT, hover_color=ON_PRIMARY))
        self.btn_check_models.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_check_models.setCursor(Qt.PointingHandCursor)
        self.btn_check_models.clicked.connect(lambda: self._verify_all_ai_models(show_dialog=True))
        row_ai_btns.addWidget(self.btn_check_models)

        self.btn_download_starnet = QPushButton("Descargar StarNet v2")
        self.btn_download_starnet.setIcon(get_icon("download", color=ACCENT_COBALT, hover_color=ON_PRIMARY))
        self.btn_download_starnet.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_download_starnet.setCursor(Qt.PointingHandCursor)
        self.btn_download_starnet.setToolTip(
            "Descarga e instala automáticamente el modelo oficial StarNet v2 ONNX (~131 MB) en models/."
        )
        self.btn_download_starnet.clicked.connect(self._download_starnet_only)
        row_ai_btns.addWidget(self.btn_download_starnet)

        card_ai_layout.addLayout(row_ai_btns)

        row_ai_btns2 = QHBoxLayout()
        row_ai_btns2.setSpacing(8)

        self.btn_prepare_offline = QPushButton("Preparar modo offline (Descargar pendientes)")
        self.btn_prepare_offline.setIcon(get_icon("download", color=ACCENT_COBALT, hover_color=ON_PRIMARY))
        self.btn_prepare_offline.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_prepare_offline.setCursor(Qt.PointingHandCursor)
        self.btn_prepare_offline.setToolTip(
            "Descarga de una vez los modelos IA, catálogos estelares y base Lensfun que falten para trabajar sin conexión."
        )
        self.btn_prepare_offline.clicked.connect(self._prepare_offline_resources)
        row_ai_btns2.addWidget(self.btn_prepare_offline)

        self.btn_open_models_dir = QPushButton("Abrir Carpeta models/")
        self.btn_open_models_dir.setIcon(get_icon("folder", color=TEXT_SECONDARY))
        self.btn_open_models_dir.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_open_models_dir.setCursor(Qt.PointingHandCursor)
        self.btn_open_models_dir.clicked.connect(self._open_models_directory)
        row_ai_btns2.addWidget(self.btn_open_models_dir)

        card_ai_layout.addLayout(row_ai_btns2)
        tools_layout.addWidget(card_ai)

        # Nota de atribución y agradecimiento a Mikita Misiura (creador de StarNet)
        self.lbl_sn_credits = QLabel(
            f"Agradecimiento especial a <b>Mikita Misiura</b> por el desarrollo, diseño y entrenamiento de "
            f"la red neuronal <a href='https://www.starnetastro.com/' style='color: {ACCENT_COBALT}; text-decoration: none;'>StarNet v2</a>, "
            "herramienta esencial en la astrofotografía moderna."
        )
        self.lbl_sn_credits.setOpenExternalLinks(True)
        self.lbl_sn_credits.setWordWrap(True)
        self.lbl_sn_credits.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10.5px; margin-top: 6px; line-height: 1.35;")
        tools_layout.addWidget(self.lbl_sn_credits)

        self.sec_tools.setContentLayout(tools_layout)
        self.grp_paths = self.sec_tools
        left_layout.addWidget(self.sec_tools)

        # -------------------------------------------------------------
        # 3. Grupo: Parámetros de Procesado por Defecto
        # -------------------------------------------------------------
        self.sec_defaults = CollapsibleSection("3. Parámetros de Procesado por Defecto", icon="sliders")
        def_layout = QVBoxLayout()
        def_layout.setContentsMargins(4, 6, 4, 6)
        def_layout.setSpacing(8)

        # Factor Kappa
        kappa_val = float(self.cfg.get("default_kappa", 2.2))
        self.spin_kappa = PrecisionSliderRow(
            title="Factor Kappa:",
            min_val=5,
            max_val=50,
            default_val=int(round(kappa_val * 10)),
            scale=10.0,
            decimals=1,
            label_width=180,
            value_width=64
        )
        # Compatibilidad: .value() retorna float para alinearse con QDoubleSpinBox
        self.spin_kappa.value = self.spin_kappa.float_value
        def_layout.addWidget(self.spin_kappa)

        # Dimensión máxima proxy
        proxy_val = int(self.cfg.get("preview_max_dim", 1600))
        self.spin_proxy = PrecisionSliderRow(
            title="Proxy de Previsualización:",
            min_val=800,
            max_val=3840,
            default_val=proxy_val,
            step=100,
            unit=" px",
            label_width=180,
            value_width=75
        )
        def_layout.addWidget(self.spin_proxy)

        # Perfil de color ICC incrustado
        row_icc = QHBoxLayout()
        lbl_icc = QLabel("Perfil de color ICC en TIFF:")
        lbl_icc.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_icc.setFixedWidth(170)
        row_icc.addWidget(lbl_icc)

        self.combo_icc = QComboBox()
        self.combo_icc.addItem("sRGB (Estándar Web y Pantallas)", "srgb")
        self.combo_icc.addItem("Adobe RGB (1998) (Gama amplia)", "adobe")
        self.combo_icc.addItem("ProPhoto RGB (Gama ultra-ancha / Astrofotografía)", "prophoto")

        saved_icc = self.cfg.get("icc_profile", "srgb")
        idx_icc = self.combo_icc.findData(saved_icc)
        if idx_icc >= 0:
            self.combo_icc.setCurrentIndex(idx_icc)

        self.combo_icc.setToolTip(
            "Define el espacio de color para la decodificación RAW y el perfil ICC incrustado en el TIFF:\n"
            "- sRGB: Máxima compatibilidad con visores web, móviles y monitores estándar.\n"
            "- Adobe RGB (1998): Mayor riqueza en cianes, verdes y fotografía de paisaje.\n"
            "- ProPhoto RGB: Gama máxima para astrofotografía a 16/32 bits, evitando cualquier\n"
            "  recorte de color (gamut clipping) en nebulosas intensas (H-Alfa, OIII)."
        )
        row_icc.addWidget(self.combo_icc, stretch=1)
        def_layout.addLayout(row_icc)

        # Idioma de la interfaz / Language
        row_lang = QHBoxLayout()
        lbl_lang = QLabel(tr("settings.language", "Idioma de la Interfaz:"))
        lbl_lang.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_lang.setFixedWidth(170)
        row_lang.addWidget(lbl_lang)

        self.combo_lang = QComboBox()
        avail_langs = get_i18n().get_available_languages()
        for code, name in avail_langs:
            self.combo_lang.addItem(f"{name} ({code.upper()})", code)

        curr_lang = get_i18n().get_current_language()
        idx_lang = self.combo_lang.findData(curr_lang)
        if idx_lang >= 0:
            self.combo_lang.setCurrentIndex(idx_lang)

        self.combo_lang.setToolTip("Selecciona el idioma de los menús, botones y herramientas de AstroLoom.")
        row_lang.addWidget(self.combo_lang, stretch=1)
        def_layout.addLayout(row_lang)

        self.sec_defaults.setContentLayout(def_layout)
        self.grp_defaults = self.sec_defaults
        left_layout.addWidget(self.sec_defaults)

        # -------------------------------------------------------------
        # 4. Grupo: Rendimiento de Hardware y Almacenamiento
        # -------------------------------------------------------------
        self.sec_perf = CollapsibleSection("4. Rendimiento de Hardware y Memoria", icon="zap")
        perf_layout = QVBoxLayout()
        perf_layout.setContentsMargins(4, 6, 4, 6)
        perf_layout.setSpacing(8)

        # Hilos concurrentes de CPU
        max_cpus = max(4, os.cpu_count() or 4)
        def_cpus = max(2, max_cpus - 2) if max_cpus > 2 else max_cpus
        cpu_val = int(self.cfg.get("cpu_workers", def_cpus))
        self.spin_cpu_workers = PrecisionSliderRow(
            title="Hilos concurrentes CPU:",
            min_val=1,
            max_val=max_cpus,
            default_val=cpu_val,
            unit=" hilos",
            label_width=180,
            value_width=75
        )
        self.spin_cpu_workers.setToolTip(
            f"Número de hilos simultáneos para decodificación, cribado de calidad y apilado en paralelo.\n"
            f"Tu equipo dispone de {max_cpus} núcleos lógicos. Se recomienda dejar 1-2 núcleos libres para el sistema operativo."
        )
        perf_layout.addWidget(self.spin_cpu_workers)

        # Estrategia de almacenamiento intermedio
        row_storage = QHBoxLayout()
        lbl_strg = QLabel("Búfer intermedio:")
        lbl_strg.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_strg.setFixedWidth(170)
        row_storage.addWidget(lbl_strg)

        self.combo_storage = QComboBox()
        self.combo_storage.addItem("Automático (según RAM disponible)", "auto")
        self.combo_storage.addItem("Memoria RAM (Ultra-rápido)", "ram")
        self.combo_storage.addItem("Caché en Disco (Bajo consumo RAM)", "disk")

        saved_storage = self.cfg.get("storage_strategy", "auto")
        idx_storage = self.combo_storage.findData(saved_storage)
        if idx_storage >= 0:
            self.combo_storage.setCurrentIndex(idx_storage)

        self.combo_storage.setToolTip(
            "Define dónde se mantienen los cuadros alineados antes del apilado final:\n"
            "- RAM: Elimina escrituras y lecturas a disco (.bin). Recomendado con 32 GB o más.\n"
            "- Disco: Escribe archivos binarios temporales. Ideal para equipos con menos memoria.\n"
            "- Automático: Evalúa la RAM física libre antes de empezar."
        )
        row_storage.addWidget(self.combo_storage, stretch=1)
        perf_layout.addLayout(row_storage)

        # Estado de Aceleración Nativa Rust / Rayon
        row_rust = QHBoxLayout()
        lbl_rust_title = QLabel("Aceleración Nativa (Rust Rayon):")
        lbl_rust_title.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        lbl_rust_title.setFixedWidth(180)
        row_rust.addWidget(lbl_rust_title)

        try:
            import astroloom_rs
            HAS_RUST = True
        except Exception:
            HAS_RUST = False

        status_txt = "● Activa (Kernels nativos multihilo Rayon SIMD)" if HAS_RUST else "● Inactiva (Fallback a NumPy estándar)"
        status_color = STATUS_SUCCESS if HAS_RUST else TEXT_SECONDARY
        lbl_rust_status = QLabel(status_txt)
        lbl_rust_status.setStyleSheet(f"color: {status_color}; font-weight: 600; font-size: 12px;")
        row_rust.addWidget(lbl_rust_status)
        row_rust.addStretch()
        perf_layout.addLayout(row_rust)

        # Aceleración GPU del Visor (OpenGL con respaldo automático en CPU)
        row_gpu_vp = QHBoxLayout()
        self.chk_gpu_viewport = QCheckBox("Aceleración GPU en el visor (OpenGL con respaldo automático en CPU)")
        self.chk_gpu_viewport.setChecked(bool(self.cfg.get("use_gpu_viewport", True)))
        self.chk_gpu_viewport.setToolTip(
            "Usa QOpenGLWidget para el renderizado del lienzo cuando hay soporte OpenGL hardware (≥ 3.3).\n"
            "Si falla initializeGL() o se detecta un driver por software (GDI Generic, llvmpipe, etc.),\n"
            "AstroLoom conmuta automáticamente al renderizador CPU/Rust sin perder funcionalidad.\n"
            "Desactívalo si experimentas parpadeos o errores gráficos con tu driver de vídeo (requiere reiniciar)."
        )
        row_gpu_vp.addWidget(self.chk_gpu_viewport)
        row_gpu_vp.addStretch()
        perf_layout.addLayout(row_gpu_vp)

        # Diagnóstico y Modo Debug
        row_debug = QHBoxLayout()
        self.chk_debug_mode = QCheckBox("Modo Debug (registro detallado en logs)")
        self.chk_debug_mode.setChecked(bool(self.cfg.get("debug_mode", False)) or is_debug_enabled())
        self.chk_debug_mode.setToolTip(
            "Activa el registro detallado (nivel DEBUG y mensajes QtDebug) en la carpeta de logs del usuario."
        )
        row_debug.addWidget(self.chk_debug_mode)
        row_debug.addStretch()

        self.btn_open_logs = QPushButton("Abrir carpeta de logs")
        self.btn_open_logs.setIcon(get_icon("folder", size=14))
        self.btn_open_logs.setToolTip("Abre la carpeta de registros (astroloom.log y crash.log) en el explorador.")
        self.btn_open_logs.clicked.connect(self._open_logs_directory)
        row_debug.addWidget(self.btn_open_logs)
        perf_layout.addLayout(row_debug)

        # Exportación: sobrescribir solo si cambia el contenido
        row_exp_ow = QHBoxLayout()
        self.chk_export_overwrite_if_changed = QCheckBox("Exportación: sobrescribir solo si cambia el archivo (Overwrite if changed)")
        self.chk_export_overwrite_if_changed.setChecked(bool(self.cfg.get("export_overwrite_if_changed", False)))
        self.chk_export_overwrite_if_changed.setToolTip(
            "Compara el archivo exportado con el existente mediante hash blake2b antes de reemplazarlo;\n"
            "si son idénticos conserva el archivo y su fecha de modificación sin reescribir disco."
        )
        row_exp_ow.addWidget(self.chk_export_overwrite_if_changed)
        row_exp_ow.addStretch()
        perf_layout.addLayout(row_exp_ow)

        self.sec_perf.setContentLayout(perf_layout)
        self.grp_perf = self.sec_perf
        left_layout.addWidget(self.sec_perf)

        left_layout.addStretch()

        scroll_area.setWidget(left_content)

        # -------------------------------------------------------------
        # 5. Botón Guardar Cambios (anclado fijamente al pie del panel)
        # -------------------------------------------------------------
        self.btn_save = QPushButton("Guardar Cambios de Configuración")
        self.btn_save.setObjectName("btn_save")
        self.btn_save.setIcon(get_icon("save", color=ON_PRIMARY))
        self.btn_save.setFixedHeight(40)
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_save.clicked.connect(self.save_settings)

        # Contenedor columna izquierda con scroll y botón Guardar fijo
        left_column = QWidget()
        left_col_layout = QVBoxLayout(left_column)
        left_col_layout.setContentsMargins(0, 0, 0, 0)
        left_col_layout.setSpacing(10)
        left_col_layout.addWidget(scroll_area, stretch=1)
        left_col_layout.addWidget(self.btn_save)

        splitter.addWidget(left_column)

        # =============================================================
        # COLUMNA DERECHA: Galería / Muestra Visual de Resultados
        # =============================================================
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(10, 6, 10, 6)
        right_layout.setSpacing(10)

        # Tarjeta contenedora de la vitrina
        showcase_card = QWidget()
        showcase_card.setObjectName("showcase_card")
        card_layout = QVBoxLayout(showcase_card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        # Cabecera de la vitrina
        header_gallery = QHBoxLayout()
        lbl_gal_icon = QLabel()
        lbl_gal_icon.setPixmap(get_svg_pixmap("image", color=ACCENT_COBALT, size=18))
        header_gallery.addWidget(lbl_gal_icon)

        lbl_gal_title = QLabel("Galería de Resultados — Motor AstroLoom")
        lbl_gal_title.setStyleSheet(f"font-weight: bold; font-size: 13px; color: {TEXT_PRIMARY};")
        header_gallery.addWidget(lbl_gal_title)
        header_gallery.addStretch()

        btn_open_full = QPushButton("Ver Imagen Completa")
        btn_open_full.setObjectName("btn_open_full")
        btn_open_full.setIcon(get_icon("maximize", color=TEXT_SECONDARY))
        btn_open_full.setStyleSheet(STYLE_SECONDARY_BTN)
        btn_open_full.setCursor(Qt.PointingHandCursor)
        btn_open_full.setToolTip("Abre la imagen a resolución original en el visor predeterminado del sistema")
        btn_open_full.clicked.connect(self._open_showcase_in_viewer)
        header_gallery.addWidget(btn_open_full)
        card_layout.addLayout(header_gallery)

        # Visor de la fotografía
        self.showcase_viewer = ShowcaseViewer(SHOWCASE_IMG_PATH)
        card_layout.addWidget(self.showcase_viewer, stretch=1)

        # Tarjeta de metadatos y créditos del autor
        author_box = QWidget()
        author_box.setObjectName("author_box")
        author_layout = QVBoxLayout(author_box)
        author_layout.setContentsMargins(12, 10, 12, 10)
        author_layout.setSpacing(6)

        row_author_title = QHBoxLayout()
        lbl_work_title = QLabel("Vía Láctea Estival — Centro Galáctico y Paisaje")
        lbl_work_title.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {OVERLAY_WARN};")
        row_author_title.addWidget(lbl_work_title)
        row_author_title.addStretch()

        self.lbl_engine_badge = QLabel(f"AstroLoom v{APP_VERSION}")
        self.lbl_engine_badge.setStyleSheet(f"color: {OVERLAY_GUIDE}; font-size: 12px; font-weight: bold;")
        row_author_title.addWidget(self.lbl_engine_badge)

        author_layout.addLayout(row_author_title)

        row_credits = QHBoxLayout()
        row_credits.setSpacing(6)
        lbl_cam_icon = QLabel()
        lbl_cam_icon.setPixmap(get_svg_pixmap("camera", color=TEXT_SECONDARY, size=14))
        row_credits.addWidget(lbl_cam_icon)
        lbl_credits = QLabel("Fotografía, Apilado y Revelado: Shilmar (100% AstroLoom Suite)")
        lbl_credits.setStyleSheet(f"font-size: 12px; color: {TEXT_PRIMARY}; font-weight: 500;")
        row_credits.addWidget(lbl_credits)
        row_credits.addStretch()
        author_layout.addLayout(row_credits)

        # Fila de etiquetas técnicas de procesamiento
        row_tags = QHBoxLayout()
        row_tags.setSpacing(6)

        tags = [
            ("● Flujo 100% AstroLoom", STATUS_SUCCESS, "#0e2a18", "#1c5a32"),
            ("● 32-bit Float HDR", OVERLAY_GUIDE, "#0d2b3e", "#1b4d6e"),
            ("● StarNet++ AI", "#ce93d8", "#2c1236", "#59266e"),
            ("● MTF Asinh", OVERLAY_WARN, "#332a0d", "#66541a"),
            ("● Alineación Subpíxel", STATUS_SUCCESS, "#132d18", "#275931"),
        ]
        for tag_text, fg_col, bg_col, border_col in tags:
            tag_lbl = QLabel(tag_text)
            tag_lbl.setStyleSheet(f"""
                QLabel {{
                    color: {fg_col};
                    background-color: {bg_col};
                    border: 1px solid {border_col};
                    border-radius: 4px;
                    padding: 2px 6px;
                    font-size: 12px;
                    font-weight: bold;
                }}
            """)
            row_tags.addWidget(tag_lbl)
        row_tags.addStretch()
        author_layout.addLayout(row_tags)

        card_layout.addWidget(author_box)

        right_layout.addWidget(showcase_card)
        splitter.addWidget(right_container)

        # Proporción de reparto (52% izquierda, 48% derecha)
        splitter.setStretchFactor(0, 52)
        splitter.setStretchFactor(1, 48)
        splitter.setSizes([620, 580])

        root_layout.addWidget(splitter)

    def _apply_styles(self) -> None:
        """Aplica estilos específicos para las tarjetas de showcase de ajustes."""
        self.setStyleSheet(f"""
            QWidget#showcase_card {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_BASE};
                border-radius: 8px;
            }}
            QWidget#author_box {{
                background-color: {BG_INPUT};
                border: 1px solid {BORDER_BASE};
                border-radius: 6px;
            }}
        """)

    def _open_models_directory(self) -> None:
        """Abre la carpeta de modelos ONNX en el explorador de archivos nativo del sistema."""
        models_dir = os.path.abspath(get_models_dir())
        os.makedirs(models_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(models_dir))

    def _open_logs_directory(self) -> None:
        """Abre la carpeta escribible de logs del usuario en el explorador del sistema."""
        logs_dir = get_logs_dir()
        os.makedirs(logs_dir, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(logs_dir))

    def _reload_fields_from_config(self) -> None:
        """Refresca los controles de Configuración tras importar datos portables."""
        self.cfg = load_config(force_reload=True)
        self.txt_sessions.setText(self.cfg.get("sessions_dir", ""))
        self.txt_stacked.setText(self.cfg.get("stacked_dir", ""))
        self.txt_export.setText(self.cfg.get("export_dir", ""))
        self.txt_presets.setText(self.cfg.get("presets_dir", ""))
        self.spin_kappa.setValue(int(round(float(self.cfg.get("default_kappa", 2.2)) * 10)))
        self.spin_proxy.setValue(int(self.cfg.get("preview_max_dim", 1500)))
        self.spin_cpu_workers.setValue(int(self.cfg.get("cpu_workers", 4)))
        idx_storage = self.combo_storage.findData(self.cfg.get("storage_strategy", "auto"))
        if idx_storage >= 0:
            self.combo_storage.setCurrentIndex(idx_storage)
        idx_icc = self.combo_icc.findData(self.cfg.get("icc_profile", "srgb"))
        if idx_icc >= 0:
            self.combo_icc.setCurrentIndex(idx_icc)
        self.chk_gpu_viewport.setChecked(bool(self.cfg.get("use_gpu_viewport", True)))
        self.chk_debug_mode.setChecked(bool(self.cfg.get("debug_mode", False)))
        if hasattr(self, "chk_export_overwrite_if_changed"):
            self.chk_export_overwrite_if_changed.setChecked(bool(self.cfg.get("export_overwrite_if_changed", False)))
        if hasattr(self, "txt_download_proxy"):
            self.txt_download_proxy.setText(str(self.cfg.get("download_proxy", "") or ""))
        new_lang = self.cfg.get("language", "es")
        idx_lang = self.combo_lang.findData(new_lang)
        if idx_lang >= 0:
            self.combo_lang.setCurrentIndex(idx_lang)
        get_i18n().set_language(new_lang, save_to_config=False)

    def _import_from_previous_version(self) -> None:
        """Importa configuración, modelos, perfiles de lente y presets desde otra carpeta de AstroLoom."""
        chosen = QFileDialog.getExistingDirectory(
            self,
            translate_text("Seleccionar carpeta anterior de AstroLoom"),
            get_app_root(),
        )
        if not chosen:
            return
        try:
            summary = import_portable_data(chosen)
        except Exception as exc:
            QMessageBox.warning(
                self,
                translate_text("Importación portable"),
                translate_text(f"No se pudieron importar los datos:\n{exc}"),
            )
            return

        self._reload_fields_from_config()
        self._verify_all_ai_models(show_dialog=False)
        yes_no = translate_text("Sí") if summary["config_imported"] else translate_text("No")
        QMessageBox.information(
            self,
            translate_text("Importación completada"),
            translate_text(
                "Datos importados correctamente:\n\n"
                f"• Configuración: {yes_no}\n"
                f"• Modelos IA / Catálogos copiados: {summary['models_copied']}\n"
                f"• Perfiles de lente copiados: {summary['lens_profiles_copied']}\n"
                f"• Presets copiados: {summary['presets_copied']}"
            ),
        )

    def _get_missing_offline_tasks(self) -> list[str]:
        from core.starnet_onnx import is_starnet_onnx_available
        from core.ai_denoise import is_nafnet_available
        from core.ai_horizon import is_ai_model_available
        from core.plate_solver import get_best_available_catalog
        from core.lens_profiles import has_lensfun_db

        missing: list[str] = []
        if not is_starnet_onnx_available():
            missing.append("StarNet v2")
        if not is_nafnet_available():
            missing.append("NAFNet Denoise")
        if not is_ai_model_available():
            missing.append("SkySeg Horizon")
        if not get_best_available_catalog("standard"):
            missing.append("Catálogo Astrométrico (Standard)")
        if not has_lensfun_db():
            missing.append("Base óptica Lensfun")
        return missing

    def _apply_proxy_from_input(self) -> None:
        """Aplica inmediatamente el proxy escrito en la UI antes de iniciar una descarga."""
        if hasattr(self, "txt_download_proxy"):
            proxy_val = self.txt_download_proxy.text().strip()
            if proxy_val != str(self.cfg.get("download_proxy", "") or ""):
                self.cfg["download_proxy"] = proxy_val
                set_config_val("download_proxy", proxy_val)

    def _export_presets_to_portable(self) -> None:
        """Envía los presets del revelador (.json) hacia una carpeta de AstroLoom portable."""
        chosen = QFileDialog.getExistingDirectory(
            self,
            translate_text("Seleccionar carpeta de AstroLoom portable destino"),
            get_app_root(),
        )
        if not chosen:
            return
        try:
            summary = export_presets_to_portable(chosen)
        except Exception as exc:
            QMessageBox.warning(
                self,
                translate_text("Enviar presets al portable"),
                translate_text(f"No se pudieron copiar los presets:\n{exc}"),
            )
            return

        QMessageBox.information(
            self,
            translate_text("Presets enviados"),
            translate_text(
                f"Se copiaron {summary['presets_copied']} presets del revelador en:\n{summary['target_presets_dir']}"
            ),
        )

    def _download_starnet_only(self) -> None:
        """Descarga e instala automáticamente el modelo oficial de StarNet v2 ONNX."""
        from core.starnet_onnx import is_starnet_onnx_available

        if is_starnet_onnx_available():
            QMessageBox.information(
                self,
                translate_text("StarNet v2 listo"),
                translate_text("El modelo StarNet v2 ONNX ya está instalado en models/."),
            )
            return
        self._run_offline_pack_tasks(["StarNet v2"])

    def _run_offline_pack_tasks(self, tasks: list[str]) -> None:
        """Ejecuta la descarga con progreso cancelable para una lista de recursos offline."""
        self._apply_proxy_from_input()
        dlg = QProgressDialog(
            translate_text("Preparando descarga de recursos offline..."),
            translate_text("Cancelar"),
            0,
            100,
            self,
        )
        dlg.setWindowTitle(translate_text("Modo offline"))
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)

        worker = _OfflinePackWorker(tasks, parent=self)
        self._offline_worker = worker
        dlg.canceled.connect(worker.cancel)
        worker.progress.connect(lambda pct, msg: (dlg.setValue(pct), dlg.setLabelText(translate_text(msg))))

        def _on_done(downloaded: list, errors: list) -> None:
            dlg.close()
            dlg.deleteLater()
            self._verify_all_ai_models(show_dialog=False)
            self._offline_worker = None
            if errors:
                QMessageBox.warning(
                    self,
                    translate_text("Descarga offline con avisos"),
                    translate_text(f"Completados: {len(downloaded)}\nErrores:\n• " + "\n• ".join(errors)),
                )
            elif downloaded:
                QMessageBox.information(
                    self,
                    translate_text("Modo offline listo"),
                    translate_text("Recursos descargados correctamente:\n\n• " + "\n• ".join(downloaded)),
                )

        worker.finished_pack.connect(_on_done)
        worker.start()

    def _prepare_offline_resources(self) -> None:
        """Descarga todos los modelos IA, catálogos y base Lensfun pendientes para uso sin conexión."""
        missing = self._get_missing_offline_tasks()
        if not missing:
            QMessageBox.information(
                self,
                translate_text("Modo offline listo"),
                translate_text("Todos los modelos IA, catálogos estelares y la base Lensfun ya están descargados."),
            )
            return

        ans = QMessageBox.question(
            self,
            translate_text("Preparar modo offline"),
            translate_text(
                "Se descargarán los siguientes recursos faltantes para trabajar sin internet:\n\n• "
                + "\n• ".join(missing)
                + "\n\n¿Deseas iniciar la descarga ahora?"
            ),
        )
        if ans != QMessageBox.Yes:
            return

        self._run_offline_pack_tasks(missing)

    def _verify_all_ai_models(self, show_dialog: bool = False) -> None:
        """Verifica la presencia e integridad de los modelos ONNX, catálogos y Lensfun."""
        from core.starnet_onnx import is_starnet_onnx_available, get_starnet_model_path
        from core.ai_denoise import is_nafnet_available, get_nafnet_model_path
        from core.ai_horizon import is_ai_model_available, get_model_path
        from core.plate_solver import get_best_available_catalog
        from core.lens_profiles import has_lensfun_db

        report = []

        # 1. StarNet v2
        if is_starnet_onnx_available():
            sn_path = get_starnet_model_path()
            sz_mb = (os.path.getsize(sn_path) / (1024 * 1024)) if sn_path and os.path.exists(sn_path) else 0.0
            self.lbl_sn_status.setText(translate_text(f"● StarNet v2 ONNX: Listo ({sz_mb:.1f} MB, GPU DirectML)"))
            self.lbl_sn_status.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            report.append(f"✓ StarNet v2 ONNX: {os.path.basename(sn_path)} ({sz_mb:.1f} MB)")
        else:
            self.lbl_sn_status.setText(translate_text("○ StarNet v2: No instalado (descarga automática bajo demanda)"))
            self.lbl_sn_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
            report.append("○ StarNet v2: " + translate_text("No instalado"))

        # 2. NAFNet Denoise
        if is_nafnet_available():
            naf_path = get_nafnet_model_path()
            sz_mb = (os.path.getsize(naf_path) / (1024 * 1024)) if naf_path and os.path.exists(naf_path) else 0.0
            self.lbl_nafnet_status.setText(translate_text(f"● NAFNet Denoise AI: Listo ({sz_mb:.1f} MB, GPU DirectML)"))
            self.lbl_nafnet_status.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            report.append(f"✓ NAFNet Denoise: {os.path.basename(naf_path)} ({sz_mb:.1f} MB)")
        else:
            self.lbl_nafnet_status.setText(translate_text("○ NAFNet Denoise AI: No instalado (descarga automática bajo demanda)"))
            self.lbl_nafnet_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
            report.append("○ NAFNet Denoise: " + translate_text("No instalado"))

        # 3. SkySeg / AI Horizon
        if is_ai_model_available():
            sky_path = get_model_path()
            sz_mb = (os.path.getsize(sky_path) / (1024 * 1024)) if sky_path and os.path.exists(sky_path) else 0.0
            self.lbl_skyseg_status.setText(translate_text(f"● SkySeg Horizon AI: Listo ({sz_mb:.1f} MB, GPU DirectML)"))
            self.lbl_skyseg_status.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            report.append(f"✓ SkySeg Horizon: {os.path.basename(sky_path)} ({sz_mb:.1f} MB)")
        else:
            self.lbl_skyseg_status.setText(translate_text("○ SkySeg Horizon AI: No instalado (descarga automática bajo demanda)"))
            self.lbl_skyseg_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
            report.append("○ SkySeg Horizon: " + translate_text("No instalado"))

        # 4. Catálogo Astrométrico
        cat_path = get_best_available_catalog("standard")
        if cat_path and os.path.exists(cat_path):
            sz_mb = os.path.getsize(cat_path) / (1024 * 1024)
            self.lbl_catalog_status.setText(translate_text(f"● Catálogo Astrométrico: Listo ({os.path.basename(cat_path)}, {sz_mb:.1f} MB)"))
            self.lbl_catalog_status.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            report.append(f"✓ Catálogo Astrométrico: {os.path.basename(cat_path)} ({sz_mb:.1f} MB)")
        else:
            self.lbl_catalog_status.setText(translate_text("○ Catálogo Astrométrico: No instalado (descarga automática bajo demanda)"))
            self.lbl_catalog_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
            report.append("○ Catálogo Astrométrico: " + translate_text("No instalado"))

        # 5. Base de perfiles Lensfun
        if has_lensfun_db():
            self.lbl_lensfun_status.setText(translate_text("● Base óptica Lensfun: Lista para uso offline"))
            self.lbl_lensfun_status.setStyleSheet(f"color: {STATUS_SUCCESS}; font-size: 12px; font-weight: 600;")
            report.append("✓ Lensfun DB")
        else:
            self.lbl_lensfun_status.setText(translate_text("○ Base óptica Lensfun: No descargada"))
            self.lbl_lensfun_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
            report.append("○ Lensfun DB: " + translate_text("No instalada"))

        if show_dialog:
            QMessageBox.information(
                self,
                translate_text("Integridad de Modelos Neuronales"),
                "\n".join(report),
            )

    def _browse_directory(self, target_line_edit: QLineEdit, dialog_title: str) -> None:
        """Abre un diálogo nativo para seleccionar una carpeta física."""
        current_val = target_line_edit.text().strip()
        start_dir = current_val if (current_val and os.path.exists(current_val)) else get_app_root()
        chosen = QFileDialog.getExistingDirectory(self, translate_text(dialog_title), start_dir)
        if chosen:
            target_line_edit.setText(os.path.normpath(chosen))

    def _open_showcase_in_viewer(self) -> None:
        """Abre la fotografía de demostración en el visor de imágenes del sistema operativo."""
        if os.path.exists(SHOWCASE_IMG_PATH):
            QDesktopServices.openUrl(QUrl.fromLocalFile(SHOWCASE_IMG_PATH))
        else:
            QMessageBox.warning(
                self,
                translate_text("Imagen no encontrada"),
                translate_text(f"No se localizó el archivo:\n{SHOWCASE_IMG_PATH}"),
            )

    def save_settings(self) -> None:
        """Persiste las opciones seleccionadas en el archivo config.json."""
        self.cfg["sessions_dir"] = self.txt_sessions.text().strip()
        self.cfg["stacked_dir"] = self.txt_stacked.text().strip()
        self.cfg["export_dir"] = self.txt_export.text().strip()
        self.cfg["presets_dir"] = self.txt_presets.text().strip()
        self.cfg["masks_dir"] = os.path.join(self.cfg["sessions_dir"], "mascaras")

        kappa_val = float(self.spin_kappa.value()) if hasattr(self.spin_kappa, "value") else 2.2
        self.cfg["default_kappa"] = kappa_val
        self.cfg["kappa"] = kappa_val
        self.cfg["preview_max_dim"] = int(self.spin_proxy.value())
        self.cfg["cpu_workers"] = int(self.spin_cpu_workers.value())
        self.cfg["storage_strategy"] = self.combo_storage.currentData()
        self.cfg["icc_profile"] = self.combo_icc.currentData()

        new_lang = self.combo_lang.currentData()
        if new_lang:
            self.cfg["language"] = new_lang

        debug_on = self.chk_debug_mode.isChecked()
        self.cfg["debug_mode"] = debug_on
        set_debug_enabled(debug_on)

        self.cfg["use_gpu_viewport"] = bool(self.chk_gpu_viewport.isChecked())
        if hasattr(self, "chk_export_overwrite_if_changed"):
            self.cfg["export_overwrite_if_changed"] = bool(self.chk_export_overwrite_if_changed.isChecked())
        if hasattr(self, "txt_download_proxy"):
            self.cfg["download_proxy"] = self.txt_download_proxy.text().strip()

        save_config(self.cfg)
        if new_lang:
            get_i18n().set_language(new_lang, save_to_config=False)
        self._verify_all_ai_models(show_dialog=False)
        QMessageBox.information(
            self,
            translate_text("Ajustes"),
            translate_text("Configuración guardada correctamente en config.json."),
        )

    def shutdown(self) -> None:
        from gui.base_worker import stop_qthreads_on

        stop_qthreads_on(self, ("_offline_worker",))

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)