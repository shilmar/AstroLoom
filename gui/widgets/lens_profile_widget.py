"""
gui/widgets/lens_profile_widget.py - Widget reutilizable de gestión de perfiles de lente (.lcp).

Usado en Stacker, Panorámicas y Revelador para evitar duplicación de lógica UI.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.lens_profiles import (
    LensCorrectionProfile,
    LensProfileManager,
    OpticalExifMetadata,
    download_lensfun_db,
    get_shared_lens_manager,
    has_lensfun_db,
    parse_lcp_file,
    parse_lensfun_file,
    profile_to_grid_config,
    select_best_profile_entry,
)
from gui.theme import (
    ACCENT_COBALT_PRESSED, ON_PRIMARY, STATUS_INFO, TEXT_SECONDARY
)


_LENS_BRAND_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\birix\b", "Irix"),
    (r"\bsamyang\b", "Samyang"),
    (r"\brokinon\b", "Rokinon"),
    (r"\bviltrox\b", "Viltrox"),
    (r"\b(?:laowa|venus(?:\s+optics)?)\b", "Laowa"),
    (r"\bsigma\b", "Sigma"),
    (r"\btamron\b", "Tamron"),
    (r"\btokina\b", "Tokina"),
    (r"\bvoigtl[aä]nder\b", "Voigtlander"),
    (r"\b(?:zeiss|bat?is|loxia|otus|milvus|touit|planar|distagon|sonnar)\b", "Zeiss"),
    (r"\byongnuo\b", "Yongnuo"),
    (r"\b7\s?artisans\b", "7Artisans"),
    (r"\bttartisan\b", "TTArtisan"),
    (r"\bmeike\b", "Meike"),
    (r"\bsirui\b", "Sirui"),
    (r"\b(?:zy\s+optics|mitakon)\b", "ZY Optics"),
    (r"\bslr\s+magic\b", "SLR Magic"),
    (r"\bhandevision\b", "HandeVision"),
    (r"\blensbaby\b", "Lensbaby"),
    (r"\bschneider\b", "Schneider"),
    (r"\bbower\b", "Bower"),
    (r"\bmoment\b", "Moment"),
    (r"\bhelios\b", "Helios"),
    (r"\bmamiya\b", "Mamiya"),
    (r"\bminolta\b", "Minolta"),
    (r"\b(?:nikon|nikkor)\b", "Nikon"),
    (r"\bcanon\b", "Canon"),
    (r"\bsony\b", "Sony"),
    (r"\bfuji(?:film|non)?\b", "Fujifilm"),
    (r"\b(?:olympus|om\s+system|om\s+digital|zuiko)\b", "OM / Olympus"),
    (r"\b(?:panasonic|lumix)\b", "Panasonic"),
    (r"\bleica\b", "Leica"),
    (r"\bpentax\b", "Pentax"),
    (r"\bricoh\b", "Ricoh"),
    (r"\bhasselblad\b", "Hasselblad"),
    (r"\bphase\s+one\b", "Phase One"),
    (r"\bsamsung\b", "Samsung"),
    (r"\bdji\b", "DJI"),
    (r"\bgopro\b", "GoPro"),
    (r"\binsta360\b", "Insta360"),
    (r"\bapple\b", "Apple"),
)


def _normalize_make_label(raw_make: str) -> str:
    """Normaliza nombres de fabricante ('NIKON CORPORATION' -> 'Nikon') para agrupar en UI."""
    s = (raw_make or "").strip()
    if not s:
        return "Otros"
    low = s.lower()
    for pattern, label in _LENS_BRAND_PATTERNS:
        if re.search(pattern, low):
            return label
    return s.split()[0].capitalize()


def _extract_lens_brand(item: dict) -> str:
    """Extrae la marca real del objetivo (Irix, Samyang, Sigma, Viltrox, etc.) antes que la montura."""
    lens_name = (item.get("lens_name") or "").lower()
    for pattern, label in _LENS_BRAND_PATTERNS:
        if re.search(pattern, lens_name):
            return label

    # En ACR, la subcarpeta inmediata bajo `LensProfiles/1.0/<Marca>/` suele ser el fabricante real
    path_str = item.get("path") or ""
    if path_str:
        parts = Path(path_str).parts
        for idx, part in enumerate(parts):
            if part == "1.0" and idx + 1 < len(parts) - 1:
                folder_brand = parts[idx + 1]
                if folder_brand.lower() not in {"thirdparty", "custom"}:
                    return _normalize_make_label(folder_brand)

    return _normalize_make_label(item.get("camera_make", ""))


def _source_label(source: str, short: bool = False) -> str:
    if source == "lcp_local":
        return "Local" if short else ".lcp local"
    if source == "lensfun":
        return "Lensfun"
    return "ACR"


class _LensfunDownloadThread(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(int)
    failed = Signal(str)

    def __init__(self, target_dir=None, parent=None) -> None:
        super().__init__(parent)
        self._target_dir = target_dir

    def run(self) -> None:
        try:
            count = download_lensfun_db(
                target_dir=self._target_dir,
                progress_cb=lambda dl, tot: self.progress.emit(dl, tot),
            )
            self.finished_ok.emit(count)
        except Exception as exc:
            self.failed.emit(str(exc))


class LensProfileWidget(QWidget):
    """Panel compacto de selección, filtrado por fabricante, importación y vista previa óptica."""

    config_changed = Signal()
    apply_requested = Signal(dict)
    preview_toggled = Signal(bool)
    lock_state_changed = Signal(bool, str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        show_apply_button: bool = False,
        show_preview_button: bool = False,
        manager: Optional[LensProfileManager] = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager or get_shared_lens_manager()
        self._indexed_loaded = False
        self._has_master_flat = False
        self._already_corrected = False
        self._locked_profile_name = ""
        self._last_exif = OpticalExifMetadata()
        self._auto_profile: Optional[LensCorrectionProfile] = None
        self._active_profile: Optional[LensCorrectionProfile] = None
        self._show_apply_button = show_apply_button
        self._show_preview_button = show_preview_button
        self._all_items: list[dict] = []
        self._dl_thread: Optional[_LensfunDownloadThread] = None

        self._build_ui()
        self._refresh_ui_state()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Fila principal: checkbox
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.chk_enable = QCheckBox("Corregir distorsión geométrica")
        self.chk_enable.toggled.connect(self._on_setting_changed)
        top_row.addWidget(self.chk_enable)
        top_row.addStretch()
        layout.addLayout(top_row)

        self.lbl_status = QLabel("Perfil: Sin tomas cargadas")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        layout.addWidget(self.lbl_status)

        # Filtro por fabricante + botón importar .lcp
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        lbl_make = QLabel("Fabricante:")
        lbl_make.setStyleSheet("font-size: 12px;")
        filter_row.addWidget(lbl_make)

        self.combo_make = QComboBox()
        self.combo_make.setMinimumWidth(100)
        self.combo_make.currentIndexChanged.connect(self._on_make_changed)
        filter_row.addWidget(self.combo_make, 1)

        self.btn_import = QPushButton("+ Importar .lcp")
        self.btn_import.setToolTip("Importa un perfil oficial .lcp a ~/.astroloom/lens_profiles/")
        self.btn_import.clicked.connect(self._on_import_clicked)
        filter_row.addWidget(self.btn_import)

        self.btn_refresh = QPushButton("Refrescar")
        self.btn_refresh.setToolTip("Reescanea las carpetas locales, ACR y Lensfun")
        self.btn_refresh.clicked.connect(self._on_refresh_clicked)
        filter_row.addWidget(self.btn_refresh)

        self.btn_lensfun = QPushButton("↓ Lensfun")
        self.btn_lensfun.setToolTip(
            "Descarga o actualiza la base de datos XML oficial de Lensfun en lens_profiles/lensfun/"
        )
        self.btn_lensfun.clicked.connect(self._on_download_lensfun_clicked)
        filter_row.addWidget(self.btn_lensfun)
        layout.addLayout(filter_row)

        # Selector de objetivo filtrado (con búsqueda editable y lista amplia)
        self.combo_profile = QComboBox()
        self.combo_profile.setMinimumWidth(160)
        self.combo_profile.setMaxVisibleItems(20)
        self.combo_profile.setEditable(True)
        self.combo_profile.setInsertPolicy(QComboBox.NoInsert)
        if self.combo_profile.completer() is not None:
            self.combo_profile.completer().setFilterMode(Qt.MatchContains)
            self.combo_profile.completer().setCaseSensitivity(Qt.CaseInsensitive)
        self.combo_profile.currentIndexChanged.connect(self._on_combo_changed)
        layout.addWidget(self.combo_profile)

        # Opciones avanzadas
        self.chk_tca = QCheckBox("Corregir aberración cromática lateral (TCA)")
        self.chk_tca.setChecked(True)
        self.chk_tca.toggled.connect(self._on_setting_changed)
        layout.addWidget(self.chk_tca)

        self.chk_vignette = QCheckBox("Aplicar viñeteo del perfil")
        self.chk_vignette.setChecked(False)
        self.chk_vignette.toggled.connect(self._on_setting_changed)
        layout.addWidget(self.chk_vignette)

        self.chk_autocrop = QCheckBox("Recorte automático de bordes (Auto-Crop)")
        self.chk_autocrop.setChecked(True)
        self.chk_autocrop.toggled.connect(self._on_setting_changed)
        layout.addWidget(self.chk_autocrop)

        # Botones de acción (Previsualizar / Aplicar)
        if self._show_preview_button or self._show_apply_button:
            btn_row = QHBoxLayout()
            btn_row.setSpacing(6)
            self.btn_preview: Optional[QPushButton] = None
            self.btn_apply: Optional[QPushButton] = None

            if self._show_preview_button:
                self.btn_preview = QPushButton("Previsualizar")
                self.btn_preview.setCheckable(True)
                self.btn_preview.setStyleSheet(
                    "QPushButton:checked {"
                    f"  background-color: {ACCENT_COBALT_PRESSED};"
                    f"  color: {ON_PRIMARY};"
                    f"  border: 1px solid {STATUS_INFO};"
                    "  font-weight: bold;"
                    "}"
                )
                self.btn_preview.setToolTip("Muestra una vista previa rápida con/sin corrección óptica")
                self.btn_preview.toggled.connect(self._on_preview_btn_toggled)
                btn_row.addWidget(self.btn_preview)

            if self._show_apply_button:
                self.btn_apply = QPushButton("Aplicar corrección óptica")
                self.btn_apply.clicked.connect(self._on_apply_clicked)
                btn_row.addWidget(self.btn_apply, 1)

            layout.addLayout(btn_row)
        else:
            self.btn_preview = None
            self.btn_apply = None

    def _ensure_indexed(self) -> None:
        if not self._indexed_loaded:
            self._all_items = self._manager.list_available_profiles()
            self._populate_makes()
            self._populate_combo()
            self._indexed_loaded = True

    def _populate_makes(self, prefer_make: str = "") -> None:
        self.combo_make.blockSignals(True)
        self.combo_make.clear()
        self.combo_make.addItem("Todos", userData="ALL")

        makes = sorted({_extract_lens_brand(it) for it in self._all_items})
        for mk in makes:
            self.combo_make.addItem(mk, userData=mk)

        if prefer_make:
            norm_pref = _normalize_make_label(prefer_make)
            idx = self.combo_make.findData(norm_pref)
            if idx >= 0:
                self.combo_make.setCurrentIndex(idx)
        self.combo_make.blockSignals(False)

    def _populate_combo(self, select_path: Optional[str] = None) -> None:
        self.combo_profile.blockSignals(True)
        self.combo_profile.clear()

        if self._auto_profile is not None:
            src_lbl = _source_label(self._auto_profile.source, short=False)
            self.combo_profile.addItem(
                f"Auto: {self._auto_profile.lens_name} ({src_lbl})",
                userData={
                    "mode": "auto",
                    "path": self._auto_profile.lcp_path,
                    "source": self._auto_profile.source,
                    "lens_name": self._auto_profile.lens_name,
                },
            )
        else:
            self.combo_profile.addItem("Auto: (No encontrado)", userData={"mode": "none", "path": None})

        selected_make = self.combo_make.currentData() or "ALL"
        for item in self._all_items:
            if selected_make != "ALL" and _extract_lens_brand(item) != selected_make:
                continue
            src_tag = _source_label(item["source"], short=True)
            label = f"[{src_tag}] {item['lens_name']}"
            if item.get("camera_make") and item["source"] != "lensfun":
                label += f" ({_normalize_make_label(item['camera_make'])})"
            self.combo_profile.addItem(
                label,
                userData={
                    "mode": "manual",
                    "path": item["path"],
                    "source": item["source"],
                    "lens_name": item["lens_name"],
                },
            )

        if select_path:
            for idx in range(1, self.combo_profile.count()):
                data = self.combo_profile.itemData(idx)
                if data and data.get("path") == select_path:
                    self.combo_profile.setCurrentIndex(idx)
                    break

        self.combo_profile.blockSignals(False)

    def _apply_detected_profile(self, prof: object, exif: object) -> None:
        """Aplica en el hilo UI el perfil y EXIF resueltos para una imagen."""
        self._last_exif = exif
        self._auto_profile = prof
        self._active_profile = prof
        # Si no hay perfil auto, prefiltrar por fabricante de la cámara para facilitar búsqueda manual
        self._populate_makes(prefer_make="" if prof is not None else exif.make)
        self._populate_combo()
        if prof is not None:
            self.combo_profile.setCurrentIndex(0)
        if self.btn_preview is not None and self.btn_preview.isChecked():
            self.btn_preview.setChecked(False)
        self._refresh_ui_state()
        self.config_changed.emit()

    def detect_from_image(self, filepath: str) -> None:
        """Detecta automáticamente el perfil óptico a partir de los metadatos de `filepath`."""
        self._ensure_indexed()
        prof, exif = self._manager.resolve_for_image(filepath)
        self._apply_detected_profile(prof, exif)

    def detect_from_image_async(self, filepath: str) -> None:
        """Versión no bloqueante de `detect_from_image`: indexa y resuelve EXIF/LCP fuera del hilo UI."""
        if not filepath:
            return
        from gui.base_worker import run_latest_wins

        def _work():
            items = self._manager.list_available_profiles() if not self._indexed_loaded else None
            prof, exif = self._manager.resolve_for_image(filepath)
            return items, prof, exif

        def _ok(res):
            items, prof, exif = res
            if items is not None:
                self._all_items = items
                self._indexed_loaded = True
            self._apply_detected_profile(prof, exif)

        run_latest_wins(self, "lens_detect", _work, _ok, lambda _err: None)

    def set_has_master_flat(self, has_flat: bool) -> None:
        """Bloquea el viñeteo del perfil cuando hay un Master Flat activo."""
        self._has_master_flat = bool(has_flat)
        if self._has_master_flat and self.chk_vignette.isChecked():
            self.chk_vignette.blockSignals(True)
            self.chk_vignette.setChecked(False)
            self.chk_vignette.blockSignals(False)
        self._refresh_ui_state()
        self.config_changed.emit()

    def set_already_corrected(self, corrected: bool, profile_name: str = "") -> None:
        """Bloquea la corrección en Revelador/Panorámicas si ya se aplicó en Stacker."""
        self._already_corrected = bool(corrected)
        self._locked_profile_name = profile_name or ""
        if self._already_corrected:
            self.chk_enable.blockSignals(True)
            self.chk_enable.setChecked(False)
            self.chk_enable.blockSignals(False)
            if self.btn_preview is not None and self.btn_preview.isChecked():
                self.btn_preview.blockSignals(True)
                self.btn_preview.setChecked(False)
                self.btn_preview.setText("Previsualizar")
                self.btn_preview.blockSignals(False)
        self._refresh_ui_state()
        self.lock_state_changed.emit(self._already_corrected, self._locked_profile_name)

    def _on_preview_btn_toggled(self, checked: bool) -> None:
        if self.btn_preview is not None:
            self.btn_preview.setText("Vista previa ACTIVA" if checked else "Previsualizar")
        self.preview_toggled.emit(checked)

    def reset(self) -> None:
        """Restablece el widget al estado inicial sin tomas ni perfil activo."""
        self._has_master_flat = False
        self._already_corrected = False
        self._locked_profile_name = ""
        self._last_exif = OpticalExifMetadata()
        self._auto_profile = None
        self._active_profile = None

        for chk, default in (
            (self.chk_enable, False),
            (self.chk_tca, True),
            (self.chk_vignette, False),
            (self.chk_autocrop, True),
        ):
            chk.blockSignals(True)
            chk.setChecked(default)
            chk.blockSignals(False)

        if self.btn_preview is not None:
            was_checked = self.btn_preview.isChecked()
            self.btn_preview.blockSignals(True)
            self.btn_preview.setChecked(False)
            self.btn_preview.setText("Previsualizar")
            self.btn_preview.blockSignals(False)
            if was_checked:
                self.preview_toggled.emit(False)

        if self._indexed_loaded:
            self._populate_makes()
            self._populate_combo()

        self._refresh_ui_state()
        self.lock_state_changed.emit(False, "")

    def _on_make_changed(self, _idx: int) -> None:
        self._ensure_indexed()
        self._populate_combo()

    def _on_combo_changed(self, idx: int) -> None:
        data = self.combo_profile.itemData(idx)
        if not data or data.get("mode") == "none":
            self._active_profile = None
        elif data.get("mode") == "auto":
            self._active_profile = self._auto_profile
        else:
            path = data.get("path")
            src = data.get("source", "lcp_local")
            lens_name = data.get("lens_name")
            self._active_profile = None
            if path:
                try:
                    if src == "lensfun":
                        entries = parse_lensfun_file(path, lens_name_filter=lens_name)
                    else:
                        entries = parse_lcp_file(path, source=src)
                    self._active_profile = select_best_profile_entry(entries, self._last_exif)
                    if self._active_profile and src == "lensfun" and self._last_exif.sensor_crop_factor > 0:
                        self._active_profile.sensor_crop_factor = self._last_exif.sensor_crop_factor
                except Exception:
                    self._active_profile = None
        self._refresh_ui_state()
        self.config_changed.emit()

    def _on_import_clicked(self) -> None:
        self._ensure_indexed()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Importar perfil de lente (.lcp)",
            "",
            "Lens Profile (*.lcp);;Todos (*.*)",
        )
        if not path:
            return
        try:
            dst = self._manager.import_lcp(path)
            self._all_items = self._manager.list_available_profiles()
            self._populate_makes()
            self._populate_combo(select_path=str(dst))
            self._on_combo_changed(self.combo_profile.currentIndex())
        except Exception as exc:
            QMessageBox.warning(self, "Error al importar .lcp", str(exc))

    def _on_setting_changed(self, *_args) -> None:
        self._refresh_ui_state()
        self.config_changed.emit()
        if self.btn_preview is not None and self.btn_preview.isChecked():
            self.preview_toggled.emit(True)

    def _on_apply_clicked(self) -> None:
        cfg = self.build_lens_config()
        if cfg is not None:
            self.apply_requested.emit(cfg)

    def _refresh_ui_state(self) -> None:
        if self._already_corrected:
            self.chk_enable.setEnabled(False)
            self.combo_make.setEnabled(False)
            self.combo_profile.setEnabled(False)
            self.btn_import.setEnabled(False)
            self.chk_tca.setEnabled(False)
            self.chk_vignette.setEnabled(False)
            self.chk_autocrop.setEnabled(False)
            if self.btn_preview is not None:
                self.btn_preview.setEnabled(False)
            if self.btn_apply is not None:
                self.btn_apply.setEnabled(False)
            prof_txt = f" ({self._locked_profile_name})" if self._locked_profile_name else ""
            self.lbl_status.setText(f"Geometría ya aplicada en Stacker{prof_txt}")
            return

        self.combo_make.setEnabled(True)
        self.combo_profile.setEnabled(True)
        self.btn_import.setEnabled(True)

        has_prof = self._active_profile is not None
        self.chk_enable.setEnabled(has_prof)
        if not has_prof and self.chk_enable.isChecked():
            self.chk_enable.blockSignals(True)
            self.chk_enable.setChecked(False)
            self.chk_enable.blockSignals(False)

        if has_prof:
            p = self._active_profile
            src_txt = _source_label(p.source, short=False)
            self.lbl_status.setText(f"Perfil activo: {p.lens_name} ({src_txt})")
            self.chk_enable.setToolTip("")
        else:
            lens_hint = self._last_exif.lens_model or "este objetivo"
            lf_hint = "" if has_lensfun_db(self._manager.lensfun_dir) else " (pulsa '↓ Lensfun' para bajar la BD)"
            self.lbl_status.setText(f"Perfil: No encontrado{lf_hint}")
            self.chk_enable.setToolTip(
                f"Sin perfil óptico disponible para {lens_hint}. "
                "Puedes importar un archivo .lcp, descargar Lensfun o seleccionarlo manualmente."
            )

        active = has_prof and self.chk_enable.isChecked()
        has_tca = bool(has_prof and (self._active_profile.tca_red or self._active_profile.tca_blue))
        self.chk_tca.setEnabled(active and has_tca)
        self.chk_autocrop.setEnabled(active)

        has_vig = bool(has_prof and self._active_profile.vignette_coeffs is not None)
        if self._has_master_flat:
            self.chk_vignette.setEnabled(False)
            self.chk_vignette.setText("Aplicar viñeteo (Desactivado: Master Flat activo)")
        else:
            self.chk_vignette.setEnabled(active and has_vig)
            self.chk_vignette.setText("Aplicar viñeteo del perfil")

        if self.btn_preview is not None:
            self.btn_preview.setEnabled(active)
            if not active and self.btn_preview.isChecked():
                self.btn_preview.blockSignals(True)
                self.btn_preview.setChecked(False)
                self.btn_preview.setText("Previsualizar")
                self.btn_preview.blockSignals(False)
                self.preview_toggled.emit(False)

        if self.btn_apply is not None:
            self.btn_apply.setEnabled(active)

    def _on_download_lensfun_clicked(self) -> None:
        if self._dl_thread is not None and self._dl_thread.isRunning():
            return
        self.btn_lensfun.setEnabled(False)
        self.lbl_status.setText("Descargando base de datos Lensfun...")
        self._dl_thread = _LensfunDownloadThread(target_dir=self._manager.lensfun_dir, parent=self)
        self._dl_thread.progress.connect(
            lambda dl, _tot: self.lbl_status.setText(f"Descargando Lensfun... ({dl // 1024} KB)")
        )
        self._dl_thread.finished_ok.connect(self._on_lensfun_downloaded)
        self._dl_thread.failed.connect(self._on_lensfun_download_failed)
        self._dl_thread.start()

    def _on_lensfun_downloaded(self, xml_count: int) -> None:
        self.btn_lensfun.setEnabled(True)
        self._on_refresh_clicked()
        if self._active_profile is None:
            self.lbl_status.setText(f"Lensfun listo ({xml_count} XML). Perfil: No encontrado")

    def _on_lensfun_download_failed(self, err: str) -> None:
        self.btn_lensfun.setEnabled(True)
        self._refresh_ui_state()
        QMessageBox.warning(self, "Error al descargar Lensfun", err)

    def _on_refresh_clicked(self) -> None:
        self._manager.refresh_index()
        self._indexed_loaded = False
        self._ensure_indexed()
        if self._last_exif.lens_model or self._last_exif.model:
            self._auto_profile = self._manager.resolve_for_exif(self._last_exif)
            if self._active_profile is None and self._auto_profile is not None:
                self._active_profile = self._auto_profile
            self._populate_makes()
            self._populate_combo()
        self._refresh_ui_state()
        self.config_changed.emit()

    def build_lens_config(self) -> Optional[dict]:
        """Devuelve el diccionario serializable para Rust/Worker o None si está desactivado."""
        if self._already_corrected or self._active_profile is None or not self.chk_enable.isChecked():
            return None
        return profile_to_grid_config(
            self._active_profile,
            has_master_flat=self._has_master_flat,
            apply_tca=self.chk_tca.isChecked(),
            apply_vignette=self.chk_vignette.isChecked(),
            auto_crop=self.chk_autocrop.isChecked(),
        )

    def get_state(self) -> dict:
        """Serializa el estado del widget para guardarlo en sesiones (.stackloom / .panoloom)."""
        return {
            "enabled": bool(self.chk_enable.isChecked()),
            "tca": bool(self.chk_tca.isChecked()),
            "vignette": bool(self.chk_vignette.isChecked()),
            "auto_crop": bool(self.chk_autocrop.isChecked()),
            "profile_path": str(self._active_profile.lcp_path) if self._active_profile else "",
            "lens_name": str(self._active_profile.lens_name) if self._active_profile else "",
            "already_corrected": bool(self._already_corrected),
            "locked_profile_name": str(self._locked_profile_name),
        }

    def set_state(self, state: Optional[dict]) -> None:
        """Restaura el estado del widget desde una sesión guardada."""
        if not isinstance(state, dict):
            return
        self._ensure_indexed()
        target_path = str(state.get("profile_path", "") or "")
        target_lens = str(state.get("lens_name", "") or "")
        if target_path:
            for idx in range(self.combo_profile.count()):
                data = self.combo_profile.itemData(idx)
                if not isinstance(data, dict) or data.get("path") != target_path:
                    continue
                if data.get("source") == "lensfun" and target_lens and data.get("lens_name") != target_lens:
                    continue
                self.combo_profile.blockSignals(True)
                self.combo_profile.setCurrentIndex(idx)
                self.combo_profile.blockSignals(False)
                self._on_combo_changed(idx)
                break

        for chk, key, default in (
            (self.chk_enable, "enabled", False),
            (self.chk_tca, "tca", True),
            (self.chk_vignette, "vignette", False),
            (self.chk_autocrop, "auto_crop", True),
        ):
            chk.blockSignals(True)
            chk.setChecked(bool(state.get(key, default)))
            chk.blockSignals(False)

        self.set_already_corrected(
            bool(state.get("already_corrected", False)),
            str(state.get("locked_profile_name", "") or ""),
        )
