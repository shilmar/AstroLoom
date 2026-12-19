# gui/dialog_web_export.py
"""
gui/dialog_web_export.py - Diálogo modal de exportación optimizada para Web y Redes Sociales.

Diseñado para astrofotografía y paisaje nocturno:
- Soporte síncrono o asíncrono en segundo plano (renderizado de capas multirresolución sin congelar la UI).
- Conversión a espacio sRGB 8-bit con dithering triangular para evitar banding en cielos oscuros.
- Submuestreo cromático 4:4:4 en JPEG (conserva el color puntual en estrellas rojas/azules).
- Soporte para WebP de alta compresión.
- Micro-enfoque de salida opcional (Unsharp Mask) calibrado para estrellas y detalles terrestres.
- Reescalado Lanczos de alta fidelidad.
- Estimación de peso en disco en tiempo real con debounce.
- Incrustación de perfil ICC sRGB y conservación de metadatos EXIF.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageFile, ImageFilter, ImageOps
from PySide6.QtCore import QMetaMethod, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.config_manager import get_config_val
from core.icc_manager import convert_colorspace, get_icc_profile_bytes
from gui.icons import get_icon
from gui.theme import (
    BG_CARD,
    BG_PANEL,
    BORDER_BASE,
    ON_PRIMARY,
    STATUS_ERROR,
    STATUS_INFO,
    STYLE_RUN_IDLE,
    STYLE_SECONDARY_BTN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

# Evitar 'broken data stream / Suspension not allowed here' en Pillow al codificar JPEG progresivo de alto detalle
ImageFile.MAXBLOCK = max(getattr(ImageFile, "MAXBLOCK", 65536), 16 * 1024 * 1024)


def extract_exif_bytes(filepath: str) -> Optional[bytes]:
    """Extrae los bytes binarios de metadatos EXIF originales desde un archivo de imagen."""
    if not filepath or not os.path.isfile(filepath):
        return None
    try:
        with Image.open(filepath) as img:
            return img.info.get("exif")
    except Exception:
        return None


def normalize_to_uint8_rgb(raw_buf: np.ndarray, source_colorspace: str = "srgb") -> np.ndarray:
    """Normaliza cualquier buffer numérico a un array uint8 RGB de 3 canales con dithering."""
    # 1. Asegurar formato 3 canales
    if raw_buf.ndim == 2:
        raw_buf = np.repeat(raw_buf[..., np.newaxis], 3, axis=2)
    elif raw_buf.ndim == 3 and raw_buf.shape[2] == 4:
        raw_buf = raw_buf[..., :3]

    # 2. Conversión cromática a sRGB si procede
    if source_colorspace and source_colorspace.lower() != "srgb":
        try:
            raw_buf = convert_colorspace(raw_buf, source_colorspace, "srgb")
        except Exception:
            pass

    # 3. Cuantización a uint8 con dithering si viene en float
    if np.issubdtype(raw_buf.dtype, np.floating):
        buf_clipped = np.clip(raw_buf, 0.0, 1.0).astype(np.float32)
        noise = np.random.default_rng().random(buf_clipped.shape, dtype=np.float32)
        noise -= 0.5
        noise *= (1.0 / 255.0)
        buf_clipped += noise
        buf_clipped *= 255.0
        buf_clipped += 0.5
        return np.clip(buf_clipped, 0.0, 255.0).astype(np.uint8)
    elif raw_buf.dtype == np.uint16:
        return (np.clip(raw_buf, 0, 65535) >> 8).astype(np.uint8)
    else:
        return np.ascontiguousarray(raw_buf, dtype=np.uint8)


def _bin_downsample(buf: np.ndarray, factor: int, target_w: int, target_h: int) -> np.ndarray:
    """Reduce resolución por promediado exacto de bloques factor×factor sin interpolación cruzada."""
    area = factor * factor
    cropped = buf[: target_h * factor, : target_w * factor]
    blocks = cropped.reshape(target_h, factor, target_w, factor, 3)
    return ((blocks.astype(np.uint16).sum(axis=(1, 3)) + (area // 2)) // area).astype(np.uint8)


def build_split_comparison_image(
    before_img: Image.Image,
    after_img: Image.Image,
    orientation: str = "vertical",
    draw_divider: bool = True,
) -> Image.Image:
    """Compone una comparativa 50/50 (Antes/Después) con línea divisoria opcional."""
    if before_img.size != after_img.size:
        before_img = before_img.resize(after_img.size, resample=Image.Resampling.LANCZOS)

    arr_b = np.asarray(before_img.convert("RGB"), dtype=np.uint8).copy()
    arr_a = np.asarray(after_img.convert("RGB"), dtype=np.uint8)
    h, w = arr_a.shape[:2]

    if orientation == "horizontal":
        mid = h // 2
        arr_b[mid:, :] = arr_a[mid:, :]
        if draw_divider and h >= 4:
            y0 = max(0, mid - 1)
            y1 = min(h, mid + 1)
            arr_b[y0:y1, :] = (arr_b[y0:y1, :].astype(np.uint16) * 51 + 245 * 204) // 255
    else:
        mid = w // 2
        arr_b[:, mid:] = arr_a[:, mid:]
        if draw_divider and w >= 4:
            x0 = max(0, mid - 1)
            x1 = min(w, mid + 1)
            arr_b[:, x0:x1] = (arr_b[:, x0:x1].astype(np.uint16) * 51 + 245 * 204) // 255

    return Image.fromarray(arr_b, mode="RGB")


def load_external_compare_image(filepath: str, source_colorspace: str = "srgb") -> np.ndarray:
    """Carga una imagen externa (RAW/FITS/TIFF/JPEG/PNG) como uint8 sRGB estirada si es lineal."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        with Image.open(filepath) as img:
            img_rgb = ImageOps.exif_transpose(img).convert("RGB")
            return np.ascontiguousarray(np.asarray(img_rgb, dtype=np.uint8))

    from core.stacking import load_image_as_float32
    from core.stretch import auto_statistical_stretch

    arr = load_image_as_float32(filepath, color_space=source_colorspace)
    if arr is None:
        raise RuntimeError(f"No se pudo decodificar la imagen: {os.path.basename(filepath)}")
    if float(np.median(arr[::8, ::8])) < 0.08:
        arr, _, _ = auto_statistical_stretch(arr)
    return normalize_to_uint8_rgb(arr, source_colorspace="srgb")


def _format_size_kb(size_kb: float) -> str:
    if size_kb >= 1024:
        return f"~{size_kb / 1024.0:.2f} MB"
    return f"~{size_kb:.0f} KB"


# Mantiene vivos los QThread cancelados hasta que terminen su ejecución nativa
# para evitar el abort fatal de Qt ("QThread: Destroyed while thread is still running").
_DETACHED_WEB_WORKERS: set["WebExportWorker"] = set()


class WebExportWorker(QThread):
    """Hilo en segundo plano para renderizar y normalizar la composición a máxima resolución sin bloquear la UI."""
    finished_render = Signal(object)
    failed_render = Signal(str)

    def __init__(
        self,
        render_fn: Callable[[], Optional[np.ndarray]],
        parent: Optional[QObject] = None,
        source_colorspace: Optional[str] = None,
    ):
        super().__init__(parent)
        self._render_fn = render_fn
        self._source_colorspace = source_colorspace
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def run(self) -> None:
        try:
            res = self._render_fn()
            if res is not None and self._source_colorspace is not None and not self._is_cancelled:
                res = normalize_to_uint8_rgb(res, self._source_colorspace)
            if not self._is_cancelled:
                self.finished_render.emit(res)
        except Exception as e:
            if not self._is_cancelled:
                self.failed_render.emit(str(e))


class WebExportDialog(QDialog):
    """
    Diálogo modal reutilizable para exportación optimizada a Web y Redes Sociales.
    Soporta generación asíncrona de la imagen en segundo plano con apertura instantánea de la UI.
    """

    def __init__(
        self,
        image_buffer: Optional[Union[np.ndarray, Callable[[], Optional[np.ndarray]]]] = None,
        render_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        initial_dimensions: Optional[Tuple[int, int]] = None,
        default_filename: str = "astroloom_web",
        exif_bytes: Optional[bytes] = None,
        source_colorspace: str = "srgb",
        compare_variants: Optional[Dict[str, Dict[str, Any]]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Exportar para Web / Redes Sociales")
        self.setMinimumWidth(460)
        self.setModal(True)
        self.setWindowIcon(get_icon("globe", size=16))

        self._source_colorspace = source_colorspace
        self._default_filename = default_filename or "astroloom_web"
        self._exif_bytes = exif_bytes
        self._updating_dims = False
        self._worker: Optional[WebExportWorker] = None
        self._compare_worker: Optional[WebExportWorker] = None
        self._base_8bit: Optional[np.ndarray] = None
        self._compare_variants: Dict[str, Dict[str, Any]] = dict(compare_variants or {})
        self._variant_cache: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}
        self._external_compare_path: Optional[str] = None
        self._pending_compare_key: Optional[str] = None

        # Si image_buffer es una función invocable, tratarlo como render_fn
        if callable(image_buffer):
            render_fn = image_buffer
            image_buffer = None

        # Determinar si la imagen ya está disponible o requiere preparación/renderizado asíncrono
        if image_buffer is not None:
            self._orig_h, self._orig_w = int(image_buffer.shape[0]), int(image_buffer.shape[1])
            needs_async_norm = (
                image_buffer.dtype != np.uint8
                or (self._source_colorspace and self._source_colorspace.lower() != "srgb")
            ) and (self._orig_h * self._orig_w > 4_000_000)
            if needs_async_norm:
                buf_ref = image_buffer
                render_fn = lambda: buf_ref
                self._is_rendering = True
            else:
                self._base_8bit = normalize_to_uint8_rgb(image_buffer, self._source_colorspace)
                self._orig_h, self._orig_w = self._base_8bit.shape[:2]
                self._is_rendering = False
        else:
            self._is_rendering = bool(render_fn is not None)
            if initial_dimensions and len(initial_dimensions) == 2:
                self._orig_w, self._orig_h = int(initial_dimensions[0]), int(initial_dimensions[1])
            else:
                self._orig_w, self._orig_h = (2048, 1365)

        self._aspect_ratio = self._orig_w / max(1, self._orig_h)

        # Timer debounce para estimación de peso en tiempo real (180 ms)
        self._estimate_timer = QTimer(self)
        self._estimate_timer.setSingleShot(True)
        self._estimate_timer.setInterval(180)
        self._estimate_timer.timeout.connect(self._update_size_estimate)

        self._init_ui()
        self._connect_signals()
        self._on_preset_changed(self.combo_preset.currentIndex())

        # Si se especificó función de renderizado asíncrono, lanzarla en segundo plano
        if self._is_rendering and render_fn is not None:
            self.btn_export.setEnabled(False)
            self.lbl_estimate.setText("Componiendo imagen a máxima resolución...")
            self.lbl_estimate.setStyleSheet(f"font-weight: bold; color: {STATUS_INFO}; font-size: 12px;")
            self.progress_bar.setVisible(True)

            self._worker = WebExportWorker(render_fn, self, source_colorspace=self._source_colorspace)
            self._worker.finished_render.connect(self._on_render_finished)
            self._worker.failed_render.connect(self._on_render_failed)
            self._worker.start()
        elif self._base_8bit is not None:
            self._schedule_estimate()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(12)

        # --- Bloque 1: Dimensiones y Escalado ---
        grp_size = QGroupBox("Dimensiones y Reescalado")
        form_size = QFormLayout(grp_size)
        form_size.setSpacing(8)

        self.combo_preset = QComboBox()
        self.combo_preset.addItem("", "orig")
        self.combo_preset.addItem("", "bin_2")
        self.combo_preset.addItem("", "bin_4")
        self.combo_preset.addItem("4K UHD (3840 px lado largo)", 3840)
        self.combo_preset.addItem("Web / Portfolio (2048 px lado largo)", 2048)
        self.combo_preset.addItem("Full HD (1920 px lado largo)", 1920)
        self.combo_preset.addItem("Instagram / Vertical (1350 px lado largo)", 1350)
        self.combo_preset.addItem("Personalizado...", "custom")
        self._refresh_preset_labels()
        default_idx = self.combo_preset.findData(2048)
        self.combo_preset.setCurrentIndex(default_idx if default_idx >= 0 else 0)

        dim_layout = QHBoxLayout()
        self.spin_width = QSpinBox()
        self.spin_width.setRange(1, max(self._orig_w, 16384))
        self.spin_width.setSuffix(" px")

        self.spin_height = QSpinBox()
        self.spin_height.setRange(1, max(self._orig_h, 16384))
        self.spin_height.setSuffix(" px")

        dim_layout.addWidget(QLabel("Ancho:"))
        dim_layout.addWidget(self.spin_width)
        dim_layout.addSpacing(10)
        dim_layout.addWidget(QLabel("Alto:"))
        dim_layout.addWidget(self.spin_height)

        self.combo_sharpen = QComboBox()
        self.combo_sharpen.addItem("Ninguno", 0)
        self.combo_sharpen.addItem("Suave (Estrellas puntuales y cielo)", 1)
        self.combo_sharpen.addItem("Medio (Detalles de paisaje y textura)", 2)
        self.combo_sharpen.setCurrentIndex(1)

        form_size.addRow("Preset:", self.combo_preset)
        form_size.addRow("Resolución:", dim_layout)
        form_size.addRow("Enfoque salida:", self.combo_sharpen)
        main_layout.addWidget(grp_size)

        # --- Bloque 2: Formato y Compresión ---
        grp_comp = QGroupBox("Formato y Calidad")
        form_comp = QFormLayout(grp_comp)
        form_comp.setSpacing(8)

        self.combo_format = QComboBox()
        self.combo_format.addItem("JPEG (.jpg) — Compatibilidad universal", "JPEG")
        self.combo_format.addItem("WebP (.webp) — Menor peso / Alta fidelidad", "WEBP")
        self.combo_format.addItem("PNG (.png) — Sin pérdidas / Web", "PNG")

        qual_layout = QHBoxLayout()
        self.slider_quality = QSlider(Qt.Orientation.Horizontal)
        self.slider_quality.setRange(50, 100)
        self.slider_quality.setValue(90)

        self.spin_quality = QSpinBox()
        self.spin_quality.setRange(50, 100)
        self.spin_quality.setValue(90)
        self.spin_quality.setSuffix(" %")

        qual_layout.addWidget(self.slider_quality)
        qual_layout.addWidget(self.spin_quality)

        self.chk_progressive = QCheckBox("JPEG Progresivo + Submuestreo 4:4:4 (mejor color en estrellas)")
        self.chk_progressive.setChecked(True)
        self.chk_progressive.setToolTip(
            "Desactiva la compresión de crominancia estándar 4:2:0 para preservar el color intenso\n"
            "en estrellas individuales pequeñas y nebulosas."
        )

        form_comp.addRow("Formato:", self.combo_format)
        form_comp.addRow("Calidad:", qual_layout)
        form_comp.addRow("", self.chk_progressive)
        main_layout.addWidget(grp_comp)

        # --- Bloque 3: Color y Metadatos ---
        grp_meta = QGroupBox("Color y Metadatos")
        vbox_meta = QVBoxLayout(grp_meta)
        vbox_meta.setSpacing(6)

        self.chk_srgb = QCheckBox("Incrustar perfil ICC sRGB IEC61966-2.1")
        self.chk_srgb.setChecked(True)
        self.chk_srgb.setToolTip("Garantiza que navegadores y móviles interpreten los tonos oscuros sin levantar el punto negro.")

        self.chk_keep_exif = QCheckBox("Conservar metadatos EXIF de cámara y exposición")
        has_exif = bool(self._exif_bytes)
        self.chk_keep_exif.setChecked(has_exif)
        self.chk_keep_exif.setEnabled(has_exif)
        if not has_exif:
            self.chk_keep_exif.setToolTip("No se detectaron metadatos EXIF binarios en la imagen cargada.")

        vbox_meta.addWidget(self.chk_srgb)
        vbox_meta.addWidget(self.chk_keep_exif)
        main_layout.addWidget(grp_meta)

        # --- Bloque 4: Comparativa / Redes (Antes/Después y Carrusel) ---
        self.grp_compare = QGroupBox("Comparativa / Redes (Opcional)")
        form_cmp = QFormLayout(self.grp_compare)
        form_cmp.setSpacing(8)

        self.combo_compare_mode = QComboBox()
        self.combo_compare_mode.addItem("Imagen única (Normal)", "single")
        self.combo_compare_mode.addItem("Imagen partida 50/50 (Vertical)", "split_v")
        self.combo_compare_mode.addItem("Imagen partida 50/50 (Horizontal)", "split_h")
        self.combo_compare_mode.addItem("Carrusel de 2 imágenes (Antes + Después)", "carousel")

        src_row = QHBoxLayout()
        src_row.setSpacing(6)
        self.combo_compare_source = QComboBox()
        for key, spec in self._compare_variants.items():
            self.combo_compare_source.addItem(spec.get("label", key), key)
        self.combo_compare_source.addItem("Toma única externa (elegir archivo)...", "external")
        self.combo_compare_source.setEnabled(False)

        self.btn_pick_compare = QPushButton("Elegir...")
        self.btn_pick_compare.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_pick_compare.setVisible(False)

        src_row.addWidget(self.combo_compare_source, stretch=1)
        src_row.addWidget(self.btn_pick_compare)

        self.chk_split_divider = QCheckBox("Línea divisoria 50/50")
        self.chk_split_divider.setChecked(True)
        self.chk_split_divider.setVisible(False)

        form_cmp.addRow("Salida:", self.combo_compare_mode)
        form_cmp.addRow("Comparar:", src_row)
        form_cmp.addRow("", self.chk_split_divider)
        main_layout.addWidget(self.grp_compare)

        # Barra de progreso delgada de actividad para renderizado asíncrono
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        # --- Pie de Diálogo: Estimación de peso y Botones de acción ---
        footer_layout = QHBoxLayout()
        self.lbl_estimate = QLabel("Calculando peso...")
        self.lbl_estimate.setStyleSheet(f"font-weight: bold; color: {STATUS_INFO}; font-size: 12px;")

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.setStyleSheet(STYLE_SECONDARY_BTN)

        self.btn_export = QPushButton("Exportar...")
        self.btn_export.setIcon(get_icon("globe", color=ON_PRIMARY, size=14))
        self.btn_export.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_export.setDefault(True)

        footer_layout.addWidget(self.lbl_estimate)
        footer_layout.addStretch()
        footer_layout.addWidget(self.btn_cancel)
        footer_layout.addWidget(self.btn_export)
        main_layout.addLayout(footer_layout)

    def _connect_signals(self) -> None:
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        self.spin_width.valueChanged.connect(self._on_width_changed)
        self.spin_height.valueChanged.connect(self._on_height_changed)
        self.combo_sharpen.currentIndexChanged.connect(self._schedule_estimate)

        self.combo_format.currentIndexChanged.connect(self._on_format_changed)
        self.slider_quality.valueChanged.connect(self.spin_quality.setValue)
        self.spin_quality.valueChanged.connect(self.slider_quality.setValue)
        self.slider_quality.valueChanged.connect(self._schedule_estimate)
        self.chk_progressive.toggled.connect(self._schedule_estimate)
        self.chk_srgb.toggled.connect(self._schedule_estimate)
        self.chk_keep_exif.toggled.connect(self._schedule_estimate)

        self.combo_compare_mode.currentIndexChanged.connect(self._on_compare_changed)
        self.combo_compare_source.currentIndexChanged.connect(self._on_compare_changed)
        self.btn_pick_compare.clicked.connect(self._on_pick_external_compare)
        self.chk_split_divider.toggled.connect(self._schedule_estimate)

        self.btn_cancel.clicked.connect(self.reject)
        self.btn_export.clicked.connect(self._on_export_clicked)

    def _refresh_preset_labels(self) -> None:
        """Actualiza los textos de presets dependientes de la resolución original."""
        labels = {
            "orig": f"Original (100% — {self._orig_w} × {self._orig_h} px)",
            "bin_2": f"50% sin interpolación (2×2 — {max(1, self._orig_w // 2)} × {max(1, self._orig_h // 2)} px)",
            "bin_4": f"25% sin interpolación (4×4 — {max(1, self._orig_w // 4)} × {max(1, self._orig_h // 4)} px)",
        }
        for key, text in labels.items():
            idx = self.combo_preset.findData(key)
            if idx >= 0:
                self.combo_preset.setItemText(idx, text)

    def _on_render_finished(self, result_image: Optional[np.ndarray]) -> None:
        """Slot llamado cuando el worker asíncrono completa la composición de la imagen."""
        self.progress_bar.setVisible(False)
        if result_image is None:
            self._on_render_failed("El pipeline no devolvió ninguna imagen.")
            return

        if result_image.dtype == np.uint8 and result_image.ndim == 3 and result_image.shape[2] == 3:
            self._base_8bit = result_image
        else:
            self._base_8bit = normalize_to_uint8_rgb(result_image, self._source_colorspace)
        new_h, new_w = self._base_8bit.shape[:2]

        if (new_w, new_h) != (self._orig_w, self._orig_h):
            self._orig_w, self._orig_h = new_w, new_h
            self._aspect_ratio = self._orig_w / max(1, self._orig_h)
            self._refresh_preset_labels()
            self.spin_width.setRange(1, max(self._orig_w, 16384))
            self.spin_height.setRange(1, max(self._orig_h, 16384))
            self._on_preset_changed(self.combo_preset.currentIndex())

        self.lbl_estimate.setStyleSheet(f"font-weight: bold; color: {STATUS_INFO}; font-size: 12px;")
        self._ensure_compare_ready_or_schedule()

    def _on_render_failed(self, error_msg: str) -> None:
        """Slot llamado en caso de error durante la composición asíncrona."""
        self.progress_bar.setVisible(False)
        self.lbl_estimate.setText(f"Error al generar imagen: {error_msg}")
        self.lbl_estimate.setStyleSheet(f"font-weight: bold; color: {STATUS_ERROR}; font-size: 12px;")
        self.btn_export.setEnabled(False)

    def _on_preset_changed(self, index: int) -> None:
        data = self.combo_preset.itemData(index)
        is_custom = (data == "custom")
        self.spin_width.setEnabled(is_custom)
        self.spin_height.setEnabled(is_custom)

        self._updating_dims = True
        if data == "orig":
            self.spin_width.setValue(self._orig_w)
            self.spin_height.setValue(self._orig_h)
        elif data in ("bin_2", "bin_4"):
            factor = 2 if data == "bin_2" else 4
            self.spin_width.setValue(max(1, self._orig_w // factor))
            self.spin_height.setValue(max(1, self._orig_h // factor))
        elif isinstance(data, int):
            long_edge = min(data, max(self._orig_w, self._orig_h))
            if self._orig_w >= self._orig_h:
                new_w = long_edge
                new_h = max(1, round(long_edge / self._aspect_ratio))
            else:
                new_h = long_edge
                new_w = max(1, round(long_edge * self._aspect_ratio))
            self.spin_width.setValue(new_w)
            self.spin_height.setValue(new_h)
        self._updating_dims = False
        self._schedule_estimate()

    def _on_width_changed(self, new_w: int) -> None:
        if self._updating_dims:
            return
        self._updating_dims = True
        self.spin_height.setValue(max(1, round(new_w / self._aspect_ratio)))
        self._updating_dims = False
        self._schedule_estimate()

    def _on_height_changed(self, new_h: int) -> None:
        if self._updating_dims:
            return
        self._updating_dims = True
        self.spin_width.setValue(max(1, round(new_h * self._aspect_ratio)))
        self._updating_dims = False
        self._schedule_estimate()

    def _on_format_changed(self) -> None:
        fmt = self.combo_format.currentData()
        is_jpeg = (fmt == "JPEG")
        is_lossy = (fmt in ("JPEG", "WEBP"))
        self.chk_progressive.setEnabled(is_jpeg)
        self.slider_quality.setEnabled(is_lossy)
        self.spin_quality.setEnabled(is_lossy)
        self._schedule_estimate()

    def _schedule_estimate(self) -> None:
        if self._base_8bit is None:
            self.lbl_estimate.setText("Componiendo imagen a máxima resolución...")
            return
        if not self._is_compare_ready():
            return
        self.lbl_estimate.setText("Calculando peso...")
        self._estimate_timer.start()

    def _is_compare_ready(self) -> bool:
        mode = self.combo_compare_mode.currentData()
        if mode == "single":
            return True
        src_key = self.combo_compare_source.currentData()
        if src_key == "external":
            return bool(self._external_compare_path and src_key in self._variant_cache)
        return src_key in self._variant_cache

    def _on_compare_changed(self) -> None:
        mode = self.combo_compare_mode.currentData()
        is_cmp = (mode != "single")
        is_split = mode in ("split_v", "split_h")
        src_key = self.combo_compare_source.currentData()

        self.combo_compare_source.setEnabled(is_cmp)
        self.btn_pick_compare.setVisible(is_cmp and src_key == "external")
        self.chk_split_divider.setVisible(is_split)

        if not is_cmp:
            self.btn_export.setEnabled(self._base_8bit is not None)
            self._schedule_estimate()
            return

        if src_key == "external" and not self._external_compare_path:
            self.btn_export.setEnabled(False)
            self.lbl_estimate.setText("Elige una imagen externa 'Antes' para comparar.")
            return

        self._ensure_compare_ready_or_schedule()

    def _on_pick_external_compare(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar imagen 'Antes' (toma única)",
            "",
            "Imágenes / RAW (*.nef *.cr2 *.cr3 *.arw *.dng *.tif *.tiff *.fits *.xisf *.jpg *.jpeg *.png *.webp)",
        )
        if not path:
            return
        self._external_compare_path = path
        ext_idx = self.combo_compare_source.findData("external")
        if ext_idx >= 0:
            self.combo_compare_source.setItemText(ext_idx, f"Externa: {os.path.basename(path)}")
        self._variant_cache.pop("external", None)
        self._ensure_compare_ready_or_schedule()

    def _ensure_compare_ready_or_schedule(self) -> None:
        if self._base_8bit is None:
            return
        mode = self.combo_compare_mode.currentData()
        if mode == "single":
            self.btn_export.setEnabled(True)
            self._schedule_estimate()
            return

        src_key = self.combo_compare_source.currentData()
        if src_key in self._variant_cache:
            self.btn_export.setEnabled(True)
            self._schedule_estimate()
            return

        if src_key == "external":
            ext_path = self._external_compare_path
            if not ext_path or not os.path.isfile(ext_path):
                self.btn_export.setEnabled(False)
                self.lbl_estimate.setText("Elige una imagen externa 'Antes' para comparar.")
                return
            render_pair_fn = lambda: (load_external_compare_image(ext_path, self._source_colorspace), None)
        else:
            spec = self._compare_variants.get(src_key, {})
            before_src = spec.get("before")
            after_src = spec.get("after")

            def _resolve(src):
                if src is None:
                    return None
                arr = src() if callable(src) else src
                return normalize_to_uint8_rgb(arr, self._source_colorspace) if arr is not None else None

            if not callable(before_src) and not callable(after_src):
                self._variant_cache[src_key] = (_resolve(before_src), _resolve(after_src))
                self.btn_export.setEnabled(True)
                self._schedule_estimate()
                return
            render_pair_fn = lambda: (_resolve(before_src), _resolve(after_src))

        self._cancel_compare_worker()
        self._pending_compare_key = src_key
        self.btn_export.setEnabled(False)
        self.lbl_estimate.setText("Generando imagen comparativa...")
        self.lbl_estimate.setStyleSheet(f"font-weight: bold; color: {STATUS_INFO}; font-size: 12px;")
        self.progress_bar.setVisible(True)

        self._compare_worker = WebExportWorker(render_pair_fn, self)
        self._compare_worker.finished_render.connect(self._on_compare_render_finished)
        self._compare_worker.failed_render.connect(self._on_render_failed)
        self._compare_worker.start()

    def _on_compare_render_finished(self, pair_res: Any) -> None:
        self.progress_bar.setVisible(False)
        key = self._pending_compare_key
        if key and isinstance(pair_res, tuple) and len(pair_res) == 2:
            b_arr, a_arr = pair_res
            b_8 = normalize_to_uint8_rgb(b_arr, "srgb") if b_arr is not None else None
            a_8 = normalize_to_uint8_rgb(a_arr, "srgb") if a_arr is not None else None
            self._variant_cache[key] = (b_8, a_8)
        self.btn_export.setEnabled(True)
        self._schedule_estimate()

    def _process_8bit_to_pil(self, buf_8bit: np.ndarray) -> Image.Image:
        target_w = self.spin_width.value()
        target_h = self.spin_height.value()
        bh, bw = buf_8bit.shape[:2]

        if (target_w, target_h) == (bw, bh):
            pil_img = Image.fromarray(buf_8bit, mode="RGB")
        else:
            preset_data = self.combo_preset.currentData()
            bin_factor = 2 if preset_data == "bin_2" else (4 if preset_data == "bin_4" else None)
            if bin_factor is None:
                for k in (2, 4):
                    if target_w * k == self._orig_w and target_h * k == self._orig_h:
                        bin_factor = k
                        break

            if (
                bin_factor
                and (bw, bh) == (self._orig_w, self._orig_h)
                and target_w * bin_factor <= bw
                and target_h * bin_factor <= bh
            ):
                # Recorta a múltiplo exacto (solo en bordes si hubo crop impar) para promediado puro sin interpolación
                pil_img = Image.fromarray(_bin_downsample(buf_8bit, bin_factor, target_w, target_h), mode="RGB")
            else:
                pil_img = Image.fromarray(buf_8bit, mode="RGB").resize(
                    (target_w, target_h), resample=Image.Resampling.LANCZOS
                )

        sharpen_level = self.combo_sharpen.currentData()
        if sharpen_level == 1:
            pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=0.8, percent=45, threshold=3))
        elif sharpen_level == 2:
            pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=75, threshold=3))

        return pil_img

    def _get_compare_pair_8bit(self) -> Tuple[np.ndarray, np.ndarray, Tuple[str, str]]:
        assert self._base_8bit is not None
        src_key = self.combo_compare_source.currentData()
        cached = self._variant_cache.get(src_key)
        if not cached:
            raise RuntimeError("La imagen comparativa aún no está lista.")
        before_8, after_8 = cached
        if before_8 is None:
            before_8 = self._base_8bit
        if after_8 is None:
            after_8 = self._base_8bit
        spec = self._compare_variants.get(src_key, {})
        suffixes = spec.get("suffixes", ("_1_antes", "_2_despues"))
        return before_8, after_8, (str(suffixes[0]), str(suffixes[1]))

    def _prepare_export_items(self) -> List[Tuple[str, Image.Image]]:
        if self._base_8bit is None:
            raise RuntimeError("La imagen aún no ha terminado de generarse.")

        mode = self.combo_compare_mode.currentData()
        if mode == "single":
            return [("", self._process_8bit_to_pil(self._base_8bit))]

        before_8, after_8, suffixes = self._get_compare_pair_8bit()
        pil_before = self._process_8bit_to_pil(before_8)
        pil_after = self._process_8bit_to_pil(after_8)

        if mode in ("split_v", "split_h"):
            ori = "horizontal" if mode == "split_h" else "vertical"
            split_pil = build_split_comparison_image(
                pil_before,
                pil_after,
                orientation=ori,
                draw_divider=self.chk_split_divider.isChecked(),
            )
            return [("", split_pil)]

        return [(suffixes[0], pil_before), (suffixes[1], pil_after)]

    def _prepare_pil_image(self) -> Image.Image:
        return self._prepare_export_items()[0][1]

    def _encode_pil_to_bytes(self, pil_img: Image.Image) -> bytes:
        fmt = self.combo_format.currentData()
        quality = self.spin_quality.value()

        save_kwargs = {}

        if fmt == "JPEG":
            save_kwargs["quality"] = quality
            save_kwargs["optimize"] = True
            save_kwargs["progressive"] = self.chk_progressive.isChecked()
            save_kwargs["subsampling"] = 0 if self.chk_progressive.isChecked() else 2
        elif fmt == "WEBP":
            save_kwargs["quality"] = quality
            save_kwargs["method"] = 4
        elif fmt == "PNG":
            save_kwargs["optimize"] = True

        if self.chk_srgb.isChecked():
            try:
                icc_bytes = get_icc_profile_bytes("srgb")
                if icc_bytes:
                    save_kwargs["icc_profile"] = icc_bytes
            except Exception:
                pass

        if self.chk_keep_exif.isChecked() and self._exif_bytes:
            save_kwargs["exif"] = self._exif_bytes

        buffer = io.BytesIO()
        pil_img.save(buffer, format=fmt, **save_kwargs)
        return buffer.getvalue()

    def _encode_to_bytes(self) -> bytes:
        return self._encode_pil_to_bytes(self._prepare_pil_image())

    def _update_size_estimate(self) -> None:
        if self._base_8bit is None or not self._is_compare_ready():
            return
        try:
            items = self._prepare_export_items()
            sizes_kb = [len(self._encode_pil_to_bytes(img)) / 1024.0 for _, img in items]
            w, h = self.spin_width.value(), self.spin_height.value()
            if len(sizes_kb) == 1:
                self.lbl_estimate.setText(f"{_format_size_kb(sizes_kb[0])} ({w} × {h} px)")
            else:
                parts = " + ".join(_format_size_kb(s) for s in sizes_kb)
                self.lbl_estimate.setText(f"{parts} ({len(sizes_kb)} × {w} × {h} px)")
        except Exception:
            self.lbl_estimate.setText("Estimación no disponible")

    def _on_export_clicked(self) -> None:
        if self._base_8bit is None:
            QMessageBox.warning(self, "Espera", "La imagen aún se está componiendo en segundo plano. Por favor, espera.")
            return
        if not self._is_compare_ready():
            QMessageBox.warning(self, "Espera", "La imagen comparativa aún no está lista.")
            return

        fmt = self.combo_format.currentData()
        if fmt == "JPEG":
            ext = ".jpg"
            file_filter = "JPEG (*.jpg *.jpeg)"
        elif fmt == "WEBP":
            ext = ".webp"
            file_filter = "WebP (*.webp)"
        else:
            ext = ".png"
            file_filter = "PNG (*.png)"

        default_dir = get_config_val("export_dir", os.getcwd())
        os.makedirs(default_dir, exist_ok=True)
        suggested = os.path.join(default_dir, f"{self._default_filename}_web{ext}")

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar imagen optimizada para Web / Redes",
            suggested,
            file_filter,
        )
        if not filepath:
            return

        filepath = os.path.abspath(os.path.normpath(str(filepath).strip()))
        if not filepath.lower().endswith(ext):
            filepath += ext

        try:
            items = self._prepare_export_items()
            if len(items) == 1:
                data = self._encode_pil_to_bytes(items[0][1])
                Path(filepath).write_bytes(data)
                notice = f"Imagen web guardada: {os.path.basename(filepath)}"
            else:
                stem, file_ext = os.path.splitext(filepath)
                saved_names = []
                for suffix, pil_img in items:
                    out_p = f"{stem}{suffix}{file_ext}"
                    Path(out_p).write_bytes(self._encode_pil_to_bytes(pil_img))
                    saved_names.append(os.path.basename(out_p))
                notice = f"Carrusel web guardado (2 imágenes): {', '.join(saved_names)}"

            self.accept()
            parent = self.parent()
            if parent is not None and hasattr(parent, "canvas_footer"):
                parent.canvas_footer.set_progress(100, notice)
        except Exception as e:
            QMessageBox.critical(self, "Error al Exportar", f"No se pudo guardar la imagen:\n{e}")

    def _cancel_worker(self, worker: Optional[WebExportWorker]) -> None:
        if not worker:
            return
        try:
            worker.cancel()
            for sig in (worker.finished_render, worker.failed_render):
                if worker.isSignalConnected(QMetaMethod.fromSignal(sig)):
                    sig.disconnect()
            if worker.isRunning():
                # Desvincular del diálogo para que cerrar/destruir el modal nunca aborte un QThread activo
                worker.setParent(None)
                if worker not in _DETACHED_WEB_WORKERS:
                    _DETACHED_WEB_WORKERS.add(worker)

                    def _cleanup(w: WebExportWorker = worker) -> None:
                        _DETACHED_WEB_WORKERS.discard(w)
                        try:
                            w.deleteLater()
                        except RuntimeError:
                            pass

                    worker.finished.connect(_cleanup)
                    if not worker.isRunning():
                        _cleanup()
        except RuntimeError:
            pass

    def _cancel_compare_worker(self) -> None:
        self._cancel_worker(self._compare_worker)
        self._compare_worker = None

    def _shutdown_workers(self) -> None:
        self._cancel_worker(self._worker)
        self._cancel_compare_worker()

    def reject(self) -> None:
        self._shutdown_workers()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown_workers()
        super().closeEvent(event)
