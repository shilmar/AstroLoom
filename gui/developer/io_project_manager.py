# gui/developer/io_project_manager.py
from __future__ import annotations
import os
import gc
import json
import zipfile
import io
import traceback
from typing import Optional, Dict, Any, List
import cv2
import numpy as np
import tifffile
from PySide6.QtCore import Qt, QCoreApplication, QEventLoop
from PySide6.QtGui import QPixmap, QImage, QColor
from PySide6.QtWidgets import QFileDialog, QMessageBox, QProgressDialog

from core.log_hub import log_hub
from core.stacking import load_image_as_float32
from core.config_manager import load_config, get_config_val
from core.icc_manager import save_tiff_with_icc, normalize_colorspace_name, get_icc_profile_bytes
from core.stretch import apply_ghs_stretch, manual_stretch
from core.star_diffusion import apply_star_diffusion
from core.mask_layers import MaskLayer, MASK_TYPE_GRADIENT_RADIAL, MASK_TYPE_IMAGE_RASTER, MASK_TYPE_IMAGE_STARS, LIMIT_MASK_NONE, apply_local_adjustments_to_image
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.developer.pipeline_stages import process_starless_base_array, render_stars_layer
from gui.developer.async_worker import CallableTaskWorker, run_callable_task_modal


# Los temporales de transferencia se sobrescriben con el mismo nombre o viven en %TEMP%;
# incrustar la base en .devloom evita que futuras ejecuciones o limpiezas rompan sesiones guardadas.
_TEMP_EMBED_BASE_FILENAMES = frozenset({
    "eclipse_hdr_base_32bit.tif",
    "eclipse_processed_32bit.tif",
    "eclipse_collage_temp_developer.tif",
    "startrail_processed_32bit.tif",
    "meteoros_transferencia_dev.tif",
})


def _should_embed_base_image(
    active_filepath: Optional[str],
    img_32: Optional[np.ndarray],
    has_embedded_base: bool = False,
) -> bool:
    if img_32 is None:
        return False
    if has_embedded_base:
        return True
    if active_filepath:
        base_name = os.path.basename(active_filepath).lower()
        if base_name in _TEMP_EMBED_BASE_FILENAMES or (
            base_name.startswith("astroloom_panorama_") and base_name.endswith(".tif")
        ):
            return True
    if active_filepath and os.path.exists(active_filepath):
        try:
            with tifffile.TiffFile(active_filepath) as tf:
                orig_shape = tf.pages[0].shape[:2]
            return img_32.shape[:2] != orig_shape
        except Exception:
            return False
    return False


def _prepare_export_sky_mask(
    cur_mask: Optional[np.ndarray],
    target_shape: tuple[int, int],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Normaliza la máscara cielo/suelo a full-res y devuelve (clean_m, smoothed_full_mask)."""
    if cur_mask is None:
        return None, None
    h_full, w_full = target_shape
    clean_m = np.squeeze(cur_mask)
    if clean_m.ndim > 2:
        clean_m = clean_m[..., 0]
    clean_m = clean_m.astype(np.float32)
    if clean_m.shape != (h_full, w_full):
        clean_m = cv2.resize(clean_m, (w_full, h_full), interpolation=cv2.INTER_LINEAR)
    ksize = int(max(15, (min(h_full, w_full) // 150) | 1))
    if ksize % 2 == 0:
        ksize += 1
    sm = cv2.GaussianBlur(clean_m, (ksize, ksize), sigmaX=ksize / 3.0)
    return clean_m, np.ascontiguousarray(sm, dtype=np.float32)


def _compose_export_base_and_mask(
    job: Dict[str, Any],
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int, int]:
    """Compone la base full-res (incl. mezcla StarNet) y prepara la máscara cielo/suelo."""
    base_img = job["image_32bit"]
    sl_img = job["image_starless"]
    st_img = job["image_stars"]
    cur_mask = job["current_mask"]
    h_full, w_full = base_img.shape[:2]

    raw_mask_3d = None
    if cur_mask is not None:
        m_clean0 = cur_mask[..., 0] if cur_mask.ndim == 3 else cur_mask
        if m_clean0.dtype != np.float32:
            m_clean0 = (m_clean0 / 255.0).astype(np.float32) if m_clean0.dtype == np.uint8 else m_clean0.astype(np.float32)
        elif float(m_clean0.max()) > 1.05:
            m_clean0 = m_clean0 / 255.0
        m_f0 = cv2.resize(m_clean0, (w_full, h_full), interpolation=cv2.INTER_LINEAR) if m_clean0.shape[:2] != (h_full, w_full) else m_clean0
        raw_mask_3d = np.ascontiguousarray(m_f0, dtype=np.float32)

    proc_sl = None
    view_mode = job["view_layer_mode"]
    if sl_img is None or st_img is None:
        full_base = base_img
    elif view_mode == 2:
        full_base = st_img
    else:
        proc_sl, _, _ = process_starless_base_array(
            sl_img,
            raw_mask_3d,
            is_full_res=True,
            is_draft=False,
            crop_rect=None,
            full_shape=(h_full, w_full),
            cached_starless_ai=job["cached_starless_ai"],
            starless_ai_enabled=job["starless_ai_enabled"],
            **job["starless_params"],
        )
        if job["has_image_layers"]:
            full_base = proc_sl
        elif view_mode == 0:
            full_base = np.clip(proc_sl + (st_img * job["star_intensity"]), 0.0, 1.0)
        else:
            full_base = proc_sl

    clean_m, full_mask = _prepare_export_sky_mask(cur_mask, (h_full, w_full))
    return full_base, proc_sl, raw_mask_3d, clean_m, full_mask, h_full, w_full


def compute_stamp_visible_image(job: Dict[str, Any]) -> np.ndarray:
    """
    Compone a resolución nativa el estado visible hasta el final de la etapa 14 (capas),
    omitiendo etapas post-capa (14b–16) para evitar doble aplicación al insertar la capa ráster.
    """
    full_base, _, _, _, full_mask, h_full, w_full = _compose_export_base_and_mask(job)
    state_stamp = DeveloperState.from_dict(job["state"].to_dict())
    state_stamp.sharp_amount = 0
    state_stamp.sharp_mask_preview = False
    state_stamp.ond_est_val = 0
    state_stamp.ond_bg_val = 0
    state_stamp.clarity_log_val = 0
    state_stamp.texture_log_val = 0
    state_stamp.gnd_antihalo_val = 0
    state_stamp.dust_visualize = False

    stamped = apply_developer_pipeline(
        target_img=full_base,
        state=state_stamp,
        precomputed_mask=full_mask,
        image_stars=job["image_stars"],
        image_starless=job["image_starless"],
        mask_layers=job["mask_layers"],
        curve_luts=job["curve_luts"],
        psf_kernel=job["psf_kernel"],
        is_preview=False,
        is_scrubbing=False,
        full_shape=(h_full, w_full),
        return_milestones=False,
        cached_ground_ai=job["cached_ground_ai"],
    )
    return np.ascontiguousarray(np.clip(stamped, 0.0, 1.0), dtype=np.float32)


def _execute_export_job(job: Dict[str, Any], emit_progress) -> tuple[str, str, List[str]]:
    """Ejecuta de forma thread-safe el renderizado full-res y guardado de exportación (TIFF/PNG/JPEG/PSD)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    logs: List[str] = []
    p = job["path"]
    ext = job["ext"]
    selected_filter = job["selected_filter"]
    base_img = job["image_32bit"]
    sl_img = job["image_starless"]
    st_img = job["image_stars"]
    cur_mask = job["current_mask"]

    emit_progress(10, "Componiendo base...")
    full_base, proc_sl, raw_mask_3d, clean_m, full_mask, h_full, w_full = _compose_export_base_and_mask(job)

    emit_progress(18, "Renderizando compuesto base...")

    def _run_pipe(
        target: np.ndarray,
        mask: Optional[np.ndarray],
        with_layers: bool,
        *,
        return_milestones: bool = False,
        precomputed_spatial: Optional[np.ndarray] = None,
    ):
        return apply_developer_pipeline(
            target_img=target,
            state=job["state"],
            precomputed_mask=mask,
            image_stars=st_img,
            image_starless=sl_img,
            mask_layers=(job["mask_layers"] if with_layers else None),
            curve_luts=job["curve_luts"],
            psf_kernel=job["psf_kernel"],
            is_preview=False,
            is_scrubbing=False,
            full_shape=(h_full, w_full),
            precomputed_spatial_base=precomputed_spatial,
            return_milestones=return_milestones,
            cached_ground_ai=job["cached_ground_ai"],
        )

    target_cs = job["target_cs"]
    icc_labels = {"srgb": "sRGB", "adobe": "Adobe RGB (1998)", "prophoto": "ProPhoto RGB"}
    icc_desc_str = icc_labels.get(target_cs, "sRGB")

    is_psd = (ext == '.psd') or ("PSD" in selected_filter and ext not in ['.tif', '.tiff', '.jpg', '.jpeg'])
    shared_spatial = None
    if is_psd:
        processed, _, _, _, _, shared_spatial, _ = _run_pipe(full_base, full_mask, True, return_milestones=True)
    else:
        processed = _run_pipe(full_base, full_mask, True)
    emit_progress(35, "Compuesto listo")

    tmp_p = os.path.join(os.path.dirname(p), f".~tmp_{os.getpid()}_{os.path.basename(p)}")
    try:
        if is_psd:
            from core.psd_export import export_developer_psd

            emit_progress(40, "Preparando capas 16-bit...")
            logs.append("[PSD] Preparando capas reveladas y estiradas en 16-bit...")

            def _render_base():
                spt = shared_spatial if (sl_img is None and full_mask is None) else None
                return _run_pipe(base_img, None, False, precomputed_spatial=spt)

            def _render_ground():
                if clean_m is not None and full_mask is not None:
                    return _run_pipe(base_img, np.zeros_like(full_mask), False)
                return None

            def _render_starless():
                if sl_img is not None:
                    if raw_mask_3d is None and full_mask is None:
                        starless_full = proc_sl
                    else:
                        starless_full, _, _ = process_starless_base_array(
                            sl_img,
                            full_mask,
                            is_full_res=True,
                            is_draft=False,
                            crop_rect=None,
                            full_shape=(h_full, w_full),
                            cached_starless_ai=job["cached_starless_ai"],
                            starless_ai_enabled=job["starless_ai_enabled"],
                            **job["starless_params"],
                        )
                    spt = shared_spatial if (starless_full is full_base and full_mask is None) else None
                    return _run_pipe(starless_full, full_mask, False, precomputed_spatial=spt)
                return None

            def _render_stars():
                if sl_img is not None and st_img is not None:
                    st_stretched = render_stars_layer(
                        st_img,
                        job["state"],
                        precomputed_mask=clean_m,
                        apply_stretch=True,
                        is_scrubbing=False,
                    )
                    stars_layer = job["stars_layer"]
                    if stars_layer is not None:
                        has_adj = (
                            abs(stars_layer.temp) > 1e-4 or abs(stars_layer.tint) > 1e-4
                            or abs(stars_layer.exposure) > 1e-3 or abs(stars_layer.contrast) > 1e-3
                            or abs(stars_layer.saturation - 1.0) > 1e-3
                        )
                        if has_adj:
                            st_stretched = apply_local_adjustments_to_image(
                                st_stretched, np.ones((h_full, w_full), dtype=np.float32), stars_layer
                            )
                            if clean_m is not None:
                                st_stretched = st_stretched * clean_m[..., np.newaxis]
                    return np.ascontiguousarray(st_stretched, dtype=np.float32)
                return None

            tasks = {"base": _render_base}
            if clean_m is not None and full_mask is not None:
                tasks["ground"] = _render_ground
            if sl_img is not None:
                tasks["starless"] = _render_starless
                if st_img is not None:
                    tasks["stars"] = _render_stars

            task_names = {
                "base": "Capa base",
                "ground": "Capa suelo",
                "starless": "Fondo starless",
                "stars": "Capa estrellas",
            }
            results = {}
            # Limitar paralelismo para no multiplicar picos de RAM en imágenes 24–60 MP
            psd_workers = 1 if (h_full * w_full >= 30_000_000) else min(2, len(tasks))
            with ThreadPoolExecutor(max_workers=psd_workers) as executor:
                fut_map = {executor.submit(fn): k for k, fn in tasks.items()}
                done = 0
                for fut in as_completed(fut_map):
                    k = fut_map[fut]
                    results[k] = fut.result()
                    done += 1
                    pct = 40 + int(28 * (done / len(tasks)))
                    emit_progress(pct, f"Listo: {task_names.get(k, k)}")

            icc_bytes = get_icc_profile_bytes(target_cs)
            ok, desc, _n_layers = export_developer_psd(
                tmp_p,
                composite_image=processed,
                base_image=results.get("base"),
                starless_image=results.get("starless"),
                stars_image=results.get("stars"),
                sky_mask=clean_m if cur_mask is not None else None,
                ground_image=results.get("ground"),
                adjustment_layers=job["mask_layers"],
                depth=16,
                icc_profile_bytes=icc_bytes,
                log_fn=logs.append,
                progress_fn=emit_progress,
            )
            if not ok:
                raise RuntimeError(desc)
        elif ext in ['.jpg', '.jpeg']:
            from core.io_utils import imwrite_unicode
            emit_progress(75, "Guardando JPEG...")
            bgr8 = cv2.cvtColor((np.clip(processed, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if not imwrite_unicode(tmp_p, bgr8, [cv2.IMWRITE_JPEG_QUALITY, 96], ext=".jpg"):
                raise RuntimeError(f"imwrite_unicode falló escribiendo {tmp_p}")
            desc = "JPEG 8-bit"
        elif ext == '.png' or "PNG" in selected_filter:
            from core.io_utils import imwrite_unicode
            emit_progress(75, "Guardando PNG 16-bit...")
            u16 = np.empty(processed.shape, dtype=np.uint16)
            np.clip(processed * 65535.0 + 0.5, 0, 65535, out=u16, casting='unsafe')
            bgr16 = cv2.cvtColor(u16, cv2.COLOR_RGB2BGR) if u16.ndim == 3 else u16
            if not imwrite_unicode(tmp_p, bgr16, [cv2.IMWRITE_PNG_COMPRESSION, 6], ext=".png"):
                raise RuntimeError(f"imwrite_unicode falló escribiendo {tmp_p}")
            desc = "PNG 16-bit"
        elif "32-bit" in selected_filter:
            emit_progress(75, "Guardando TIFF 32-bit...")
            out32 = np.ascontiguousarray(np.clip(processed, 0.0, 1.0), dtype=np.float32)
            save_tiff_with_icc(tmp_p, out32, compression='zlib', photometric='rgb', source_color_space=target_cs)
            desc = "TIFF 32-bit float (ICC)"
        else:
            emit_progress(75, "Guardando TIFF 16-bit...")
            u16 = np.empty(processed.shape, dtype=np.uint16)
            np.clip(processed * 65535.0 + 0.5, 0, 65535, out=u16, casting='unsafe')
            save_tiff_with_icc(tmp_p, u16, compression='zlib', photometric='rgb', source_color_space=target_cs)
            desc = "TIFF 16-bit (ICC)"

        from core.headless_cli import atomic_write_if_changed
        written = atomic_write_if_changed(
            tmp_p,
            p,
            overwrite_if_changed=bool(job.get("overwrite_if_changed", False)),
        )
        if not written:
            desc = f"{desc} — sin cambios (omitido)"
            logs.append(f"[EXPORT] Archivo idéntico al existente; se conserva {os.path.basename(p)} sin sobrescribir.")
    except Exception:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass
        raise

    return desc, icc_desc_str, logs


class ProjectIOController:
    """Mixin para gestión de I/O de imágenes, exportación multicapa y proyectos .devloom."""

    def __init__(self, tab):
        self.tab = tab

    def load_image_direct(
        self,
        filepath: str,
        mask: np.ndarray = None,
        geometry_corrected: bool = False,
        lens_profile_name: str = "",
        auto_stretch: bool = True,
        preloaded_raw: Optional[tuple] = None,
        mark_as_new_project: bool = False,
    ):
        if getattr(self.tab, "_is_saving_project", False):
            return
        # 1. Cancelar workers previos si seguían ejecutándose
        if getattr(self.tab, 'ground_ai_denoise_worker', None) and self.tab.ground_ai_denoise_worker.isRunning():
            self.tab.ground_ai_denoise_worker.cancel()
        self.tab.ground_ai_denoise_worker = None

        if getattr(self.tab, 'ai_denoise_worker', None) and self.tab.ai_denoise_worker.isRunning():
            self.tab.ai_denoise_worker.cancel()
        self.tab.ai_denoise_worker = None

        # 2. Limpieza completa de datos de imagen y cachés de IA previos
        self.tab._invalidate_pipeline_caches()
        self.tab.active_filepath = filepath
        if mask is not None:
            m_norm = mask[..., 0].astype(np.float32) if mask.ndim == 3 else mask.astype(np.float32)
            if m_norm.max() > 1.05:
                m_norm /= 255.0
            self.tab.current_mask = np.ascontiguousarray(np.clip(m_norm, 0.0, 1.0), dtype=np.float32)
        else:
            self.tab.current_mask = None
        self.tab.image_starless = None
        self.tab.raw_linear_starless = None
        self.tab.starless_is_stretched = False
        self.tab.image_stars = None
        self.tab.proxy_starless = None
        self.tab.proxy_stars = None
        self.tab.proxy_mask = None
        self.tab.preview_proxy = None
        self.tab.draft_proxy = None
        self.tab.draft_starless = None
        self.tab.draft_stars = None
        self.tab.draft_mask = None

        self.tab.current_project_path = None
        self.tab._has_embedded_base = False
        self.tab.pipeline_version = 2
        if hasattr(self.tab, "mask_layers_widget"):
            self.tab.mask_layers_widget.set_pipeline_version(2)
        self.tab._cache_ground_ai = None
        self.tab._cache_starless_ai = None
        self.tab.gnd_ai_denoise_enabled = False
        self.tab.starless_ai_denoise_enabled = False
        self.tab.gnd_denoise_val = 0.0

        self.tab.is_zoomed_100 = False
        self.tab.zoom_rel_coords = (0.5, 0.5)
        self.tab._zoom_crop_rect = None
        self.tab.has_custom_snapshot = False
        self.tab.snapshot_before_pixmap = None
        self.tab.initial_bp = 0.0
        self.tab.initial_mtf = 0.15
        self.tab.initial_stretch_mode = "mtf"
        if hasattr(self.tab, '_reset_auto_stf_ui'):
            self.tab._reset_auto_stf_ui()

        if hasattr(self.tab, 'canvas') and self.tab.canvas is not None:
            self.tab.canvas.is_zoomed = False
            self.tab.canvas.set_external_crop(None, None)
            self.tab.canvas.reset_crop_rect()
            if self.tab.canvas.crop_mode:
                self.tab.canvas.set_crop_mode(False)
            self.tab.canvas.set_layer_brush_enabled(False)
            self.tab.canvas.set_active_layer_mask(None)
            self.tab.canvas.clear_all_masking()
            if hasattr(self.tab.canvas, 'set_before_pixmap'):
                self.tab.canvas.set_before_pixmap(None)
            if hasattr(self.tab.canvas, 'set_split_view_enabled'):
                self.tab.canvas.set_split_view_enabled(False)

        if hasattr(self.tab, 'btn_split_view') and self.tab.btn_split_view is not None:
            self.tab.btn_split_view.blockSignals(True)
            self.tab.btn_split_view.setChecked(False)
            self.tab.btn_split_view.blockSignals(False)
        if hasattr(self.tab, '_update_split_orientation_ui'):
            self.tab._update_split_orientation_ui()

        self.tab.reset_all_parameters()
        self.tab._set_starnet_tools_enabled(False)
        self.tab.combo_layer.setEnabled(False)
        self.tab.slider_stars.setEnabled(False)
        
        self.tab.log_message(f"Cargando imagen: {os.path.basename(filepath)}...")
        self.tab.slider_contrast_starless.setEnabled(False)
        self.tab.slider_contrast_starless.setValue(0)
        self.tab.contrast_starless_val = 0.0
        self.tab.lbl_contrast_starless.setText("0.00")        
        if hasattr(self.tab, 'curve_widget'):
            self.tab.curve_widget.reset_all_curves()
        self.tab.slider_ond_est.setEnabled(False)
        self.tab.slider_ond_bg.setEnabled(False)
        
        try:
            if preloaded_raw is not None:
                raw_clip, cs_loaded = preloaded_raw
                self.tab.current_color_space = cs_loaded
                self.tab.image_32bit = raw_clip
            else:
                from core.config_manager import get_config_val
                from core.icc_manager import (
                    extract_icc_profile,
                    identify_colorspace_from_icc,
                    normalize_colorspace_name
                )
                configured_cs = normalize_colorspace_name(get_config_val("icc_profile", "srgb"))
                embedded_icc = extract_icc_profile(filepath) if filepath.lower().endswith(('.tif', '.tiff')) else None
                if embedded_icc:
                    self.tab.current_color_space = identify_colorspace_from_icc(embedded_icc)
                else:
                    self.tab.current_color_space = configured_cs

                raw_img = load_image_as_float32(filepath, color_space=self.tab.current_color_space)

                # Saneamiento preventivo de NaNs e infinitos
                if np.isnan(raw_img).any() or np.isinf(raw_img).any():
                    self.tab.log_message("[AVISO] La imagen contenía píxeles indefinidos (NaN/Inf). Han sido saneados automáticamente.")
                    raw_img = np.nan_to_num(raw_img, nan=0.0, posinf=1.0, neginf=0.0)

                self.tab.image_32bit = np.clip(raw_img, 0.0, 1.0).astype(np.float32)
            self.tab.canvas.set_native_image_size((self.tab.image_32bit.shape[1], self.tab.image_32bit.shape[0]))

            is_loading = getattr(self.tab, '_is_loading_project', False)
            if not is_loading:
                self.tab._generate_preview_proxy()
                if auto_stretch:
                    self.tab.ai_ctrl.apply_auto_mtf()
                else:
                    self.tab.ai_ctrl.sync_controls(0.0, 0.50)
                    self.tab.update_stretch_preview(immediate=True)
                self.tab.initial_bp = self.tab.panel_stretch.bp_val if hasattr(self.tab, 'panel_stretch') else 0.0
                self.tab.initial_mtf = self.tab.panel_stretch.mtf_val if hasattr(self.tab, 'panel_stretch') else 0.15
                self.tab.has_custom_snapshot = False
                self.tab.snapshot_before_pixmap = None
                self.tab._generate_before_reference()
            self.tab._update_canvas_info_label()

            if not is_loading:
                self.tab._geometry_corrected = bool(geometry_corrected)
                self.tab._lens_profile_name = str(lens_profile_name or "")
                if hasattr(self.tab, "lens_widget"):
                    self.tab.lens_widget.set_already_corrected(
                        self.tab._geometry_corrected, self.tab._lens_profile_name
                    )
                    if not self.tab._geometry_corrected:
                        self.tab.lens_widget.detect_from_image(filepath)

            if self.tab.current_mask is not None:
                self.tab.canvas.set_refined_mask(self.tab.current_mask)
            else:
                self.tab.canvas.set_refined_mask(None)
            self.tab._update_mask_status_ui()

            # Asegurar que se crea la capa Fondo (Imagen Base) en el Gestor de Capas
            if not is_loading and hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.ensure_base_layer()

            # Inicializar historial de Deshacer / Rehacer limpio para la nueva imagen
            if hasattr(self.tab, '_undo_debounce_timer'):
                self.tab._undo_debounce_timer.stop()
            self.tab.undo_stack.clear()
            self.tab.redo_stack.clear()
            if hasattr(self.tab, "_clear_undo_spills"):
                self.tab._clear_undo_spills()
            self.tab._last_committed_state = self.tab._capture_state()
            self.tab._update_undo_redo_buttons()

            if not is_loading:
                self.tab.current_project_path = None
                self.tab._is_dirty = bool(mark_as_new_project)
                self.tab._update_project_ui_status()
            if hasattr(self.tab, "_refresh_metadata_inspector_if_open"):
                self.tab._refresh_metadata_inspector_if_open()

            self.tab.log_message(f"Imagen en memoria ({self.tab.image_32bit.shape[1]}x{self.tab.image_32bit.shape[0]} px). Vista acelerada activa.")
        except Exception as e:
            self.tab.log_message(f"[ERROR] No se pudo cargar: {e}")
            QMessageBox.critical(self.tab, "Error", f"Fallo al abrir archivo:\n{e}")

    def load_coronal_stack(
        self,
        filepath: str,
        raster_layers: list,
        geometry_corrected: bool = False,
        lens_profile_name: str = "",
        auto_stretch: bool = True,
        mark_as_new_project: bool = False,
    ) -> None:
        """
        Carga la imagen base HDR de eclipse y apila los filtros coronales calculados
        como capas ráster de imagen independientes con modos de fusión y opacidades.
        """
        self.load_image_direct(
            filepath,
            mask=None,
            geometry_corrected=geometry_corrected,
            lens_profile_name=lens_profile_name,
            auto_stretch=auto_stretch,
            mark_as_new_project=mark_as_new_project,
        )

        if hasattr(self.tab, 'mask_layers_widget') and raster_layers:
            # Las capas raster_layers vienen ordenadas de base a cima:
            # [NRGF, SWAP, Larson, Steerable, NAFE, WOW, MGN]
            # Al insertarlas secuencialmente en position=0, la última (MGN) quedará en el TOP absoluto
            for layer_dict in raster_layers:
                name = layer_dict.get("name", "Filtro Coronal")
                if layer_dict.get("layer_type") == "gradient_radial":
                    rad_layer = MaskLayer(
                        name=name,
                        mask_type=MASK_TYPE_GRADIENT_RADIAL,
                        limit_mask=LIMIT_MASK_NONE,
                        radial_center=tuple(layer_dict.get("radial_center", (0.5, 0.5))),
                        radial_radius_x=float(layer_dict.get("radial_radius_x", 0.25)),
                        radial_radius_y=float(layer_dict.get("radial_radius_y", 0.35)),
                        radial_feather=float(layer_dict.get("radial_feather", 0.50)),
                        inverted=bool(layer_dict.get("inverted", True)),
                    )
                    self.tab.mask_layers_widget.layers.insert(0, rad_layer)
                    self.tab.mask_layers_widget._rebuild_list_items(select_layer_id=rad_layer.id)
                    self.tab.mask_layers_widget.layers_changed.emit()
                    continue

                img_data = layer_dict.get("image_data")
                blend_mode = layer_dict.get("blend_mode", "normal")
                opacity = float(layer_dict.get("opacity", 1.0))
                if img_data is not None:
                    layer = self.tab.mask_layers_widget.add_raster_layer(
                        name=name,
                        image_data=img_data,
                        blend_mode=blend_mode,
                        opacity=opacity,
                        position=0
                    )
                    if layer_dict.get("brush_mask") is not None:
                        layer.set_brush_mask(layer_dict["brush_mask"])

            self.tab.update_stretch_preview(immediate=True)
            self.tab._last_committed_state = self.tab._capture_state()
            self.tab._update_undo_redo_buttons()
            self.tab.log_message(f"Multicapa coronal transferida con éxito ({len(raster_layers)} capas ráster activas).")

    def _on_generate_sky_annotations(self) -> None:
        """Ejecuta plate solving sobre la imagen base del Revelador y crea una capa con constelaciones y estrellas."""
        if self.tab.image_32bit is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Carga primero una imagen antes de anotar constelaciones.")
            return

        from PySide6.QtCore import QThread, Signal
        from core.plate_solver import get_best_available_catalog, download_catalog

        if get_best_available_catalog("lite") is None:
            reply = QMessageBox.question(
                self.tab,
                "Catálogo Astrométrico Requerido",
                "No hay ningún catálogo astrométrico instalado en models/catalogs/.\n"
                "¿Quieres descargar el catálogo 'Lite (Hipparcos)' (~6 MB) desde GitHub Releases ahora?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply != QMessageBox.Yes:
                return
            from PySide6.QtWidgets import QProgressDialog

            dlg = QProgressDialog("Descargando catálogo 'lite' desde GitHub Releases...", "Cancelar", 0, 100, self.tab)
            dlg.setWindowTitle("Catálogo Astrométrico")
            dlg.setMinimumDuration(0)
            dlg.setValue(0)
            cancelled = {"flag": False}

            class _DevCatDlWorker(QThread):
                prog = Signal(int, float, float)
                done = Signal(str)
                err = Signal(str)

                def run(self):
                    try:
                        path = download_catalog(
                            "lite",
                            progress_callback=lambda pct, dl, tot: self.prog.emit(pct, dl, tot),
                            cancel_check=lambda: cancelled["flag"],
                        )
                        self.done.emit(path)
                    except Exception as exc:
                        self.err.emit(str(exc))

            dl_worker = _DevCatDlWorker(self.tab)
            dlg.canceled.connect(lambda: cancelled.__setitem__("flag", True))
            dl_worker.prog.connect(lambda pct, dl, tot: (dlg.setValue(pct), dlg.setLabelText(f"Descargando 'lite': {dl:.1f} / {tot:.1f} MB ({pct}%)")))
            dl_worker.done.connect(lambda p: (dlg.close(), self.tab.log_message(f"Catálogo 'lite' instalado: {p}"), self._on_generate_sky_annotations()))
            dl_worker.err.connect(lambda e: (dlg.close(), QMessageBox.warning(self.tab, "Descarga de Catálogo", e)))
            self.tab._dev_cat_dl_worker = dl_worker
            dl_worker.start()
            return

        btn = getattr(self.tab.mask_layers_widget, "btn_add_sky_annotations", None)
        if btn is not None:
            btn.setEnabled(False)
        self.tab.log_message("Resolviendo campo estelar (Plate Solving) para anotar constelaciones...")

        img_ref = self.tab.image_32bit
        mask_ref = self.tab.current_mask
        fp_ref = getattr(self.tab, "active_filepath", None) or getattr(self.tab, "current_filepath", None)
        show_con = getattr(getattr(self.tab.mask_layers_widget, "chk_annot_constellations", None), "isChecked", lambda: True)()
        show_stars = getattr(getattr(self.tab.mask_layers_widget, "chk_annot_stars", None), "isChecked", lambda: True)()
        show_dso = getattr(getattr(self.tab.mask_layers_widget, "chk_annot_dso", None), "isChecked", lambda: True)()

        class _SkyAnnotWorker(QThread):
            done = Signal(object)
            failed = Signal(str)

            def run(self):
                try:
                    from core.sky_annotations import generate_sky_annotation_layer_data
                    res = generate_sky_annotation_layer_data(
                        img_ref,
                        sky_mask=mask_ref,
                        filepath=fp_ref,
                        show_constellations=show_con,
                        show_constellation_names=show_con,
                        show_star_names=show_stars,
                        show_dso=show_dso,
                    )
                    self.done.emit(res)
                except Exception as exc:
                    self.failed.emit(str(exc))

        def _cleanup():
            if btn is not None:
                btn.setEnabled(True)

        def _on_done(res):
            _cleanup()
            if res is None:
                self.tab.log_message("No se pudo resolver el campo estelar con los catálogos disponibles.")
                QMessageBox.information(
                    self.tab, "Plate Solving sin coincidencias",
                    "No se encontraron suficientes estrellas de catálogo en la imagen "
                    "(o la imagen usa proyección panorámica curva)."
                )
                return
            rgb_f32, alpha_f32, sol = res
            reliable = bool(sol.get("reliable", True))
            n_inliers = int(sol.get("num_inliers", 0))
            rms_px = float(sol.get("rms_px", 0.0))
            layer_name = (
                "Constelaciones y Estrellas"
                if reliable
                else "Constelaciones y Estrellas (Baja confianza)"
            )
            layer = self.tab.mask_layers_widget.add_raster_layer(
                name=layer_name,
                image_data=rgb_f32,
                blend_mode="normal",
                opacity=0.90,
                position=0,
            )
            layer.set_brush_mask(alpha_f32)
            self.tab.update_stretch_preview(immediate=True)
            self.tab._commit_action()
            if reliable:
                self.tab.log_message(
                    f"Capa 'Constelaciones y Estrellas' añadida "
                    f"(RA={sol['ra_deg']:.1f}°, Dec={sol['dec_deg']:.1f}°, {n_inliers} estrellas, RMS={rms_px:.2f} px)."
                )
            else:
                self.tab.log_message(
                    f"⚠ Solución astrométrica poco fiable "
                    f"(RA={sol['ra_deg']:.1f}°, Dec={sol['dec_deg']:.1f}°, {n_inliers} estrellas, RMS={rms_px:.2f} px). "
                    f"Verifica visualmente que las estrellas coincidan."
                )
                QMessageBox.warning(
                    self.tab,
                    "Plate Solving poco fiable",
                    f"Se encontraron pocas coincidencias ({n_inliers} estrellas, RMS {rms_px:.2f} px) "
                    "y la posición de las constelaciones podría ser incorrecta.\n\n"
                    "Consejo: activa o genera primero una máscara de cielo para excluir suelo/árboles, "
                    "y comprueba con zoom si las estrellas con nombre coinciden.",
                )

        def _on_failed(err_msg: str):
            _cleanup()
            self.tab.log_message(f"Error al generar capa de constelaciones: {err_msg}")
            QMessageBox.critical(self.tab, "Error en Anotación Estelar", err_msg)

        self.tab._sky_annot_worker = _SkyAnnotWorker(self.tab)
        self.tab._sky_annot_worker.done.connect(_on_done)
        self.tab._sky_annot_worker.failed.connect(_on_failed)
        self.tab._sky_annot_worker.start()

    def _on_import_raster_layer(self) -> None:
        """Abre un diálogo de archivo para cargar una imagen externa como nueva capa ráster (H-Alfa, Suelo, etc.)."""
        if self.tab.image_32bit is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Abre primero una imagen base antes de añadir capas ráster.")
            return

        filtros = (
            "Imágenes Astronómicas y RAW (*.tif *.tiff *.fits *.fit *.xisf *.nef *.cr2 *.cr3 *.arw *.dng *.png *.jpg *.jpeg);;"
            "Archivos TIFF / FITS / XISF (*.tif *.tiff *.fits *.fit *.xisf);;"
            "Archivos RAW (*.nef *.cr2 *.cr3 *.arw *.dng);;"
            "Todos los archivos (*.*)"
        )
        cfg = load_config()
        default_dir = cfg.get("stacked_dir", os.getcwd())
        filepath, _ = QFileDialog.getOpenFileName(
            self.tab, "Cargar Capa de Imagen Ráster (H-Alfa, Suelo Hora Azul, Cometa...)", default_dir, filtros
        )
        if not filepath:
            return

        try:
            self.tab.log_message(f"Cargando capa ráster: {os.path.basename(filepath)}...")
            raw_img = load_image_as_float32(filepath, color_space=self.tab.current_color_space)
            if raw_img is None:
                QMessageBox.warning(self.tab, "Error de Carga", f"No se pudo cargar la imagen:\n{filepath}")
                return

            if np.isnan(raw_img).any() or np.isinf(raw_img).any():
                raw_img = np.nan_to_num(raw_img, nan=0.0, posinf=1.0, neginf=0.0)

            if raw_img.ndim == 2:
                raw_img = np.repeat(raw_img[..., np.newaxis], 3, axis=-1)
            elif raw_img.ndim == 3 and raw_img.shape[2] == 1:
                raw_img = np.repeat(raw_img[..., np.newaxis], 3, axis=-1)

            # Redimensionado adaptativo si difiere del tamaño de la imagen base
            target_h, target_w = self.tab.image_32bit.shape[:2]
            if raw_img.shape[:2] != (target_h, target_w):
                h_r, w_r = raw_img.shape[:2]
                ar_raw = float(w_r) / float(h_r)
                ar_target = float(target_w) / float(target_h)
                if abs(ar_raw - ar_target) < 0.02:
                    self.tab.log_message(
                        f"Ajustando dimensiones de la capa ráster ({w_r}x{h_r} -> {target_w}x{target_h})..."
                    )
                    raw_img = cv2.resize(raw_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
                else:
                    self.tab.log_message(
                        f"Encajando capa ráster preservando aspect ratio ({w_r}x{h_r} en lienzo {target_w}x{target_h})..."
                    )
                    scale = min(float(target_w) / float(w_r), float(target_h) / float(h_r))
                    new_w = max(1, int(round(w_r * scale)))
                    new_h = max(1, int(round(h_r * scale)))
                    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                    fitted = cv2.resize(raw_img, (new_w, new_h), interpolation=interp)

                    canvas_layer = np.zeros((target_h, target_w, 3), dtype=np.float32)
                    off_x = (target_w - new_w) // 2
                    off_y = (target_h - new_h) // 2
                    canvas_layer[off_y:off_y + new_h, off_x:off_x + new_w] = fitted
                    raw_img = canvas_layer

            layer_name = os.path.splitext(os.path.basename(filepath))[0]
            layer = self.tab.mask_layers_widget.add_raster_layer(
                name=layer_name,
                image_data=np.clip(raw_img, 0.0, 1.0).astype(np.float32),
                blend_mode="normal",
                opacity=1.0,
                position=0
            )

            self.tab.update_stretch_preview(immediate=True)
            self.tab._commit_action()
            self.tab.log_message(f"Capa ráster '{layer.name}' añadida con éxito.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self.tab, "Error al Cargar Capa Ráster", f"Error inesperado al importar la imagen:\n{str(e)}")

    def stamp_visible_layer(self) -> None:
        """Fusiona la pila visible a resolución nativa en una nueva capa ráster arriba (Ctrl+Alt+Shift+E)."""
        if self.tab.image_32bit is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("Abre primero una imagen antes de estampar la vista visible.")
            return
        if getattr(self.tab, "_stamp_worker", None) is not None:
            return

        h_full, w_full = self.tab.image_32bit.shape[:2]
        est_mb = (h_full * w_full * 3 * 4) / (1024.0 * 1024.0)
        if est_mb > 500.0:
            self.tab.log_message(
                f"[CAPAS] Estampando capa visible full-res (~{est_mb:.0f} MB en RAM). "
                "Elimínala si notas presión de memoria."
            )

        curve_luts = {}
        if hasattr(self.tab, "curve_widget"):
            for key_c in ("rgb", "hue_sat", "luma_sat"):
                if not self.tab.curve_widget.is_identity(key_c):
                    curve_luts[key_c] = self.tab.curve_widget.get_lut(key_c)

        raw_layers = (
            self.tab.mask_layers_widget.layers
            if (hasattr(self.tab, "mask_layers_widget") and self.tab.mask_layers_widget.layers)
            else None
        )
        mask_layers = [l.shallow_snapshot() for l in raw_layers] if raw_layers else None
        has_img_layers = hasattr(self.tab, "mask_layers_widget") and self.tab.mask_layers_widget.has_image_layers()

        job = {
            "image_32bit": self.tab.image_32bit,
            "image_starless": self.tab.image_starless,
            "image_stars": self.tab.image_stars,
            "current_mask": self.tab.current_mask,
            "view_layer_mode": int(self.tab.view_layer_mode),
            "star_intensity": float(self.tab.star_intensity),
            "starless_params": self.tab._starless_filter_params(),
            "cached_starless_ai": getattr(self.tab, "_cache_starless_ai", None),
            "starless_ai_enabled": bool(getattr(self.tab, "starless_ai_denoise_enabled", False)),
            "cached_ground_ai": self.tab._cache_ground_ai if getattr(self.tab, "gnd_ai_denoise_enabled", False) else None,
            "state": DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False)),
            "curve_luts": curve_luts,
            "psf_kernel": self.tab.ai_ctrl._get_current_deconv_psf() if hasattr(self.tab, "_get_current_deconv_psf") else None,
            "mask_layers": mask_layers,
            "has_image_layers": has_img_layers,
        }

        if hasattr(self.tab, "_set_ai_processing_state"):
            self.tab.ai_ctrl._set_ai_processing_state(True, "Estampando capa visible...")
        else:
            self.tab.set_canvas_progress(25, "Estampando capa visible...")

        worker = CallableTaskWorker(lambda: compute_stamp_visible_image(job), parent=self.tab)
        self.tab._stamp_worker = worker

        def _cleanup():
            self.tab._stamp_worker = None
            if hasattr(self.tab, "_set_ai_processing_state"):
                self.tab.ai_ctrl._set_ai_processing_state(False)

        def _on_done(stamped: np.ndarray):
            _cleanup()
            existing_count = sum(
                1 for l in getattr(self.tab.mask_layers_widget, "layers", [])
                if str(getattr(l, "name", "")).startswith("Sello visible")
            )
            layer_name = f"Sello visible {existing_count + 1}" if existing_count > 0 else "Sello visible"
            self.tab.mask_layers_widget.add_raster_layer(
                name=layer_name,
                image_data=stamped,
                blend_mode="normal",
                opacity=1.0,
                position=0,
            )
            self.tab.update_stretch_preview(immediate=True)
            self.tab._commit_action()
            self.tab.log_message(
                f"[CAPAS] Capa '{layer_name}' ({stamped.shape[1]}×{stamped.shape[0]} px, ~{est_mb:.0f} MB) añadida arriba."
            )

        def _on_err(err_msg: str):
            _cleanup()
            self.tab.log_message(f"[ERROR] No se pudo estampar la vista visible: {err_msg}")
            QMessageBox.warning(self.tab, "Error al Estampar Capas", f"No se pudo crear la capa estampada:\n{err_msg}")

        worker.finished_success.connect(_on_done)
        worker.error_occurred.connect(_on_err)
        worker.start()

    def _on_master_mask_updated_from_raster(self, new_mask: np.ndarray) -> None:
        """Actualiza la máscara maestra de horizonte de la escena a partir de la detección realizada en una capa ráster."""
        if new_mask is None or self.tab.image_32bit is None:
            return
        h, w = self.tab.image_32bit.shape[:2]
        if new_mask.shape[:2] != (h, w):
            new_mask = cv2.resize(new_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        self.tab.current_mask = np.ascontiguousarray(np.clip(new_mask, 0.0, 1.0), dtype=np.float32)
        self.tab._mask_source_name = "Hora Azul (Capa Ráster)"
        self.tab._generate_preview_proxy()
        self.tab.update_stretch_preview()
        self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
        self.tab._update_mask_status_ui()
        self.tab.log_message("[MÁSCARA] Horizonte maestro de la escena sincronizado desde Capa Ráster (Hora Azul).")

    def open_image_file(self):
        if not self.tab._check_unsaved_changes():
            return
        filtros = (
            "Imágenes Astronómicas y RAW (*.tif *.tiff *.fits *.fit *.xisf *.nef *.cr2 *.cr3 *.arw *.dng);;"
            "Archivos RAW (*.nef *.cr2 *.cr3 *.arw *.dng);;"
            "Archivos TIFF (*.tif *.tiff);;"
            "Archivos FITS (*.fits *.fit);;"
            "Archivos XISF (*.xisf)"
        )
        cfg = load_config()
        default_dir = cfg.get("stacked_dir", os.getcwd())

        p, _ = QFileDialog.getOpenFileName(
            self.tab, "Abrir Imagen de Astronomía o RAW", default_dir, filtros
        )
        if p:
            self.load_image_direct(p)

    def _on_canvas_files_dropped(self, paths: list):
        """Carga automáticamente la primera imagen arrastrada sobre el lienzo."""
        if paths:
            first_path = paths[0]
            if first_path.lower().endswith((".devloom", ".loom")):
                if not self.tab._check_unsaved_changes():
                    return
                self.load_project(first_path)
            else:
                if not self.tab._check_unsaved_changes():
                    return
                self.load_image_direct(first_path)

    def export_image(self, force_format: Optional[str] = None):
        if self.tab.image_32bit is None or getattr(self.tab, "_is_saving_project", False):
            return

        filtros = (
            "TIFF 16-bit (*.tif *.tiff);;"
            "TIFF 32-bit Float (*.tif *.tiff);;"
            "PSD Multicapa (*.psd);;"
            "PNG (*.png);;"
            "JPEG (*.jpg *.jpeg)"
        )
        if force_format == "psd":
            filtro_por_defecto = "PSD Multicapa (*.psd)"
            default_filename = "revelado_capas.psd"
        elif force_format == "tiff32":
            filtro_por_defecto = "TIFF 32-bit Float (*.tif *.tiff)"
            default_filename = "revelado_32bit.tif"
        elif force_format == "png":
            filtro_por_defecto = "PNG (*.png)"
            default_filename = "revelado_final.png"
        elif force_format in ("jpg", "jpeg"):
            filtro_por_defecto = "JPEG (*.jpg *.jpeg)"
            default_filename = "revelado_final.jpg"
        else:
            filtro_por_defecto = "TIFF 16-bit (*.tif *.tiff)"
            default_filename = "revelado_final.tif"
        
        cfg = load_config()
        default_dir = cfg.get("export_dir", os.getcwd())
        os.makedirs(default_dir, exist_ok=True)
        default_path = os.path.join(default_dir, default_filename)

        p, selected_filter = QFileDialog.getSaveFileName(
            self.tab, 
            "Exportar PSD Multicapa" if force_format == "psd" else "Exportar Revelado", 
            default_path, 
            filtros, 
            selectedFilter=filtro_por_defecto
        )
        if not p:
            return

        p = os.path.abspath(os.path.normpath(str(p).strip()))

        # Asegurar extensión adecuada según lo introducido por el usuario o el filtro seleccionado
        ext = os.path.splitext(p)[1].lower()
        if not ext:
            if "PSD" in selected_filter or "*.psd" in selected_filter:
                ext = ".psd"
            elif "PNG" in selected_filter or "*.png" in selected_filter:
                ext = ".png"
            elif "JPEG" in selected_filter or "*.jpg" in selected_filter:
                ext = ".jpg"
            else:
                ext = ".tif"
            p += ext

        if getattr(self.tab, "_export_worker", None) is not None and self.tab._export_worker.isRunning():
            return

        h_full, w_full = self.tab.image_32bit.shape[:2]
        self.tab.set_canvas_progress(5, "Iniciando exportación...")
        self.tab.log_message(f"Exportando imagen completa ({w_full}x{h_full} px)...")
        if hasattr(self.tab, "_set_ai_processing_state"):
            self.tab.ai_ctrl._set_ai_processing_state(True)
        else:
            self.tab.setCursor(Qt.WaitCursor)

        curve_luts = {}
        if hasattr(self.tab, "curve_widget"):
            for key_c in ("rgb", "hue_sat", "luma_sat"):
                if not self.tab.curve_widget.is_identity(key_c):
                    curve_luts[key_c] = self.tab.curve_widget.get_lut(key_c)

        raw_layers = (
            self.tab.mask_layers_widget.layers
            if (hasattr(self.tab, "mask_layers_widget") and self.tab.mask_layers_widget.layers)
            else None
        )
        mask_layers = [l.shallow_snapshot() for l in raw_layers] if raw_layers else None
        stars_layer = next(
            (l.shallow_snapshot() for l in (raw_layers or []) if getattr(l, "mask_type", "") == MASK_TYPE_IMAGE_STARS),
            None,
        )
        has_img_layers = hasattr(self.tab, "mask_layers_widget") and self.tab.mask_layers_widget.has_image_layers()
        target_cs = getattr(self.tab, "current_color_space", normalize_colorspace_name(get_config_val("icc_profile", "srgb")))

        job = {
            "path": p,
            "ext": ext,
            "selected_filter": selected_filter,
            "image_32bit": self.tab.image_32bit,
            "image_starless": self.tab.image_starless,
            "image_stars": self.tab.image_stars,
            "current_mask": self.tab.current_mask,
            "view_layer_mode": int(self.tab.view_layer_mode),
            "star_intensity": float(self.tab.star_intensity),
            "starless_params": self.tab._starless_filter_params(),
            "cached_starless_ai": getattr(self.tab, "_cache_starless_ai", None),
            "starless_ai_enabled": bool(getattr(self.tab, "starless_ai_denoise_enabled", False)),
            "cached_ground_ai": self.tab._cache_ground_ai if getattr(self.tab, "gnd_ai_denoise_enabled", False) else None,
            "state": DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False)),
            "curve_luts": curve_luts,
            "psf_kernel": self.tab.ai_ctrl._get_current_deconv_psf() if hasattr(self.tab, "_get_current_deconv_psf") else None,
            "mask_layers": mask_layers,
            "stars_layer": stars_layer,
            "has_image_layers": has_img_layers,
            "st_params": self.tab.panel_stretch.get_state() if hasattr(self.tab, "panel_stretch") and self.tab.panel_stretch is not None else {},
            "star_diff_params": {
                "strength": float(getattr(self.tab, "star_diff_strength", 0.0)),
                "radius": float(getattr(self.tab, "star_diff_radius", 20.0)),
                "threshold": float(getattr(self.tab, "star_diff_threshold", 0.45)),
                "color_boost": float(getattr(self.tab, "star_diff_color_boost", 0.5)),
                "mode": getattr(self.tab, "star_diff_mode", "screen"),
            },
            "target_cs": target_cs,
            "overwrite_if_changed": bool(get_config_val("export_overwrite_if_changed", False)),
        }

        worker = CallableTaskWorker(lambda emit_prog: _execute_export_job(job, emit_prog), pass_progress=True, parent=self.tab)
        self.tab._export_worker = worker
        worker.progress_changed.connect(self.tab.set_canvas_progress)

        def _on_done(result):
            self.tab._export_worker = None
            if hasattr(self.tab, "_set_ai_processing_state"):
                self.tab.ai_ctrl._set_ai_processing_state(False)
            else:
                self.tab.unsetCursor()
            desc, icc_desc_str, logs = result
            for msg in logs:
                self.tab.log_message(msg)
            if (ext == '.psd') or ("PSD" in selected_filter and ext not in ['.tif', '.tiff', '.jpg', '.jpeg']):
                self.tab.log_message(f"Imagen PSD guardada en: {os.path.basename(p)} ({desc})")
                self.tab.set_canvas_progress(100, f"PSD guardado: {os.path.basename(p)}")
                if hasattr(self.tab, "show_toast"):
                    self.tab.show_toast(f"PSD guardado: {os.path.basename(p)}", slot="export", level="success")
            else:
                self.tab.log_message(f"Imagen guardada en: {os.path.basename(p)} ({desc} [{icc_desc_str}])")
                self.tab.set_canvas_progress(100, f"Imagen guardada: {os.path.basename(p)}")
                if hasattr(self.tab, "show_toast"):
                    self.tab.show_toast(f"Exportación lista: {os.path.basename(p)}", slot="export", level="success")

        def _on_err(err_msg: str):
            self.tab._export_worker = None
            if hasattr(self.tab, "_set_ai_processing_state"):
                self.tab.ai_ctrl._set_ai_processing_state(False)
            else:
                self.tab.unsetCursor()
            self.tab.hide_canvas_progress()
            self.tab.log_message(f"[ERROR EXPORT] Fallo al escribir el archivo: {err_msg}")
            QMessageBox.critical(self.tab, "Error de Exportación", f"Fallo al escribir el archivo:\n{err_msg}")

        worker.finished_success.connect(_on_done)
        worker.error_occurred.connect(_on_err)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def export_web_image(self) -> None:
        """Abre inmediatamente el diálogo modal de exportación web mientras la composición se genera en segundo plano."""
        if self.tab.image_32bit is None:
            if hasattr(self.tab, "show_canvas_notice"):
                self.tab.show_canvas_notice("No hay ninguna imagen cargada para exportar.")
            return

        h_full, w_full = self.tab.image_32bit.shape[:2]
        self.tab.log_message(f"Abriendo exportación Web y componiendo imagen en segundo plano ({w_full}x{h_full} px)...")

        # Captura inmutable en hilo UI: el QThread de exportación no debe leer widgets ni estado mutable
        img_32bit_snap = self.tab.image_32bit
        sl_img_snap = self.tab.image_starless
        st_img_snap = self.tab.image_stars
        cur_mask_snap = self.tab.current_mask.copy() if self.tab.current_mask is not None else None
        view_mode_snap = int(getattr(self.tab, 'view_layer_mode', 0))
        star_intensity_snap = float(getattr(self.tab, 'star_intensity', 1.0))
        has_img_layers_snap = hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.has_image_layers()
        starless_params_snap = (
            self.tab._starless_filter_params()
            if (sl_img_snap is not None and st_img_snap is not None)
            else None
        )
        cached_sl_ai_snap = getattr(self.tab, '_cache_starless_ai', None)
        sl_ai_enabled_snap = bool(getattr(self.tab, 'starless_ai_denoise_enabled', False))
        cached_gnd_ai_snap = self.tab._cache_ground_ai if getattr(self.tab, 'gnd_ai_denoise_enabled', False) else None
        state_snap = DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False))

        curve_luts_snap: Dict[str, np.ndarray] = {}
        if hasattr(self.tab, 'curve_widget'):
            for cname in ("rgb", "hue_sat", "luma_sat"):
                if not self.tab.curve_widget.is_identity(cname):
                    curve_luts_snap[cname] = np.array(self.tab.curve_widget.get_lut(cname), copy=True)

        psf_kernel_snap = self.tab.ai_ctrl._get_current_deconv_psf() if hasattr(self.tab, '_get_current_deconv_psf') else None
        raw_layers = (
            self.tab.mask_layers_widget.layers
            if (hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.layers)
            else None
        )
        mask_layers_snap = [l.shallow_snapshot() for l in raw_layers] if raw_layers else None

        init_stretch_mode = str(getattr(self.tab, "initial_stretch_mode", "mtf"))
        init_bp = float(getattr(self.tab, "initial_bp", 0.0))
        init_mtf = float(getattr(self.tab, "initial_mtf", 0.1))
        init_ghs_sp = float(getattr(self.tab, "initial_ghs_sp", 0.02))
        init_ghs_d = float(getattr(self.tab, "initial_ghs_d", 5.0))
        init_ghs_b = float(getattr(self.tab, "initial_ghs_b", 2.0))
        init_ghs_hp = float(getattr(self.tab, "initial_ghs_hp", 0.0))
        init_ghs_lp = float(getattr(self.tab, "initial_ghs_lp", 0.0))
        init_ghs_bp = float(getattr(self.tab, "initial_ghs_bp", 0.0))
        init_ghs_cm = str(getattr(self.tab, "initial_ghs_color_mode", "luma"))

        def _render_full_composite(layers_override: Optional[List[Any]] = None) -> Optional[np.ndarray]:
            _, full_mask = _prepare_export_sky_mask(cur_mask_snap, (h_full, w_full))

            if sl_img_snap is not None and st_img_snap is not None:
                if view_mode_snap == 2:
                    full_base = st_img_snap
                else:
                    proc_sl, _, _ = process_starless_base_array(
                        sl_img_snap,
                        full_mask,
                        is_full_res=True,
                        is_draft=False,
                        crop_rect=None,
                        full_shape=(h_full, w_full),
                        cached_starless_ai=cached_sl_ai_snap,
                        starless_ai_enabled=sl_ai_enabled_snap,
                        pre_starless_img=None,
                        **(starless_params_snap or {}),
                    )
                    if has_img_layers_snap or view_mode_snap == 1:
                        full_base = proc_sl
                    else:
                        full_base = np.clip(proc_sl + (st_img_snap * star_intensity_snap), 0.0, 1.0)
            else:
                full_base = img_32bit_snap

            active_layers = mask_layers_snap if layers_override is None else layers_override
            return apply_developer_pipeline(
                target_img=full_base,
                state=state_snap,
                precomputed_mask=full_mask,
                image_stars=st_img_snap,
                image_starless=sl_img_snap,
                mask_layers=active_layers,
                curve_luts=curve_luts_snap,
                psf_kernel=psf_kernel_snap,
                is_preview=False,
                is_scrubbing=False,
                crop_rect=None,
                full_shape=(h_full, w_full),
                cached_ground_ai=cached_gnd_ai_snap,
                is_full_res=True,
            )

        def _render_before_linear() -> Optional[np.ndarray]:
            if init_stretch_mode == "ghs":
                return apply_ghs_stretch(
                    img_32bit_snap,
                    sp=init_ghs_sp,
                    d=init_ghs_d,
                    b=init_ghs_b,
                    hp=init_ghs_hp,
                    lp=init_ghs_lp,
                    bp=init_ghs_bp,
                    color_mode=init_ghs_cm,
                )
            return manual_stretch(img_32bit_snap, black_point=init_bp, midtone=init_mtf)

        def _is_annot_layer(layer: Any) -> bool:
            return (
                getattr(layer, "mask_type", None) == MASK_TYPE_IMAGE_RASTER
                and "constelaciones" in str(getattr(layer, "name", "")).lower()
            )

        compare_variants: Dict[str, Dict[str, Any]] = {}
        if mask_layers_snap:
            annot_layers = [l for l in mask_layers_snap if _is_annot_layer(l)]
            if annot_layers:
                any_annot_on = any(bool(getattr(l, "enabled", True)) for l in annot_layers)

                def _clone_layers_with_annot(enabled_flag: bool) -> List[Any]:
                    cloned = []
                    for l in mask_layers_snap:
                        c = l.shallow_snapshot()
                        if _is_annot_layer(c):
                            c.enabled = enabled_flag
                        cloned.append(c)
                    return cloned

                compare_variants["sky_annotations"] = {
                    "label": "Foto limpia vs Anotaciones (Plate Solver)",
                    "before": (lambda: _render_full_composite(_clone_layers_with_annot(False))) if any_annot_on else None,
                    "after": None if any_annot_on else (lambda: _render_full_composite(_clone_layers_with_annot(True))),
                    "suffixes": ("_1_limpia", "_2_anotada"),
                }

        compare_variants["linear_vs_dev"] = {
            "label": "Sin revelar (Base lineal) vs Revelado",
            "before": _render_before_linear,
            "after": None,
            "suffixes": ("_1_antes", "_2_revelado"),
        }

        from gui.dialog_web_export import WebExportDialog, extract_exif_bytes
        exif_bytes = extract_exif_bytes(self.tab.active_filepath) if getattr(self.tab, 'active_filepath', None) else None
        base_name = os.path.splitext(os.path.basename(self.tab.active_filepath))[0] if getattr(self.tab, 'active_filepath', None) else "revelado_astroloom"
        src_cs = getattr(self.tab, 'current_color_space', 'srgb')

        dlg = WebExportDialog(
            image_buffer=None,
            render_fn=_render_full_composite,
            initial_dimensions=(w_full, h_full),
            default_filename=base_name,
            exif_bytes=exif_bytes,
            source_colorspace=src_cs,
            compare_variants=compare_variants,
            parent=self.tab,
        )
        dlg.exec()
            
    def save_project(self) -> bool:
        """Guarda el proyecto en el archivo actual (.devloom) o solicita ruta si es nuevo (Ctrl+S)."""
        if self.tab.image_32bit is None:
            self.tab.log_message("[AVISO] No hay ninguna imagen cargada para guardar como proyecto.")
            return False

        if self.tab.current_project_path:
            return self._do_save_project(self.tab.current_project_path)
        else:
            return self.save_project_as_dialog()

    def save_project_as_dialog(self) -> bool:
        """Abre el diálogo para guardar el proyecto con un nuevo nombre (Ctrl+Shift+S)."""
        if self.tab.image_32bit is None:
            self.tab.log_message("[AVISO] No hay ninguna imagen cargada para guardar como proyecto.")
            return False

        cfg = load_config()
        default_dir = cfg.get("developer_projects_dir") or cfg.get("stacked_dir", os.getcwd())
        default_name = "mi_revelado.devloom"
        if self.tab.active_filepath:
            base_stem = os.path.splitext(os.path.basename(self.tab.active_filepath))[0]
            default_name = f"{base_stem}.devloom"

        init_path = os.path.join(default_dir, default_name)
        filepath, _ = QFileDialog.getSaveFileName(
            self.tab,
            "Guardar Proyecto de Revelado",
            init_path,
            "Proyecto AstroLoom (*.devloom *.loom);;Todos los archivos (*.*)"
        )
        if not filepath:
            return False

        if not filepath.lower().endswith((".devloom", ".loom")):
            filepath += ".devloom"

        return self._do_save_project(filepath)

    def _do_save_project(self, filepath: str) -> bool:
        """Ejecuta la serialización y compresión del proyecto .devloom en segundo plano sin bloquear la UI."""
        if getattr(self.tab, "_is_saving_project", False):
            self.tab.log_message("[AVISO] Ya hay un guardado de proyecto en curso.")
            return False

        self.tab._is_saving_project = True
        save_ok = False
        try:
            if hasattr(self.tab, "_set_ai_processing_state"):
                self.tab.ai_ctrl._set_ai_processing_state(True)
            else:
                self.tab.setCursor(Qt.WaitCursor)
            self.tab.log_message(f"--- Guardando proyecto: {os.path.basename(filepath)} ---")
            self.tab.set_canvas_progress(5, "Iniciando guardado de proyecto...")

            # Instantánea segura en hilo UI antes de entrar en el worker
            state_dict = self.tab._capture_state(include_mask_layers=False)
            raw_layers = self.tab.mask_layers_widget.layers if hasattr(self.tab, 'mask_layers_widget') else []
            layers = [l.shallow_snapshot() if hasattr(l, "shallow_snapshot") else l for l in raw_layers]
            master_mask = self.tab.current_mask
            active_filepath = self.tab.active_filepath
            img_32 = self.tab.image_32bit

            starnet_data = None
            if getattr(self.tab, 'image_starless', None) is not None or getattr(self.tab, 'image_stars', None) is not None:
                starnet_data = {
                    "image_starless": getattr(self.tab, 'image_starless', None),
                    "image_stars": getattr(self.tab, 'image_stars', None),
                    "raw_linear_starless": getattr(self.tab, 'raw_linear_starless', None),
                }

            ai_denoise_data = None
            sl_ai_cache = getattr(self.tab, '_cache_starless_ai', None)
            gnd_ai_cache = getattr(self.tab, '_cache_ground_ai', None)
            if sl_ai_cache is not None or gnd_ai_cache is not None:
                ai_denoise_data = {
                    "starless_ai": sl_ai_cache,
                    "ground_ai": gnd_ai_cache,
                    "starless_ai_enabled": bool(getattr(self.tab, 'starless_ai_denoise_enabled', False)),
                    "ground_ai_enabled": bool(getattr(self.tab, 'gnd_ai_denoise_enabled', False)),
                }

            proj_pipeline_version = int(getattr(self.tab, "pipeline_version", 2))
            has_embedded_base = bool(getattr(self.tab, "_has_embedded_base", False))

            def _save_job(emit_progress) -> bool:
                cropped_base = (
                    img_32
                    if (starnet_data is None and _should_embed_base_image(active_filepath, img_32, has_embedded_base))
                    else None
                )

                from core.project_io import save_devloom_project
                return bool(save_devloom_project(
                    file_path=filepath,
                    developer_state=state_dict,
                    mask_layers=layers,
                    master_sky_mask=master_mask,
                    source_image_path=active_filepath,
                    starnet_data=starnet_data,
                    cropped_base_image=cropped_base,
                    ai_denoise_data=ai_denoise_data,
                    progress_callback=emit_progress,
                    pipeline_version=proj_pipeline_version,
                ))

            def _on_prog(pct: int, msg: str):
                self.tab.set_canvas_progress(pct, msg)
                self.tab.log_message(f"[PROYECTO] {msg}")

            ok = bool(run_callable_task_modal(
                self.tab,
                _save_job,
                pass_progress=True,
                on_progress=_on_prog,
                worker_holder=(self.tab, "_save_worker"),
            ))

            if ok:
                self.tab.current_project_path = os.path.abspath(filepath)
                self.tab._is_dirty = False
                self.tab._update_project_ui_status()
                self.tab.log_message(f"✓ Proyecto guardado correctamente: {os.path.basename(filepath)}")
                self.tab.set_canvas_progress(100, "Proyecto guardado")
                if hasattr(self.tab, "show_toast"):
                    self.tab.show_toast(f"Proyecto guardado: {os.path.basename(filepath)}", slot="project", level="success")
                save_ok = True
                return True
            else:
                self.tab.log_message("[ERROR] No se pudo guardar el archivo de proyecto.")
                return False
        except Exception as e:
            self.tab.log_message(f"[ERROR] Excepción al guardar proyecto: {e}")
            QMessageBox.critical(self.tab, "Error al guardar", f"Fallo al guardar el proyecto:\n{e}")
            return False
        finally:
            self.tab._is_saving_project = False
            self.tab._save_worker = None
            if not save_ok:
                self.tab.hide_canvas_progress()
            if hasattr(self.tab, "_set_ai_processing_state"):
                self.tab.ai_ctrl._set_ai_processing_state(False)
            else:
                self.tab.unsetCursor()

    def open_project_dialog(self):
        """Abre un diálogo para seleccionar y cargar un proyecto .devloom (Ctrl+O)."""
        if getattr(self.tab, "_is_saving_project", False):
            return
        if not self.tab._check_unsaved_changes():
            return

        cfg = load_config()
        default_dir = cfg.get("developer_projects_dir") or cfg.get("stacked_dir", os.getcwd())

        filepath, _ = QFileDialog.getOpenFileName(
            self.tab,
            "Abrir Proyecto de Revelado",
            default_dir,
            "Proyecto AstroLoom (*.devloom *.loom);;Todos los archivos (*.*)"
        )
        if filepath:
            self.load_project(filepath)

    def load_project(self, filepath: str) -> bool:
        """Carga una sesión completa de desarrollo desde un archivo .devloom en hilo secundario con progreso."""
        if getattr(self.tab, "_is_saving_project", False) or getattr(self.tab, "_is_loading_project", False):
            return False
        from core.project_io import load_devloom_project, resolve_source_image_path
        self.tab._is_loading_project = True
        progress = None
        cancel_flag = [False]
        try:
            self.tab.setCursor(Qt.WaitCursor)
            self.tab.log_message(f"--- Abriendo proyecto: {os.path.basename(filepath)} ---")

            progress = QProgressDialog("Abriendo proyecto...", "Cancelar", 0, 100, self.tab)
            progress.setWindowTitle("Cargar Proyecto AstroLoom")
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.setAutoReset(False)
            progress.setAutoClose(False)
            progress.setValue(5)

            def _on_cancel():
                cancel_flag[0] = True
                w = getattr(self.tab, "_load_worker", None)
                if w is not None:
                    w.cancel()

            progress.canceled.connect(_on_cancel)
            progress.show()

            def on_progress(pct: int, msg: str):
                if progress and not cancel_flag[0] and not progress.wasCanceled():
                    progress.setValue(pct)
                    progress.setLabelText(msg)
                self.tab.log_message(f"[PROYECTO] {msg}")

            def _load_devloom_job(worker, emit_prog):
                data = load_devloom_project(filepath, progress_callback=emit_prog)
                if worker.is_cancelled():
                    raise InterruptedError("Carga de proyecto cancelada.")
                return data

            proj_data = run_callable_task_modal(
                self.tab,
                _load_devloom_job,
                pass_progress=True,
                pass_worker=True,
                on_progress=on_progress,
                worker_holder=(self.tab, "_load_worker"),
            )
            if cancel_flag[0] or (progress is not None and progress.wasCanceled()):
                raise InterruptedError("Carga de proyecto cancelada.")

            source_info = proj_data.get("source_image", {})
            img_filename = source_info.get("filename") or "desconocida"
            cropped_base = proj_data.get("cropped_base_image")

            # 1. Resolver ruta de la imagen base
            on_progress(30, f"Localizando imagen base: {img_filename}...")
            resolved_img_path = resolve_source_image_path(source_info, filepath)
            if not resolved_img_path and cropped_base is None:
                if progress:
                    progress.hide()
                self.tab.unsetCursor()
                reply = QMessageBox.question(
                    self.tab,
                    "Imagen base no encontrada",
                    f"No se pudo encontrar la imagen base vinculada al proyecto:\n\n"
                    f"  ▶ Archivo: \"{img_filename}\"\n\n"
                    f"¿Deseas buscarla manualmente en tu equipo?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes
                )
                if reply == QMessageBox.Yes:
                    filtros = (
                        "Imágenes Astronómicas y RAW (*.tif *.tiff *.fits *.fit *.xisf *.nef *.cr2 *.cr3 *.arw *.dng);;"
                        "Archivos TIFF (*.tif *.tiff);;Archivos FITS (*.fits *.fit);;Archivos XISF (*.xisf);;Todos los archivos (*.*)"
                    )
                    found_path, _ = QFileDialog.getOpenFileName(
                        self.tab,
                        f"Localizar imagen base: {img_filename}",
                        os.path.dirname(filepath),
                        filtros
                    )
                    if found_path:
                        resolved_img_path = found_path
                    else:
                        self.tab.log_message("[AVISO] Carga de proyecto cancelada: no se seleccionó ninguna imagen.")
                        return False
                else:
                    self.tab.log_message(f"[AVISO] Carga de proyecto cancelada: imagen '{img_filename}' no disponible.")
                    return False
                if progress:
                    progress.show()
                self.tab.setCursor(Qt.WaitCursor)

            # 2. Cargar imagen base (incrustada si existe, si no desde disco en segundo plano)
            if cropped_base is not None:
                on_progress(45, f"Restaurando imagen base incrustada ({img_filename})...")
                from core.icc_manager import (
                    extract_icc_profile,
                    identify_colorspace_from_icc,
                    normalize_colorspace_name,
                )
                configured_cs = normalize_colorspace_name(get_config_val("icc_profile", "srgb"))
                embedded_icc = (
                    extract_icc_profile(resolved_img_path)
                    if (resolved_img_path and resolved_img_path.lower().endswith((".tif", ".tiff")))
                    else None
                )
                cs_loaded = identify_colorspace_from_icc(embedded_icc) if embedded_icc else configured_cs
                raw_img = np.ascontiguousarray(cropped_base, dtype=np.float32)
                had_nan = bool(np.isnan(raw_img).any() or np.isinf(raw_img).any())
                if had_nan:
                    raw_img = np.nan_to_num(raw_img, nan=0.0, posinf=1.0, neginf=0.0)
                raw_clip = np.clip(raw_img, 0.0, 1.0).astype(np.float32)
                base_display_path = resolved_img_path or source_info.get("absolute_path") or img_filename
            else:
                on_progress(45, f"Cargando imagen en memoria ({img_filename})...")

                def _load_base_job(worker):
                    from core.icc_manager import (
                        extract_icc_profile,
                        identify_colorspace_from_icc,
                        normalize_colorspace_name,
                    )
                    configured_cs = normalize_colorspace_name(get_config_val("icc_profile", "srgb"))
                    embedded_icc = (
                        extract_icc_profile(resolved_img_path)
                        if resolved_img_path.lower().endswith((".tif", ".tiff"))
                        else None
                    )
                    cs_loaded = identify_colorspace_from_icc(embedded_icc) if embedded_icc else configured_cs
                    raw_img = load_image_as_float32(resolved_img_path, color_space=cs_loaded)
                    if worker.is_cancelled():
                        raise InterruptedError("Carga de proyecto cancelada.")
                    had_nan = bool(np.isnan(raw_img).any() or np.isinf(raw_img).any())
                    if had_nan:
                        raw_img = np.nan_to_num(raw_img, nan=0.0, posinf=1.0, neginf=0.0)
                    raw_clip = np.clip(raw_img, 0.0, 1.0).astype(np.float32)
                    return raw_clip, cs_loaded, had_nan

                raw_clip, cs_loaded, had_nan = run_callable_task_modal(
                    self.tab,
                    _load_base_job,
                    pass_worker=True,
                    worker_holder=(self.tab, "_load_worker"),
                )
                if cancel_flag[0] or (progress is not None and progress.wasCanceled()):
                    raise InterruptedError("Carga de proyecto cancelada.")
                base_display_path = resolved_img_path
            if had_nan:
                self.tab.log_message("[AVISO] La imagen contenía píxeles indefinidos (NaN/Inf). Han sido saneados automáticamente.")

            master_mask = proj_data.get("master_sky_mask")
            self.load_image_direct(
                base_display_path,
                mask=master_mask,
                preloaded_raw=(raw_clip, cs_loaded),
            )

            # Conservar marca de base incrustada si existía en el contenedor
            if cropped_base is not None:
                self.tab._is_cropped = True
                self.tab._has_embedded_base = True

            # 3. Restaurar capas StarNet si estaban empaquetadas
            starnet_dict = proj_data.get("starnet", {})
            sl_img = starnet_dict.get("image_starless")
            st_img = starnet_dict.get("image_stars")
            raw_sl_img = starnet_dict.get("raw_linear_starless")

            if sl_img is not None and st_img is not None:
                on_progress(65, "Restaurando capas desacopladas de StarNet...")
                self.tab.image_starless = np.ascontiguousarray(sl_img, dtype=np.float32)
                self.tab.image_stars = np.ascontiguousarray(st_img, dtype=np.float32)
                self.tab.raw_linear_starless = np.ascontiguousarray(raw_sl_img, dtype=np.float32) if raw_sl_img is not None else None
                self.tab.starless_is_stretched = proj_data.get("starless_is_stretched", False)

                # Si las capas StarNet difieren dimensionalmente de la imagen base cargada
                # (por ejemplo, si se recortó la imagen en sesión antes de guardar el proyecto),
                # reconstruimos la base lineal 32-bit exacta a partir de las capas desacopladas.
                if self.tab.image_32bit is None or self.tab.image_32bit.shape[:2] != self.tab.image_starless.shape[:2]:
                    raw_base = self.tab.raw_linear_starless if self.tab.raw_linear_starless is not None else self.tab.image_starless
                    base_reconstructed = raw_base + self.tab.image_stars
                    self.tab.image_32bit = np.clip(base_reconstructed, 0.0, 1.0).astype(np.float32)
                    self.tab.canvas.set_native_image_size((self.tab.image_32bit.shape[1], self.tab.image_32bit.shape[0]))
                    self.tab._is_cropped = True

                self.tab._set_starnet_tools_enabled(True)
                self.tab.combo_layer.setEnabled(True)
                self.tab.slider_stars.setEnabled(True)
                self.tab._cache_starless_ai = None

            # Sincronizar máscara maestra a las dimensiones de la imagen base activa
            if master_mask is not None and self.tab.image_32bit is not None:
                if master_mask.shape[:2] != self.tab.image_32bit.shape[:2]:
                    self.tab.current_mask = cv2.resize(master_mask, (self.tab.image_32bit.shape[1], self.tab.image_32bit.shape[0]), interpolation=cv2.INTER_LINEAR)
                else:
                    self.tab.current_mask = master_mask.copy()
                self.tab.canvas.set_refined_mask(self.tab.current_mask)
                self.tab._update_mask_status_ui()

            self.tab._generate_preview_proxy()

            # 4. Restaurar capas de ajuste y máscaras locales
            on_progress(80, "Restaurando pila de capas y máscaras...")
            loaded_pv = int(proj_data.get("pipeline_version", 1))
            self.tab.pipeline_version = loaded_pv
            raw_layers = proj_data.get("mask_layers", [])
            dev_state = proj_data.get("developer_state", {})
            dev_state["mask_layers"] = raw_layers
            dev_state["pipeline_version"] = loaded_pv
            if hasattr(self.tab, "mask_layers_widget"):
                self.tab.mask_layers_widget.set_pipeline_version(loaded_pv)

            # 5. Restaurar estado de controles y paneles
            on_progress(90, "Restaurando parámetros de revelado y curvas...")
            if dev_state:
                self.tab._restore_state(dev_state, render_preview=False)

            self.tab._geometry_corrected = bool(proj_data.get("geometry_corrected", False))
            self.tab._lens_profile_name = str(proj_data.get("lens_profile_name", ""))
            if hasattr(self.tab, "lens_widget"):
                self.tab.lens_widget.set_already_corrected(self.tab._geometry_corrected, self.tab._lens_profile_name)

            # 5b. Restaurar cachés de reducción de ruido IA (NAFNet) y estado visual de botones
            ai_denoise_dict = proj_data.get("ai_denoise") or {}
            sl_ai = ai_denoise_dict.get("starless_ai")
            gnd_ai = ai_denoise_dict.get("ground_ai")
            self.tab._cache_starless_ai = np.ascontiguousarray(sl_ai, dtype=np.float32) if sl_ai is not None else None
            self.tab.starless_ai_denoise_enabled = bool(ai_denoise_dict.get("starless_ai_enabled", False)) and (self.tab._cache_starless_ai is not None)
            self.tab._cache_ground_ai = np.ascontiguousarray(gnd_ai, dtype=np.float32) if gnd_ai is not None else None
            self.tab.gnd_ai_denoise_enabled = bool(ai_denoise_dict.get("ground_ai_enabled", False)) and (self.tab._cache_ground_ai is not None)
            if hasattr(self.tab, 'panel_starnet'):
                self.tab.panel_starnet.set_ai_denoise_active(self.tab.starless_ai_denoise_enabled)
            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.set_ai_denoise_active(self.tab.starless_ai_denoise_enabled)
                self.tab.mask_layers_widget.set_ground_ai_denoise_active(self.tab.gnd_ai_denoise_enabled)

            # 6. Resetear historial de Deshacer/Rehacer al estado recién cargado
            self.tab.undo_stack.clear()
            self.tab.redo_stack.clear()
            if hasattr(self.tab, "_clear_undo_spills"):
                self.tab._clear_undo_spills()
            self.tab._last_committed_state = self.tab._capture_state()
            self.tab._update_undo_redo_buttons()

            # 7. Actualizar estado de proyecto
            self.tab.current_project_path = os.path.abspath(filepath)
            self.tab._is_dirty = False
            self.tab._update_project_ui_status()
            if hasattr(self.tab, "_refresh_metadata_inspector_if_open"):
                self.tab._refresh_metadata_inspector_if_open()

            # 8. Forzar renderizado y refresco inmediato
            on_progress(98, "Renderizando vista previa...")
            self.tab._is_loading_project = False
            self.tab._invalidate_pipeline_caches()
            self.tab.update_stretch_preview(immediate=True)
            self.tab.initial_bp = self.tab.panel_stretch.bp_val if hasattr(self.tab, 'panel_stretch') else 0.0
            self.tab.initial_mtf = self.tab.panel_stretch.mtf_val if hasattr(self.tab, 'panel_stretch') else 0.15
            self.tab.initial_stretch_mode = getattr(self.tab, "stretch_mode", "mtf")
            self.tab.initial_ghs_sp = self.tab.spin_ghs_sp.value() if hasattr(self.tab, 'spin_ghs_sp') else 0.02
            self.tab.initial_ghs_d = self.tab.spin_ghs_d.value() if hasattr(self.tab, 'spin_ghs_d') else 5.0
            self.tab.initial_ghs_b = self.tab.spin_ghs_b.value() if hasattr(self.tab, 'spin_ghs_b') else 2.0
            self.tab.initial_ghs_hp = self.tab.spin_ghs_hp.value() if hasattr(self.tab, 'spin_ghs_hp') else 0.0
            self.tab.initial_ghs_lp = self.tab.spin_ghs_lp.value() if hasattr(self.tab, 'spin_ghs_lp') else 0.0
            self.tab.initial_ghs_bp = self.tab.spin_ghs_bp.value() if hasattr(self.tab, 'spin_ghs_bp') else 0.0
            self.tab.initial_ghs_color_mode = getattr(self.tab, "ghs_color_mode", "luma")
            self.tab._generate_before_reference()
            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.invalidate_layer_thumbnail(None, rebuild_now=True)

            on_progress(100, f"Proyecto cargado: {os.path.basename(filepath)}")
            self.tab.log_message(f"✓ Proyecto cargado con éxito: {os.path.basename(filepath)}")
            return True

        except InterruptedError:
            self.tab.log_message("[AVISO] Carga de proyecto cancelada por el usuario.")
            return False
        except Exception as e:
            self.tab.log_message(f"[ERROR] Error al cargar proyecto: {e}")
            QMessageBox.critical(self.tab, "Error al cargar proyecto", f"No se pudo cargar el archivo:\n{e}")
            return False
        finally:
            self.tab._is_loading_project = False
            self.tab._load_worker = None
            if progress:
                progress.close()
                progress.deleteLater()
            self.tab.unsetCursor()
