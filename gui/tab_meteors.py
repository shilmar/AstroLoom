# gui/tab_meteors.py
"""
gui/tab_meteors.py - Pestaña dedicada para la Detección, Clasificación y Composición de Lluvias de Meteoros.

Implementa:
1. Ingesta de serie temporal de tomas de lluvia de estrellas (RAW, TIFF, FITS, JPEG).
2. Detección automática de trazas transitorias y descarte de balizas de aviación / satélites.
3. Reproyección astronómica homográfica de cada meteoro para compensar la rotación terrestre.
4. Estimación y visualización del radiante celeste con presets astronómicos (Perseidas, Gemínidas, etc.).
5. Tira de inspección y culling rápido para validación visual de meteoros reales vs. artefactos.
6. Fusión fotométrica de flujo neto sin degradación de SNR sobre fondo limpio apilado.
7. Exportación en TIFF 16-bit / 32-bit, PSD multicapa nativo y transferencia al Revelador.
"""

import os
import time
from collections import OrderedDict
from typing import Optional, List, Dict, Any, Callable, Tuple, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
import tifffile
import numpy as np
import cv2

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QFileDialog, QMessageBox, QComboBox, QCheckBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QProgressBar, QScrollArea, QSplitter, QFrame, QSizePolicy,
    QApplication, QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox, QSlider
)

from core.log_hub import log_hub
from gui.widgets.viewer_toolbar import ViewerToolbar, CanvasFooterBar

from core.stacking import load_image_as_float32
from core.meteors import (
    MeteorCandidate,
    MeteorSessionConfig,
    detect_streaks_in_frame,
    resolve_meteor_homographies,
    rebase_meteor_homographies,
    reproject_candidate_to_ref,
    estimate_radiant_intersection,
    classify_sporadics,
    refine_satellite_classifications,
    compose_meteor_shower_image,
    build_astrometry_from_homographies,
    compute_virtual_time_homographies,
    warp_sky_to_time,
    build_meteor_proxy_cache,
    render_meteor_proxy_at_time,
    export_meteor_layered_psd,
    load_fast_meteor_frame,
    ThreadSafeFrameCache,
    extract_frame_timestamp,
    save_meteor_session,
    load_meteor_session,
)
from core.panorama import extract_bright_stars, build_star_asterisms
from core.config_manager import get_config_val
from core.icc_manager import save_tiff_with_icc
from core.work_gate import get_global_work_gate, estimate_frame_work_bytes
from gui.canvas import MaskCanvas
from gui.ai_workers import AIHorizonWorker
from gui.widgets.drop_widgets import DropTableWidget
from gui.widgets.series_table_widget import SeriesFilesTableWidget
from gui.theme import (
    ACCENT_COBALT, BG_CARD, BORDER_BASE, CHART_GREEN, ON_PRIMARY, OVERLAY_ACTIVE, OVERLAY_WARN, STATUS_ERROR, STATUS_INFO, STATUS_SUCCESS, STYLE_RUN_ACTIVE, STYLE_RUN_CANCELLING, STYLE_RUN_IDLE, STYLE_SECONDARY_BTN, STYLE_SPECIAL_ACTION_BTN, STYLE_TRANSFER_BTN, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, apply_compact_table_style
)
from gui.icons import get_icon
from gui.widgets.collapsible_section import CollapsibleSection
from gui.widgets.lens_profile_widget import LensProfileWidget
from gui.widgets.precision_slider import PrecisionSliderRow
from gui.widgets.export_button import ExportSplitButton
from gui.base_worker import BaseCancelableWorker, stop_qthreads_on


class MeteorWorker(BaseCancelableWorker):
    """Worker en segundo plano para escaneo y composición de lluvias de meteoros."""
    progress = Signal(int, str)
    task_finished = Signal(object, str)
    cancelled = Signal()
    error = Signal(str)

    def __init__(self, task_type: str, params: Dict[str, Any]):
        super().__init__()
        self.task_type = task_type
        self.params = params

    def run(self):
        try:
            if self.task_type == "scan_meteors":
                self._run_scan()
            elif self.task_type == "fuse_meteors":
                self._run_fuse()
            elif self.task_type == "build_proxy":
                self._run_build_proxy()
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:
            if self._is_cancelled:
                self.cancelled.emit()
            else:
                self.error.emit(str(e))

    def _run_scan(self):
        files: List[str] = self.params["files"]
        ref_idx: int = self.params.get("ref_idx", 0)
        sens_sigma: float = self.params.get("sensitivity_sigma", 4.2)
        min_len: float = self.params.get("min_length_px", 24.0)
        max_len: float = self.params.get("max_length_px", 2500.0)
        filter_airplanes: bool = self.params.get("filter_airplanes", True)
        filter_satellites: bool = self.params.get("filter_satellites", True)
        tol_deg: float = self.params.get("radiant_tolerance_deg", 7.0)
        ground_mask: Optional[np.ndarray] = self.params.get("ground_mask")
        mount_mode: str = self.params.get("mount_mode", "fixed_tripod")
        mask_mode: str = self.params.get("mask_mode", "fixed")
        lens_cfg: Optional[Dict[str, Any]] = self.params.get("lens_config")
        mask_already_corrected: bool = bool(self.params.get("mask_already_lens_corrected", False))

        total = len(files)
        if total < 2:
            raise ValueError("Se requieren al menos 2 tomas para escanear trazas diferenciales.")

        self.progress.emit(2, f"Cargando toma de referencia maestra ({os.path.basename(files[ref_idx])})...")
        ref_img_scan, scale_ref = load_fast_meteor_frame(files[ref_idx])
        if lens_cfg is not None:
            from core.lens_profiles import apply_lens_correction_to_frame, apply_lens_correction_to_mask
            ref_img_scan = apply_lens_correction_to_frame(ref_img_scan, lens_cfg)
            if ground_mask is not None and not mask_already_corrected:
                ground_mask = apply_lens_correction_to_mask(ground_mask, lens_cfg)
        h_ref_scan, w_ref_scan = ref_img_scan.shape[:2]
        h_ref_full = int(round(h_ref_scan * scale_ref))
        w_ref_full = int(round(w_ref_scan * scale_ref))

        ref_asterisms = None
        if mount_mode != "star_tracker":
            self.progress.emit(5, "Extrayendo asterismos estelares de referencia...")
            ref_sky_img = ref_img_scan
            if ground_mask is not None:
                from core.meteors import extract_sky_mask
                sky_ref_u8 = extract_sky_mask(ground_mask, ref_img_scan.shape[:2], erode_px=15)
                if sky_ref_u8 is not None:
                    ref_sky_img = ref_img_scan * (sky_ref_u8[..., None] if ref_img_scan.ndim == 3 else sky_ref_u8)
            pts_ref = extract_bright_stars(ref_sky_img, max_stars=90)
            feats_ref, quads_ref = (None, None)
            if len(pts_ref) >= 6:
                feats_ref, quads_ref = build_star_asterisms(pts_ref)
            ref_asterisms = (feats_ref, quads_ref, pts_ref) if (feats_ref is not None) else None

        # Configuración de hilos concurrentes optimizada (lee Ajustes -> cpu_workers)
        cfg_threads = get_config_val("cpu_workers", get_config_val("performance.max_cpu_threads", None))
        if cfg_threads and isinstance(cfg_threads, int) and cfg_threads > 0:
            eff_workers = min(cfg_threads, total)
        else:
            cpu_cnt = os.cpu_count() or 4
            eff_workers = min(max(2, cpu_cnt - 1), 8, total)

        frame_cache = ThreadSafeFrameCache(max_items=max(eff_workers * 2, 8), lens_config=lens_cfg)
        frame_cache.seed(files[ref_idx], ref_img_scan, scale_ref)
        work_gate = get_global_work_gate()
        meteor_frame_weight = estimate_frame_work_bytes(w_ref_scan, h_ref_scan, channels=3, working_multiplier=3.5)

        per_frame_masks: Dict[int, np.ndarray] = {}
        cached_masks: Optional[Dict[int, np.ndarray]] = self.params.get("cached_frame_masks")
        if mount_mode == "star_tracker" and mask_mode in ("every_4", "every_frame"):
            if cached_masks and all(i in cached_masks for i in range(total)):
                self.progress.emit(10, "Reutilizando máscaras IA en caché de la sesión...")
                per_frame_masks = dict(cached_masks)
            else:
                from core.ai_horizon import auto_detect_sky_mask
                step = 4 if mask_mode == "every_4" else 1
                key_indices = sorted(set(range(0, total, step)) | {ref_idx})
                for k_pos, k_idx in enumerate(key_indices):
                    if self._is_cancelled:
                        raise InterruptedError("Operación cancelada por el usuario.")
                    pct = int(6 + 14 * (k_pos / max(1, len(key_indices))))
                    self.progress.emit(pct, f"Calculando máscara IA de horizonte ({k_pos + 1}/{len(key_indices)})...")
                    img_k, _ = frame_cache.get_or_load(files[k_idx])
                    m_k, _ = auto_detect_sky_mask(img_k, feather_radius=7, threshold=0.5)
                    per_frame_masks[k_idx] = m_k
                if mask_mode == "every_4":
                    last_m = per_frame_masks.get(0)
                    for i in range(total):
                        if i in per_frame_masks and (i % 4 == 0):
                            last_m = per_frame_masks[i]
                        elif i not in per_frame_masks and last_m is not None:
                            per_frame_masks[i] = last_m
            if ref_idx in per_frame_masks:
                ground_mask = per_frame_masks[ref_idx]

        def _process_single_frame(idx: int) -> Tuple[int, List[MeteorCandidate]]:
            if self._is_cancelled:
                return idx, []

            target_fp = files[idx]
            neighbor_idx = idx - 1 if idx > 0 else min(1, total - 1)
            neighbor_fp = files[neighbor_idx]
            frame_mask = per_frame_masks.get(idx, ground_mask)

            with work_gate.hold(meteor_frame_weight, cancel_check=lambda: self._is_cancelled):
                curr_img, scale_factor = frame_cache.get_or_load(target_fp)
                bg_img, _ = frame_cache.get_or_load(neighbor_fp)

                cands = detect_streaks_in_frame(
                    img_curr=curr_img,
                    img_bg=bg_img,
                    filepath=target_fp,
                    frame_idx=idx,
                    start_id=1,
                    sensitivity_sigma=sens_sigma,
                    min_length_px=min_len,
                    max_length_px=max_len,
                    filter_airplanes=filter_airplanes,
                    filter_satellites=filter_satellites,
                    scale_factor=scale_factor,
                    ground_mask=frame_mask
                )

            return idx, cands

        base_prog = 20 if per_frame_masks else 10
        self.progress.emit(base_prog, f"Iniciando escaneo paralelo ({eff_workers} hilos CPU)...")
        completed_tasks: List[Tuple[int, List[MeteorCandidate]]] = []

        with ThreadPoolExecutor(max_workers=eff_workers) as executor:
            future_to_idx = {executor.submit(_process_single_frame, i): i for i in range(total)}
            done_count = 0
            for fut in as_completed(future_to_idx):
                if self._is_cancelled:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise InterruptedError("Operación cancelada por el usuario.")

                idx_res, cands_res = fut.result()
                completed_tasks.append((idx_res, cands_res))
                done_count += 1
                prog = int(base_prog + (80 - base_prog) * (done_count / total))
                self.progress.emit(prog, f"Escaneadas ({done_count}/{total}) tomas: {os.path.basename(files[idx_res])}...")

        # Ordenar por índice de fotograma y resolver alineación astrométrica (solo en Trípode Fijo)
        completed_tasks.sort(key=lambda t: t[0])
        astrometry_out: Optional[Dict[str, Any]] = None
        if mount_mode == "star_tracker":
            self.progress.emit(84, "Modo Star Tracker: omitiendo compensación de rotación terrestre...")
            homographies_map: Dict[int, Optional[np.ndarray]] = {i: None for i in range(total)}
        else:
            frames_with_cands = [idx_res for idx_res, cands_res in completed_tasks if cands_res]
            astrometry_out = {"timestamps": dict(self.params.get("cached_timestamps") or {})}
            homographies_map = resolve_meteor_homographies(
                files=files,
                ref_idx=ref_idx,
                target_indices=frames_with_cands,
                frame_cache=frame_cache,
                ref_img_scan=ref_img_scan,
                scale_ref=scale_ref,
                ref_asterisms=ref_asterisms,
                ground_mask=ground_mask,
                progress_callback=lambda p, m: self.progress.emit(p, m),
                astrometry_out=astrometry_out,
            )

        all_candidates: List[MeteorCandidate] = []
        next_cand_id = 1

        for idx_res, cands_res in completed_tasks:
            H_res = homographies_map.get(idx_res)
            for c in cands_res:
                reproject_candidate_to_ref(c, H_res)
                c.id = next_cand_id
                next_cand_id += 1
                all_candidates.append(c)

        # Refinar satélites multicuadro y cruces orbitales (Propuestas 2 y 3A)
        self.progress.emit(86, "Analizando persistencia orbital y cruces de satélites...")
        refine_satellite_classifications(all_candidates, filter_satellites=filter_satellites)

        # Estimar punto radiante óptimo por intersección
        self.progress.emit(88, "Calculando punto radiante celeste óptimo...")
        radiant_pt = estimate_radiant_intersection(all_candidates, (h_ref_full, w_ref_full))

        if radiant_pt is not None:
            self.progress.emit(94, f"Radiante estimado en ({radiant_pt[0]:.1f}, {radiant_pt[1]:.1f}) px. Clasificando esporádicos...")
            classify_sporadics(all_candidates, radiant_pt, tolerance_deg=tol_deg)

        self.progress.emit(100, f"Escaneo finalizado: {len(all_candidates)} trazas detectadas.")
        result = {
            "candidates": all_candidates,
            "radiant_pt": radiant_pt,
            "homographies": homographies_map,
            "astrometry": astrometry_out,
            "ref_img": ref_img_scan,
            "files": files,
            "ref_idx": ref_idx,
            "frame_masks": per_frame_masks,
            "ref_mask": ground_mask,
        }
        self.task_finished.emit(result, "scan_meteors")

    def _run_fuse(self):
        base_img: np.ndarray = self.params["base_img"]
        candidates: List[MeteorCandidate] = self.params["candidates"]
        homographies_map: Dict[int, Optional[np.ndarray]] = self.params["homographies"]
        boost: float = self.params.get("boost_flux", 1.0)
        include_sporadics: bool = self.params.get("include_sporadics", False)
        ground_mask: Optional[np.ndarray] = self.params.get("ground_mask")
        feather: int = self.params.get("feather_px", 10)
        scanned_files: List[str] = self.params.get("scanned_files") or []
        old_ref_idx: Optional[int] = self.params.get("old_ref_idx")
        new_ref_path: Optional[str] = self.params.get("new_ref_path")
        mount_mode: str = self.params.get("mount_mode", "fixed_tripod")
        lens_cfg: Optional[Dict[str, Any]] = self.params.get("lens_config")
        mask_already_corrected: bool = bool(self.params.get("mask_already_lens_corrected", False))
        base_is_custom_sky: bool = bool(self.params.get("base_is_custom_sky", False))
        target_ts: Optional[float] = self.params.get("target_time_ts")
        astrometry: Optional[Dict[str, Any]] = self.params.get("astrometry")
        base_radiant_pt: Optional[Tuple[float, float]] = self.params.get("radiant_point")

        def _check_cancel() -> None:
            if self._is_cancelled:
                raise InterruptedError("Operación cancelada por el usuario.")

        _check_cancel()
        if lens_cfg is not None:
            from core.lens_profiles import apply_lens_correction_to_frame, apply_lens_correction_to_mask
            if not base_is_custom_sky:
                base_img = apply_lens_correction_to_frame(base_img, lens_cfg)
            if ground_mask is not None and not mask_already_corrected:
                ground_mask = apply_lens_correction_to_mask(ground_mask, lens_cfg)

        _check_cancel()
        new_ref_idx = old_ref_idx
        radiant_pt = None
        if (
            mount_mode != "star_tracker"
            and scanned_files
            and old_ref_idx is not None
            and new_ref_path
            and new_ref_path in scanned_files
        ):
            target_idx = scanned_files.index(new_ref_path)
            if target_idx != old_ref_idx:
                homographies_map = rebase_meteor_homographies(
                    files=scanned_files,
                    old_ref_idx=old_ref_idx,
                    new_ref_idx=target_idx,
                    homographies_map=homographies_map,
                    candidates=candidates,
                    ground_mask=ground_mask,
                    progress_callback=self.progress.emit,
                    lens_config=lens_cfg,
                )
                _check_cancel()
                new_ref_idx = target_idx
                radiant_pt = estimate_radiant_intersection(candidates, base_img.shape[:2])
                if astrometry is not None:
                    astrometry = dict(astrometry)
                    astrometry["ref_idx"] = new_ref_idx

        eff_homographies = homographies_map
        reprojected_override: Optional[Dict[int, Tuple[Tuple[float, float], Tuple[float, float]]]] = None
        radiant_pt_t: Optional[Tuple[float, float]] = None
        warped_base: Optional[np.ndarray] = None

        _check_cancel()
        if mount_mode != "star_tracker" and target_ts is not None and astrometry is not None:
            timestamps = astrometry.get("timestamps") or {}
            t_ref = float(timestamps.get(new_ref_idx, 0.0)) if new_ref_idx is not None else 0.0
            if t_ref > 0.0 and abs(float(target_ts) - t_ref) >= 0.5:
                H_ref_to_t, eff_candidate_map = compute_virtual_time_homographies(
                    astrometry, homographies_map, float(target_ts)
                )
                if H_ref_to_t is not None:
                    eff_homographies = eff_candidate_map
                    # Usar el frame real más cercano a t cuando no hay cielo apilado externo para evitar bordes vacíos
                    valid_anchor_indices = [
                        i for i, ts in timestamps.items()
                        if 0 <= i < len(scanned_files) and ts > 0.0
                    ]
                    if not base_is_custom_sky and valid_anchor_indices:
                        anchor_idx = min(valid_anchor_indices, key=lambda i: abs(float(timestamps[i]) - float(target_ts)))
                        if anchor_idx != new_ref_idx:
                            self.progress.emit(3, f"Cargando cielo ancla cercano ({os.path.basename(scanned_files[anchor_idx])})...")
                            anchor_img = load_image_as_float32(scanned_files[anchor_idx])
                            _check_cancel()
                            if lens_cfg is not None:
                                from core.lens_profiles import apply_lens_correction_to_frame
                                anchor_img = apply_lens_correction_to_frame(anchor_img, lens_cfg)
                            H_base_to_t, _ = compute_virtual_time_homographies(
                                astrometry, homographies_map, float(target_ts), base_ts=float(timestamps[anchor_idx])
                            )
                            base_img = warp_sky_to_time(anchor_img, H_base_to_t, ground_mask=ground_mask, feather_px=feather)
                        else:
                            base_img = warp_sky_to_time(base_img, H_ref_to_t, ground_mask=ground_mask, feather_px=feather)
                    else:
                        base_img = warp_sky_to_time(base_img, H_ref_to_t, ground_mask=ground_mask, feather_px=feather)
                    _check_cancel()

                    warped_base = base_img
                    reprojected_override = {}
                    for c in candidates:
                        H_c = eff_homographies.get(c.frame_index)
                        if H_c is not None:
                            pts = np.array([[c.start_pt[0], c.start_pt[1]], [c.end_pt[0], c.end_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)
                            w_pts = cv2.perspectiveTransform(pts, H_c)
                            reprojected_override[c.id] = (
                                (float(w_pts[0, 0, 0]), float(w_pts[0, 0, 1])),
                                (float(w_pts[1, 0, 0]), float(w_pts[1, 0, 1])),
                            )
                        else:
                            reprojected_override[c.id] = (c.start_pt, c.end_pt)

                    ref_rad = radiant_pt or base_radiant_pt
                    if ref_rad is not None:
                        r_arr = np.array([[[ref_rad[0], ref_rad[1]]]], dtype=np.float32)
                        rw = cv2.perspectiveTransform(r_arr, H_ref_to_t)[0, 0]
                        if np.all(np.isfinite(rw)):
                            radiant_pt_t = (float(rw[0]), float(rw[1]))

        fused = compose_meteor_shower_image(
            base_image=base_img,
            candidates=candidates,
            homographies_map=eff_homographies,
            boost_flux=boost,
            include_sporadics=include_sporadics,
            ground_mask=ground_mask,
            feather_px=feather,
            progress_callback=self.progress.emit,
            lens_config=lens_cfg,
            cancel_check=lambda: self._is_cancelled,
            reprojected_override=reprojected_override,
            flux_boost_map=self.params.get("flux_boost_map"),
        )
        _check_cancel()
        self.task_finished.emit(
            {
                "fused": fused,
                "homographies": homographies_map,
                "effective_homographies": eff_homographies,
                "reprojected_override": reprojected_override,
                "radiant_pt_t": radiant_pt_t,
                "target_time_ts": target_ts,
                "warped_base": warped_base,
                "astrometry": astrometry,
                "ref_idx": new_ref_idx,
                "radiant_pt": radiant_pt,
            },
            "fuse_meteors",
        )

    def _run_build_proxy(self):
        base_img: Optional[np.ndarray] = self.params.get("base_img")
        ref_path: Optional[str] = self.params.get("ref_path")
        base_is_fast: bool = bool(self.params.get("base_is_fast", False))
        base_is_custom_sky: bool = bool(self.params.get("base_is_custom_sky", False))
        lens_cfg: Optional[Dict[str, Any]] = self.params.get("lens_config")
        ground_mask: Optional[np.ndarray] = self.params.get("ground_mask")
        mask_already_corrected: bool = bool(self.params.get("mask_already_lens_corrected", False))

        if base_img is None and ref_path:
            base_img, _ = load_fast_meteor_frame(ref_path)
            base_is_fast = True
        if base_img is None:
            self.task_finished.emit({"proxy_cache": None}, "build_proxy")
            return

        if lens_cfg is not None:
            from core.lens_profiles import apply_lens_correction_to_frame, apply_lens_correction_to_mask
            if not base_is_custom_sky and not base_is_fast:
                base_img = apply_lens_correction_to_frame(base_img, lens_cfg)
            if ground_mask is not None and not mask_already_corrected:
                ground_mask = apply_lens_correction_to_mask(ground_mask, lens_cfg)

        cache = build_meteor_proxy_cache(
            base_image=base_img,
            candidates=self.params["candidates"],
            homographies_map=self.params.get("homographies"),
            ground_mask=ground_mask,
            lens_config=lens_cfg,
            size_full=self.params.get("size_full"),
            max_dim=1200,
            feather_px=10,
            progress_callback=self.progress.emit,
            cancel_check=lambda: self._is_cancelled,
        )
        self.task_finished.emit({"proxy_cache": cache}, "build_proxy")


class MeteorTab(QWidget):
    """Pestaña maestra para la detección y composición de lluvias de meteoros."""
    export_to_developer = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.files_list: List[str] = []
        self.excluded_files: Set[str] = set()
        self.ref_idx: int = 0
        self._scanned_files: List[str] = []
        self._scanned_ref_idx: Optional[int] = None
        self._base_ref_path: Optional[str] = None
        self.candidates: List[MeteorCandidate] = []
        self.homographies_map: Dict[int, Optional[np.ndarray]] = {}
        self.radiant_point: Optional[Tuple[float, float]] = None
        self.base_reference_img: Optional[np.ndarray] = None
        self.custom_stacked_sky: Optional[np.ndarray] = None
        self.composite_result: Optional[np.ndarray] = None
        self.current_preview_img: Optional[np.ndarray] = None
        self.current_mask: Optional[np.ndarray] = None
        self.frame_masks: Dict[int, np.ndarray] = {}
        self._frame_masks_key: Optional[Tuple[Tuple[str, ...], str]] = None
        self._session_path: Optional[str] = None
        self._mask_provider: Optional[Callable[[], Optional[np.ndarray]]] = None
        self._pending_ai_lens_sig: Optional[tuple] = None
        self._inflight_ai_lens_sig: Optional[tuple] = None
        self._canvas_lens_sig: Optional[tuple] = None
        self._current_preview_idx: Optional[int] = None
        self._astrometry: Optional[Dict[str, Any]] = None
        self._target_time_ts: Optional[float] = None
        self._time_range: Optional[Tuple[float, float]] = None
        self._proxy_cache: Optional[Dict[str, Any]] = None
        self._sky_only_proxy: Optional[Dict[str, Any]] = None
        self._anchor_sky_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._effective_homographies: Optional[Dict[int, Optional[np.ndarray]]] = None
        self._display_reprojected: Dict[int, Tuple[Tuple[float, float], Tuple[float, float]]] = {}
        self._display_radiant_point: Optional[Tuple[float, float]] = None
        self._warped_base_for_psd: Optional[np.ndarray] = None
        self._preview_scale: float = 1.0
        self._is_time_preview_active: bool = False
        self._time_preview_timer = QTimer(self)
        self._time_preview_timer.setSingleShot(True)
        # Debounce durante el arrastre; al soltar el deslizador se renderiza de inmediato
        self._time_preview_timer.setInterval(100)
        self._time_preview_timer.timeout.connect(self._render_time_preview_tick)
        self.worker: Optional[MeteorWorker] = None
        self.proxy_worker: Optional[MeteorWorker] = None
        self.ai_worker: Optional[AIHorizonWorker] = None
        self._loading_fuse_base: bool = False
        self._fuse_base_gen: int = 0

        self._setup_ui()

    def set_stacker_mask_provider(self, provider: Callable[[], Optional[np.ndarray]]) -> None:
        """Permite importar la máscara de horizonte calculada en el Apilador."""
        self._mask_provider = provider

    def _setup_ui(self) -> None:
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        splitter_h = QSplitter(Qt.Horizontal)
        splitter_h.setChildrenCollapsible(True)

        # -------------------------------------------------------------
        # PANEL IZQUIERDO: Acordeón de Configuración y Control
        # -------------------------------------------------------------
        left_container = QWidget()
        left_container.setMinimumWidth(340)
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(2, 2, 2, 2)
        left_layout.setSpacing(6)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_content = QWidget()
        panel_layout = QVBoxLayout(scroll_content)
        panel_layout.setContentsMargins(2, 2, 6, 2)
        panel_layout.setSpacing(4)

        # SECCIÓN 1: Ingesta de Serie y Toma Maestra
        sec_ingest = CollapsibleSection("1. Ingesta de Serie Temporal", is_expanded=True, icon_name="camera")
        ingest_l = sec_ingest.content_layout

        btn_row_load = QHBoxLayout()
        self.btn_load_series = QPushButton("Cargar Serie...")
        self.btn_load_series.setIcon(get_icon("folder", color=TEXT_SECONDARY))
        self.btn_load_series.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_series.clicked.connect(self._on_load_series_clicked)

        self.btn_clear_series = QPushButton("Limpiar")
        self.btn_clear_series.setIcon(get_icon("trash", color=TEXT_SECONDARY))
        self.btn_clear_series.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_series.clicked.connect(self._on_clear_series_clicked)

        self.btn_set_ref = QPushButton("Marcar REF")
        self.btn_set_ref.setIcon(get_icon("target", color=TEXT_SECONDARY))
        self.btn_set_ref.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_set_ref.setToolTip("Establece la toma seleccionada como marco de referencia astronómica y composición")
        self.btn_set_ref.clicked.connect(self._on_set_ref_clicked)

        self.btn_blink = QPushButton("Visor Blink")
        self.btn_blink.setIcon(get_icon("eye", color=TEXT_SECONDARY))
        self.btn_blink.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_blink.setToolTip("Abre el visor interactivo Blink para revisar la serie de meteoros y descartar tomas con teclado (X/P)")
        self.btn_blink.clicked.connect(self.open_blink_viewer)

        btn_row_load.addWidget(self.btn_load_series)
        btn_row_load.addWidget(self.btn_clear_series)
        btn_row_load.addWidget(self.btn_set_ref)
        btn_row_load.addWidget(self.btn_blink)
        ingest_l.addLayout(btn_row_load)

        btn_row_session = QHBoxLayout()
        self.btn_save_session = QPushButton("Guardar Sesión...")
        self.btn_save_session.setIcon(get_icon("save", color=TEXT_SECONDARY))
        self.btn_save_session.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_save_session.setToolTip("Guarda la serie, referencia, parámetros, trazas detectadas y máscaras en un archivo .meteorloom")
        self.btn_save_session.clicked.connect(self._on_save_session_clicked)

        self.btn_load_session = QPushButton("Cargar Sesión...")
        self.btn_load_session.setIcon(get_icon("folder", color=TEXT_SECONDARY))
        self.btn_load_session.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_session.setToolTip("Restaura una sesión de lluvia de meteoros guardada (.meteorloom)")
        self.btn_load_session.clicked.connect(self._on_load_session_clicked)

        btn_row_session.addWidget(self.btn_save_session)
        btn_row_session.addWidget(self.btn_load_session)
        ingest_l.addLayout(btn_row_session)

        self.table_widget_files = SeriesFilesTableWidget(mode="meteors")
        self.table_widget_files.setMinimumHeight(140)
        self.table_files = self.table_widget_files.table
        self.files_list = self.table_widget_files.files_list
        self.excluded_files = self.table_widget_files.excluded_files
        self.table_widget_files.file_selected.connect(lambda row, p: self._preview_frame(row))
        self.table_widget_files.reference_changed.connect(lambda idx: setattr(self, "ref_idx", idx))
        self.table_widget_files.files_dropped.connect(self.add_series_files)
        ingest_l.addWidget(self.table_widget_files)

        panel_layout.addWidget(sec_ingest)

        # SECCIÓN 2: Corrección Óptica de Lente (.lcp)
        self.sec_lens = CollapsibleSection("2. Corrección Óptica de Lente (.lcp)", is_expanded=False, icon_name="camera")
        self.lens_widget = LensProfileWidget(show_preview_button=False)
        self.lens_widget.config_changed.connect(self._on_lens_config_changed)
        self.sec_lens.content_layout.addWidget(self.lens_widget)
        panel_layout.addWidget(self.sec_lens)

        # SECCIÓN 3: Máscara de Horizonte y Suelo (Prioridad antes del Escaneo)
        sec_mask = CollapsibleSection("3. Máscara de Horizonte y Suelo", is_expanded=True, icon_name="brush")
        mask_l = sec_mask.content_layout

        row_mask_btns = QHBoxLayout()
        self.btn_detect_ai_mask = QPushButton("Detectar por IA")
        self.btn_detect_ai_mask.setIcon(get_icon("sparkles", color=ACCENT_COBALT))
        self.btn_detect_ai_mask.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_detect_ai_mask.setToolTip("Segmentación semántica neuronal local (U²-Net) para delimitar el cielo y suelo automáticamente en 1 segundo.")
        self.btn_detect_ai_mask.clicked.connect(self._on_detect_ai_mask_clicked)

        self.btn_load_mask_file = QPushButton("Cargar Archivo...")
        self.btn_load_mask_file.setIcon(get_icon("folder", color=TEXT_SECONDARY))
        self.btn_load_mask_file.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_mask_file.setToolTip("Carga una imagen de máscara desde archivo (PNG, TIFF, JPG).")
        self.btn_load_mask_file.clicked.connect(self._on_load_mask_file_clicked)

        self.btn_import_mask = QPushButton("Del Apilador")
        self.btn_import_mask.setIcon(get_icon("layers", color=TEXT_SECONDARY))
        self.btn_import_mask.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_import_mask.setToolTip("Importa la máscara de horizonte calculada en el Apilador (Pestaña 1).")
        self.btn_import_mask.clicked.connect(self._on_import_mask_clicked)

        row_mask_btns.addWidget(self.btn_detect_ai_mask)
        row_mask_btns.addWidget(self.btn_load_mask_file)
        row_mask_btns.addWidget(self.btn_import_mask)
        mask_l.addLayout(row_mask_btns)

        row_mask_opts = QHBoxLayout()
        self.chk_show_mask = QCheckBox("Mostrar Máscara en Visor")
        self.chk_show_mask.setChecked(False)
        self.chk_show_mask.setToolTip("Superpone la máscara en tono rubí sobre la toma en el visor para inspección visual directa.")
        self.chk_show_mask.toggled.connect(self._on_toggle_show_mask)

        self.btn_clear_mask = QPushButton("Limpiar")
        self.btn_clear_mask.setIcon(get_icon("trash", color=TEXT_SECONDARY))
        self.btn_clear_mask.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_clear_mask.setToolTip("Elimina la máscara actual y permite el escaneo en todo el encuadre.")
        self.btn_clear_mask.clicked.connect(self._on_clear_mask_clicked)

        row_mask_opts.addWidget(self.chk_show_mask)
        row_mask_opts.addStretch()
        row_mask_opts.addWidget(self.btn_clear_mask)
        mask_l.addLayout(row_mask_opts)

        self.lbl_mask_status = QLabel("Máscara: Ninguna (suelo no protegido)")
        self.lbl_mask_status.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        mask_l.addWidget(self.lbl_mask_status)

        panel_layout.addWidget(sec_mask)

        # SECCIÓN 4: Detector Automático de Trazas y Bólidos
        sec_detect = CollapsibleSection("4. Detector de Meteoros y Trazas", is_expanded=True, icon_name="zap")
        det_l = sec_detect.content_layout

        row_mount = QHBoxLayout()
        lbl_mount = QLabel("Montura:")
        lbl_mount.setFixedWidth(135)
        self.combo_mount_mode = QComboBox()
        self.combo_mount_mode.addItem("Trípode Fijo (Suelo Estático)", "fixed_tripod")
        self.combo_mount_mode.addItem("Star Tracker (Seguimiento)", "star_tracker")
        self.combo_mount_mode.setToolTip(
            "Trípode Fijo: compensa la rotación terrestre alineando las trazas al cielo de referencia.\n"
            "Star Tracker: las estrellas ya están seguidas; omite la compensación de rotación."
        )
        self.combo_mount_mode.currentIndexChanged.connect(self._on_mount_mode_changed)
        row_mount.addWidget(lbl_mount)
        row_mount.addWidget(self.combo_mount_mode)
        det_l.addLayout(row_mount)

        self.row_mask_mode_widget = QWidget()
        row_mask_mode = QHBoxLayout(self.row_mask_mode_widget)
        row_mask_mode.setContentsMargins(0, 0, 0, 0)
        lbl_mask_mode = QLabel("Máscara Suelo:")
        lbl_mask_mode.setFixedWidth(135)
        self.combo_mask_mode = QComboBox()
        self.combo_mask_mode.addItem("Fija (Referencia / Actual)", "fixed")
        self.combo_mask_mode.addItem("Dinámica IA (Cada 4 frames)", "every_4")
        self.combo_mask_mode.addItem("Dinámica IA (Cada frame)", "every_frame")
        self.combo_mask_mode.setToolTip(
            "En Star Tracker el suelo se desplaza entre tomas. Recalcular la máscara IA evita falsos positivos en el horizonte."
        )
        row_mask_mode.addWidget(lbl_mask_mode)
        row_mask_mode.addWidget(self.combo_mask_mode)
        det_l.addWidget(self.row_mask_mode_widget)
        self.row_mask_mode_widget.setVisible(False)

        self.slider_sens = PrecisionSliderRow(
            title="Sensibilidad Detección",
            min_val=25,
            max_val=70,
            default_val=42,
            scale=10.0,
            unit=" σ",
            decimals=1,
            label_width=135
        )
        self.slider_sens.setToolTip("Umbral estadístico de corte en sigma. Un valor menor detecta meteoros más débiles; un valor mayor suprime ruido térmico.")
        det_l.addWidget(self.slider_sens)

        self.slider_min_len = PrecisionSliderRow(
            title="Longitud Mínima",
            min_val=10,
            max_val=150,
            default_val=24,
            scale=1.0,
            unit=" px",
            decimals=0,
            label_width=135
        )
        det_l.addWidget(self.slider_min_len)

        self.chk_filter_planes = QCheckBox("Descartar balizas de aviones (Rojo/Verde)")
        self.chk_filter_planes.setChecked(True)
        self.chk_filter_planes.setToolTip("Identifica automáticamente luces estroboscópicas rojas y verdes puras de navegación aérea.")
        det_l.addWidget(self.chk_filter_planes)

        self.chk_filter_sat = QCheckBox("Descartar trazas de satélites (Starlink)")
        self.chk_filter_sat.setChecked(True)
        self.chk_filter_sat.setToolTip("Descarta trazas ultralargas uniformes de borde a borde sin perfil asimétrico meteórico.")
        det_l.addWidget(self.chk_filter_sat)

        self.lbl_scan_mask_info = QLabel("Máscara: Ninguna (escaneo en todo el encuadre)")
        self.lbl_scan_mask_info.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        det_l.addWidget(self.lbl_scan_mask_info)

        self.btn_scan = QPushButton("ESCANEAR SERIE DE METEOROS")
        self.btn_scan.setIcon(get_icon("search", color=ON_PRIMARY))
        self.btn_scan.setFixedHeight(36)
        self.btn_scan.setCursor(Qt.PointingHandCursor)
        self.btn_scan.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_scan.clicked.connect(self._on_scan_clicked)
        det_l.addWidget(self.btn_scan)

        panel_layout.addWidget(sec_detect)

        # SECCIÓN 5: Radiante Celeste y Clasificación
        sec_radiant = CollapsibleSection("5. Radiante Celeste y Clasificación", is_expanded=True, icon_name="sparkles")
        rad_l = sec_radiant.content_layout

        self.slider_tol = PrecisionSliderRow(
            title="Tolerancia Radiante",
            min_val=2,
            max_val=20,
            default_val=7,
            unit="°",
            decimals=0,
            label_width=135
        )
        self.slider_tol.setToolTip("Divergencia máxima angular permitida respecto al radiante para clasificar como miembro de la lluvia.")
        rad_l.addWidget(self.slider_tol)

        self.chk_include_sporadics = QCheckBox("Incluir bólidos esporádicos en compuesto")
        self.chk_include_sporadics.setChecked(True)
        self.chk_include_sporadics.setToolTip("Si se desmarca, solo se fundirán los meteoros que convergen físicamente hacia el radiante.")
        self.chk_include_sporadics.toggled.connect(self._on_preview_params_changed)
        rad_l.addWidget(self.chk_include_sporadics)

        self.lbl_radiant_info = QLabel("Radiante: No calculado (ejecuta el escaneo)")
        self.lbl_radiant_info.setStyleSheet(f"color: {ACCENT_COBALT}; font-size: 12px; font-weight: bold;")
        rad_l.addWidget(self.lbl_radiant_info)

        panel_layout.addWidget(sec_radiant)

        # SECCIÓN 6: Fusión Fotométrica y Acabado
        sec_fuse = CollapsibleSection("6. Fusión Fotométrica y Acabado", is_expanded=True, icon_name="sliders")
        fuse_l = sec_fuse.content_layout

        row_sky = QHBoxLayout()
        self.btn_load_sky_stack = QPushButton("Cargar Cielo Apilado...")
        self.btn_load_sky_stack.setIcon(get_icon("layers", color=TEXT_SECONDARY))
        self.btn_load_sky_stack.setStyleSheet(STYLE_SECONDARY_BTN)
        self.btn_load_sky_stack.setToolTip("Opcional: Si tienes una imagen del cielo previamente apilada sin ruido (Pestaña 1), úsala como fondo maestro.")
        self.btn_load_sky_stack.clicked.connect(self._on_load_sky_stack_clicked)
        row_sky.addWidget(self.btn_load_sky_stack)
        fuse_l.addLayout(row_sky)

        self.slider_boost = PrecisionSliderRow(
            title="Realce de Flujo",
            min_val=10,
            max_val=300,
            default_val=100,
            scale=100.0,
            unit="x",
            decimals=2,
            label_width=135
        )
        self.slider_boost.valueChanged.connect(self._on_preview_params_changed)
        fuse_l.addWidget(self.slider_boost)

        self.time_slider_container = QWidget()
        row_time = QHBoxLayout(self.time_slider_container)
        row_time.setContentsMargins(0, 2, 0, 2)
        row_time.setSpacing(6)
        self.lbl_time_title = QLabel("Instante Cielo:")
        self.lbl_time_title.setFixedWidth(135)
        self.lbl_time_title.setCursor(Qt.PointingHandCursor)
        self.lbl_time_title.setToolTip(
            "Desplaza el instante virtual de la noche para encuadrar Vía Láctea y radiante sobre el paisaje.\n"
            "Doble clic para restablecer al instante de la toma de referencia."
        )
        self.lbl_time_title.mouseDoubleClickEvent = lambda e: self._reset_time_slider_to_ref()
        self.slider_time = QSlider(Qt.Horizontal)
        self.slider_time.setRange(0, 1000)
        self.slider_time.setValue(0)
        self.slider_time.setEnabled(False)
        self.slider_time.setToolTip("Elige la hora virtual del cielo estrellado (preview instantáneo; pulsa Fusionar para resolución nativa).")
        self.slider_time.valueChanged.connect(self._on_time_slider_changed)
        self.slider_time.sliderReleased.connect(self._on_time_slider_released)
        self.lbl_time_value = QLabel("--:--:--")
        self.lbl_time_value.setFixedWidth(68)
        self.lbl_time_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_time_value.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 600;")
        row_time.addWidget(self.lbl_time_title)
        row_time.addWidget(self.slider_time, 1)
        row_time.addWidget(self.lbl_time_value)
        self.time_slider_container.setVisible(self.combo_mount_mode.currentData() == "fixed_tripod")
        fuse_l.addWidget(self.time_slider_container)

        self.btn_fuse = QPushButton("FUSIONAR LLUVIA DE METEOROS")
        self.btn_fuse.setIcon(get_icon("sparkles", color=ON_PRIMARY))
        self.btn_fuse.setFixedHeight(40)
        self.btn_fuse.setCursor(Qt.PointingHandCursor)
        self.btn_fuse.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_fuse.clicked.connect(self._on_fuse_clicked)
        fuse_l.addWidget(self.btn_fuse)

        panel_layout.addWidget(sec_fuse)

        # SECCIÓN 7: Exportación y Acabado
        sec_export = CollapsibleSection("7. Exportación y Acabado", is_expanded=True, icon_name="save")
        exp_l = sec_export.content_layout

        btn_row_exp = QHBoxLayout()
        self.btn_save_tiff = ExportSplitButton(
            text="Guardar...",
            on_master_export=self._on_save_master_clicked,
            on_web_export=self._on_export_web_clicked,
            style="secondary",
            parent=self
        )
        self.btn_save_tiff.setup_standard_menu(
            on_format_export=lambda fmt: self._on_save_master_clicked(force_format=fmt),
            psd_label="Exportar PSD en Capas..."
        )
        self.btn_save_tiff.setFixedHeight(36)
        self.btn_save_tiff.setToolTip(
            "Guarda el compuesto final de la lluvia de meteoros.\n"
            "• Clic principal: Formatos maestros (TIFF 16/32-bit, PSD en capas, PNG, JPEG directo).\n"
            "• Desplegable (▼) o Ctrl+Alt+W: Acceso directo a formatos y Exportar para Web / Redes Sociales (sRGB 8-bit, Lanczos, WebP/JPEG/PNG)."
        )

        # Alias de compatibilidad hacia atrás
        self.btn_save_psd = self.btn_save_tiff

        self.btn_send_dev = QPushButton("Enviar al Revelador")
        self.btn_send_dev.setIcon(get_icon("sliders", color=ACCENT_COBALT))
        self.btn_send_dev.setFixedHeight(36)
        self.btn_send_dev.setStyleSheet(STYLE_SPECIAL_ACTION_BTN)
        self.btn_send_dev.setToolTip("Transfiere el compuesto de meteoros 32-bit directamente al Revelador.")
        self.btn_send_dev.clicked.connect(self._on_send_to_developer_clicked)

        btn_row_exp.addWidget(self.btn_save_tiff, 1)
        btn_row_exp.addWidget(self.btn_send_dev, 1)
        exp_l.addLayout(btn_row_exp)

        panel_layout.addWidget(sec_export)
        panel_layout.addStretch()

        scroll.setWidget(scroll_content)
        left_layout.addWidget(scroll)

        # -------------------------------------------------------------
        # PANEL DERECHO: Toolbar Unificada, Canvas Interactivo y Galería de Culling
        # -------------------------------------------------------------
        self.left_container = left_container
        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # Barra superior del visor con Toolbar unificada
        self.toolbar = ViewerToolbar(
            self,
            show_left_toggle=True,
            show_right_toggle=False,
            show_view_mode=True,
            show_composite_btn=True,
            show_clipping=True,
            show_zoom=True,
            show_magnifier=True,
        )
        self.toolbar.left_panel_toggled.connect(self.toggle_left_panel)
        self.combo_view_mode = self.toolbar.combo_view_mode
        self.btn_view_composite = self.toolbar.btn_composite
        self.combo_view_mode.currentIndexChanged.connect(self._on_view_mode_changed)
        self.btn_view_composite.toggled.connect(self._on_toggle_view_composite)

        self.lbl_view_status = QLabel("")
        self.lbl_view_status.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.toolbar.add_widget(self.lbl_view_status)

        right_layout.addWidget(self.toolbar)

        splitter_v = QSplitter(Qt.Vertical)
        splitter_v.setChildrenCollapsible(False)
        self.splitter_v = splitter_v

        # 1. Visor Canvas con Barra de Pie (CanvasFooterBar)
        self.canvas = MaskCanvas(self, enable_masking=False)
        self.canvas.files_dropped.connect(self.add_series_files)
        self.toolbar.connect_canvas(self.canvas)

        canvas_box = QWidget()
        canvas_box_layout = QVBoxLayout(canvas_box)
        canvas_box_layout.setContentsMargins(0, 0, 0, 0)
        canvas_box_layout.setSpacing(0)
        canvas_box_layout.addWidget(self.canvas, 1)
        self.canvas_footer = CanvasFooterBar(self)
        self.progress_bar = self.canvas_footer.progress_bar
        canvas_box_layout.addWidget(self.canvas_footer)

        self.canvas.zoom_toggled.connect(
            lambda is_z, *_: self.canvas_footer.set_zoom_text("Zoom: 100% (1:1)" if is_z else "Zoom: Ajustar (Fit)")
        )

        splitter_v.addWidget(canvas_box)

        # 2. Tira Inferior: Galería de Culling e Inspección de Trazas
        culling_box = QGroupBox("Galería de Trazas Detectadas (Culling Interactivo)")
        culling_box.setStyleSheet(
            f"QGroupBox {{ font-weight: bold; color: {TEXT_PRIMARY}; margin-top: 8px; padding-top: 8px; background-color: {BG_CARD}; border: 1px solid {BORDER_BASE}; border-radius: 6px; }}"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 1px 6px; }"
        )
        cull_l = QVBoxLayout(culling_box)
        cull_l.setContentsMargins(6, 6, 6, 4)
        cull_l.setSpacing(4)

        # Barra de herramientas de culling rápido
        bar_cull = QHBoxLayout()
        self.btn_select_all = QPushButton("Incluir Todos")
        self.btn_select_all.clicked.connect(lambda: self._set_cull_filter_state("all", True))
        self.btn_deselect_planes = QPushButton("Descartar Aviones/Satélites")
        self.btn_deselect_planes.clicked.connect(lambda: self._set_cull_filter_state("planes", False))
        self.btn_deselect_sporadics = QPushButton("Descartar Esporádicos")
        self.btn_deselect_sporadics.clicked.connect(lambda: self._set_cull_filter_state("sporadics", False))

        bar_cull.addWidget(self.btn_select_all)
        bar_cull.addWidget(self.btn_deselect_planes)
        bar_cull.addWidget(self.btn_deselect_sporadics)
        bar_cull.addSpacing(10)
        self.chk_highlight_streak = QCheckBox("Resaltar Traza")
        self.chk_highlight_streak.setIcon(get_icon("target", color=TEXT_SECONDARY, size=13))
        self.chk_highlight_streak.setChecked(True)
        self.chk_highlight_streak.setToolTip("Dibuja un óvalo / cápsula luminosa alrededor de la traza seleccionada")
        self.chk_highlight_streak.toggled.connect(self._on_toggle_highlight)
        bar_cull.addWidget(self.chk_highlight_streak)

        self.chk_highlight_all = QCheckBox("Resaltar Todas")
        self.chk_highlight_all.setIcon(get_icon("eye", color=TEXT_SECONDARY, size=13))
        self.chk_highlight_all.setChecked(False)
        self.chk_highlight_all.setToolTip("Muestra cápsulas y etiquetas luminosas sobre todas las trazas incluidas simultáneamente en el visor")
        self.chk_highlight_all.toggled.connect(self._on_toggle_highlight_all)
        bar_cull.addWidget(self.chk_highlight_all)

        self.chk_show_radiant = QCheckBox("Radiante")
        self.chk_show_radiant.setIcon(get_icon("sparkles", color=TEXT_SECONDARY, size=13))
        self.chk_show_radiant.setChecked(False)
        self.chk_show_radiant.setToolTip("Marca en el visor el punto radiante estimado (o una flecha direccional si queda fuera del encuadre)")
        self.chk_show_radiant.toggled.connect(self._on_toggle_radiant_overlay)
        bar_cull.addWidget(self.chk_show_radiant)

        self.chk_show_radiant_rays = QCheckBox("Caminos Radiante")
        self.chk_show_radiant_rays.setIcon(get_icon("compass", color=TEXT_SECONDARY, size=13))
        self.chk_show_radiant_rays.setChecked(False)
        self.chk_show_radiant_rays.setToolTip("Dibuja líneas discontinuas de convergencia desde el radiante hacia los meteoros incluidos")
        self.chk_show_radiant_rays.toggled.connect(self._on_toggle_radiant_overlay)
        bar_cull.addWidget(self.chk_show_radiant_rays)

        self.btn_zoom_streak = QPushButton("Centrar Traza (1:1)")
        self.btn_zoom_streak.setIcon(get_icon("zoom_in", color=TEXT_SECONDARY, size=13))
        self.btn_zoom_streak.setToolTip("Centra y amplía la vista al 100% exactamente sobre la traza seleccionada")
        self.btn_zoom_streak.clicked.connect(self._on_center_streak_clicked)
        bar_cull.addWidget(self.btn_zoom_streak)

        bar_cull.addStretch()
        self.lbl_cand_summary = QLabel("0 trazas detectadas")
        self.lbl_cand_summary.setStyleSheet(f"color: {OVERLAY_WARN}; font-weight: bold;")
        bar_cull.addWidget(self.lbl_cand_summary)

        # Botón plegar/desplegar galería inferior (detrás de la etiqueta de meteoros seleccionados)
        self.btn_toggle_cull_panel = QPushButton()
        self.btn_toggle_cull_panel.setIcon(
            get_icon("chevron_down", color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13)
        )
        self.btn_toggle_cull_panel.setCheckable(True)
        self.btn_toggle_cull_panel.setChecked(True)
        self.btn_toggle_cull_panel.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_cull_panel.setFixedSize(26, 24)
        self.btn_toggle_cull_panel.setToolTip("Plegar / Desplegar galería de trazas de meteoros (Atajo: F9)")
        self.btn_toggle_cull_panel.clicked.connect(self.toggle_cull_panel)
        bar_cull.addWidget(self.btn_toggle_cull_panel)

        cull_l.addLayout(bar_cull)

        # Control de brillo individual para el meteoro seleccionado
        self.cand_boost_bar = QWidget()
        boost_row = QHBoxLayout(self.cand_boost_bar)
        boost_row.setContentsMargins(2, 0, 2, 0)
        boost_row.setSpacing(10)
        self.lbl_cand_boost_id = QLabel("Sin traza seleccionada")
        self.lbl_cand_boost_id.setMinimumWidth(140)
        self.lbl_cand_boost_id.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 600;")
        boost_row.addWidget(self.lbl_cand_boost_id)

        self.slider_cand_boost = PrecisionSliderRow(
            title="Brillo Individual",
            min_val=25,
            max_val=300,
            default_val=100,
            scale=100.0,
            unit="x",
            decimals=2,
            label_width=115,
        )
        self.slider_cand_boost.setToolTip(
            "Ajusta la luminosidad solo del meteoro seleccionado preservando su gradiente longitudinal.\n"
            "Se combina con el Realce de Flujo global y se guarda en la sesión .meteorloom (doble clic: 1.00x)."
        )
        self.slider_cand_boost.setEnabled(False)
        self.slider_cand_boost.valueChanged.connect(self._on_cand_boost_changed)
        boost_row.addWidget(self.slider_cand_boost, 1)
        cull_l.addWidget(self.cand_boost_bar)

        # Tabla de candidatos
        self.table_cull = QTableWidget(0, 9)
        self.table_cull.setHorizontalHeaderLabels([
            "Incluir", "ID", "Fotograma", "Clasificación",
            "Longitud", "Ángulo", "Brillo Pico", "Brillo", "Divergencia Radiante"
        ])
        self.table_cull.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table_cull.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeToContents)
        self.table_cull.horizontalHeader().setSectionResizeMode(8, QHeaderView.ResizeToContents)
        self.table_cull.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_cull.setSelectionMode(QAbstractItemView.SingleSelection)
        apply_compact_table_style(self.table_cull)
        self.table_cull.itemChanged.connect(self._on_cull_item_changed)
        self.table_cull.itemSelectionChanged.connect(self._on_cull_selection_changed)
        self.table_cull.cellDoubleClicked.connect(lambda r, c: self._on_center_streak_clicked())
        cull_l.addWidget(self.table_cull)

        splitter_v.addWidget(culling_box)
        splitter_v.setSizes([600, 220])

        right_layout.addWidget(splitter_v)

        self.splitter_h = splitter_h
        from gui.widgets.viewer_toolbar import bind_collapsible_left_panel
        bind_collapsible_left_panel(self.splitter_h, self.left_container, self.toolbar)
        splitter_h.addWidget(left_container)
        splitter_h.addWidget(right_container)
        splitter_h.setStretchFactor(0, 0)
        splitter_h.setStretchFactor(1, 10)
        splitter_h.setSizes([450, 1350])

        main_layout.addWidget(splitter_h)

        # Atajos de teclado locales para el visor
        self.shortcut_f7 = QShortcut(QKeySequence(Qt.Key_F7), self)
        self.shortcut_f7.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_f7.activated.connect(lambda: self.toggle_left_panel())

        self.shortcut_bracket = QShortcut(QKeySequence(Qt.Key_BracketLeft), self)
        self.shortcut_bracket.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_bracket.activated.connect(lambda: self.toggle_left_panel())

        self.shortcut_f9 = QShortcut(QKeySequence(Qt.Key_F9), self)
        self.shortcut_f9.setContext(Qt.WidgetWithChildrenShortcut)
        self.shortcut_f9.activated.connect(lambda: self.toggle_cull_panel())

    def toggle_left_panel(self, visible: Optional[bool] = None) -> None:
        """Muestra u oculta el panel lateral izquierdo de controles de meteoros (Atajo: F7 o [)."""
        if not hasattr(self, 'left_container'):
            return
        from gui.widgets.viewer_toolbar import toggle_collapsible_left_panel
        toggle_collapsible_left_panel(
            self, self.left_container, getattr(self, 'splitter_h', None), getattr(self, 'toolbar', None), visible, 450
        )

    def toggle_cull_panel(self, visible: Optional[bool] = None) -> None:
        """Pliega o despliega la tabla de candidatos de la galería inferior de culling (Atajo: F9)."""
        if not hasattr(self, 'table_cull') or not hasattr(self, 'splitter_v'):
            return
        if visible is None:
            visible = not self.table_cull.isVisible()
        if not visible and self.table_cull.isVisible():
            sizes = self.splitter_v.sizes()
            if len(sizes) >= 2 and sizes[1] > 60:
                self._last_cull_height = sizes[1]
        self.table_cull.setVisible(visible)
        if hasattr(self, 'cand_boost_bar'):
            self.cand_boost_bar.setVisible(visible)
        if hasattr(self, 'btn_toggle_cull_panel'):
            self.btn_toggle_cull_panel.blockSignals(True)
            self.btn_toggle_cull_panel.setChecked(visible)
            icon_name = "chevron_down" if visible else "chevron_up"
            self.btn_toggle_cull_panel.setIcon(
                get_icon(icon_name, color=TEXT_SECONDARY, hover_color=ON_PRIMARY, active_color=STATUS_INFO, size=13)
            )
            self.btn_toggle_cull_panel.blockSignals(False)
        if visible:
            sizes = self.splitter_v.sizes()
            total_h = sum(sizes) if sizes else 800
            restore_h = getattr(self, '_last_cull_height', 220)
            self.splitter_v.setSizes([max(200, total_h - restore_h), restore_h])
        else:
            self.splitter_v.setSizes([3000, 42])

    def keyPressEvent(self, event):
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit, QDoubleSpinBox, QSpinBox)):
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key_F7, Qt.Key_BracketLeft):
            self.toggle_left_panel()
            event.accept()
            return
        elif event.key() == Qt.Key_F9:
            self.toggle_cull_panel()
            event.accept()
            return
        elif event.key() == Qt.Key_J:
            if hasattr(self, 'toolbar') and hasattr(self.toolbar, 'btn_clipping'):
                self.toolbar.btn_clipping.toggle()
            event.accept()
            return
        elif event.key() == Qt.Key_Z:
            if hasattr(self, 'toolbar') and hasattr(self.toolbar, 'btn_magnifier'):
                self.toolbar.btn_magnifier.toggle()
            event.accept()
            return
        super().keyPressEvent(event)

    def log(self, msg: str) -> None:
        log_hub.log("Meteoros", msg)

    # -------------------------------------------------------------
    # EVENTOS DE CARGA Y TABLA DE ARCHIVOS
    # -------------------------------------------------------------
    def add_series_files(self, paths: List[str]) -> None:
        """Añade tomas de la serie temporal mediante diálogo o arrastrar y soltar (Drag and Drop)."""
        valid_exts = {
            ".tif", ".tiff", ".fit", ".fits", ".fts",
            ".arw", ".cr2", ".cr3", ".nef", ".dng", ".raw", ".raf", ".orf", ".rw2",
            ".jpg", ".jpeg", ".png"
        }
        clean_paths = [os.path.abspath(p) for p in paths if os.path.splitext(p)[1].lower() in valid_exts]
        if not clean_paths:
            return

        was_empty = (len(self.files_list) == 0)
        self.table_widget_files.add_files(clean_paths)
        if was_empty and self.files_list:
            self.ref_idx = 0
            self.table_widget_files.set_reference_index(0)

        self.log(f"Serie de meteoros: {len(self.files_list)} tomas registradas.")

        if self.files_list:
            if hasattr(self, "lens_widget"):
                self.lens_widget.detect_from_image_async(self.files_list[0])
            self._preview_frame(self.ref_idx)

    def _on_load_series_clicked(self) -> None:
        filters = "Imágenes Astrofotográficas (*.tif *.tiff *.fit *.fits *.fts *.arw *.cr2 *.cr3 *.nef *.dng *.raw *.raf *.orf *.rw2 *.jpg *.jpeg *.png);;Todos (*.*)"
        paths, _ = QFileDialog.getOpenFileNames(self, "Cargar Serie de Lluvia de Meteoros", "", filters)
        if paths:
            self.add_series_files(paths)

    def _on_clear_series_clicked(self) -> None:
        self.table_widget_files.clear_files()
        self.candidates.clear()
        self.homographies_map.clear()
        self.frame_masks.clear()
        self._frame_masks_key = None
        self._scanned_files = []
        self._scanned_ref_idx = None
        self.radiant_point = None
        self._session_path = None
        self.ref_idx = 0
        self._refresh_cull_table()
        self.composite_result = None
        self.base_reference_img = None
        self._base_ref_is_fast_preview = False
        self.current_preview_img = None
        self._current_preview_idx = None
        self._canvas_lens_sig = None
        self._astrometry = None
        self._target_time_ts = None
        self._time_range = None
        self._proxy_cache = None
        self._sky_only_proxy = None
        self._anchor_sky_cache.clear()
        self._effective_homographies = None
        self._display_reprojected = {}
        self._display_radiant_point = None
        self._warped_base_for_psd = None
        self._preview_scale = 1.0
        self._is_time_preview_active = False
        self._sync_time_slider_bounds()
        if hasattr(self, 'btn_view_composite'):
            self.btn_view_composite.setChecked(False)
            self.btn_view_composite.setEnabled(False)
        self.canvas.clear_image()
        self.canvas.clear_multi_highlight_reticles()
        self.canvas.clear_radiant_overlay()
        self.lbl_view_status.setText("")
        self.log("Serie de meteoros vaciada.")

    def _on_mount_mode_changed(self) -> None:
        is_tracker = self.combo_mount_mode.currentData() == "star_tracker"
        self.row_mask_mode_widget.setVisible(is_tracker)
        if hasattr(self, "time_slider_container"):
            self.time_slider_container.setVisible(not is_tracker)
        if not is_tracker:
            self.combo_mask_mode.setCurrentIndex(0)

    def _on_set_ref_clicked(self) -> None:
        rows = self.table_files.selectionModel().selectedRows()
        if rows:
            self.ref_idx = rows[0].row()
            self.table_widget_files.set_reference_index(self.ref_idx)
            self._invalidate_proxy_cache()
            self._preview_frame(self.ref_idx)
            self.log(f"Toma de referencia maestra establecida: {os.path.basename(self.files_list[self.ref_idx])}")

    def _on_save_session_clicked(self) -> None:
        default_dir = os.path.dirname(self._session_path) if self._session_path else (
            os.path.dirname(self.files_list[0]) if self.files_list else ""
        )
        default_file = self._session_path or os.path.join(default_dir, "meteoros_sesion.meteorloom")
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Guardar Sesión de Lluvia de Meteoros", default_file,
            "Meteor Session (*.meteorloom *.json)"
        )
        if not filepath:
            return

        session_data = {
            "files": self.files_list,
            "excluded_files": sorted(self.excluded_files),
            "ref_idx": self.ref_idx,
            "scanned_files": self._scanned_files,
            "scanned_ref_idx": self._scanned_ref_idx,
            "parameters": {
                "mount_mode": self.combo_mount_mode.currentData(),
                "mask_mode": self.combo_mask_mode.currentData(),
                "sensitivity_sigma": self.slider_sens.float_value(),
                "min_length_px": self.slider_min_len.float_value(),
                "filter_airplanes": self.chk_filter_planes.isChecked(),
                "filter_satellites": self.chk_filter_sat.isChecked(),
                "radiant_tolerance_deg": self.slider_tol.float_value(),
                "include_sporadics": self.chk_include_sporadics.isChecked(),
                "boost_flux": self.slider_boost.float_value(),
            },
            "radiant_point": self.radiant_point,
            "candidates": self.candidates,
            "homographies": self.homographies_map,
            "astrometry": self._astrometry,
            "target_time_ts": self._target_time_ts,
        }
        from gui.export_utils import run_async_export

        ref_mask_snap = self.current_mask
        frame_masks_snap = dict(self.frame_masks) if self.frame_masks else {}

        def _save_job() -> str:
            save_meteor_session(
                filepath,
                session_data,
                ref_mask=ref_mask_snap,
                frame_masks=frame_masks_snap,
            )
            return filepath

        def _on_ok(saved_fp: str) -> None:
            self._session_path = saved_fp
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.set_progress(100, f"Sesión guardada: {os.path.basename(saved_fp)}")
            self.log(f"Sesión de meteoros guardada en {os.path.basename(saved_fp)}.")

        def _on_err(err: str) -> None:
            QMessageBox.critical(self, "Error al guardar sesión", err)

        run_async_export(
            self,
            _save_job,
            _on_ok,
            _on_err,
            status_msg=f"Guardando sesión {os.path.basename(filepath)}...",
        )

    def _on_load_session_clicked(self) -> None:
        default_dir = os.path.dirname(self._session_path) if self._session_path else ""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Cargar Sesión de Lluvia de Meteoros", default_dir,
            "Meteor Session (*.meteorloom *.json)"
        )
        if not filepath:
            return

        self.setCursor(Qt.WaitCursor)
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.set_progress(-1, f"Cargando sesión {os.path.basename(filepath)}...")
        try:
            from gui.developer.async_worker import run_callable_task_modal

            def _load_job():
                d, r_mask, f_masks = load_meteor_session(filepath)
                v_files = [f for f in d.get("files", []) if os.path.exists(f)]
                ex_set = {ex for ex in d.get("excluded_files", []) if ex in v_files}
                act_files = [f for f in v_files if f not in ex_set]
                astro = d.get("astrometry")
                hmap = d.get("homographies", {})
                p_dict = d.get("parameters", {})
                if (
                    astro is None
                    and p_dict.get("mount_mode", "fixed_tripod") == "fixed_tripod"
                    and len(hmap) >= 2
                ):
                    sc_files = [f for f in d.get("scanned_files", []) if os.path.exists(f)]
                    a_files = sc_files if sc_files else act_files
                    sc_ref = d.get("scanned_ref_idx")
                    a_ref = sc_ref if (sc_ref is not None and 0 <= sc_ref < len(a_files)) else 0
                    if a_files:
                        astro = build_astrometry_from_homographies(
                            files=a_files,
                            ref_idx=a_ref,
                            homographies_map=hmap,
                        )
                return d, r_mask, f_masks, v_files, astro

            data, ref_mask, frame_masks, files, loaded_astrometry = run_callable_task_modal(self, _load_job)
        except Exception as e:
            QMessageBox.critical(self, "Error al cargar sesión", str(e))
            return
        finally:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.hide_progress()
            self.unsetCursor()

        self._on_clear_series_clicked()
        self._session_path = filepath

        if files:
            self.add_series_files(files)

        self.excluded_files.clear()
        for ex in data.get("excluded_files", []):
            if ex in self.files_list:
                self.excluded_files.add(ex)

        ref_idx = int(data.get("ref_idx", 0))
        if self.files_list and 0 <= ref_idx < len(self.files_list):
            self.ref_idx = ref_idx
            self.table_widget_files.set_reference_index(self.ref_idx)

        params = data.get("parameters", {})
        idx_m = self.combo_mount_mode.findData(params.get("mount_mode", "fixed_tripod"))
        if idx_m >= 0:
            self.combo_mount_mode.setCurrentIndex(idx_m)
        idx_mm = self.combo_mask_mode.findData(params.get("mask_mode", "fixed"))
        if idx_mm >= 0:
            self.combo_mask_mode.setCurrentIndex(idx_mm)

        if "sensitivity_sigma" in params:
            self.slider_sens.setValue(int(round(float(params["sensitivity_sigma"]) * 10)))
        if "min_length_px" in params:
            self.slider_min_len.setValue(int(round(float(params["min_length_px"]))))
        if "filter_airplanes" in params:
            self.chk_filter_planes.setChecked(bool(params["filter_airplanes"]))
        if "filter_satellites" in params:
            self.chk_filter_sat.setChecked(bool(params["filter_satellites"]))
        if "radiant_tolerance_deg" in params:
            self.slider_tol.setValue(int(round(float(params["radiant_tolerance_deg"]))))
        if "include_sporadics" in params:
            self.chk_include_sporadics.setChecked(bool(params["include_sporadics"]))
        if "boost_flux" in params:
            self.slider_boost.setValue(int(round(float(params["boost_flux"]) * 100)))

        self.candidates = data.get("candidates", [])
        self.homographies_map = data.get("homographies", {})
        self.radiant_point = data.get("radiant_point")
        self._astrometry = loaded_astrometry
        self._target_time_ts = data.get("target_time_ts")
        self._scanned_files = data.get("scanned_files", [])
        self._scanned_ref_idx = data.get("scanned_ref_idx")
        self.frame_masks = frame_masks
        active_files = [f for f in self.files_list if f not in self.excluded_files]
        self._frame_masks_key = (
            (tuple(active_files), str(params.get("mask_mode", "fixed")))
            if frame_masks
            else None
        )

        self._set_active_mask(ref_mask, "Sesión guardada" if ref_mask is not None else "")
        self._sync_time_slider_bounds()

        if self.radiant_point is not None:
            self.lbl_radiant_info.setText(
                f"Radiante detectado: ({self.radiant_point[0]:.1f}, {self.radiant_point[1]:.1f}) px"
            )
        else:
            self.lbl_radiant_info.setText("Radiante: No calculado (ejecuta el escaneo)")

        self._refresh_cull_table()
        if hasattr(self, 'btn_view_composite'):
            self.btn_view_composite.setEnabled(bool(self.candidates))
        if self.candidates:
            self.table_cull.selectRow(0)
        self._update_multi_highlight_reticles()
        self._update_radiant_overlay()

        if self.files_list:
            self._preview_frame(self.ref_idx)

        if self._astrometry and self._target_time_ts is not None:
            t_ref_loaded = float((self._astrometry.get("timestamps") or {}).get(self._astrometry.get("ref_idx"), 0.0))
            if t_ref_loaded > 0.0 and abs(float(self._target_time_ts) - t_ref_loaded) >= 0.5:
                self._render_time_preview_tick()

        self.log(f"Sesión cargada: {len(self.files_list)} tomas, {len(self.candidates)} trazas.")

    def open_blink_viewer(self) -> None:
        """Abre el visor interactivo Blink para revisar la serie de meteoros y cribar tomas."""
        if not self.files_list:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay tomas cargadas para inspeccionar en Visor Blink.")
            return

        from gui.dialog_blink import BlinkDialog

        curr_idx = 0
        rows = self.table_files.selectionModel().selectedRows()
        if rows:
            curr_idx = rows[0].row()
        elif 0 <= self.ref_idx < len(self.files_list):
            curr_idx = self.ref_idx

        dlg = BlinkDialog(
            file_list=self.files_list,
            excluded_files=self.excluded_files,
            current_index=curr_idx,
            metadata_cache=self.table_widget_files._metadata_cache,
            parent=self
        )
        dlg.exclusion_changed.connect(self._on_blink_exclusion_changed)
        dlg.selection_applied.connect(self._on_blink_selection_applied)
        dlg.order_changed.connect(self._on_blink_order_changed)
        dlg.exec()
        if dlg.file_list != self.files_list:
            self._on_blink_order_changed(dlg.file_list)

    def _on_blink_order_changed(self, new_order: list):
        self.table_widget_files.files_list = list(new_order)
        self.files_list = self.table_widget_files.files_list
        self.table_widget_files._user_sorted = True
        self.table_widget_files._refresh_all_rows()
        self.table_widget_files.files_changed.emit(self.table_widget_files.files_list)

    def _on_blink_exclusion_changed(self, filepath: str, is_included: bool) -> None:
        if is_included:
            self.excluded_files.discard(filepath)
        else:
            self.excluded_files.add(filepath)
        self.table_widget_files.set_excluded_files(self.excluded_files)

    def _on_blink_selection_applied(self, excluded_set: set) -> None:
        self.excluded_files = set(excluded_set)
        self.table_widget_files.set_excluded_files(self.excluded_files)

    def _on_view_mode_changed(self) -> None:
        img = self.current_preview_img
        if img is None:
            return
        if self.combo_view_mode.currentIndex() == 0:
            self._display_image_in_canvas(img)
            return
        from gui.base_worker import run_latest_wins

        def _ok(display_u8):
            if self.current_preview_img is img:
                self.canvas.load_image(img, display_stretched=display_u8)

        run_latest_wins(self, "meteor_view_mode", lambda: self._compute_display_image(img), _ok)

    def _compute_display_image(self, img: np.ndarray) -> np.ndarray:
        """Calcula la representación en pantalla en uint8 según el modo de visualización elegido."""
        idx = self.combo_view_mode.currentIndex()
        try:
            if idx == 0:
                # 1. Modo Natural / sRGB (Fiel al Revelador y a la cámara, sin doble gamma)
                return cv2.convertScaleAbs(np.clip(img, 0.0, 1.0), alpha=255.0)

            elif idx == 1:
                # 2. Modo Auto-MTF (Cielo Profundo / FITS lineal)
                from core.stretch import calculate_mtf_params, manual_stretch
                bp, m = calculate_mtf_params(img, target_background=0.18)
                stretched = manual_stretch(img, black_point=bp, midtone=m)
                return cv2.convertScaleAbs(np.clip(stretched, 0.0, 1.0), alpha=255.0)

            elif idx == 2:
                # 3. Modo Realce de Trazas (Alto Contraste y realce adaptativo de trazas tenues)
                sample = img[::4, ::4]
                med = float(np.median(sample))
                mad = float(np.median(np.abs(sample - med)))
                bp = float(np.clip(med - 0.5 * mad, 0.0, 0.9))
                clipped = np.clip((img - bp) / max(1e-4, 1.0 - bp), 0.0, 1.0)
                if clipped.ndim == 3:
                    hsv = cv2.cvtColor((clipped * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV)
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                    hsv[..., 2] = clahe.apply(hsv[..., 2])
                    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                else:
                    gray = (clipped * 255.0).astype(np.uint8)
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                    return clahe.apply(gray)
        except Exception:
            return cv2.convertScaleAbs(np.clip(img, 0.0, 1.0), alpha=255.0)
        return cv2.convertScaleAbs(np.clip(img, 0.0, 1.0), alpha=255.0)

    def _display_image_in_canvas(self, img: np.ndarray) -> None:
        """Transfiere un array float32 al canvas utilizando la visualización calibrada."""
        self.current_preview_img = img
        display_u8 = self._compute_display_image(img)
        self.canvas.load_image(img, display_stretched=display_u8)
        if hasattr(self, 'canvas_footer') and img is not None:
            h, w = img.shape[:2]
            self.canvas_footer.set_image_info(w, h, "32-bit Float", "sRGB")

    def _build_lens_state(self) -> Tuple[Optional[Dict[str, Any]], bool]:
        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        mask_already_corrected = False
        mask_sig = getattr(self, "_pending_ai_lens_sig", None)
        if lens_cfg is not None and mask_sig is not None:
            from core.lens_profiles import lens_config_signature
            mask_already_corrected = (mask_sig == lens_config_signature(lens_cfg))
        return lens_cfg, mask_already_corrected

    def _on_lens_config_changed(self) -> None:
        self._invalidate_proxy_cache()
        if not self.files_list:
            return
        if hasattr(self, "btn_view_composite") and self.btn_view_composite.isChecked():
            return
        lens_cfg, _ = self._build_lens_state()
        if lens_cfg is None and self._canvas_lens_sig is None and self.current_preview_img is not None:
            return
        idx = self._current_preview_idx if self._current_preview_idx is not None else self.ref_idx
        if 0 <= idx < len(self.files_list):
            self._preview_frame(idx)

    def _preview_frame(self, idx: int) -> None:
        if not (0 <= idx < len(self.files_list)):
            return
        from gui.base_worker import run_latest_wins

        self._is_time_preview_active = False
        self._preview_scale = 1.0
        filepath = self.files_list[idx]
        total = len(self.files_list)
        is_ref = (idx == self.ref_idx)
        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None

        def _load():
            raw = load_image_as_float32(filepath)
            ref_copy = raw.copy() if is_ref else None
            disp = raw
            lens_sig = None
            if lens_cfg is not None:
                from core.lens_profiles import apply_lens_correction_to_frame, lens_config_signature
                disp = apply_lens_correction_to_frame(raw, lens_cfg)
                lens_sig = lens_config_signature(lens_cfg)
            return ref_copy, disp, lens_sig

        def _ok(payload):
            ref_copy, disp, lens_sig = payload
            if ref_copy is not None and idx == self.ref_idx:
                self.base_reference_img = ref_copy
                self._base_ref_is_fast_preview = False
                self._base_ref_path = filepath
            self._canvas_lens_sig = lens_sig
            self._current_preview_idx = idx
            self._display_image_in_canvas(disp)
            self.lbl_view_status.setText(f"Toma ({idx + 1}/{total}): {os.path.basename(filepath)}")
            self._update_multi_highlight_reticles()

        run_latest_wins(
            self,
            "meteor_frame_preview",
            _load,
            _ok,
            lambda msg: self.log(f"Error cargando previsualización: {msg}"),
        )

    # -------------------------------------------------------------
    # ESCANEO AUTOMÁTICO Y WORKER
    # -------------------------------------------------------------
    def _on_scan_clicked(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.btn_scan.setText("Cancelando...")
            return

        active_files = [f for f in self.files_list if f not in self.excluded_files]
        if len(active_files) < 2:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Carga al menos 2 tomas activas para detectar trazas de meteoros.")
            return

        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Iniciando escaneo...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.btn_scan.setText("DETENER ESCANEO")
        self.btn_scan.setStyleSheet(STYLE_RUN_ACTIVE)
        self.btn_fuse.setEnabled(False)

        active_ref_path = self.files_list[self.ref_idx] if (0 <= self.ref_idx < len(self.files_list)) else active_files[0]
        active_ref_idx = active_files.index(active_ref_path) if active_ref_path in active_files else 0

        mount_mode = self.combo_mount_mode.currentData()
        mask_mode = self.combo_mask_mode.currentData()
        lens_cfg, mask_already_corrected = self._build_lens_state()
        from core.lens_profiles import lens_config_signature
        lens_sig = lens_config_signature(lens_cfg) if lens_cfg is not None else None
        scan_key = (tuple(active_files), str(mask_mode), lens_sig)
        cached_masks = (
            self.frame_masks
            if (self.frame_masks and self._frame_masks_key == scan_key)
            else None
        )

        cached_ts: Dict[int, float] = {}
        for i_f, fp in enumerate(active_files):
            ts_f = self.table_widget_files.get_timestamp(fp)
            if ts_f and ts_f > 0.0:
                cached_ts[i_f] = float(ts_f)

        params = {
            "files": active_files,
            "ref_idx": active_ref_idx,
            "sensitivity_sigma": self.slider_sens.float_value(),
            "min_length_px": self.slider_min_len.float_value(),
            "filter_airplanes": self.chk_filter_planes.isChecked(),
            "filter_satellites": self.chk_filter_sat.isChecked(),
            "radiant_tolerance_deg": self.slider_tol.float_value(),
            "ground_mask": self.current_mask,
            "mount_mode": mount_mode,
            "mask_mode": mask_mode,
            "cached_frame_masks": cached_masks,
            "cached_timestamps": cached_ts,
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": mask_already_corrected,
        }

        self.worker = MeteorWorker("scan_meteors", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.task_finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.cancelled.connect(self._on_worker_cancelled)
        self.worker.start()

    def _reset_action_buttons(self) -> None:
        self.btn_scan.setText("ESCANEAR SERIE DE METEOROS")
        self.btn_scan.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_scan.setEnabled(True)
        self.btn_fuse.setText("FUSIONAR LLUVIA DE METEOROS")
        self.btn_fuse.setStyleSheet(STYLE_RUN_IDLE)
        self.btn_fuse.setEnabled(True)

    def _on_fuse_clicked(self) -> None:
        if self._loading_fuse_base:
            self._fuse_base_gen += 1
            self._loading_fuse_base = False
            self.progress_bar.setVisible(False)
            if hasattr(self, 'canvas_footer'):
                self.canvas_footer.hide_progress()
            self._reset_action_buttons()
            self.log("Fusión cancelada por el usuario.")
            return
        if self.worker is not None and self.worker.isRunning():
            if self.worker.task_type == "fuse_meteors":
                self.worker.cancel()
                self.btn_fuse.setText("Cancelando...")
            return
        if self.proxy_worker is not None and self.proxy_worker.isRunning():
            self.proxy_worker.cancel()

        active_cands = [c for c in self.candidates if c.is_meteor]
        if not active_cands:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay meteoros seleccionados en la galería para componer.")
            return

        target_ref_path = (
            self.files_list[self.ref_idx]
            if (self.files_list and 0 <= self.ref_idx < len(self.files_list))
            else None
        )
        if self.custom_stacked_sky is not None:
            self._launch_fuse_worker(self.custom_stacked_sky, None)
            return
        if target_ref_path is not None:
            if (
                self.base_reference_img is None
                or getattr(self, '_base_ref_is_fast_preview', False)
                or self._base_ref_path != target_ref_path
            ):
                from gui.base_worker import run_latest_wins

                self.log(f"Cargando fotograma maestro a resolución nativa ({os.path.basename(target_ref_path)})...")
                if hasattr(self, 'canvas_footer'):
                    self.canvas_footer.set_progress(0, "Cargando fotograma maestro...")
                self._loading_fuse_base = True
                self._fuse_base_gen += 1
                gen = self._fuse_base_gen
                self.btn_fuse.setText("DETENER FUSIÓN")
                self.btn_fuse.setStyleSheet(STYLE_RUN_ACTIVE)
                self.btn_fuse.setEnabled(True)
                self.btn_scan.setEnabled(False)

                def _base_ok(loaded):
                    if gen != self._fuse_base_gen:
                        return
                    self._loading_fuse_base = False
                    if loaded is None:
                        self._reset_action_buttons()
                        if hasattr(self, "canvas_footer"):
                            self.canvas_footer.hide_progress()
                            self.canvas_footer.show_notice("No hay imagen base de referencia cargada.")
                        return
                    self.base_reference_img = loaded
                    self._base_ref_is_fast_preview = False
                    self._base_ref_path = target_ref_path
                    self._launch_fuse_worker(loaded, target_ref_path)

                def _base_err(msg: str):
                    if gen != self._fuse_base_gen:
                        return
                    self._loading_fuse_base = False
                    self._reset_action_buttons()
                    if hasattr(self, "canvas_footer"):
                        self.canvas_footer.hide_progress()
                    self.log(f"Error cargando fotograma maestro: {msg}")

                run_latest_wins(self, "meteor_fuse_base", lambda: load_image_as_float32(target_ref_path), _base_ok, _base_err)
                return
            self._launch_fuse_worker(self.base_reference_img, target_ref_path)
            return

        if hasattr(self, "canvas_footer"):
            self.canvas_footer.show_notice("No hay imagen base de referencia cargada.")

    def _launch_fuse_worker(self, base_img: np.ndarray, target_ref_path: Optional[str]) -> None:
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Iniciando composición...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.btn_fuse.setText("DETENER FUSIÓN")
        self.btn_fuse.setStyleSheet(STYLE_RUN_ACTIVE)
        self.btn_fuse.setEnabled(True)
        self.btn_scan.setEnabled(False)

        lens_cfg, mask_already_corrected = self._build_lens_state()
        params = {
            "base_img": base_img,
            "candidates": self.candidates,
            "homographies": self.homographies_map,
            "boost_flux": self.slider_boost.float_value(),
            "flux_boost_map": {c.id: float(getattr(c, "flux_boost", 1.0)) for c in self.candidates},
            "include_sporadics": self.chk_include_sporadics.isChecked(),
            "ground_mask": self.current_mask,
            "scanned_files": self._scanned_files,
            "old_ref_idx": self._scanned_ref_idx,
            "new_ref_path": target_ref_path if self.custom_stacked_sky is None else None,
            "mount_mode": self.combo_mount_mode.currentData(),
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": mask_already_corrected,
            "base_is_custom_sky": self.custom_stacked_sky is not None,
            "target_time_ts": self._target_time_ts,
            "astrometry": self._astrometry,
            "radiant_point": self.radiant_point,
        }

        self.worker = MeteorWorker("fuse_meteors", params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.task_finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.cancelled.connect(self._on_worker_cancelled)
        self.worker.start()

    def _on_worker_progress(self, val: int, msg: str) -> None:
        self.progress_bar.setValue(val)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(val, msg)
        self.log(msg)

    def _on_worker_finished(self, result: object, task_type: str) -> None:
        self.progress_bar.setVisible(False)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self._reset_action_buttons()

        if task_type == "scan_meteors":
            data = result
            self.candidates = data["candidates"]
            self.radiant_point = data["radiant_pt"]
            self.homographies_map = data["homographies"]
            self._astrometry = data.get("astrometry")
            self._target_time_ts = None
            self._effective_homographies = None
            self._display_reprojected = {}
            self._display_radiant_point = None
            self._warped_base_for_psd = None
            self._invalidate_proxy_cache()
            self._scanned_files = data.get("files", [])
            self._scanned_ref_idx = data.get("ref_idx")
            self.frame_masks = data.get("frame_masks") or {}
            self._frame_masks_key = (
                (tuple(self._scanned_files), str(self.combo_mask_mode.currentData()))
                if self.frame_masks
                else None
            )
            if self.frame_masks and data.get("ref_mask") is not None:
                self._set_active_mask(data["ref_mask"], "IA Dinámica (Referencia)")
            if self.base_reference_img is None:
                self.base_reference_img = data["ref_img"]
                self._base_ref_is_fast_preview = True
                if self._scanned_ref_idx is not None and self._scanned_ref_idx < len(self._scanned_files):
                    self._base_ref_path = self._scanned_files[self._scanned_ref_idx]

            if self.radiant_point is not None:
                self.lbl_radiant_info.setText(
                    f"Radiante detectado: ({self.radiant_point[0]:.1f}, {self.radiant_point[1]:.1f}) px"
                )
            else:
                self.lbl_radiant_info.setText("Radiante: No convergente (pocos meteoros o dispersión alta)")

            self._sync_time_slider_bounds()
            self._refresh_cull_table()
            if hasattr(self, 'btn_view_composite'):
                self.btn_view_composite.setEnabled(True)
            if self.candidates:
                self.table_cull.selectRow(0)
            self._update_multi_highlight_reticles()
            self._update_radiant_overlay()
            self.log(f"Escaneo completado: {len(self.candidates)} trazas detectadas y registradas.")

        elif task_type == "fuse_meteors":
            fused_img = result["fused"] if isinstance(result, dict) else result
            if isinstance(result, dict):
                self.homographies_map = result["homographies"]
                self._scanned_ref_idx = result["ref_idx"]
                if result.get("astrometry") is not None:
                    self._astrometry = result["astrometry"]
                self._effective_homographies = result.get("effective_homographies") or self.homographies_map
                self._display_reprojected = result.get("reprojected_override") or {}
                self._display_radiant_point = result.get("radiant_pt_t")
                self._warped_base_for_psd = result.get("warped_base")
                if result.get("radiant_pt") is not None:
                    self.radiant_point = result["radiant_pt"]
                    self.lbl_radiant_info.setText(
                        f"Radiante detectado: ({self.radiant_point[0]:.1f}, {self.radiant_point[1]:.1f}) px"
                    )
            self._is_time_preview_active = False
            self._preview_scale = 1.0
            self.composite_result = fused_img
            self._base_ref_is_fast_preview = False
            if hasattr(self, 'btn_view_composite'):
                self.btn_view_composite.setEnabled(True)
                self.btn_view_composite.blockSignals(True)
                self.btn_view_composite.setChecked(True)
                self.btn_view_composite.blockSignals(False)
            self._display_image_in_canvas(fused_img)
            t_used = result.get("target_time_ts") if isinstance(result, dict) else None
            if t_used is not None and self._astrometry:
                t_str = time.strftime("%H:%M:%S", time.localtime(float(t_used)))
                self.lbl_view_status.setText(f"Compuesto final ({t_str})")
            else:
                self.lbl_view_status.setText("Compuesto final de meteoros")
            self.log("Composición final de lluvia de meteoros completada con flujo neto.")
            rows = self.table_cull.selectionModel().selectedRows()
            if rows and rows[0].row() < len(self.candidates):
                self._update_highlight_reticle(self.candidates[rows[0].row()])
            self._update_multi_highlight_reticles()
            self._update_radiant_overlay()

    def _on_worker_error(self, err_msg: str) -> None:
        self.progress_bar.setVisible(False)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self._reset_action_buttons()
        QMessageBox.critical(self, "Error de Procesado", err_msg)
        self.log(f"ERROR: {err_msg}")

    def _on_worker_cancelled(self) -> None:
        self.progress_bar.setVisible(False)
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self._reset_action_buttons()
        self.log("Operación cancelada por el usuario.")

    # -------------------------------------------------------------
    # DESLIZADOR TEMPORAL Y PREVIEW PROXY EN TIEMPO REAL
    # -------------------------------------------------------------
    def _invalidate_proxy_cache(self) -> None:
        if self.proxy_worker is not None and self.proxy_worker.isRunning():
            self.proxy_worker.cancel()
        self._proxy_cache = None
        self._sky_only_proxy = None
        self._anchor_sky_cache.clear()

    def _sync_time_slider_bounds(self) -> None:
        if not hasattr(self, "slider_time"):
            return
        astro = self._astrometry
        valid_ts = sorted(
            float(ts) for ts in (astro.get("timestamps") or {}).values() if ts and float(ts) > 0.0
        ) if astro else []
        can_slide = bool(
            astro
            and len(astro.get("solved_poses") or {}) >= 2
            and astro.get("focal_px")
            and astro.get("size_full")
            and len(valid_ts) >= 2
            and (valid_ts[-1] - valid_ts[0]) >= 1.0
        )
        if not can_slide:
            self._time_range = None
            self.slider_time.blockSignals(True)
            self.slider_time.setEnabled(False)
            self.slider_time.setValue(0)
            self.slider_time.blockSignals(False)
            self.lbl_time_value.setText("--:--:--")
            return

        t_min, t_max = valid_ts[0], valid_ts[-1]
        self._time_range = (t_min, t_max)
        ref_idx = astro.get("ref_idx")
        t_ref = float((astro.get("timestamps") or {}).get(ref_idx, t_min))
        if self._target_time_ts is None or not (t_min <= self._target_time_ts <= t_max):
            self._target_time_ts = t_ref if (t_min <= t_ref <= t_max) else t_min

        frac = (self._target_time_ts - t_min) / max(1e-6, t_max - t_min)
        self.slider_time.blockSignals(True)
        self.slider_time.setEnabled(True)
        self.slider_time.setValue(int(round(np.clip(frac, 0.0, 1.0) * 1000.0)))
        self.slider_time.blockSignals(False)
        self.lbl_time_value.setText(time.strftime("%H:%M:%S", time.localtime(self._target_time_ts)))

    def _reset_time_slider_to_ref(self) -> None:
        if not self._astrometry or not self._time_range:
            return
        ref_idx = self._astrometry.get("ref_idx")
        t_ref = float((self._astrometry.get("timestamps") or {}).get(ref_idx, 0.0))
        t_min, t_max = self._time_range
        if t_min <= t_ref <= t_max:
            frac = (t_ref - t_min) / max(1e-6, t_max - t_min)
            self.slider_time.setValue(int(round(np.clip(frac, 0.0, 1.0) * 1000.0)))

    def _on_time_slider_changed(self, value: int) -> None:
        if not self._time_range:
            return
        t_min, t_max = self._time_range
        t = t_min + (float(value) / 1000.0) * (t_max - t_min)
        self._target_time_ts = t
        self.lbl_time_value.setText(time.strftime("%H:%M:%S", time.localtime(t)))
        self._time_preview_timer.start()

    def _on_time_slider_released(self) -> None:
        if not self._time_range or not self._astrometry:
            return
        self._time_preview_timer.stop()
        t_min, t_max = self._time_range
        t = t_min + (float(self.slider_time.value()) / 1000.0) * (t_max - t_min)
        self._target_time_ts = t
        self.lbl_time_value.setText(time.strftime("%H:%M:%S", time.localtime(t)))
        self._render_time_preview_tick()

    def _on_preview_params_changed(self) -> None:
        if self._is_time_preview_active:
            self._time_preview_timer.start()

    def _get_base_img_for_proxy(self) -> Tuple[Optional[np.ndarray], Optional[str], bool, bool]:
        if self.custom_stacked_sky is not None:
            return self.custom_stacked_sky, None, False, True
        ref_path = (
            self.files_list[self.ref_idx]
            if (self.files_list and 0 <= self.ref_idx < len(self.files_list))
            else None
        )
        if self.base_reference_img is not None:
            return self.base_reference_img, ref_path, bool(getattr(self, "_base_ref_is_fast_preview", False)), False
        return None, ref_path, False, False

    def _start_proxy_worker_if_needed(self) -> None:
        if self._proxy_cache is not None or not self._astrometry:
            return
        if self.proxy_worker is not None and self.proxy_worker.isRunning():
            return
        if not any(c.is_meteor for c in self.candidates):
            return

        base_img, ref_path, base_is_fast, is_custom = self._get_base_img_for_proxy()
        if base_img is None and not ref_path:
            return
        lens_cfg, mask_already_corrected = self._build_lens_state()

        if hasattr(self, "canvas_footer"):
            self.canvas_footer.set_progress(0, "Preparando capa rápida de meteoros...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        self.proxy_worker = MeteorWorker(
            "build_proxy",
            {
                "base_img": base_img,
                "ref_path": ref_path,
                "base_is_fast": base_is_fast,
                "base_is_custom_sky": is_custom,
                "candidates": self.candidates,
                "homographies": self.homographies_map,
                "ground_mask": self.current_mask,
                "lens_config": lens_cfg,
                "mask_already_lens_corrected": mask_already_corrected,
                "size_full": self._astrometry.get("size_full"),
            },
        )
        self.proxy_worker.progress.connect(self._on_proxy_worker_progress)
        self.proxy_worker.task_finished.connect(self._on_proxy_worker_finished)
        self.proxy_worker.error.connect(self._on_proxy_worker_error)
        self.proxy_worker.cancelled.connect(self._on_proxy_worker_cancelled)
        self.proxy_worker.start()

    def _on_proxy_worker_progress(self, val: int, msg: str) -> None:
        self.progress_bar.setValue(val)
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.set_progress(val, msg)

    def _on_proxy_worker_finished(self, result: object, _task_type: str) -> None:
        self.progress_bar.setVisible(False)
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.hide_progress()
        if isinstance(result, dict) and result.get("proxy_cache") is not None:
            self._proxy_cache = result["proxy_cache"]
            self._sky_only_proxy = None
            if self._is_time_preview_active and self._target_time_ts is not None:
                self._render_time_preview_tick()

    def _on_proxy_worker_error(self, err_msg: str) -> None:
        self.progress_bar.setVisible(False)
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.hide_progress()
        if self._is_time_preview_active and hasattr(self, "lbl_view_status"):
            self.lbl_view_status.setText("Error preparando preview de meteoros (mostrando solo cielo)")
        self.log(f"Aviso preparando preview rápido: {err_msg}")

    def _on_proxy_worker_cancelled(self) -> None:
        self.progress_bar.setVisible(False)
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.hide_progress()

    def _ensure_sky_only_proxy(self) -> Optional[Dict[str, Any]]:
        if self._sky_only_proxy is not None:
            return self._sky_only_proxy
        if not self._astrometry:
            return None
        base_img, ref_path, base_is_fast, is_custom = self._get_base_img_for_proxy()
        if base_img is None and not ref_path:
            return None

        from gui.base_worker import run_latest_wins

        lens_cfg, mask_already_corrected = self._build_lens_state()
        gmask_snap = self.current_mask
        hmap_snap = dict(self.homographies_map)
        size_full = self._astrometry.get("size_full")

        def _build_sky_proxy():
            b_img = base_img
            b_fast = base_is_fast
            loaded_fast = None
            if b_img is None and ref_path:
                b_img, _ = load_fast_meteor_frame(ref_path)
                loaded_fast = b_img
                b_fast = True
            if lens_cfg is not None and not is_custom and not b_fast:
                from core.lens_profiles import apply_lens_correction_to_frame
                b_img = apply_lens_correction_to_frame(b_img, lens_cfg)
            gm = gmask_snap
            if lens_cfg is not None and gm is not None and not mask_already_corrected:
                from core.lens_profiles import apply_lens_correction_to_mask
                gm = apply_lens_correction_to_mask(gm, lens_cfg)
            proxy = build_meteor_proxy_cache(
                base_image=b_img,
                candidates=[],
                homographies_map=hmap_snap,
                ground_mask=gm,
                lens_config=lens_cfg,
                size_full=size_full,
                max_dim=1200,
                feather_px=10,
            )
            return proxy, loaded_fast

        def _on_ready(res):
            proxy, loaded_fast = res
            if loaded_fast is not None and self.base_reference_img is None:
                self.base_reference_img = loaded_fast
                self._base_ref_is_fast_preview = True
                self._base_ref_path = ref_path
            self._sky_only_proxy = proxy
            if self._target_time_ts is not None and self._astrometry:
                self._render_time_preview_tick()

        run_latest_wins(self, "meteor_sky_proxy", _build_sky_proxy, _on_ready)
        return None

    def _render_time_preview_tick(self) -> None:
        if self._target_time_ts is None or not self._astrometry:
            return
        if self.combo_mount_mode.currentData() == "star_tracker":
            return

        cache = self._proxy_cache
        preparing_meteors = False
        if cache is None:
            self._start_proxy_worker_if_needed()
            cache = self._ensure_sky_only_proxy()
            preparing_meteors = any(c.is_meteor for c in self.candidates)
            if cache is None:
                return

        H_ref_to_t, eff_hmap = compute_virtual_time_homographies(
            self._astrometry, self.homographies_map, float(self._target_time_ts)
        )
        if H_ref_to_t is None:
            return

        # Usar la toma real más cercana al instante virtual como cielo base para evitar esquinas negras
        sky_src_override: Optional[np.ndarray] = None
        H_sky_override: Optional[np.ndarray] = None
        target_ts = float(self._target_time_ts)
        timestamps = self._astrometry.get("timestamps") or {}
        ref_idx = self._astrometry.get("ref_idx")
        w_p, h_p = cache["size_p"]
        if self.custom_stacked_sky is None and self.files_list and timestamps:
            valid_indices = [
                i for i, ts in timestamps.items()
                if 0 <= i < len(self.files_list) and ts and float(ts) > 0.0
            ]
            if valid_indices:
                anchor_idx = min(valid_indices, key=lambda i: abs(float(timestamps[i]) - target_ts))
                if anchor_idx != ref_idx:
                    cached_anchor = self._anchor_sky_cache.get(anchor_idx)
                    if cached_anchor is not None and cached_anchor.shape[:2] == (h_p, w_p):
                        self._anchor_sky_cache.move_to_end(anchor_idx)
                        sky_src_override = cached_anchor
                        H_sky_override, _ = compute_virtual_time_homographies(
                            self._astrometry, self.homographies_map, target_ts, base_ts=float(timestamps[anchor_idx])
                        )
                    else:
                        # Cargar la toma ancla más cercana fuera del hilo UI (solo cuenta la última)
                        from gui.base_worker import run_latest_wins
                        anchor_path = self.files_list[anchor_idx]
                        lens_cfg, _ = self._build_lens_state()

                        def _load_anchor():
                            img_a, _ = load_fast_meteor_frame(anchor_path, max_dim=max(w_p, h_p))
                            if lens_cfg is not None:
                                from core.lens_profiles import apply_lens_correction_to_frame
                                img_a = apply_lens_correction_to_frame(img_a, lens_cfg)
                            if img_a.shape[:2] != (h_p, w_p):
                                img_a = cv2.resize(img_a, (w_p, h_p), interpolation=cv2.INTER_AREA)
                            return np.ascontiguousarray(np.clip(img_a, 0.0, 1.0), dtype=np.float32)

                        def _on_anchor_ready(arr):
                            if arr is None:
                                return
                            self._anchor_sky_cache[anchor_idx] = arr
                            self._anchor_sky_cache.move_to_end(anchor_idx)
                            while len(self._anchor_sky_cache) > 8:
                                self._anchor_sky_cache.popitem(last=False)
                            if self._is_time_preview_active and self._target_time_ts is not None:
                                self._render_time_preview_tick()

                        run_latest_wins(self, "meteor_anchor_sky", _load_anchor, _on_anchor_ready)

        proxy_img = render_meteor_proxy_at_time(
            proxy_cache=cache,
            H_ref_to_t_full=H_ref_to_t,
            boost_flux=self.slider_boost.float_value(),
            include_sporadics=self.chk_include_sporadics.isChecked(),
            sky_src_override=sky_src_override,
            H_sky_override_full=H_sky_override,
            flux_boost_map={c.id: float(getattr(c, "flux_boost", 1.0)) for c in self.candidates},
            active_ids={c.id for c in self.candidates if c.is_meteor},
        )

        self._effective_homographies = eff_hmap
        self._display_reprojected = {}
        for c in self.candidates:
            H_c = eff_hmap.get(c.frame_index)
            if H_c is not None:
                pts = np.array([[c.start_pt[0], c.start_pt[1]], [c.end_pt[0], c.end_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)
                w_pts = cv2.perspectiveTransform(pts, H_c)
                self._display_reprojected[c.id] = (
                    (float(w_pts[0, 0, 0]), float(w_pts[0, 0, 1])),
                    (float(w_pts[1, 0, 0]), float(w_pts[1, 0, 1])),
                )
        if self.radiant_point is not None:
            r_arr = np.array([[[self.radiant_point[0], self.radiant_point[1]]]], dtype=np.float32)
            rw = cv2.perspectiveTransform(r_arr, H_ref_to_t)[0, 0]
            self._display_radiant_point = (float(rw[0]), float(rw[1])) if np.all(np.isfinite(rw)) else self.radiant_point
        else:
            self._display_radiant_point = None

        self._preview_scale = float(cache["scale_p"])
        self._is_time_preview_active = True

        if hasattr(self, "btn_view_composite"):
            self.btn_view_composite.setEnabled(True)
            if not self.btn_view_composite.isChecked():
                self.btn_view_composite.blockSignals(True)
                self.btn_view_composite.setChecked(True)
                self.btn_view_composite.blockSignals(False)

        self._display_image_in_canvas(proxy_img)
        t_str = time.strftime("%H:%M:%S", time.localtime(float(self._target_time_ts)))
        if preparing_meteors:
            self.lbl_view_status.setText(f"Preview temporal ({t_str}) — preparando capa de meteoros...")
        else:
            self.lbl_view_status.setText(f"Preview temporal ({t_str}) — pulsa Fusionar para resolución nativa")

        rows = self.table_cull.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self.candidates):
            self._update_highlight_reticle(self.candidates[rows[0].row()])
        self._update_multi_highlight_reticles()
        self._update_radiant_overlay()

    # -------------------------------------------------------------
    # GALERÍA DE CULLING E INSPECCIÓN INTERACTIVA
    # -------------------------------------------------------------
    def _refresh_cull_table(self) -> None:
        self.table_cull.blockSignals(True)
        self.table_cull.setRowCount(len(self.candidates))

        meteors_active = 0
        for row, c in enumerate(self.candidates):
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if c.is_meteor else Qt.Unchecked)
            if c.is_meteor:
                meteors_active += 1

            id_item = QTableWidgetItem(f"#{c.id:02d}")
            fn_item = QTableWidgetItem(c.filename)

            if c.is_airplane:
                status_str = "Avión / Baliza"
                color = STATUS_ERROR
            elif c.is_satellite:
                status_str = "Satélite"
                color = ACCENT_COBALT
            elif c.is_sporadic:
                status_str = "Meteoro Esporádico"
                color = OVERLAY_WARN
            else:
                status_str = "Meteoro (Radiante)"
                color = STATUS_SUCCESS

            status_item = QTableWidgetItem(status_str)
            status_item.setForeground(QColor(color))
            status_item.setToolTip(f"Continuidad de haz luminoso: {c.line_continuity * 100:.0f}%")

            len_item = QTableWidgetItem(f"{c.length_px:.1f} px")
            ang_item = QTableWidgetItem(f"{c.angle_deg:.1f}°")
            flux_item = QTableWidgetItem(f"{c.peak_flux:.2f}")
            c_boost = float(getattr(c, "flux_boost", 1.0))
            boost_item = QTableWidgetItem(f"{c_boost:.2f}x")
            div_str = f"{c.divergence_angle_deg:.1f}°" if c.divergence_angle_deg is not None else "-"
            div_item = QTableWidgetItem(div_str)

            self.table_cull.setItem(row, 0, chk)
            self.table_cull.setItem(row, 1, id_item)
            self.table_cull.setItem(row, 2, fn_item)
            self.table_cull.setItem(row, 3, status_item)
            self.table_cull.setItem(row, 4, len_item)
            self.table_cull.setItem(row, 5, ang_item)
            self.table_cull.setItem(row, 6, flux_item)
            self.table_cull.setItem(row, 7, boost_item)
            self.table_cull.setItem(row, 8, div_item)

        self.lbl_cand_summary.setText(f"{meteors_active}/{len(self.candidates)} meteoros seleccionados")
        self.table_cull.blockSignals(False)
        self._sync_cand_boost_slider()

    def _sync_cand_boost_slider(self) -> None:
        if not hasattr(self, "slider_cand_boost"):
            return
        rows = self.table_cull.selectionModel().selectedRows() if self.table_cull.selectionModel() else []
        if not rows or rows[0].row() >= len(self.candidates):
            self.slider_cand_boost.blockSignals(True)
            self.slider_cand_boost.setValue(100)
            self.slider_cand_boost.setEnabled(False)
            self.slider_cand_boost.blockSignals(False)
            self.lbl_cand_boost_id.setText("Sin traza seleccionada")
            return
        c = self.candidates[rows[0].row()]
        self.slider_cand_boost.blockSignals(True)
        self.slider_cand_boost.setEnabled(True)
        self.slider_cand_boost.setValue(int(round(float(getattr(c, "flux_boost", 1.0)) * 100)))
        self.slider_cand_boost.blockSignals(False)
        self.lbl_cand_boost_id.setText(f"Traza #{c.id:02d}")

    def _on_cand_boost_changed(self) -> None:
        rows = self.table_cull.selectionModel().selectedRows() if self.table_cull.selectionModel() else []
        if not rows or rows[0].row() >= len(self.candidates):
            return
        row = rows[0].row()
        c = self.candidates[row]
        val = self.slider_cand_boost.float_value()
        c.flux_boost = float(val)
        self.table_cull.blockSignals(True)
        item = self.table_cull.item(row, 7)
        if item is not None:
            item.setText(f"{val:.2f}x")
        self.table_cull.blockSignals(False)
        self._on_preview_params_changed()

    def _invalidate_proxy_if_missing_active(self) -> None:
        """Reconstruye _proxy_cache solo si se activó algún candidato no presente en cand_patches."""
        if self._proxy_cache is None:
            return
        cached_ids = self._proxy_cache.get("cached_cand_ids")
        if cached_ids is None:
            self._invalidate_proxy_cache()
            return
        if any(c.is_meteor and c.id not in cached_ids for c in self.candidates):
            self._invalidate_proxy_cache()

    def _on_cull_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            row = item.row()
            if row < len(self.candidates):
                self.candidates[row].is_meteor = (item.checkState() == Qt.Checked)
                self._invalidate_proxy_if_missing_active()
                active_count = sum(1 for c in self.candidates if c.is_meteor)
                self.lbl_cand_summary.setText(f"{active_count}/{len(self.candidates)} meteoros seleccionados")
                if self._is_time_preview_active:
                    self._time_preview_timer.start()
                rows = self.table_cull.selectionModel().selectedRows()
                if rows and rows[0].row() == row:
                    self._update_highlight_reticle(self.candidates[row])
                self._update_multi_highlight_reticles()

    def _on_toggle_view_composite(self, checked: bool) -> None:
        if checked:
            if self._is_time_preview_active and self._target_time_ts is not None:
                self._render_time_preview_tick()
                return
            elif self.composite_result is not None:
                self._is_time_preview_active = False
                self._preview_scale = 1.0
                self._display_image_in_canvas(self.composite_result)
                self.lbl_view_status.setText("Compuesto final de meteoros")
            elif self._target_time_ts is not None and self._astrometry:
                self._render_time_preview_tick()
                return
            elif self.files_list:
                self._preview_frame(self.ref_idx)
                self.lbl_view_status.setText(f"Toma de referencia: {os.path.basename(self.files_list[self.ref_idx])}")
            else:
                self.btn_view_composite.setChecked(False)
            rows = self.table_cull.selectionModel().selectedRows()
            if rows and rows[0].row() < len(self.candidates):
                self._update_highlight_reticle(self.candidates[rows[0].row()])
        else:
            self._is_time_preview_active = False
            self._preview_scale = 1.0
            rows = self.table_cull.selectionModel().selectedRows()
            if rows and rows[0].row() < len(self.candidates):
                c = self.candidates[rows[0].row()]
                self._preview_frame(c.frame_index)
                self._update_highlight_reticle(c)
            elif self.files_list:
                self._preview_frame(self.ref_idx)
        self._update_multi_highlight_reticles()
        self._update_radiant_overlay()

    def _on_cull_selection_changed(self) -> None:
        self._sync_cand_boost_slider()
        rows = self.table_cull.selectionModel().selectedRows()
        if not rows:
            self.canvas.clear_highlight_reticle()
            return
        row = rows[0].row()
        if row < len(self.candidates):
            c = self.candidates[row]
            is_global = (
                (hasattr(self, 'btn_view_composite') and self.btn_view_composite.isChecked())
                or (hasattr(self, 'chk_highlight_all') and self.chk_highlight_all.isChecked())
            )
            if is_global:
                # Mantener la vista de conjunto (compuesto o referencia con todas las trazas) y mover el resalte
                self._update_highlight_reticle(c)
            else:
                # Previsualizar el fotograma individual que contiene la traza original
                self._preview_frame(c.frame_index)
                self._update_highlight_reticle(c)
            self._update_multi_highlight_reticles()
            self._update_radiant_overlay()

    def _get_cand_overlay_pts(
        self, c: MeteorCandidate, is_global: bool
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        if is_global:
            if c.id in self._display_reprojected:
                p1, p2 = self._display_reprojected[c.id]
            elif c.reprojected_start is not None and c.reprojected_end is not None:
                p1, p2 = c.reprojected_start, c.reprojected_end
            else:
                p1, p2 = c.start_pt, c.end_pt
            s = self._preview_scale if self._is_time_preview_active else 1.0
            if abs(s - 1.0) > 1e-4:
                return (p1[0] * s, p1[1] * s), (p2[0] * s, p2[1] * s)
            return p1, p2
        return c.start_pt, c.end_pt

    def _update_highlight_reticle(self, c: MeteorCandidate) -> None:
        """Actualiza el óvalo luminoso en el visor para la traza indicada."""
        if not hasattr(self, 'chk_highlight_streak') or not self.chk_highlight_streak.isChecked():
            self.canvas.clear_highlight_reticle()
            return
        # Color: amarillo eléctrico si está incluido como meteoro, rojo brillante si es avión o descartado
        color = "#ffea00" if (c.is_meteor and not c.is_airplane) else STATUS_ERROR
        label = f"#{c.id:02d} ({c.length_px:.0f}px)"

        is_global = (
            (hasattr(self, 'btn_view_composite') and self.btn_view_composite.isChecked())
            or (hasattr(self, 'chk_highlight_all') and self.chk_highlight_all.isChecked())
        )
        start, end = self._get_cand_overlay_pts(c, is_global)
        if is_global and (c.id in self._display_reprojected or (c.reprojected_start is not None and c.reprojected_end is not None)):
            pad = 20
            bbox = (
                int(min(start[0], end[0])) - pad,
                int(min(start[1], end[1])) - pad,
                int(max(start[0], end[0])) + pad,
                int(max(start[1], end[1])) + pad,
            )
        else:
            bbox = c.bbox

        self.canvas.set_highlight_reticle(
            start_pt=start,
            end_pt=end,
            bbox=bbox,
            color=color,
            label=label,
            padding=18.0
        )

    def _on_toggle_highlight(self, enabled: bool) -> None:
        if not enabled:
            self.canvas.clear_highlight_reticle()
        else:
            rows = self.table_cull.selectionModel().selectedRows()
            if rows and rows[0].row() < len(self.candidates):
                self._update_highlight_reticle(self.candidates[rows[0].row()])

    def _on_center_streak_clicked(self) -> None:
        """Centra y amplía la vista 1:1 sobre la traza seleccionada."""
        rows = self.table_cull.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self.candidates):
            return
        c = self.candidates[rows[0].row()]
        is_global = (
            (hasattr(self, 'btn_view_composite') and self.btn_view_composite.isChecked())
            or (hasattr(self, 'chk_highlight_all') and self.chk_highlight_all.isChecked())
        )
        start, end = self._get_cand_overlay_pts(c, is_global)
        mid_x = (start[0] + end[0]) / 2.0
        mid_y = (start[1] + end[1]) / 2.0
        self.canvas.center_on_image_point((mid_x, mid_y), zoom_in=True)

    def _set_cull_filter_state(self, filter_type: str, state: bool) -> None:
        for c in self.candidates:
            if filter_type == "all":
                c.is_meteor = state
            elif filter_type == "planes" and (c.is_airplane or c.is_satellite):
                c.is_meteor = state
            elif filter_type == "sporadics" and c.is_sporadic:
                c.is_meteor = state
        self._invalidate_proxy_if_missing_active()
        self._refresh_cull_table()
        if self._is_time_preview_active:
            self._time_preview_timer.start()
        rows = self.table_cull.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self.candidates):
            self._update_highlight_reticle(self.candidates[rows[0].row()])
        self._update_multi_highlight_reticles()
        self._update_radiant_overlay()

    def _update_multi_highlight_reticles(self) -> None:
        """Actualiza el resalte simultáneo de todas las trazas activas en el visor."""
        if not hasattr(self, 'chk_highlight_all') or not self.chk_highlight_all.isChecked():
            self.canvas.clear_multi_highlight_reticles()
            return

        is_global = (
            (hasattr(self, 'btn_view_composite') and self.btn_view_composite.isChecked())
            or (hasattr(self, 'chk_highlight_all') and self.chk_highlight_all.isChecked())
        )
        active_reticles = []

        for c in self.candidates:
            if not c.is_meteor:
                continue

            start, end = self._get_cand_overlay_pts(c, is_global)

            color = OVERLAY_ACTIVE if not c.is_sporadic else OVERLAY_WARN
            label = f"#{c.id:02d}"

            active_reticles.append({
                "start_pt": (float(start[0]), float(start[1])),
                "end_pt": (float(end[0]), float(end[1])),
                "color": color,
                "label": label,
                "padding": 15.0,
                "id": c.id
            })

        self.canvas.set_multi_highlight_reticles(active_reticles)

    def _on_toggle_highlight_all(self, enabled: bool) -> None:
        if self._is_time_preview_active:
            rows = self.table_cull.selectionModel().selectedRows()
            if rows and rows[0].row() < len(self.candidates):
                self._update_highlight_reticle(self.candidates[rows[0].row()])
            self._update_multi_highlight_reticles()
            return
        if enabled:
            if self.composite_result is not None:
                if hasattr(self, 'btn_view_composite') and not self.btn_view_composite.isChecked():
                    self.btn_view_composite.setChecked(True)
            elif self.files_list:
                self._preview_frame(self.ref_idx)
                self.lbl_view_status.setText(f"Toma de referencia: {os.path.basename(self.files_list[self.ref_idx])}")
                rows = self.table_cull.selectionModel().selectedRows()
                if rows and rows[0].row() < len(self.candidates):
                    self._update_highlight_reticle(self.candidates[rows[0].row()])
        else:
            rows = self.table_cull.selectionModel().selectedRows()
            if rows and rows[0].row() < len(self.candidates):
                c = self.candidates[rows[0].row()]
                if not (hasattr(self, 'btn_view_composite') and self.btn_view_composite.isChecked() and self.composite_result is not None):
                    self._preview_frame(c.frame_index)
                self._update_highlight_reticle(c)
        self._update_multi_highlight_reticles()

    def _update_radiant_overlay(self) -> None:
        """Actualiza en el visor el marcador del radiante y la prolongación real de cada traza."""
        show_pt = hasattr(self, 'chk_show_radiant') and self.chk_show_radiant.isChecked()
        show_rays = hasattr(self, 'chk_show_radiant_rays') and self.chk_show_radiant_rays.isChecked()
        s = self._preview_scale if self._is_time_preview_active else 1.0
        raw_pt = self._display_radiant_point if self._display_radiant_point is not None else self.radiant_point
        pt = (raw_pt[0] * s, raw_pt[1] * s) if (show_pt and raw_pt is not None) else None
        rays = []
        if show_rays:
            ext = 20000.0 * s
            for c in self.candidates:
                if not c.is_meteor:
                    continue
                start, end = self._get_cand_overlay_pts(c, is_global=True)
                dx = float(end[0]) - float(start[0])
                dy = float(end[1]) - float(start[1])
                length = (dx * dx + dy * dy) ** 0.5
                if length < 1e-4:
                    continue
                ux, uy = dx / length, dy / length
                mx = 0.5 * (float(start[0]) + float(end[0]))
                my = 0.5 * (float(start[1]) + float(end[1]))
                rays.append({
                    "radiant_pt": (mx - ux * ext, my - uy * ext),
                    "target_pt": (mx + ux * ext, my + uy * ext),
                    "color": STATUS_INFO if not c.is_sporadic else "#d49b72",
                })

        if pt is None and not rays:
            self.canvas.clear_radiant_overlay()
            return

        self.canvas.set_radiant_overlay(pt, rays)

    def _on_toggle_radiant_overlay(self, enabled: bool) -> None:
        if enabled and not self._is_time_preview_active:
            if self.composite_result is not None:
                if hasattr(self, 'btn_view_composite') and not self.btn_view_composite.isChecked():
                    self.btn_view_composite.setChecked(True)
            elif self.files_list:
                self._preview_frame(self.ref_idx)
                self.lbl_view_status.setText(f"Toma de referencia: {os.path.basename(self.files_list[self.ref_idx])}")
        self._update_radiant_overlay()

    # -------------------------------------------------------------
    # IMPORTACIÓN DE SUELO Y CIELO APILADO
    # -------------------------------------------------------------
    def _on_load_sky_stack_clicked(self) -> None:
        filters = "Imágenes TIFF / FITS (*.tif *.tiff *.fit *.fits);;Todos (*.*)"
        path, _ = QFileDialog.getOpenFileName(self, "Cargar Imagen de Cielo Apilado Base", "", filters)
        if not path:
            return
        from gui.base_worker import run_latest_wins

        def _sky_ok(img):
            self.custom_stacked_sky = img
            self._invalidate_proxy_cache()
            self._display_image_in_canvas(self.custom_stacked_sky)
            self.lbl_view_status.setText(f"Cielo apilado: {os.path.basename(path)}")
            self.log(f"Cielo apilado maestro cargado desde: {os.path.basename(path)}")

        def _sky_err(msg: str):
            self.log(f"Error al cargar cielo apilado: {msg}")
            QMessageBox.critical(self, "Error", f"No se pudo cargar la imagen: {msg}")

        run_latest_wins(
            self,
            "meteor_sky_stack",
            lambda: load_image_as_float32(path),
            _sky_ok,
            _sky_err,
        )

    def _update_canvas_mask_overlay(self) -> None:
        """Transfiere la máscara al visor para representación visual en color (Rojo = Suelo, Verde = Cielo)."""
        if hasattr(self, 'chk_show_mask') and self.chk_show_mask.isChecked() and self.current_mask is not None:
            self.canvas.set_refined_mask(self.current_mask, mode="bicolor")
            self.canvas.set_mask_visible(True)
        else:
            self.canvas.set_mask_visible(False)

    def _set_active_mask(self, mask: Optional[np.ndarray], source_name: str) -> None:
        self._pending_ai_lens_sig = None
        self.current_mask = mask
        self._invalidate_proxy_cache()
        if mask is not None:
            txt = f"Máscara activa: {source_name} (Suelo protegido ✓)"
            color = CHART_GREEN
            info_txt = "Máscara: Suelo protegido ✓"
        else:
            txt = "Máscara: Ninguna (suelo no protegido)"
            color = TEXT_MUTED
            info_txt = "Máscara: Ninguna (escaneo en todo el encuadre)"

        if hasattr(self, 'lbl_mask_status'):
            self.lbl_mask_status.setText(txt)
            self.lbl_mask_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: bold;")
        if hasattr(self, 'lbl_scan_mask_info'):
            self.lbl_scan_mask_info.setText(info_txt)
            self.lbl_scan_mask_info.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: bold;")

        self._update_canvas_mask_overlay()
        if source_name:
            self.log(f"Máscara de horizonte establecida: {source_name}")

    def _on_toggle_show_mask(self, checked: bool) -> None:
        self._update_canvas_mask_overlay()

    def _on_clear_mask_clicked(self) -> None:
        self._set_active_mask(None, "")
        self.chk_show_mask.setChecked(False)
        self.canvas.set_mask_visible(False)
        self.log("Máscara de horizonte eliminada.")

    def _on_detect_ai_mask_clicked(self) -> None:
        """Segmentación semántica neuronal del cielo y suelo usando el modelo IA local en segundo plano."""
        if self.ai_worker is not None and self.ai_worker.isRunning():
            return

        target: Any = None
        target_from_canvas = False
        if self.canvas.orig_rgb is not None:
            target = self.canvas.orig_rgb
            target_from_canvas = True
        elif self.base_reference_img is not None:
            target = self.base_reference_img
        elif self.files_list:
            target = self.files_list[self.ref_idx]

        if target is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Carga primero la serie temporal para detectar el horizonte con IA.")
            return

        lens_cfg = self.lens_widget.build_lens_config() if hasattr(self, "lens_widget") else None
        self._inflight_ai_lens_sig = None
        if lens_cfg is not None:
            from core.lens_profiles import apply_lens_correction_to_frame, lens_config_signature
            cur_sig = lens_config_signature(lens_cfg)
            self._inflight_ai_lens_sig = cur_sig
            if not (target_from_canvas and self._canvas_lens_sig == cur_sig):
                from gui.base_worker import run_latest_wins

                target_src = target

                def _prep_target():
                    arr = load_image_as_float32(target_src) if isinstance(target_src, str) else target_src
                    return apply_lens_correction_to_frame(
                        arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else arr,
                        lens_cfg,
                    )

                self.btn_detect_ai_mask.setEnabled(False)
                self.btn_detect_ai_mask.setText("Rectificando toma...")
                run_latest_wins(
                    self,
                    "meteor_ai_target",
                    _prep_target,
                    self._launch_ai_mask_worker,
                    self._on_ai_mask_target_error,
                )
                return

        self._launch_ai_mask_worker(target)

    def _on_ai_mask_target_error(self, msg: str) -> None:
        self.btn_detect_ai_mask.setEnabled(True)
        self.btn_detect_ai_mask.setText("Detectar por IA")
        self.btn_detect_ai_mask.setIcon(get_icon("sparkles", color=ACCENT_COBALT))
        self.log(f"Error cargando toma para IA de horizonte: {msg}")

    def _launch_ai_mask_worker(self, target) -> None:
        self.btn_detect_ai_mask.setEnabled(False)
        self.btn_detect_ai_mask.setText("Detectando IA...")
        self.btn_detect_ai_mask.setIcon(get_icon("refresh", color=ON_PRIMARY))
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.set_progress(0, "Detectando IA...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.setCursor(Qt.WaitCursor)
        self.log("[IA HORIZONTE] Ejecutando segmentación neuronal de cielo y suelo en segundo plano...")

        self.ai_worker = AIHorizonWorker(
            image_rgb=target,
            feather_radius=7,
            threshold=0.5,
            parent=self
        )
        self.ai_worker.finished_success.connect(self._on_ai_mask_worker_finished)
        self.ai_worker.error_occurred.connect(self._on_ai_mask_worker_error)
        self.ai_worker.start()

    def _on_ai_mask_worker_finished(self, mask: np.ndarray, method_name: str) -> None:
        self.btn_detect_ai_mask.setEnabled(True)
        self.btn_detect_ai_mask.setText("Detectar por IA")
        self.btn_detect_ai_mask.setIcon(get_icon("sparkles", color=ACCENT_COBALT))
        self.unsetCursor()
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)

        self._set_active_mask(mask.astype(np.float32), f"IA ({method_name})")
        self._pending_ai_lens_sig = self._inflight_ai_lens_sig
        self._inflight_ai_lens_sig = None
        if hasattr(self, 'chk_show_mask'):
            self.chk_show_mask.setChecked(True)
        self.log(f"✓ [IA HORIZONTE] Suelo y cielo detectados con éxito usando {method_name}.")

    def _on_ai_mask_worker_error(self, err_msg: str) -> None:
        self.btn_detect_ai_mask.setEnabled(True)
        self.btn_detect_ai_mask.setText("Detectar por IA")
        self.btn_detect_ai_mask.setIcon(get_icon("sparkles", color=ACCENT_COBALT))
        self.unsetCursor()
        if hasattr(self, 'canvas_footer'):
            self.canvas_footer.hide_progress()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.log(f"[ERROR IA HORIZONTE] Falló la detección: {err_msg}")
        QMessageBox.warning(self, "Error Detección IA", f"No se pudo completar la segmentación por IA:\n{err_msg}")

    def _on_import_mask_clicked(self) -> None:
        if self._mask_provider is not None:
            mask = self._mask_provider()
            if mask is not None:
                self._set_active_mask(mask, "Importada del Apilador")
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.set_progress(100, "Máscara del Apilador vinculada")
                return
        if hasattr(self, "canvas_footer"):
            self.canvas_footer.show_notice("No hay máscara de horizonte en el Apilador; créala o cárgala desde disco.")

    def _on_load_mask_file_clicked(self) -> None:
        filters = "Imágenes de Máscara (*.png *.tif *.tiff *.jpg *.jpeg);;Todos (*.*)"
        path, _ = QFileDialog.getOpenFileName(self, "Cargar Archivo de Máscara de Suelo/Horizonte", "", filters)
        if not path:
            return
        try:
            from core.io_utils import imread_unicode
            m = imread_unicode(path, cv2.IMREAD_UNCHANGED)
            if m is None:
                raise ValueError("No se pudo decodificar el archivo de imagen.")
            if m.ndim == 3:
                m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            m_f32 = m.astype(np.float32) / (65535.0 if m.dtype == np.uint16 else 255.0)
            self._set_active_mask(m_f32, os.path.basename(path))
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.set_progress(100, f"Máscara cargada: {os.path.basename(path)}")
        except Exception as e:
            QMessageBox.critical(self, "Error al cargar máscara", f"Fallo al leer la máscara:\n{e}")

    # -------------------------------------------------------------
    # EXPORTACIÓN Y REVELADOR
    # -------------------------------------------------------------
    def _on_save_master_clicked(self, force_format: Optional[str] = None) -> None:
        """Abre el diálogo unificado de guardado permitiendo elegir formato por extensión o filtro (TIFF 16/32, PSD, PNG, JPEG)."""
        img = self.composite_result if self.composite_result is not None else self.base_reference_img
        if img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen compuesta disponible para guardar.")
            return

        from gui.export_utils import ask_export_path, run_async_export, save_flat_image
        export_dir = get_config_val("export_dir", os.getcwd())
        default_base = "lluvia_meteoros_capas" if force_format == "psd" else "lluvia_meteoros"
        chosen = ask_export_path(
            self,
            "Guardar Compuesto de Meteoros",
            default_base=default_base,
            force_format=force_format,
            psd_label="PSD por Capas (*.psd)",
            default_dir=export_dir,
            default_format="tiff32",
        )
        if not chosen:
            return
        path, fmt = chosen

        if fmt == "psd":
            self._do_save_psd(path)
            return

        def _on_ok(desc: str) -> None:
            self.log(f"Compuesto de meteoros guardado ({desc}): {path}")
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.set_progress(100, f"Imagen guardada: {os.path.basename(path)}")

        def _on_err(err: str) -> None:
            QMessageBox.critical(self, "Error", f"No se pudo guardar la imagen: {err}")

        run_async_export(
            self,
            lambda: save_flat_image(path, img, fmt),
            _on_ok,
            _on_err,
            status_msg=f"Guardando {os.path.basename(path)}...",
        )

    def _do_save_psd(self, path: str) -> None:
        from gui.export_utils import run_async_export

        lens_cfg, _ = self._build_lens_state()
        if self._warped_base_for_psd is not None:
            base = self._warped_base_for_psd
            need_lens_base = False
        elif self.custom_stacked_sky is not None:
            base = self.custom_stacked_sky
            need_lens_base = False
        else:
            base = self.base_reference_img
            need_lens_base = lens_cfg is not None
        if base is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen base para exportar en capas PSD.")
            return

        candidates = list(self.candidates)
        homographies_map = self._effective_homographies or self.homographies_map
        include_sporadics = self.chk_include_sporadics.isChecked()
        boost_flux = self.slider_boost.float_value()
        flux_boost_map = {c.id: float(getattr(c, "flux_boost", 1.0)) for c in candidates}

        def _save() -> Optional[str]:
            b = base
            if need_lens_base and lens_cfg is not None:
                from core.lens_profiles import apply_lens_correction_to_frame
                b = apply_lens_correction_to_frame(b, lens_cfg)
            return export_meteor_layered_psd(
                output_path=path,
                base_image=b,
                candidates=candidates,
                homographies_map=homographies_map,
                include_sporadics=include_sporadics,
                boost_flux=boost_flux,
                lens_config=lens_cfg,
                return_path=True,
                flux_boost_map=flux_boost_map,
            )

        def _on_ok(saved_path: Optional[str]) -> None:
            if saved_path:
                fmt_tag = "PSB" if saved_path.lower().endswith(".psb") else "PSD"
                self.log(f"Composición {fmt_tag} multicapa exportada con éxito en: {saved_path}")
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.set_progress(100, f"{fmt_tag} guardado: {os.path.basename(saved_path)}")
            else:
                if hasattr(self, "canvas_footer"):
                    self.canvas_footer.hide_progress()
                QMessageBox.warning(self, "Aviso", "No se pudo exportar el archivo PSD multicapa.")

        def _on_err(err: str) -> None:
            QMessageBox.critical(self, "Error", f"No se pudo exportar el archivo PSD multicapa:\n{err}")

        run_async_export(
            self,
            _save,
            _on_ok,
            _on_err,
            status_msg=f"Exportando PSD {os.path.basename(path)}...",
        )

    def _on_export_web_clicked(self) -> None:
        """Abre el diálogo modal de exportación optimizada para Web y Redes Sociales."""
        img = self.composite_result if self.composite_result is not None else self.base_reference_img
        if img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("No hay imagen compuesta disponible para guardar.")
            return

        from gui.dialog_web_export import WebExportDialog, extract_exif_bytes
        ref_path = None
        if hasattr(self, 'files_list') and self.files_list:
            idx = getattr(self, 'ref_idx', 0)
            if 0 <= idx < len(self.files_list):
                ref_path = self.files_list[idx]
            else:
                ref_path = self.files_list[0]

        exif_bytes = extract_exif_bytes(ref_path) if ref_path else None
        base_name = os.path.splitext(os.path.basename(ref_path))[0] if ref_path else "lluvia_meteoros"

        dlg = WebExportDialog(
            image_buffer=img,
            default_filename=base_name,
            exif_bytes=exif_bytes,
            source_colorspace="srgb",
            parent=self,
        )
        dlg.exec()

    def _on_send_to_developer_clicked(self) -> None:
        img = self.composite_result if self.composite_result is not None else self.base_reference_img
        if img is None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.show_notice("Genera o carga primero un compuesto de meteoros para transferir.")
            return

        win = self.window()
        if hasattr(win, "confirm_developer_replace") and not win.confirm_developer_replace():
            return

        from gui.export_utils import run_async_export

        export_dir = os.path.abspath("exportaciones")
        os.makedirs(export_dir, exist_ok=True)
        transfer_path = os.path.join(export_dir, "meteoros_transferencia_dev.tif")

        def _write_transfer() -> str:
            out_f32 = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
            save_tiff_with_icc(transfer_path, out_f32, color_space="srgb")
            return transfer_path

        def _on_ok(path_written: str) -> None:
            if hasattr(self, "canvas_footer"):
                self.canvas_footer.hide_progress()
            self.export_to_developer.emit(path_written)
            self.log(f"Compuesto de meteoros transferido al Revelador / Editor ({path_written}).")

        def _on_err(err: str) -> None:
            if hasattr(win, "cancel_developer_replace"):
                win.cancel_developer_replace()
            QMessageBox.critical(self, "Error", f"No se pudo transferir la imagen: {err}")

        worker = run_async_export(
            self,
            _write_transfer,
            _on_ok,
            _on_err,
            status_msg="Preparando transferencia al Revelador...",
        )
        if worker is None and hasattr(win, "cancel_developer_replace"):
            win.cancel_developer_replace()

    def shutdown(self) -> None:
        stop_qthreads_on(self, ("worker", "proxy_worker", "ai_worker", "_export_worker"))
        if hasattr(self, "table_widget_files"):
            self.table_widget_files.cancel_scan()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)
