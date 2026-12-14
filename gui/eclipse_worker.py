"""Worker y despacho de filtros coronales para la pestaña Eclipse."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.config_manager import get_config_val
from core.eclipse import (
    align_eclipse_bracketing,
    apply_asinh_stretch,
    apply_coronal_highpass,
    apply_dark_structure_enhancement,
    apply_fnrgf,
    apply_larson_sekanina,
    apply_mgn,
    apply_nafe,
    apply_nrgf,
    apply_steerable_g2,
    apply_swap_filter,
    apply_wow_edge_aware,
    compute_inner_limit_map,
    compute_red_excess_mask,
    crop_frame_roi,
    detect_eclipse_disk,
    export_coronal_layers_psd,
    extract_exposure_info,
    fuse_hdr_bracketing,
    limb_signal_status,
    refine_disk_subpixel,
    select_shared_lunar_radius,
)
import cv2
from core.icc_manager import save_tiff_with_icc
from core.stacking import load_image_as_float32


_CORONAL_FILTER_PROGRESS = {
    "steerable_g2": (25, "Calculando filtro Steerable G2 (Freeman & Adelson / tensor de estructura)..."),
    "larson_sekanina": (25, "Calculando gradiente rotacional Larson-Sekanina (Keys bicubic)..."),
    "swap": (25, "Calculando filtro SWAP (compresión polar angular tipo PROBA2)..."),
    "mgn": (25, "Calculando filtro multiescala MGN (Morgan & Druckmüller)..."),
    "nafe": (25, "Calculando ecualización difusa NAFE (Druckmüller 2013 / FFT)..."),
    "wow": (25, "Calculando WOW guiado bilateral (starlet B3)..."),
    "fnrgf": (25, "Calculando FNRGF azimutal de Fourier (Morgan & Druckmüller)..."),
    "nrgf": (20, "Calculando filtro NRGF (gradiente radial polar)..."),
}

_CORONAL_FILTER_PREFIX = {
    "steerable_g2": "g2",
    "larson_sekanina": "ls",
    "swap": "swap",
    "mgn": "mgn",
    "nafe": "nafe",
    "wow": "wow",
    "fnrgf": "fnrgf",
    "nrgf": "nrgf",
}


def _dispatch_coronal_filter(
    filter_id: str,
    img: np.ndarray,
    cx: float,
    cy: float,
    mask_r: float,
    params: dict,
    *,
    per_filter_keys: bool = False,
    scale: float = 1.0,
    progress_cb=None,
):
    """Despacho unificado para los 9 filtros coronales (individual y stack multicapa)."""
    if progress_cb is not None and filter_id in _CORONAL_FILTER_PROGRESS:
        pct, msg = _CORONAL_FILTER_PROGRESS[filter_id]
        progress_cb(pct, msg)

    use_detail_rings = params.get("use_detail_rings", True)
    use_inner_limit = params.get("use_inner_limit", True) and mask_r > 5.0
    prefix = _CORONAL_FILTER_PREFIX.get(filter_id, filter_id)
    blend_key = f"{prefix}_blend" if per_filter_keys else "blend"
    reach_key = f"{prefix}_reach" if per_filter_keys else "reach"
    reach = params.get(reach_key, 3.5)

    inner_info = None
    eval_img = img
    inner_valid = None
    if use_inner_limit:
        cached_inner = params.get("_inner_info")
        if cached_inner is not None:
            inner_info = cached_inner
        else:
            inner_info = compute_inner_limit_map(img, cx, cy, mask_r)
        eval_img = inner_info["clean_image"]
        inner_valid = inner_info["corona_support"]

    def _finish_inner(filtered_out: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if filtered_out is None or inner_info is None or filter_id in ("swap", "dark_structure"):
            return filtered_out
        # Mantener intactos en el resultado final los píxeles de borde blanco, protuberancias y perlas
        # fuera del disco lunar físico (r >= mask_r), sin halos ni artefactos de filtro.
        core = inner_info["core_mask"]
        h_i, w_i = filtered_out.shape[:2]
        y_c, x_c = np.indices((h_i, w_i), dtype=np.float32)
        outside_moon = np.hypot(x_c - float(cx), y_c - float(cy)) >= float(mask_r)
        restore_mask = core & outside_moon
        if not np.any(restore_mask):
            return filtered_out
        out = filtered_out.copy()
        if out.ndim == 3 and img.ndim == 3:
            out[restore_mask] = img[restore_mask]
        elif out.ndim == 2 and img.ndim == 2:
            out[restore_mask] = img[restore_mask]
        elif out.ndim == 3 and img.ndim == 2:
            out[restore_mask] = img[restore_mask, None]
        return out

    if filter_id == "steerable_g2":
        sigmas = tuple(max(0.75, s * scale) for s in (1.5, 3.0, 6.0, 12.0))
        return _finish_inner(apply_steerable_g2(
            eval_img,
            center_x=cx,
            center_y=cy,
            radius_min=mask_r,
            sigmas=sigmas,
            blend_ratio=params.get(blend_key, 0.50),
            radius_max_factor=reach,
            use_detail_rings=use_detail_rings,
            valid_mask=inner_valid,
        ))
    if filter_id == "larson_sekanina":
        default_blend = 0.20 if per_filter_keys else 0.50
        return _finish_inner(apply_larson_sekanina(
            eval_img,
            center_x=cx,
            center_y=cy,
            delta_theta_deg=params.get("ls_delta_theta", 1.0),
            blend_ratio=params.get(blend_key, default_blend),
            protect_prominences=params.get("ls_protect_prominences", True),
            radius_min=mask_r,
            radius_max_factor=reach,
            use_detail_rings=use_detail_rings,
        ))
    if filter_id == "swap":
        return apply_swap_filter(
            eval_img,
            center_x=cx,
            center_y=cy,
            radius_min=mask_r,
            window_deg=params.get("swap_window_deg", 15.0),
            c0=params.get("swap_c0", 0.75),
            blend_ratio=params.get(blend_key, 1.0),
            radius_max_factor=reach,
        )
    if filter_id == "mgn":
        lunar_mask = (cx, cy, mask_r) if mask_r > 5 else None
        sigmas = tuple(max(0.75, s * scale) for s in (1.5, 3.0, 6.0, 12.0, 24.0, 48.0))
        return _finish_inner(apply_mgn(
            eval_img,
            sigmas=sigmas,
            k=params.get("mgn_k", 0.70),
            gamma=params.get("mgn_gamma", 2.8),
            blend_ratio=params.get(blend_key, 0.50),
            noise_floor=params.get("mgn_noise_floor", 0.003),
            chroma_denoise_sigma=params.get("mgn_chroma_denoise", 16.0) * scale,
            lunar_mask_params=lunar_mask,
            edges=params.get("mgn_edges", "unbiased"),
            valid_mask=inner_valid,
        ))
    if filter_id == "nafe":
        return _finish_inner(apply_nafe(
            eval_img,
            center_x=cx,
            center_y=cy,
            radius_min=mask_r,
            sigma=params.get("nafe_sigma", 0.035),
            blend_ratio=params.get(blend_key, 0.79),
            use_overlay=params.get("nafe_use_overlay", True),
        ))
    if filter_id == "wow":
        return _finish_inner(apply_wow_edge_aware(
            eval_img,
            center_x=cx,
            center_y=cy,
            radius_min=mask_r,
            n_scales=params.get("wow_scales", 7),
            guided=params.get("wow_guided", True),
            blend_ratio=params.get(blend_key, 0.50),
            use_detail_rings=use_detail_rings,
        ))
    if filter_id == "fnrgf":
        default_bin = 1.0 if not per_filter_keys else 2.0
        return _finish_inner(apply_fnrgf(
            eval_img,
            center_x=cx,
            center_y=cy,
            fourier_order=params.get("fnrgf_order", 4),
            bin_px=max(0.5, params.get("bin_px", default_bin) * scale),
            blend_ratio=params.get(blend_key, 0.55),
            radius_min=mask_r,
            radius_max_factor=reach,
            use_detail_rings=use_detail_rings,
            valid_mask=inner_valid,
        ))
    if filter_id == "dark_structure":
        prom_m = None
        if params.get("dark_protect_prominences", True) and img.ndim == 3:
            prom_m = compute_red_excess_mask(img, cx, cy, radius_min=mask_r)
        return apply_dark_structure_enhancement(
            img,
            amount=params.get("dark_amount", 0.40),
            center_x=cx,
            center_y=cy,
            radius_mask=mask_r,
            radius_max_factor=reach,
            layers=params.get("dark_layers", 5),
            prominence_mask=prom_m,
        )
    if filter_id == "nrgf":
        return _finish_inner(apply_nrgf(
            eval_img,
            center_x=cx,
            center_y=cy,
            bin_px=max(0.5, params.get("bin_px", 2.0) * scale),
            robust=params.get("robust", True),
            blend_ratio=params.get(blend_key, 0.55),
            radius_min=mask_r,
            radius_max_factor=reach,
            use_detail_rings=use_detail_rings,
            partial_annuli=params.get("nrgf_partial_annuli", "observed"),
            valid_mask=inner_valid,
        ))
    return None


class EclipseWorker(QThread):
    """Worker en segundo plano para detección de limbo, alineación y cálculo intensivo."""
    progress = Signal(int, str)
    finished = Signal(object, str)
    error = Signal(str)

    def __init__(self, task_type: str, params: dict):
        super().__init__()
        self.task_type = task_type
        self.params = params

    def run(self):
        try:
            if self.task_type == "batch_detect":
                files = self.params["files"]
                exposures = self.params.get("exposures") or [1.0] * len(files)
                mode = self.params.get("mode", "solar")
                ref_idx = self.params.get("ref_idx", 0)
                total = len(files)
                detections = [None] * total

                self.progress.emit(5, "Iniciando detección subpíxel de limbo (ancla de referencia + radio corto)...")

                # 1. Detectar ancla física segura (usando ref_idx salvo que esté subexpuesta sin corona cerrada)
                order_by_exp = sorted(range(total), key=lambda i: exposures[i] if i < len(exposures) else 1.0)
                ref_img = load_image_as_float32(files[ref_idx])
                ref_too_dark, _ = limb_signal_status(ref_img) if mode == "solar" else (False, False)
                if ref_too_dark and total > 1:
                    anchor_idx = order_by_exp[len(order_by_exp) // 2]
                    anchor_img = load_image_as_float32(files[anchor_idx])
                    acx, acy, anchor_r = detect_eclipse_disk(anchor_img, mode=mode, expected_radius=None)
                    detections[anchor_idx] = (acx, acy, anchor_r)
                    shared_r = anchor_r if anchor_r > 10.0 else None
                    ref_cx, ref_cy, ref_r = detect_eclipse_disk(
                        ref_img, mode=mode, expected_radius=shared_r, expected_center=(acx, acy) if shared_r else None
                    )
                    detections[ref_idx] = (ref_cx, ref_cy, ref_r)
                else:
                    ref_cx, ref_cy, ref_r = detect_eclipse_disk(ref_img, mode=mode, expected_radius=None)
                    detections[ref_idx] = (ref_cx, ref_cy, ref_r)
                    shared_r = ref_r if ref_r > 10.0 else None

                # Refinar el radio compartido con la exposición más corta que tenga limbo completo y no saturado
                if mode == "solar" and total > 1 and shared_r is not None:
                    for cand_idx in order_by_exp:
                        if cand_idx == ref_idx and not ref_too_dark:
                            break
                        cand_img = load_image_as_float32(files[cand_idx])
                        too_dark, is_sat = limb_signal_status(cand_img)
                        if too_dark or is_sat:
                            continue
                        cx_c, cy_c, r_c = detect_eclipse_disk(cand_img, mode=mode, expected_radius=None)
                        if 0.85 * shared_r <= r_c <= 1.15 * shared_r:
                            shared_r = r_c
                            detections[cand_idx] = (cx_c, cy_c, r_c)
                            if abs(shared_r - ref_r) > 0.05:
                                ref_cx, ref_cy, ref_r = detect_eclipse_disk(
                                    ref_img, mode=mode, expected_radius=shared_r, expected_center=(ref_cx, ref_cy)
                                )
                                detections[ref_idx] = (ref_cx, ref_cy, ref_r)
                            break

                expected_r = shared_r
                expected_c = (ref_cx, ref_cy) if expected_r is not None else None

                # 2. Detectar el resto de tomas usando expected_r y expected_c en paralelo a resolución 1:1 nativa
                items_to_detect = [(idx, path) for idx, path in enumerate(files) if detections[idx] is None]

                if items_to_detect:
                    try:
                        cpu_workers = int(get_config_val("cpu_workers", max(2, (os.cpu_count() or 4) - 2)))
                    except Exception:
                        cpu_workers = max(2, (os.cpu_count() or 4) - 2)
                    eff_workers = max(1, min(cpu_workers, 4, len(items_to_detect)))

                    def _detect_task(item):
                        idx, path = item
                        img = load_image_as_float32(path)
                        cx, cy, r = detect_eclipse_disk(
                            img, mode=mode, expected_radius=expected_r, expected_center=expected_c
                        )
                        return idx, (cx, cy, r), os.path.basename(path)

                    completed = sum(1 for d in detections if d is not None)
                    if eff_workers == 1 or len(items_to_detect) == 1:
                        for item in items_to_detect:
                            if self.isInterruptionRequested():
                                break
                            idx, det, bname = _detect_task(item)
                            detections[idx] = det
                            completed += 1
                            pct = int(10 + (completed / total) * 85)
                            self.progress.emit(pct, f"Escaneando limbo ({completed}/{total}): {bname}")
                    else:
                        executor = ThreadPoolExecutor(max_workers=eff_workers)
                        cancelled = False
                        try:
                            future_to_item = {executor.submit(_detect_task, item): item for item in items_to_detect}
                            pending = set(future_to_item.keys())
                            while pending:
                                if self.isInterruptionRequested():
                                    cancelled = True
                                    break
                                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                                if self.isInterruptionRequested():
                                    cancelled = True
                                    break
                                for future in done:
                                    idx, det, bname = future.result()
                                    detections[idx] = det
                                    completed += 1
                                    pct = int(10 + (completed / total) * 85)
                                    self.progress.emit(pct, f"Escaneando limbo ({completed}/{total}): {bname}")
                        finally:
                            if cancelled:
                                try:
                                    executor.shutdown(wait=False, cancel_futures=True)
                                except Exception:
                                    executor.shutdown(wait=False)
                            else:
                                executor.shutdown(wait=True)

                if self.isInterruptionRequested():
                    return

                self.progress.emit(100, "Detección subpíxel completada para todas las tomas.")
                self.finished.emit(detections, "batch_detect")

            elif self.task_type == "hdr_fusion":
                files = self.params["files"]
                exposures = self.params["exposures"]
                centers = self.params.get("centers", None)
                ref_idx = self.params.get("ref_idx", 0)
                auto_align = self.params.get("auto_align", True)
                sat_thresh = self.params.get("sat_thresh", 0.90)
                asinh_factor = self.params.get("asinh_factor", 0.0)
                mode = self.params.get("mode", "solar")

                cached_aligned = self.params.get("cached_aligned_images")
                if cached_aligned is not None:
                    self.progress.emit(20, "Reutilizando tomas alineadas en memoria caché (omitiendo lectura de disco y alineación)...")
                    aligned_images = cached_aligned
                    final_centers = self.params["cached_final_centers"]
                    raw_centers = self.params.get("cached_raw_centers", final_centers)
                    shifts = self.params["cached_shifts"]
                    common_mask = self.params.get("cached_common_mask")
                    was_cached = True
                else:
                    was_cached = False
                    total = len(files)
                    loaded_images = [None] * total
                    final_centers = [None] * total
                    raw_centers = [None] * total
                    self.progress.emit(5, "Iniciando carga paralela de tomas de bracketing (1:1 nativo)...")

                    expected_r = None
                    expected_c = None
                    if centers is not None:
                        det_pairs = [
                            (
                                exposures[i] if i < len(exposures) else 1.0,
                                c[2] if (c is not None and len(c) > 2) else None,
                                False,
                            )
                            for i, c in enumerate(centers)
                        ]
                        shared_r, disagree = select_shared_lunar_radius(det_pairs)
                        if shared_r is not None:
                            expected_r = shared_r
                            if disagree:
                                self.progress.emit(10, f"Aviso: radios lunares previos difieren >1 px; fijando radio de toma corta R={shared_r:.1f} px.")
                        if ref_idx < len(centers) and centers[ref_idx] is not None and len(centers[ref_idx]) > 2:
                            expected_c = (float(centers[ref_idx][0]), float(centers[ref_idx][1]))

                    try:
                        cpu_workers = int(get_config_val("cpu_workers", max(2, (os.cpu_count() or 4) - 2)))
                    except Exception:
                        cpu_workers = max(2, (os.cpu_count() or 4) - 2)
                    eff_workers = max(1, min(cpu_workers, 4, total))

                    crop_roi = self.params.get("crop_roi", False)
                    crop_size = int(self.params.get("crop_size", 3000))

                    def _load_and_detect_one(idx_path):
                        idx, path = idx_path
                        img = load_image_as_float32(path)
                        if centers is not None and idx < len(centers) and centers[idx] is not None and centers[idx][2] > 5:
                            raw_c = centers[idx]
                        else:
                            cx, cy, r = detect_eclipse_disk(
                                img, mode=mode, expected_radius=expected_r, expected_center=expected_c
                            )
                            raw_c = (cx, cy, r)

                        if crop_roi and raw_c is not None and len(raw_c) > 2 and raw_c[2] > 5:
                            cropped_img, cropped_c = crop_frame_roi(img, raw_c[0], raw_c[1], raw_c[2], crop_size=crop_size)
                        else:
                            cropped_img, cropped_c = img, raw_c

                        return idx, cropped_img, raw_c, cropped_c, os.path.basename(path)

                    completed = 0
                    items = list(enumerate(files))
                    if eff_workers == 1 or total == 1:
                        for item in items:
                            if self.isInterruptionRequested():
                                break
                            idx, img, raw_c, cropped_c, bname = _load_and_detect_one(item)
                            loaded_images[idx] = img
                            raw_centers[idx] = raw_c
                            final_centers[idx] = cropped_c
                            completed += 1
                            self.progress.emit(
                                int(5 + (completed / total) * 40),
                                f"Cargando ({completed}/{total}): {bname}"
                            )
                    else:
                        executor = ThreadPoolExecutor(max_workers=eff_workers)
                        cancelled = False
                        try:
                            future_to_item = {executor.submit(_load_and_detect_one, item): item for item in items}
                            pending = set(future_to_item.keys())
                            while pending:
                                if self.isInterruptionRequested():
                                    cancelled = True
                                    break
                                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                                if self.isInterruptionRequested():
                                    cancelled = True
                                    break
                                for future in done:
                                    idx, img, raw_c, cropped_c, bname = future.result()
                                    loaded_images[idx] = img
                                    raw_centers[idx] = raw_c
                                    final_centers[idx] = cropped_c
                                    completed += 1
                                    self.progress.emit(
                                        int(5 + (completed / total) * 40),
                                        f"Cargando ({completed}/{total}): {bname}"
                                    )
                        finally:
                            if cancelled:
                                try:
                                    executor.shutdown(wait=False, cancel_futures=True)
                                except Exception:
                                    executor.shutdown(wait=False)
                            else:
                                executor.shutdown(wait=True)

                    if self.isInterruptionRequested():
                        return

                    if auto_align and len(final_centers) == len(loaded_images) and all(img is not None for img in loaded_images):
                        self.progress.emit(50, "Alineando tomas por centro de limbo (Lanczos4, campo común sin replicar bordes)...")
                        center_pts = [(c[0], c[1]) for c in final_centers]
                        aligned_images, shifts, common_mask = align_eclipse_bracketing(
                            loaded_images,
                            center_pts,
                            ref_idx=ref_idx,
                            consume_input=True,
                            border_mode=cv2.BORDER_CONSTANT,
                            return_common_mask=True,
                            interp_margin=4,
                        )
                    else:
                        aligned_images = [img for img in loaded_images if img is not None]
                        shifts = [(0.0, 0.0)] * len(aligned_images)
                        common_mask = None

                    # shortcut: liberamos tomas originales antes de fusionar para reducir el pico de memoria a la mitad
                    del loaded_images

                ref_center_info = final_centers[ref_idx] if (ref_idx < len(final_centers) and final_centers[ref_idx] is not None) else None
                det_final_pairs = [
                    (
                        exposures[i] if i < len(exposures) else 1.0,
                        c[2] if (c is not None and len(c) > 2) else None,
                        False,
                    )
                    for i, c in enumerate(final_centers)
                ]
                shared_r_final, _ = select_shared_lunar_radius(det_final_pairs)
                if ref_center_info is not None and len(ref_center_info) > 2:
                    r_use = shared_r_final if (shared_r_final is not None and shared_r_final > 5.0) else ref_center_info[2]
                    lunar_mask = (ref_center_info[0], ref_center_info[1], r_use)
                    ref_center_info = (ref_center_info[0], ref_center_info[1], r_use)
                else:
                    lunar_mask = None
                subtract_sky = self.params.get("subtract_sky", True)

                progress_msg = "Calculando ponderaciones y fusionando flujo fotométrico HDR..." if mode == "solar" else "Fusionando tomas con exposición multiescala (Mertens HDR)..."
                self.progress.emit(75, progress_msg)
                auto_wb = self.params.get("auto_wb_corona", True)
                gradual_handover = self.params.get("gradual_handover", True)
                match_frames = self.params.get("match_frames", True)
                corona_warmth = self.params.get("corona_warmth", 0.0)
                sky_temp = self.params.get("sky_temp", 0.0)
                equalize_sky = self.params.get("equalize_sky_gradient", False)
                hdr_raw = fuse_hdr_bracketing(
                    aligned_images,
                    exposures,
                    saturation_threshold=sat_thresh,
                    asinh_stretch=0.0,
                    mode=mode,
                    lunar_mask_params=lunar_mask,
                    subtract_sky=subtract_sky,
                    auto_wb_corona=auto_wb,
                    gradual_handover=gradual_handover,
                    corona_warmth=corona_warmth,
                    sky_temp=sky_temp,
                    equalize_sky_gradient=equalize_sky,
                    clip_highlights=False,
                    valid_mask=common_mask,
                    match_frames=match_frames,
                )

                prom_protect = float(self.params.get("prom_protect", 0.45))
                white_pt = 1.0 + prom_protect * 5.0
                color_pres = 0.90 if prom_protect > 0.001 else 0.0
                hdr_stretched = apply_asinh_stretch(
                    hdr_raw,
                    stretch_factor=asinh_factor,
                    shoulder_threshold=0.78,
                    white_point=white_pt,
                    color_preserve=color_pres
                )

                self.progress.emit(100, "Fusión HDR de 32 bits completada.")
                self.finished.emit({
                    "hdr_raw": hdr_raw,
                    "hdr_image": hdr_stretched,
                    "centers": final_centers,
                    "raw_centers": raw_centers,
                    "shifts": shifts,
                    "ref_idx": ref_idx,
                    "aligned_images": aligned_images,
                    "fused_geom": ref_center_info,
                    "common_mask": common_mask,
                    "was_cached": was_cached
                }, "hdr_fusion")

            elif self.task_type == "apply_filters":
                base_img = self.params["image"]
                cx = self.params["cx"]
                cy = self.params["cy"]
                r = self.params["radius"]
                mask_r = self.params.get("mask_radius", r)
                filter_type = self.params.get("filter_type", "mgn")
                use_highpass = self.params.get("use_highpass", False)
                hp_strength = self.params.get("hp_strength", 0.5)
                reach = self.params.get("reach", 3.5)

                scale = float(self.params.get("scale", 1.0))
                use_detail_rings = self.params.get("use_detail_rings", True)
                use_inner_limit = self.params.get("use_inner_limit", True) and mask_r > 5.0
                inner_info = compute_inner_limit_map(base_img, cx, cy, mask_r) if use_inner_limit else None
                dispatch_params = dict(self.params)
                if inner_info is not None:
                    dispatch_params["_inner_info"] = inner_info

                dispatch_id = filter_type if filter_type in _CORONAL_FILTER_PROGRESS else "nrgf"
                filtered = _dispatch_coronal_filter(
                    dispatch_id,
                    base_img,
                    cx,
                    cy,
                    mask_r,
                    dispatch_params,
                    per_filter_keys=False,
                    scale=scale,
                    progress_cb=self.progress.emit,
                )

                if use_highpass and hp_strength > 0.01:
                    self.progress.emit(75, "Realzando filamentos finos mediante filtro tangencial...")
                    filtered = apply_coronal_highpass(
                        filtered,
                        strength=hp_strength,
                        radius_min=mask_r,
                        center_x=cx,
                        center_y=cy,
                        radius_max_factor=reach,
                        use_detail_rings=use_detail_rings,
                        valid_mask=inner_info["corona_support"] if inner_info is not None else None,
                    )

                use_dark = self.params.get("use_dark_structure", False)
                dark_amount = self.params.get("dark_amount", 0.0)
                dark_layers = self.params.get("dark_layers", 5)
                dark_protect_prom = self.params.get("dark_protect_prominences", True)

                if use_dark and dark_amount > 0.001:
                    self.progress.emit(85, "Realzando estructuras oscuras y cavidades coronales...")
                    prom_m = None
                    if dark_protect_prom and filtered.ndim == 3:
                        prom_m = compute_red_excess_mask(filtered, cx, cy, radius_min=mask_r)
                    filtered = apply_dark_structure_enhancement(
                        filtered,
                        amount=dark_amount,
                        center_x=cx,
                        center_y=cy,
                        radius_mask=mask_r,
                        radius_max_factor=reach,
                        layers=dark_layers,
                        prominence_mask=prom_m
                    )

                self.progress.emit(100, "Filtros de corona aplicados con éxito.")
                self.finished.emit(filtered, "apply_filters")

            elif self.task_type == "export_coronal_psd":
                filepath = self.params["filepath"]
                base_img = self.params["base_image"]
                cx = self.params["cx"]
                cy = self.params["cy"]
                r = self.params["radius"]
                depth = self.params.get("depth", 16)

                self.progress.emit(20, "Generando capas de filtros coronales (NRGF, WOW, MGN, NAFE, Steerable G2, Larson-Sekanina, SWAP)...")
                ok, desc, num_layers = export_coronal_layers_psd(
                    filepath,
                    base_img,
                    cx,
                    cy,
                    r,
                    depth=depth,
                    log_fn=lambda m: self.progress.emit(50, m)
                )
                if not ok:
                    raise RuntimeError(desc)
                self.progress.emit(100, f"PSD exportado: {desc}")
                self.finished.emit((filepath, desc), "export_coronal_psd")

            elif self.task_type == "compute_coronal_stack":
                base_img = self.params["base_image"]
                cx = self.params["cx"]
                cy = self.params["cy"]
                r = self.params["radius"]
                selected_configs = self.params["selected_configs"]
                out_base_path = self.params["out_base_path"]

                # 1. Guardar la imagen base como TIFF 32-bit float con ICC
                self.progress.emit(10, "Guardando imagen base HDR en 32-bit...")
                photometric = 'minisblack' if base_img.ndim == 2 else 'rgb'
                out_img = np.ascontiguousarray(np.clip(base_img, 0.0, 1.0), dtype=np.float32)
                save_tiff_with_icc(out_base_path, out_img, compression='zlib', photometric=photometric)

                base_rgb = out_img
                if base_rgb.ndim == 2:
                    base_rgb = np.repeat(base_rgb[..., None], 3, axis=2)

                mask_r = self.params.get("mask_radius", r)
                fp = dict(self.params.get("filter_params", {}))
                if fp.get("use_inner_limit", True) and mask_r > 5.0:
                    fp["_inner_info"] = compute_inner_limit_map(base_rgb, cx, cy, mask_r)

                computed_layers = []
                total = len(selected_configs)
                for i, cfg in enumerate(selected_configs):
                    flt_id = cfg["id"]
                    name = cfg["name"]
                    pct = 15 + int(((i + 1) / max(1, total)) * 80)
                    self.progress.emit(pct, f"Calculando {name}...")

                    filtered = _dispatch_coronal_filter(
                        flt_id,
                        base_rgb,
                        cx,
                        cy,
                        mask_r,
                        fp,
                        per_filter_keys=True,
                    )

                    if filtered is not None:
                        computed_layers.append({
                            "name": name,
                            "image_data": filtered,
                            "blend_mode": cfg["blend_mode"],
                            "opacity": cfg["opacity"]
                        })

                h_b, w_b = base_rgb.shape[:2]
                if w_b > 0 and h_b > 0 and r > 5:
                    computed_layers.append({
                        "layer_type": "gradient_radial",
                        "name": "Fondo Exterior (2R)",
                        "radial_center": (float(cx / w_b), float(cy / h_b)),
                        "radial_radius_x": float((2.0 * r) / w_b),
                        "radial_radius_y": float((2.0 * r) / h_b),
                        "radial_feather": 0.50,
                        "inverted": True,
                    })

                self.progress.emit(100, f"Multicapa coronal calculada ({len(computed_layers)} capas).")
                self.finished.emit((out_base_path, computed_layers), "compute_coronal_stack")

        except Exception as e:
            self.error.emit(f"Error durante el procesado: {str(e)}")

