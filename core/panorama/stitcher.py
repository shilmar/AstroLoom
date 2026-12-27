# core/panorama/stitcher.py
"""
Orquestador de composición panorámica y mosaicos nocturnos (Nightscape Stitcher).

Divide el pipeline en fases explícitas:
1. Carga de vistas previas ligeras para calibración de cámara y máscara de horizonte IA.
2. Calibración global de poses 3D (Plate Solving / Asterismos Estelares / SIFT BA) o fallback 2D.
3. Configuración del lienzo y proyección cartográfica con límites de resolución.
4. Ajuste fotométrico conjunto (viñeteo radial + ganancias RGB).
5. Partición Voronoi, fusión multibanda/homografía y auto-recorte (delegados a `blending.py`).
"""

import gc
import logging
import os
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np
import tifffile

logger = logging.getLogger("AstroLoom.Panorámicas")

HAS_RUST = True

from core.stacking import load_image_as_float32
from core.panorama.blending import (
    _spill_panel_layer,
    apply_auto_crop_inscribed,
    blend_3d_warped_panels,
    blend_homography_fallback,
    compute_voronoi_partition,
)
from core.panorama.geometry import (
    _apply_view_orientation,
    _build_overlap_graph,
    _compute_global_homographies,
    _find_reachable_nodes,
    _level_and_center_rotations,
    _refine_astro_camera_rig,
    _warp_panel_with_distortion,
    apply_arch_curvature_deformation,
    build_star_asterisms,
    estimate_camera_rotation_from_stars,
    extract_bright_stars,
    match_star_asterisms,
)
from core.panorama.models import (
    PanoramaPanelMetadata,
    PanoramaResult,
    PanoramaSettings,
    extract_panel_metadata,
    resolve_max_canvas_limits,
)
from core.panorama.photometry import (
    build_normalized_r2_map,
    solve_joint_photometry,
)
from core.panorama.session import stack_panel_group


def _load_calibration_previews(
    panels_paths: List[str],
    settings: PanoramaSettings,
    abort_flag: Optional[Callable[[], bool]] = None,
) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    """Carga vistas previas reducidas (y copia limpia sin CLAHE cuando se requiere)."""
    imgs_small: List[np.ndarray] = []
    need_clean_small = (
        (getattr(settings, "preview_scale", 1.0) < 1.0)
        or getattr(settings, "use_plate_solving", False)
        or getattr(settings, "exposure_comp", False)
    )
    clean_imgs_small: Optional[List[np.ndarray]] = [] if need_clean_small else None

    for path in panels_paths:
        if abort_flag and abort_flag():
            raise InterruptedError("Operación cancelada por el usuario.")

        from core.io_utils import RAW_EXTENSIONS, load_raw_half_size
        ext = os.path.splitext(path)[1].lower()
        if ext in RAW_EXTENSIONS:
            try:
                from core.config_manager import get_config_val
                from core.icc_manager import get_rawpy_colorspace
                raw_cs = get_rawpy_colorspace(get_config_val("icc_profile", "srgb"))
                rgb_half = load_raw_half_size(
                    path,
                    output_bps=8,
                    gamma=(2.222, 4.5),
                    output_color=raw_cs,
                    adjust_maximum_thr=0.0,
                )
                small = cv2.resize(
                    rgb_half,
                    (rgb_half.shape[1] // 2, rgb_half.shape[0] // 2),
                    interpolation=cv2.INTER_AREA,
                )
                del rgb_half
            except Exception:
                img_f = load_image_as_float32(path)
                u8 = (np.clip(img_f, 0.0, 1.0) * 255.0).astype(np.uint8)
                small = cv2.resize(u8, (u8.shape[1] // 4, u8.shape[0] // 4), interpolation=cv2.INTER_AREA)
                del img_f, u8
        else:
            img_f = load_image_as_float32(path)
            u8 = (np.clip(img_f, 0.0, 1.0) * 255.0).astype(np.uint8)
            small = cv2.resize(u8, (u8.shape[1] // 4, u8.shape[0] // 4), interpolation=cv2.INTER_AREA)
            del img_f, u8

        if getattr(settings, "lens_config", None):
            from core.lens_profiles import apply_lens_correction_to_frame
            sm_f = small.astype(np.float32) * (1.0 / 255.0)
            sm_f = apply_lens_correction_to_frame(sm_f, settings.lens_config)
            if (sm_f < 0.0).any():
                sm_f = np.where(sm_f < 0.0, 0.0, sm_f)
            small = (np.clip(sm_f, 0.0, 1.0) * 255.0).astype(np.uint8)
            del sm_f

        if clean_imgs_small is not None:
            clean_imgs_small.append(small.copy())

        if settings.astro_mode:
            lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            small = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

        imgs_small.append(small)
        gc.collect()

    return imgs_small, clean_imgs_small


def _detect_sky_masks_small(
    imgs_small: List[np.ndarray],
    settings: PanoramaSettings,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Optional[List[np.ndarray]]:
    """Segmenta máscaras de cielo sobre las miniaturas cuando está habilitado."""
    use_mask_opt = getattr(settings, "use_auto_mask", True)
    if not (settings.astro_mode or use_mask_opt):
        return None
    try:
        if progress_callback:
            progress_callback(18, "Segmentando horizonte y bóveda celeste con IA...")
        from core.ai_horizon import auto_detect_sky_mask
        return [auto_detect_sky_mask(sm)[0] for sm in imgs_small]
    except Exception:
        return None


def _estimate_camera_rig(
    panels_paths: List[str],
    metas: List[PanoramaPanelMetadata],
    imgs_small: List[np.ndarray],
    clean_imgs_small: Optional[List[np.ndarray]],
    sky_masks_sm: Optional[List[np.ndarray]],
    full_w: int,
    full_h: int,
    scale_to_full: float,
    settings: PanoramaSettings,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Estima rotaciones 3D globales (Plate Solving -> Asterismos -> SIFT BA) o fallback homográfico 2D."""
    n = len(panels_paths)
    small_h, small_w = imgs_small[0].shape[:2]
    cameras = None
    rmats_corr = None
    global_H: Dict[int, np.ndarray] = {}
    connected_indices = list(range(n))

    sensor_max_px = float(max(full_w, full_h))
    if settings.focal_length_override is not None and settings.focal_length_override > 1.0:
        focal_full = float(settings.focal_length_override) * (sensor_max_px / 36.0)
    elif metas[0].focal_length_mm is not None and metas[0].focal_length_mm > 1.0:
        focal_full = float(metas[0].focal_length_mm) * (sensor_max_px / 36.0)
    else:
        focal_full = float(sensor_max_px * 1.0)
    focal_work = focal_full / scale_to_full

    star_edges_affine: Dict[Tuple[int, int], Tuple[np.ndarray, int]] = {}
    star_edges_rot: Dict[Tuple[int, int], Tuple[np.ndarray, int]] = {}
    astro_pair_matches: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    lens_k1, lens_k2, lens_dcx_full, lens_dcy_full = 0.0, 0.0, 0.0, 0.0
    plate_sols: List[Optional[Dict[str, Any]]] = []
    pano_anchor_idx: int = n // 2

    # 3.0 Plate Solving Local Offline + Ajuste Conjunto de Lente y Poses SO(3)
    if getattr(settings, "use_plate_solving", False) and clean_imgs_small is not None:
        try:
            from core.plate_solver import (
                HAS_RUST_PLATE_SOLVER,
                build_star_anchors_between_frames,
                get_best_available_catalog,
                solve_frame,
            )
            req_profile = getattr(settings, "plate_catalog_profile", "auto")
            if req_profile == "auto":
                f_mm = settings.focal_length_override or metas[0].focal_length_mm or 24.0
                if f_mm <= 26.0:
                    req_profile = "lite"
                elif f_mm <= 55.0:
                    req_profile = "standard"
                else:
                    req_profile = "deep"
            cat_path = get_best_available_catalog(req_profile)
            if HAS_RUST_PLATE_SOLVER and cat_path:
                if progress_callback:
                    progress_callback(21, "Ejecutando plate solving astrométrico sobre el cielo...")
                plate_sols = []
                for i in range(n):
                    if abort_flag and abort_flag():
                        raise InterruptedError("Operación cancelada por el usuario.")
                    sm_mask = sky_masks_sm[i] if (sky_masks_sm is not None and i < len(sky_masks_sm)) else None
                    sol = solve_frame(
                        clean_imgs_small[i],
                        sky_mask=sm_mask,
                        focal_px_hint=focal_work,
                        catalog_path=cat_path,
                        scale_to_full=scale_to_full,
                        filepath=panels_paths[i],
                    )
                    plate_sols.append(sol)

                solved_valid = [s for s in plate_sols if s is not None]
                if len(solved_valid) >= 2:
                    focal_full = float(np.median([s["focal_px"] for s in solved_valid]))
                    k1_med = float(np.median([s.get("k1", 0.0) for s in solved_valid]))
                    focal_work = focal_full / scale_to_full
                    logger.info(
                        f"Plate solving: {len(solved_valid)}/{n} paneles resueltos "
                        f"(focal calibrada={focal_full:.1f} px, k1={k1_med:.4f})."
                    )

                    min_ps_anchors = max(4, min(settings.min_inliers, 6))
                    for i in range(n):
                        if plate_sols[i] is None:
                            continue
                        for j in range(i + 1, n):
                            if plate_sols[j] is None:
                                continue
                            pair = build_star_anchors_between_frames(
                                plate_sols[i],
                                plate_sols[j],
                                os.path.basename(panels_paths[i]),
                                os.path.basename(panels_paths[j]),
                            )
                            anchors = pair["anchors"]
                            if len(anchors) >= min_ps_anchors:
                                R_j_to_i = pair["rotation_b_to_a"]
                                star_edges_rot[(j, i)] = (R_j_to_i, len(anchors))
                                star_edges_rot[(i, j)] = (R_j_to_i.T, len(anchors))

                                pts_a = np.array([[a["x_a"], a["y_a"]] for a in anchors], dtype=np.float32)
                                pts_b = np.array([[a["x_b"], a["y_b"]] for a in anchors], dtype=np.float32)
                                w_anc = np.array([a["weight"] for a in anchors], dtype=np.float32)
                                astro_pair_matches.append((i, j, pts_a, pts_b, w_anc))

                                M_aff, _ = cv2.estimateAffinePartial2D(
                                    pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=8.0
                                )
                                if M_aff is not None:
                                    H_j_to_i = np.vstack([M_aff, [0, 0, 1]])
                                    try:
                                        H_i_to_j = np.linalg.inv(H_j_to_i)
                                        star_edges_affine[(j, i)] = (H_j_to_i, len(anchors))
                                        star_edges_affine[(i, j)] = (H_i_to_j, len(anchors))
                                    except np.linalg.LinAlgError:
                                        pass

                    if len(solved_valid) == n and settings.projection != "plane":
                        anchor_idx = n // 2
                        pano_anchor_idx = anchor_idx
                        r_anchor = np.asarray(plate_sols[anchor_idx]["rotation_icrf"], dtype=np.float64)
                        r_init = [
                            r_anchor.T @ np.asarray(plate_sols[i]["rotation_icrf"], dtype=np.float64)
                            for i in range(n)
                        ]
                        r_ref, focal_full, lens_k1, lens_k2, lens_dcx_full, lens_dcy_full = _refine_astro_camera_rig(
                            r_init,
                            astro_pair_matches,
                            full_w,
                            full_h,
                            focal_full,
                            0.0 if getattr(settings, "lens_config", None) else k1_med,
                            anchor_idx=anchor_idx,
                            lock_radial_distortion=bool(getattr(settings, "lens_config", None)),
                        )
                        focal_work = focal_full / scale_to_full
                        half_fov_v = float(np.arctan(0.5 * full_h / max(100.0, focal_full)))
                        rmats_corr = _level_and_center_rotations(
                            r_ref,
                            level_horizon=settings.wave_correction,
                            half_fov_v_rad=half_fov_v,
                        )
                        cameras = [True] * n
                        if getattr(settings, "lens_config", None):
                            lens_k1, lens_k2 = 0.0, 0.0
                        logger.info(
                            f"Ajuste astrométrico conjunto: f={focal_full:.1f} px, "
                            f"k1={lens_k1:.4f}, k2={lens_k2:.4f}, dcx={lens_dcx_full:.1f}, dcy={lens_dcy_full:.1f}."
                        )
                        if progress_callback:
                            progress_callback(35, f"Alineación astrométrica 3D completada ({n}/{n} paneles resueltos).")
        except InterruptedError:
            raise
        except Exception as e_ps:
            logger.warning(f"Plate solving omitido por error, usando fallback clásico: {e_ps}")

    # 3.1 Identificación Estelar por Asterismos
    if (cameras is None or rmats_corr is None) and settings.star_matching and settings.projection != "plane":
        if progress_callback:
            progress_callback(25, "Identificando estrellas brillantes y asterismos estelares...")

        stars_per_panel = [extract_bright_stars(sm, max_stars=120) for sm in imgs_small]
        quads_per_panel = [build_star_asterisms(pts, k_neighbors=7) for pts in stars_per_panel]
        min_star_inliers = max(4, min(settings.min_inliers, 5))

        for i in range(n):
            for j in range(i + 1, n):
                if abort_flag and abort_flag():
                    raise InterruptedError("Operación cancelada por el usuario.")
                if (j, i) in star_edges_rot and (i, j) in star_edges_rot:
                    continue
                if len(stars_per_panel[i]) < 4 or len(stars_per_panel[j]) < 4:
                    continue

                pts_i_m, pts_j_m, n_inl = match_star_asterisms(
                    quads_per_panel[i][0], quads_per_panel[i][1], stars_per_panel[i],
                    quads_per_panel[j][0], quads_per_panel[j][1], stars_per_panel[j],
                    tolerance=0.038, min_votes=2,
                )

                if n_inl >= min_star_inliers:
                    pts_i_full = pts_i_m * scale_to_full
                    pts_j_full = pts_j_m * scale_to_full
                    astro_pair_matches.append((i, j, pts_i_full, pts_j_full, np.ones(len(pts_i_full), dtype=np.float32)))
                    M_aff, _ = cv2.estimateAffinePartial2D(pts_j_full, pts_i_full, method=cv2.RANSAC, ransacReprojThreshold=8.0)
                    if M_aff is not None:
                        H_j_to_i = np.vstack([M_aff, [0, 0, 1]])
                        try:
                            H_i_to_j = np.linalg.inv(H_j_to_i)
                            star_edges_affine[(j, i)] = (H_j_to_i, n_inl)
                            star_edges_affine[(i, j)] = (H_i_to_j, n_inl)
                        except np.linalg.LinAlgError:
                            pass

                    R_j_to_i, n_rot_inl = estimate_camera_rotation_from_stars(
                        pts_i_m, pts_j_m, small_w, small_h, focal_work
                    )
                    if R_j_to_i is not None and n_rot_inl >= min_star_inliers:
                        star_edges_rot[(j, i)] = (R_j_to_i, n_rot_inl)
                        star_edges_rot[(i, j)] = (R_j_to_i.T, n_rot_inl)

        if star_edges_rot:
            best_anchor = n // 2
            best_reach = 0
            for cand in range(n):
                reach = len(_find_reachable_nodes(cand, star_edges_rot))
                if reach > best_reach:
                    best_reach = reach
                    best_anchor = cand

            if best_reach == n:
                R_global = {best_anchor: np.eye(3, dtype=np.float64)}
                queue = [best_anchor]
                visited = {best_anchor}
                while queue:
                    curr = queue.pop(0)
                    nbrs = [
                        (j, star_edges_rot[(j, curr)][0], star_edges_rot[(j, curr)][1])
                        for j in range(n)
                        if (j, curr) in star_edges_rot and j not in visited
                    ]
                    nbrs.sort(key=lambda item: item[2], reverse=True)
                    for j, R_j_to_curr, _ in nbrs:
                        visited.add(j)
                        R_global[j] = R_global[curr] @ R_j_to_curr
                        queue.append(j)

                r_ref, focal_full, lens_k1, lens_k2, lens_dcx_full, lens_dcy_full = _refine_astro_camera_rig(
                    [R_global[i] for i in range(n)],
                    astro_pair_matches,
                    full_w,
                    full_h,
                    focal_full,
                    0.0,
                    anchor_idx=best_anchor,
                    lock_radial_distortion=bool(getattr(settings, "lens_config", None)),
                )
                focal_work = focal_full / scale_to_full
                half_fov_v = float(np.arctan(0.5 * full_h / max(100.0, focal_full)))
                rmats_corr = _level_and_center_rotations(
                    r_ref,
                    level_horizon=settings.wave_correction,
                    half_fov_v_rad=half_fov_v,
                )
                cameras = [True] * n
                if progress_callback:
                    progress_callback(35, f"Alineación por asterismos estelares completada ({len(star_edges_rot) // 2} solapamientos).")

    # 3.2 Fallback a calibración SIFT + Ajuste de Haces de Rayos
    if (cameras is None or rmats_corr is None) and settings.projection != "plane":
        if sky_masks_sm is not None:
            try:
                if progress_callback:
                    progress_callback(25, "Calibrando cámaras sobre rasgos del cielo (horizonte protegido)...")
                sift_sky = cv2.SIFT_create(contrastThreshold=0.015, edgeThreshold=15)
                feats_sky = [
                    cv2.detail.computeImageFeatures2(sift_sky, im, (m > 0.5).astype(np.uint8) * 255)
                    for im, m in zip(imgs_small, sky_masks_sm)
                ]
                matcher_sky = cv2.detail_BestOf2NearestMatcher(False, settings.confidence_thresh)
                pairwise_sky = matcher_sky.apply2(feats_sky)
                estimator_sky = cv2.detail_HomographyBasedEstimator()
                cams_init: List[Any] = []
                ok_est, cams_init = estimator_sky.apply(feats_sky, pairwise_sky, cams_init)
                if ok_est and len(cams_init) == n:
                    for c in cams_init:
                        c.R = c.R.astype(np.float32)
                    adjuster_sky = cv2.detail_BundleAdjusterRay()
                    adjuster_sky.setConfThresh(0.35)
                    ok_ba, cams_ba = adjuster_sky.apply(feats_sky, pairwise_sky, cams_init)
                    if ok_ba and len(cams_ba) == n:
                        cameras = list(cams_ba)
                        scale_work_to_full = full_w / (cameras[0].ppx * 2.0)
                        focal_full = float(np.median([c.focal * scale_work_to_full for c in cameras]))
                        half_fov_v = float(np.arctan(0.5 * full_h / max(100.0, focal_full)))
                        rmats_corr = _level_and_center_rotations(
                            [c.R for c in cameras],
                            level_horizon=settings.wave_correction,
                            half_fov_v_rad=half_fov_v,
                        )
                        if progress_callback:
                            progress_callback(35, "Alineación estelar completada con ajuste de haces de rayos.")
            except Exception:
                cameras = None
                rmats_corr = None

        if cameras is None or rmats_corr is None:
            if progress_callback:
                progress_callback(25, "Estimando geometría 3D con ajuste de haces global...")
            stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
            status = stitcher.estimateTransform(imgs_small)

            if status == 0 and len(stitcher.cameras()) == n:
                cameras = list(stitcher.cameras())
                scale_work_to_full = full_w / (cameras[0].ppx * 2.0)
                focal_full = float(np.median([c.focal * scale_work_to_full for c in cameras]))
                half_fov_v = float(np.arctan(0.5 * full_h / max(100.0, focal_full)))
                rmats_corr = _level_and_center_rotations(
                    [c.R for c in cameras],
                    level_horizon=settings.wave_correction,
                    half_fov_v_rad=half_fov_v,
                )
                if progress_callback:
                    progress_callback(35, "Alineación 3D global completada con ajuste de haces óptimo.")

    # Fallback a grafo 2D de homografías
    if cameras is None or rmats_corr is None:
        if progress_callback:
            progress_callback(30, "Alineando paneles mediante grafo 2D de correspondencias...")
        features_list = []
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01)
        for sm in imgs_small:
            gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
            kps, des = sift.detectAndCompute(gray, None)
            kps_full = [
                cv2.KeyPoint(
                    kp.pt[0] * scale_to_full,
                    kp.pt[1] * scale_to_full,
                    kp.size * scale_to_full,
                    kp.angle,
                    kp.response,
                    kp.octave,
                    kp.class_id,
                )
                for kp in kps
            ]
            features_list.append((kps_full, des))

        edges = _build_overlap_graph(
            features_list,
            min_inliers=settings.min_inliers,
            ratio_thresh=0.82,
            star_edges_affine=star_edges_affine,
        )
        if not edges:
            raise ValueError("No se encontraron solapamientos suficientes entre los paneles.")
        global_H, _anchor_idx = _compute_global_homographies(n, edges)
        connected_indices = sorted(list(global_H.keys()))

    return {
        "cameras": cameras,
        "rmats_corr": rmats_corr,
        "focal_full": focal_full,
        "lens_k1": lens_k1,
        "lens_k2": lens_k2,
        "lens_dcx_full": lens_dcx_full,
        "lens_dcy_full": lens_dcy_full,
        "plate_sols": plate_sols,
        "pano_anchor_idx": pano_anchor_idx,
        "global_H": global_H,
        "connected_indices": connected_indices,
    }


def _setup_3d_canvas_projection(
    rmats_corr: List[np.ndarray],
    n: int,
    full_w: int,
    full_h: int,
    focal_full: float,
    settings: PanoramaSettings,
    max_canvas_pixels: int,
    max_canvas_dim: int,
) -> Tuple[str, List[np.ndarray], Any, float, float, int, int, int, int, int, int, str]:
    """Configura orientación virtual, warper 3D y reescalado seguro del lienzo."""
    proj_type = settings.projection
    valid_projs = ("spherical", "cylindrical", "plane", "stereographic", "mercator", "paniniA2B1")
    if proj_type not in valid_projs:
        proj_type = "spherical"

    rmats_oriented = _apply_view_orientation(
        rmats_corr,
        pitch_deg=getattr(settings, "view_pitch_deg", 0.0),
        roll_deg=getattr(settings, "view_roll_deg", 0.0),
        yaw_deg=getattr(settings, "view_yaw_deg", 0.0),
    )

    def _compute_bounds(p_type: str, f_val: float, w_px: int, h_px: int):
        wpr = cv2.PyRotationWarper(p_type, f_val)
        c_list, s_list = [], []
        K_loc = np.array([[f_val, 0, w_px / 2.0], [0, f_val, h_px / 2.0], [0, 0, 1]], dtype=np.float32)
        for i in range(n):
            roi = wpr.warpRoi((w_px, h_px), K_loc, rmats_oriented[i].astype(np.float32))
            c_list.append((roi[0], roi[1]))
            s_list.append((roi[2], roi[3]))
        mn_x = min(c[0] for c in c_list)
        mn_y = min(c[1] for c in c_list)
        mx_x = max(c[0] + s[0] for c, s in zip(c_list, s_list))
        mx_y = max(c[1] + s[1] for c, s in zip(c_list, s_list))
        return wpr, s_list, int(mn_x), int(mn_y), int(mx_x - mn_x), int(mx_y - mn_y)

    warper, sizes, min_x, min_y, canvas_w, canvas_h = _compute_bounds(proj_type, focal_full, full_w, full_h)

    max_panel_dim = max((max(s[0], s[1]) for s in sizes), default=0)
    if (
        canvas_w <= 0
        or canvas_h <= 0
        or max(canvas_w, canvas_h) > max(full_w, full_h) * 18
        or max_panel_dim > max(full_w, full_h) * 8
    ) and proj_type != "spherical":
        logger.warning(f"Proyección '{proj_type}' excedió límites de lienzo ({canvas_w}x{canvas_h}); usando 'spherical'.")
        proj_type = "spherical"
        warper, sizes, min_x, min_y, canvas_w, canvas_h = _compute_bounds(proj_type, focal_full, full_w, full_h)

    base_scale = float(settings.preview_scale) if getattr(settings, "preview_scale", 1.0) < 1.0 else 1.0
    max_dim = max(canvas_w, canvas_h)
    need_rescale = (base_scale < 1.0) or (canvas_w * canvas_h > max_canvas_pixels) or (max_dim > max_canvas_dim)
    rescaled_note = ""

    if need_rescale:
        if base_scale < 1.0:
            scale_canvas = base_scale
        else:
            orig_mp = (canvas_w * canvas_h) / 1e6
            scale_mp = np.sqrt(max_canvas_pixels / (canvas_w * canvas_h)) if canvas_w * canvas_h > max_canvas_pixels else 1.0
            scale_dim = float(max_canvas_dim) / max_dim if max_dim > max_canvas_dim else 1.0
            scale_canvas = min(scale_mp, scale_dim)
            rescaled_note = f" (reescalada desde {orig_mp:.1f} MP por límite de {max_canvas_pixels // 1_000_000} MP)"
            logger.info(
                f"Lienzo nativo ({canvas_w}x{canvas_h}, {orig_mp:.1f} MP) excede límite "
                f"({max_canvas_pixels // 1_000_000} MP / {max_canvas_dim} px); escala={scale_canvas:.3f}."
            )

        focal_full *= scale_canvas
        cur_w = int(full_w * scale_canvas)
        cur_h = int(full_h * scale_canvas)
        warper, _sizes, min_x, min_y, canvas_w, canvas_h = _compute_bounds(proj_type, focal_full, cur_w, cur_h)
    else:
        scale_canvas = 1.0
        cur_w = int(full_w * scale_canvas)
        cur_h = int(full_h * scale_canvas)

    return proj_type, rmats_oriented, warper, focal_full, scale_canvas, cur_w, cur_h, min_x, min_y, canvas_w, canvas_h, rescaled_note


def _estimate_joint_photometry_for_panels(
    n: int,
    proj_type: str,
    focal_full: float,
    cur_w: int,
    cur_h: int,
    cur_dcx: float,
    cur_dcy: float,
    lens_k1: float,
    lens_k2: float,
    rmats_corr: List[np.ndarray],
    settings: PanoramaSettings,
    src_for_gain: Optional[List[np.ndarray]],
) -> Tuple[np.ndarray, float, float, bool, bool]:
    """Estima ganancias RGB por panel y viñeteado radial compartido sobre miniaturas proyectadas."""
    panel_gains_rgb = np.ones((n, 3), dtype=np.float32)
    joint_vig_a = 0.0
    joint_vig_b = 0.0
    lens_vig_active = bool(
        getattr(settings, "lens_config", None) and settings.lens_config.get("apply_vignette")
    )
    estimate_joint_vig = bool(
        settings.exposure_comp and getattr(settings, "vignette_auto", True) and not lens_vig_active
    )
    use_joint_vig = False

    if settings.exposure_comp and src_for_gain is not None:
        try:
            gc_scale = min(0.25, 320.0 / max(1.0, float(max(cur_w, cur_h))))
            gc_w, gc_h = max(32, int(cur_w * gc_scale)), max(32, int(cur_h * gc_scale))
            gc_focal = focal_full * gc_scale
            gc_dcx = cur_dcx * gc_scale
            gc_dcy = cur_dcy * gc_scale
            gc_warper = cv2.PyRotationWarper(proj_type, gc_focal)
            K_gc = np.array(
                [[gc_focal, 0, gc_w / 2.0], [0, gc_focal, gc_h / 2.0], [0, 0, 1]],
                dtype=np.float32,
            )
            v_amt_manual = 0.0 if (lens_vig_active or estimate_joint_vig) else float(getattr(settings, "vignette_amount", 0.5))
            r2_base = build_normalized_r2_map(gc_h, gc_w)
            solid_mask = np.full((gc_h, gc_w), 255, dtype=np.uint8)
            gc_corners, gc_imgs, gc_masks, gc_r2 = [], [], [], []
            for idx_c in range(n):
                im_sm = cv2.resize(src_for_gain[idx_c], (gc_w, gc_h), interpolation=cv2.INTER_AREA)
                im_f_gc = np.ascontiguousarray(im_sm.astype(np.float32) * (1.0 / 255.0))
                if v_amt_manual > 0.01 and HAS_RUST and hasattr(astroloom_rs, "apply_vignette_and_gain_rs"):
                    astroloom_rs.apply_vignette_and_gain_rs(im_f_gc, v_amt_manual, 1.0)
                c_gc, w_im_gc = _warp_panel_with_distortion(
                    gc_warper, im_f_gc, K_gc, rmats_corr[idx_c].astype(np.float32),
                    lens_k1, lens_k2, gc_dcx, gc_dcy, cv2.INTER_LINEAR,
                )
                _, w_m_gc = _warp_panel_with_distortion(
                    gc_warper, solid_mask, K_gc, rmats_corr[idx_c].astype(np.float32),
                    lens_k1, lens_k2, gc_dcx, gc_dcy, cv2.INTER_NEAREST,
                )
                _, w_r2_gc = _warp_panel_with_distortion(
                    gc_warper, r2_base, K_gc, rmats_corr[idx_c].astype(np.float32),
                    lens_k1, lens_k2, gc_dcx, gc_dcy, cv2.INTER_LINEAR,
                )
                gc_corners.append(c_gc)
                gc_imgs.append(w_im_gc)
                gc_masks.append(w_m_gc)
                gc_r2.append(w_r2_gc)

            panel_gains_rgb, joint_vig_a, joint_vig_b = solve_joint_photometry(
                gc_imgs, gc_masks, gc_r2, gc_corners, estimate_vignette=estimate_joint_vig
            )
            use_joint_vig = estimate_joint_vig
            logger.info(
                "Ajuste fotométrico conjunto: vig=(a=%.3f, b=%.3f, esquina=%.2fx), ganancias RGB=[%.3f..%.3f]",
                joint_vig_a,
                joint_vig_b,
                float(np.exp(joint_vig_a + joint_vig_b)),
                float(np.min(panel_gains_rgb)),
                float(np.max(panel_gains_rgb)),
            )
            del gc_corners, gc_imgs, gc_masks, gc_r2, r2_base, solid_mask
        except Exception as e_gc:
            logger.warning(f"Ajuste fotométrico conjunto omitido: {e_gc}")
            panel_gains_rgb = np.ones((n, 3), dtype=np.float32)
            joint_vig_a, joint_vig_b = 0.0, 0.0
            use_joint_vig = False

    return panel_gains_rgb, joint_vig_a, joint_vig_b, use_joint_vig, lens_vig_active


def _render_constellation_overlay(
    plate_sols: List[Optional[Dict[str, Any]]],
    rmats_corr: List[np.ndarray],
    lens_dcx_full: float,
    lens_dcy_full: float,
    focal_full: float,
    scale_canvas: float,
    warper: Any,
    K: np.ndarray,
    min_x: int,
    min_y: int,
    canvas_w: int,
    canvas_h: int,
    arch_curvature: float,
    sky_mask_final_pano: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Proyecta constelaciones y estrellas nombradas sobre el lienzo panorámico."""
    try:
        from core.sky_annotations import project_sky_annotations, render_sky_annotations_rgba

        pp_vec = np.array(
            [
                lens_dcx_full / max(1.0, focal_full / scale_canvas),
                lens_dcy_full / max(1.0, focal_full / scale_canvas),
                1.0,
            ],
            dtype=np.float64,
        )
        pp_vec /= np.linalg.norm(pp_vec)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v_pp = np.cross(pp_vec, z_axis)
        s_pp = float(np.linalg.norm(v_pp))
        c_pp = float(np.dot(pp_vec, z_axis))
        if s_pp > 1e-7:
            k_pp = v_pp / s_pp
            Km_pp = np.array([[0.0, -k_pp[2], k_pp[1]], [k_pp[2], 0.0, -k_pp[0]], [-k_pp[1], k_pp[0], 0.0]])
            R_pp = np.eye(3) + s_pp * Km_pp + (1.0 - c_pp) * (Km_pp @ Km_pp)
        else:
            R_pp = np.eye(3)

        H_acc = np.zeros((3, 3), dtype=np.float64)
        for i_s, ps_i in enumerate(plate_sols):
            if ps_i is None:
                continue
            R_i_est = rmats_corr[i_s].astype(np.float64) @ R_pp @ np.asarray(ps_i["rotation_icrf"], dtype=np.float64).T
            H_acc += R_i_est
        U_h, _, Vt_h = np.linalg.svd(H_acc)
        R_icrf_to_world = U_h @ Vt_h
        if np.linalg.det(R_icrf_to_world) < 0:
            U_h[:, -1] *= -1
            R_icrf_to_world = U_h @ Vt_h

        half_cw = canvas_w * 0.5
        curv_val = float(arch_curvature)
        cx_k, cy_k = float(K[0, 2]), float(K[1, 2])

        def _pano_proj(u_icrf: np.ndarray) -> Optional[Tuple[float, float]]:
            ray_w = R_icrf_to_world @ u_icrf
            up = np.array([0.0, 1.0, 0.0]) if abs(ray_w[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            ex = np.cross(up, ray_w)
            ex /= np.linalg.norm(ex)
            ey = np.cross(ray_w, ex)
            R_dir = np.column_stack([ex, ey, ray_w]).astype(np.float32)
            wx, wy = warper.warpPoint((cx_k, cy_k), K, R_dir)
            px_c = float(wx) - float(min_x)
            py_c = float(wy) - float(min_y)
            if not np.isfinite(px_c) or not np.isfinite(py_c):
                return None
            if abs(curv_val) > 1e-4 and half_cw > 1.0:
                nx = (px_c - half_cw) / half_cw
                py_c += curv_val * float(canvas_h) * (1.0 - nx * nx)
            if px_c < -canvas_w * 0.15 or px_c > canvas_w * 1.15 or py_c < -canvas_h * 0.15 or py_c > canvas_h * 1.15:
                return None
            return (px_c, py_c)

        polylines, labels = project_sky_annotations(
            _pano_proj, canvas_w, canvas_h, sky_mask=sky_mask_final_pano, subdivide_steps=10
        )
        return render_sky_annotations_rgba(canvas_w, canvas_h, polylines, labels)
    except Exception as e_ann:
        logger.warning(f"No se pudo generar capa de anotaciones en panorámica: {e_ann}")
        return None


def stitch_nightscape_panorama(
    panels_paths: List[str],
    settings: Optional[PanoramaSettings] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    panels_metadata: Optional[List[PanoramaPanelMetadata]] = None,
) -> PanoramaResult:
    """Canalización completa de cosido panorámico nocturno (Nightscape Panorama Stitcher)."""
    t0 = time.time()
    cv2.ocl.setUseOpenCL(False)
    if settings is None:
        settings = PanoramaSettings()

    n = len(panels_paths)
    if n < 2:
        raise ValueError("Se requieren al menos 2 imágenes para componer una panorámica.")

    logger.info(f"Iniciando cosido de {n} paneles (proyección={settings.projection}, astro_mode={settings.astro_mode})...")

    # 1. Metadatos
    if progress_callback:
        progress_callback(5, "Extrayendo metadatos EXIF de los paneles...")
    metas = (
        panels_metadata
        if (panels_metadata is not None and len(panels_metadata) == n)
        else [extract_panel_metadata(p, idx) for idx, p in enumerate(panels_paths)]
    )
    full_w = metas[0].width
    full_h = metas[0].height

    # 2. Vistas previas de calibración y máscaras de horizonte IA
    if progress_callback:
        progress_callback(10, f"Generando vistas previas optimizadas para {n} paneles...")
    imgs_small, clean_imgs_small = _load_calibration_previews(panels_paths, settings, abort_flag=abort_flag)
    small_w = imgs_small[0].shape[1]
    scale_to_full = full_w / float(small_w)
    sky_masks_sm = _detect_sky_masks_small(imgs_small, settings, progress_callback=progress_callback)

    # 3. Calibración de poses 3D o fallback homográfico 2D
    rig = _estimate_camera_rig(
        panels_paths=panels_paths,
        metas=metas,
        imgs_small=imgs_small,
        clean_imgs_small=clean_imgs_small,
        sky_masks_sm=sky_masks_sm,
        full_w=full_w,
        full_h=full_h,
        scale_to_full=scale_to_full,
        settings=settings,
        progress_callback=progress_callback,
        abort_flag=abort_flag,
    )
    cameras = rig["cameras"]
    rmats_corr = rig["rmats_corr"]
    focal_full = rig["focal_full"]
    lens_k1 = rig["lens_k1"]
    lens_k2 = rig["lens_k2"]
    lens_dcx_full = rig["lens_dcx_full"]
    lens_dcy_full = rig["lens_dcy_full"]
    plate_sols = rig["plate_sols"]
    pano_anchor_idx = rig["pano_anchor_idx"]
    global_H = rig["global_H"]
    connected_indices = rig["connected_indices"]

    # 4. Lienzo, fotometría y fusión
    if progress_callback:
        progress_callback(50, "Calculando dimensiones del lienzo panorámico...")
    max_canvas_pixels, max_canvas_dim = resolve_max_canvas_limits(getattr(settings, "max_canvas_mp", 0))
    sky_mask_final_pano: Optional[np.ndarray] = None
    warper = None
    K = None
    min_x, min_y = 0, 0
    scale_canvas = 1.0

    if cameras is not None and rmats_corr is not None:
        (
            proj_type,
            rmats_corr,
            warper,
            focal_full,
            scale_canvas,
            cur_w,
            cur_h,
            min_x,
            min_y,
            canvas_w,
            canvas_h,
            rescaled_note,
        ) = _setup_3d_canvas_projection(
            rmats_corr, n, full_w, full_h, focal_full, settings, max_canvas_pixels, max_canvas_dim
        )
        cur_dcx = lens_dcx_full * scale_canvas
        cur_dcy = lens_dcy_full * scale_canvas
        K = np.array([[focal_full, 0, cur_w / 2.0], [0, focal_full, cur_h / 2.0], [0, 0, 1]], dtype=np.float32)

        src_for_gain = clean_imgs_small if (clean_imgs_small is not None and len(clean_imgs_small) == n) else imgs_small
        panel_gains_rgb, joint_vig_a, joint_vig_b, use_joint_vig, lens_vig_active = (
            _estimate_joint_photometry_for_panels(
                n, proj_type, focal_full, cur_w, cur_h, cur_dcx, cur_dcy,
                lens_k1, lens_k2, rmats_corr, settings, src_for_gain,
            )
        )
        del imgs_small
        gc.collect()

        if progress_callback:
            progress_callback(60, f"Calculando partición óptima de costuras ({canvas_w}x{canvas_h}, {canvas_w * canvas_h / 1e6:.1f} MP)...")
        logger.info(f"Lienzo proyectado: {canvas_w}x{canvas_h} px ({canvas_w * canvas_h / 1e6:.1f} MP, escala={scale_canvas:.3f}).")

        best_idx_sm, v_scale = compute_voronoi_partition(
            n, proj_type, focal_full, warper, rmats_corr,
            cur_w, cur_h, cur_dcx, cur_dcy, lens_k1, lens_k2,
            min_x, min_y, canvas_w, canvas_h, abort_flag=abort_flag,
        )
        blended_img, total_mask, sky_mask_final_pano, panel_layers, panel_spill_dir = blend_3d_warped_panels(
            panels_paths=panels_paths,
            settings=settings,
            warper=warper,
            K=K,
            rmats_corr=rmats_corr,
            best_idx_sm=best_idx_sm,
            v_scale=v_scale,
            scale_canvas=scale_canvas,
            cur_w=cur_w,
            cur_h=cur_h,
            cur_dcx=cur_dcx,
            cur_dcy=cur_dcy,
            lens_k1=lens_k1,
            lens_k2=lens_k2,
            min_x=min_x,
            min_y=min_y,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            panel_gains_rgb=panel_gains_rgb,
            joint_vig_a=joint_vig_a,
            joint_vig_b=joint_vig_b,
            use_joint_vig=use_joint_vig,
            lens_vig_active=lens_vig_active,
            clean_imgs_small=clean_imgs_small,
            sky_masks_sm=sky_masks_sm,
            progress_callback=progress_callback,
            abort_flag=abort_flag,
            load_image_fn=load_image_as_float32,
        )
        del best_idx_sm
    else:
        del imgs_small
        gc.collect()
        (
            blended_img,
            total_mask,
            panel_layers,
            panel_spill_dir,
            canvas_w,
            canvas_h,
            rescaled_note,
        ) = blend_homography_fallback(
            panels_paths=panels_paths,
            connected_indices=connected_indices,
            global_H=global_H,
            full_w=full_w,
            full_h=full_h,
            scale_to_full=scale_to_full,
            settings=settings,
            max_canvas_pixels=max_canvas_pixels,
            max_canvas_dim=max_canvas_dim,
            clean_imgs_small=clean_imgs_small,
            progress_callback=progress_callback,
            abort_flag=abort_flag,
            load_image_fn=load_image_as_float32,
        )

    # 5. Deformación de arco / curvatura de horizonte
    if abs(settings.arch_curvature) > 1e-4:
        if progress_callback:
            progress_callback(94, "Aplicando deformación de arco y curvatura de horizonte...")
        blended_img = apply_arch_curvature_deformation(blended_img, settings.arch_curvature)
        if total_mask is not None:
            total_mask = apply_arch_curvature_deformation(total_mask, settings.arch_curvature)
        if sky_mask_final_pano is not None:
            sky_mask_final_pano = (
                apply_arch_curvature_deformation(
                    (np.clip(sky_mask_final_pano, 0.0, 1.0) * 255.0).astype(np.uint8),
                    settings.arch_curvature,
                ).astype(np.float32)
                / 255.0
            )

    # 6. Anotaciones opcionales de constelaciones
    annotation_rgba = None
    if (
        getattr(settings, "annotate_constellations", False)
        and cameras is not None
        and rmats_corr is not None
        and warper is not None
        and K is not None
        and plate_sols
        and pano_anchor_idx < len(plate_sols)
        and plate_sols[pano_anchor_idx] is not None
    ):
        annotation_rgba = _render_constellation_overlay(
            plate_sols=plate_sols,
            rmats_corr=rmats_corr,
            lens_dcx_full=lens_dcx_full,
            lens_dcy_full=lens_dcy_full,
            focal_full=focal_full,
            scale_canvas=scale_canvas,
            warper=warper,
            K=K,
            min_x=min_x,
            min_y=min_y,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            arch_curvature=float(settings.arch_curvature),
            sky_mask_final_pano=sky_mask_final_pano,
        )

    if sky_mask_final_pano is not None:
        del sky_mask_final_pano

    # 7. Auto-recorte por rectángulo máximo inscrito
    cropped_img = None
    crop_rect = None
    if settings.auto_crop:
        if progress_callback:
            progress_callback(95, "Calculando rectángulo máximo inscrito (auto-recorte)...")
        cropped_img, crop_rect = apply_auto_crop_inscribed(blended_img, total_mask)

    total_time = time.time() - t0
    logger.info(f"Cosido completado: {len(connected_indices)}/{n} paneles integrados en {total_time:.1f}s.")
    if progress_callback:
        progress_callback(100, f"Panorámica completada en {total_time:.1f}s.")

    msg_prefix = "[Borrador Rápido] " if getattr(settings, "preview_scale", 1.0) < 1.0 else ""
    return PanoramaResult(
        image=blended_img,
        cropped_image=cropped_img,
        crop_rect=crop_rect,
        mask=total_mask,
        panels_stitched=len(connected_indices),
        total_panels=n,
        resolution=(canvas_w, canvas_h),
        projection=settings.projection,
        processing_time_s=total_time,
        message=f"{msg_prefix}Se cosieron exitosamente {len(connected_indices)} de {n} paneles en {total_time:.1f} segundos{rescaled_note}.",
        annotation_rgba=annotation_rgba,
        panel_layers=panel_layers,
        panel_layers_dir=panel_spill_dir if panel_layers else None,
        arch_curvature=float(settings.arch_curvature),
    )


def stack_and_stitch_nightscape_panorama(
    grouped_panels: List[List[str]],
    settings: Optional[PanoramaSettings] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
) -> PanoramaResult:
    """Apila primero cada grupo de tomas por tesela y luego cose las maestras en la panorámica final."""
    if settings is None:
        settings = PanoramaSettings()

    total_groups = len(grouped_panels)
    if total_groups < 2:
        raise ValueError("Se requieren al menos 2 teselas para componer una panorámica.")

    total_burst_shots = sum(len(g) for g in grouped_panels)
    logger.info(f"Iniciando apilado en ráfaga + cosido: {total_groups} teselas ({total_burst_shots} tomas totales)...")

    temp_dir = tempfile.mkdtemp(prefix="astroloom_pano_burst_")
    master_paths = []
    master_metas = []

    try:
        is_draft = getattr(settings, "preview_scale", 1.0) < 1.0
        if is_draft:
            if progress_callback:
                progress_callback(10, f"[Borrador] Seleccionando tomas base para {total_groups} teselas...")
            for idx, group in enumerate(grouped_panels):
                orig_meta = extract_panel_metadata(group[0], idx)
                master_paths.append(group[0])
                master_metas.append(orig_meta)
        else:
            for idx, group in enumerate(grouped_panels):
                if abort_flag and abort_flag():
                    raise InterruptedError("Operación cancelada por el usuario.")

                if progress_callback:
                    prog = int(5 + 40 * (idx / total_groups))
                    progress_callback(prog, f"[Fase 1/2] Apilando tesela {idx + 1}/{total_groups} ({len(group)} tomas)...")

                orig_meta = extract_panel_metadata(group[0], idx)
                burst_mask = settings.use_auto_mask if settings.burst_use_mask is None else settings.burst_use_mask
                stacked_img = stack_panel_group(
                    group,
                    mount_mode=settings.mount_mode,
                    use_mask=burst_mask,
                    abort_flag=abort_flag,
                )

                master_filename = f"master_panel_{idx:03d}.tif"
                master_filepath = os.path.join(temp_dir, master_filename)
                tifffile.imwrite(master_filepath, stacked_img.astype(np.float32), photometric="rgb")
                del stacked_img
                gc.collect()

                orig_meta.filepath = master_filepath
                orig_meta.filename = master_filename
                master_paths.append(master_filepath)
                master_metas.append(orig_meta)

        def remapped_progress(p: int, msg: str):
            if progress_callback:
                p_global = int(45 + 0.55 * p)
                progress_callback(p_global, f"[Fase 2/2] {msg}")

        return stitch_nightscape_panorama(
            panels_paths=master_paths,
            settings=settings,
            progress_callback=remapped_progress,
            abort_flag=abort_flag,
            panels_metadata=master_metas,
        )
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass
