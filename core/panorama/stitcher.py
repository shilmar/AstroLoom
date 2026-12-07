# core/panorama.py
"""
core/panorama.py - Módulo de Composición Panorámica y Mosaicos Nocturnos (Nightscape Stitcher).

Diseñado específicamente para fotografía de paisaje nocturno y astrofotografía:
1. Extracción de metadatos de paneles (focal, timestamp, ISO, orientación).
2. Detección y descripción de rasgos mejorada para astrofotografía (CLAHE + estirado asinh/gamma
   sobre una copia local para capturar tanto estrellas como relieves terrestres en sombras profundas).
3. Soporte nativo multifila (multi-row) mediante grafo 2D de conectividad y emparejamiento bidireccional.
4. Estimación robusta de homografías mediante RANSAC con umbrales adaptados a cielos oscuros.
5. Proyecciones cartográficas: Cilíndrica (Cylindrical), Esférica (Spherical) y Plana (Rectilinear/Plane).
6. Compensación de viñeteo / ganancia entre paneles y corrección de horizonte.
7. Fusión multicanal piramidal (Laplacian Multi-Band Blending) y degradado por mapa de distancias.
8. Algoritmo O(H x W) de Recorte Automático de Rectángulo Máximo Inscrito (Zero-border auto-crop).
9. Mantenimiento del flujo de trabajo de 16/32-bit float para exportación directa al Revelador.
"""

import os
import gc
import json
import time
import logging
import tempfile
import shutil
from typing import Optional, List, Tuple, Dict, Any, Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
import tifffile
from PIL import Image, ExifTags

logger = logging.getLogger("AstroLoom.Panorámicas")

import astroloom_rs

HAS_RUST = True

from core.stacking import load_image_as_float32, get_image_dimensions


from core.panorama.models import (
    PanoramaPanelMetadata, PanoramaSettings, PanoramaResult,
    _get_system_ram_gb, resolve_max_canvas_limits, extract_panel_metadata,
    find_maximum_inscribed_rectangle,
)
from core.panorama.geometry import (
    extract_bright_stars, build_star_asterisms, match_star_asterisms,
    estimate_camera_rotation_from_stars, _find_reachable_nodes,
    _level_and_center_rotations, _unproject_radtan_rays, _refine_astro_camera_rig,
    _warp_panel_with_distortion, _apply_view_orientation,
    apply_arch_curvature_deformation, _build_overlap_graph, _compute_global_homographies,
)
from core.panorama.session import group_panel_paths, stack_panel_group

def stitch_nightscape_panorama(
    panels_paths: List[str],
    settings: Optional[PanoramaSettings] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    panels_metadata: Optional[List[PanoramaPanelMetadata]] = None
) -> PanoramaResult:
    """
    Canalización completa de cosido panorámico nocturno (Nightscape Panorama Stitcher).
    
    Pasos:
    1. Ingesta de paneles y extracción de metadatos EXIF.
    2. Carga de vistas previas ligeras con pre-realce astro (CLAHE) para calibración de cámaras.
    3. Calibración global de rotación 3D (SO(3)) y longitud focal mediante ajuste de haces (Bundle Adjustment).
    4. Corrección horizontal de horizonte (Wave Correction) para nivelar la panorámica.
    5. Fallback automático a grafo 2D de correspondencias afines (SIFT + RANSAC BFS) si la calibración global falla.
    6. Proyección cartográfica de alta fidelidad: Esférica, Cilíndrica o Plana (PyRotationWarper).
    7. Fusión en streaming continuo de memoria O(1) con ponderación suave por mapa de distancias potenciado.
    8. Cálculo de Rectángulo Máximo Inscrito (Auto-recorte).
    """
    t0 = time.time()
    cv2.ocl.setUseOpenCL(False)  # Evitar desbordamiento de memoria GPU en arrays panorámicos
    if settings is None:
        settings = PanoramaSettings()

    n = len(panels_paths)
    if n < 2:
        raise ValueError("Se requieren al menos 2 imágenes para componer una panorámica.")

    logger.info(f"Iniciando cosido de {n} paneles (proyección={settings.projection}, astro_mode={settings.astro_mode})...")

    # -------------------------------------------------------------
    # 1. Extracción de metadatos de los paneles
    # -------------------------------------------------------------
    if progress_callback:
        progress_callback(5, "Extrayendo metadatos EXIF de los paneles...")

    metas = panels_metadata if (panels_metadata is not None and len(panels_metadata) == n) else [extract_panel_metadata(p, idx) for idx, p in enumerate(panels_paths)]
    full_w = metas[0].width
    full_h = metas[0].height

    # -------------------------------------------------------------
    # 2. Carga de vistas previas ligeras para calibración de cámara
    # -------------------------------------------------------------
    if progress_callback:
        progress_callback(10, f"Generando vistas previas optimizadas para {n} paneles...")

    imgs_small = []
    need_clean_small = (
        (getattr(settings, 'preview_scale', 1.0) < 1.0)
        or getattr(settings, 'use_plate_solving', False)
        or getattr(settings, 'exposure_comp', False)
    )
    clean_imgs_small = [] if need_clean_small else None
    for i, path in enumerate(panels_paths):
        if abort_flag and abort_flag():
            raise InterruptedError("Operación cancelada por el usuario.")

        ext = os.path.splitext(path)[1].lower()
        if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
            try:
                import rawpy
                from core.config_manager import get_config_val
                from core.icc_manager import get_rawpy_colorspace
                raw_cs = get_rawpy_colorspace(get_config_val("icc_profile", "srgb"))
                with rawpy.imread(path) as r:
                    # Mismos parámetros fotométricos que load_image_as_float32 para igualar borrador y alta resolución
                    rgb_half = r.postprocess(
                        half_size=True,
                        gamma=(2.222, 4.5),
                        no_auto_bright=True,
                        use_camera_wb=True,
                        output_color=raw_cs,
                        adjust_maximum_thr=0.0,
                    )
                small = cv2.resize(rgb_half, (rgb_half.shape[1] // 2, rgb_half.shape[0] // 2), interpolation=cv2.INTER_AREA)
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

        # Preservar miniatura limpia para borrador rápido sin distorsión CLAHE de detección
        if clean_imgs_small is not None:
            clean_imgs_small.append(small.copy())

        # Pre-realce CLAHE para cielo estrellado y detalles en sombras
        if settings.astro_mode:
            lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l = clahe.apply(l)
            small = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

        imgs_small.append(small)
        gc.collect()

    small_h, small_w = imgs_small[0].shape[:2]
    scale_to_full = full_w / float(small_w)

    # -------------------------------------------------------------
    # 2.5 Segmentación de Horizonte IA (Desacoplamiento Cielo / Suelo)
    # -------------------------------------------------------------
    sky_masks_sm = None
    use_mask_opt = getattr(settings, 'use_auto_mask', True)
    if settings.astro_mode or use_mask_opt:
        try:
            if progress_callback:
                progress_callback(18, "Segmentando horizonte y bóveda celeste con IA...")
            from core.ai_horizon import auto_detect_sky_mask
            sky_masks_sm = []
            for sm in imgs_small:
                m_sky, _ = auto_detect_sky_mask(sm)
                sky_masks_sm.append(m_sky)
        except Exception:
            sky_masks_sm = None

    # -------------------------------------------------------------
    # 3. Estimación de Rotación 3D Global (Bundle Adjustment / Asterismos Estelares)
    # -------------------------------------------------------------
    cameras = None
    rmats_corr = None
    connected_indices = list(range(n))

    # Estimación de distancia focal de trabajo y completa
    # Nota: En sensores 35mm (Full Frame), la cota máxima del sensor siempre corresponde a 36.0 mm
    sensor_max_px = float(max(full_w, full_h))
    if settings.focal_length_override is not None and settings.focal_length_override > 1.0:
        focal_full = float(settings.focal_length_override) * (sensor_max_px / 36.0)
    elif metas[0].focal_length_mm is not None and metas[0].focal_length_mm > 1.0:
        focal_full = float(metas[0].focal_length_mm) * (sensor_max_px / 36.0)
    else:
        focal_full = float(sensor_max_px * 1.0)
    focal_work = focal_full / scale_to_full

    star_edges_affine = {}
    star_edges_rot = {}
    astro_pair_matches: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    lens_k1, lens_k2, lens_dcx_full, lens_dcy_full = 0.0, 0.0, 0.0, 0.0
    plate_sols: List[Optional[Dict[str, Any]]] = []
    pano_anchor_idx: int = n // 2

    # 3.0 Plate Solving Local Offline (Quads 4D + catálogo ALCAT001) + Ajuste Conjunto de Lente y Poses SO(3)
    if getattr(settings, 'use_plate_solving', False) and clean_imgs_small is not None:
        try:
            from core.plate_solver import (
                HAS_RUST_PLATE_SOLVER,
                get_best_available_catalog,
                solve_frame,
                build_star_anchors_between_frames,
            )
            req_profile = getattr(settings, 'plate_catalog_profile', 'auto')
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
                plate_sols: List[Optional[Dict[str, Any]]] = []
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

    # 3.1 Identificación Estelar por Asterismos (si Plate Solving fue parcial o está desactivado)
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
                    tolerance=0.038, min_votes=2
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
                    # Ordenar vecinos por mayor número de estrellas coincidentes para minimizar deriva BFS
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

    # 3.2 Fallback a calibración SIFT + Ajuste de Haces de Rayos (cielos nublados, crepúsculo o sin estrellas)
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
                cams_init = []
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

        # Fallback a Stitcher estándar conjunto si la máscara o calibración estelar no converge
        if cameras is None or rmats_corr is None:
            if progress_callback:
                progress_callback(25, "Estimando geometría 3D con ajuste de haces global...")
            stitch_mode = cv2.Stitcher_PANORAMA
            stitcher = cv2.Stitcher_create(stitch_mode)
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

    # Fallback a grafo 2D de homografías si la calibración 3D no converge o es proyección plana
    if cameras is None or rmats_corr is None:
        if progress_callback:
            progress_callback(30, "Alineando paneles mediante grafo 2D de correspondencias...")
        features_list = []
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01)
        for i, sm in enumerate(imgs_small):
            gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
            kps, des = sift.detectAndCompute(gray, None)
            kps_full = [
                cv2.KeyPoint(kp.pt[0] * scale_to_full, kp.pt[1] * scale_to_full, kp.size * scale_to_full,
                             kp.angle, kp.response, kp.octave, kp.class_id)
                for kp in kps
            ]
            features_list.append((kps_full, des))

        edges = _build_overlap_graph(
            features_list,
            min_inliers=settings.min_inliers,
            ratio_thresh=0.82,
            star_edges_affine=star_edges_affine
        )
        if not edges:
            raise ValueError("No se encontraron solapamientos suficientes entre los paneles.")
        global_H, anchor_idx = _compute_global_homographies(n, edges)
        connected_indices = sorted(list(global_H.keys()))

    # -------------------------------------------------------------
    # 4. Configuración del Lienzo y Proyección Geométrica
    # -------------------------------------------------------------
    if progress_callback:
        progress_callback(50, "Calculando dimensiones del lienzo panorámico...")

    proj_type = settings.projection
    valid_projs = ("spherical", "cylindrical", "plane", "stereographic", "mercator", "paniniA2B1")
    if proj_type not in valid_projs:
        proj_type = "spherical"

    MAX_CANVAS_PIXELS, MAX_CANVAS_DIM = resolve_max_canvas_limits(getattr(settings, 'max_canvas_mp', 0))
    rescaled_note = ""

    if cameras is not None and rmats_corr is not None:
        # Aplicar orientación 3D virtual (Pitch / Roll / Yaw) antes de proyectar
        rmats_corr = _apply_view_orientation(
            rmats_corr,
            pitch_deg=getattr(settings, 'view_pitch_deg', 0.0),
            roll_deg=getattr(settings, 'view_roll_deg', 0.0),
            yaw_deg=getattr(settings, 'view_yaw_deg', 0.0),
        )

        warper = cv2.PyRotationWarper(proj_type, focal_full)
        corners = []
        sizes = []
        for i in range(n):
            K = np.array([
                [focal_full, 0, full_w / 2.0],
                [0, focal_full, full_h / 2.0],
                [0, 0, 1]
            ], dtype=np.float32)
            roi = warper.warpRoi((full_w, full_h), K, rmats_corr[i].astype(np.float32))
            corners.append((roi[0], roi[1]))
            sizes.append((roi[2], roi[3]))

        min_x = min(c[0] for c in corners)
        min_y = min(c[1] for c in corners)
        max_x = max(c[0] + s[0] for c, s in zip(corners, sizes))
        max_y = max(c[1] + s[1] for c, s in zip(corners, sizes))

        canvas_w = int(max_x - min_x)
        canvas_h = int(max_y - min_y)

        # Fallback seguro a esférica si stereographic/panini/mercator diverge en FOV extremo (>160°)
        max_panel_dim = max((max(s[0], s[1]) for s in sizes), default=0)
        if (
            canvas_w <= 0
            or canvas_h <= 0
            or max(canvas_w, canvas_h) > max(full_w, full_h) * 18
            or max_panel_dim > max(full_w, full_h) * 8
        ) and proj_type != "spherical":
            logger.warning(f"Proyección '{proj_type}' excedió límites de lienzo ({canvas_w}x{canvas_h}); usando 'spherical'.")
            proj_type = "spherical"
            warper = cv2.PyRotationWarper(proj_type, focal_full)
            corners, sizes = [], []
            for i in range(n):
                K = np.array([[focal_full, 0, full_w / 2.0], [0, focal_full, full_h / 2.0], [0, 0, 1]], dtype=np.float32)
                roi = warper.warpRoi((full_w, full_h), K, rmats_corr[i].astype(np.float32))
                corners.append((roi[0], roi[1]))
                sizes.append((roi[2], roi[3]))
            min_x = min(c[0] for c in corners)
            min_y = min(c[1] for c in corners)
            max_x = max(c[0] + s[0] for c, s in zip(corners, sizes))
            max_y = max(c[1] + s[1] for c, s in zip(corners, sizes))
            canvas_w = int(max_x - min_x)
            canvas_h = int(max_y - min_y)

        base_scale = float(settings.preview_scale) if getattr(settings, 'preview_scale', 1.0) < 1.0 else 1.0
        max_dim = max(canvas_w, canvas_h)
        need_rescale = (base_scale < 1.0) or (canvas_w * canvas_h > MAX_CANVAS_PIXELS) or (max_dim > MAX_CANVAS_DIM)

        if need_rescale:
            if base_scale < 1.0:
                scale_canvas = base_scale
            else:
                orig_mp = (canvas_w * canvas_h) / 1e6
                scale_mp = np.sqrt(MAX_CANVAS_PIXELS / (canvas_w * canvas_h)) if canvas_w * canvas_h > MAX_CANVAS_PIXELS else 1.0
                scale_dim = float(MAX_CANVAS_DIM) / max_dim if max_dim > MAX_CANVAS_DIM else 1.0
                scale_canvas = min(scale_mp, scale_dim)
                rescaled_note = f" (reescalada desde {orig_mp:.1f} MP por límite de {MAX_CANVAS_PIXELS // 1_000_000} MP)"
                logger.info(
                    f"Lienzo nativo ({canvas_w}x{canvas_h}, {orig_mp:.1f} MP) excede límite "
                    f"({MAX_CANVAS_PIXELS // 1_000_000} MP / {MAX_CANVAS_DIM} px); escala={scale_canvas:.3f}."
                )

            focal_full *= scale_canvas
            warper = cv2.PyRotationWarper(proj_type, focal_full)
            corners = []
            sizes = []
            cur_w = int(full_w * scale_canvas)
            cur_h = int(full_h * scale_canvas)
            for i in range(n):
                K = np.array([
                    [focal_full, 0, cur_w / 2.0],
                    [0, focal_full, cur_h / 2.0],
                    [0, 0, 1]
                ], dtype=np.float32)
                roi = warper.warpRoi((cur_w, cur_h), K, rmats_corr[i].astype(np.float32))
                corners.append((roi[0], roi[1]))
                sizes.append((roi[2], roi[3]))

            min_x = min(c[0] for c in corners)
            min_y = min(c[1] for c in corners)
            max_x = max(c[0] + s[0] for c, s in zip(corners, sizes))
            max_y = max(c[1] + s[1] for c, s in zip(corners, sizes))
            canvas_w = int(max_x - min_x)
            canvas_h = int(max_y - min_y)
        else:
            scale_canvas = 1.0

        cur_w = int(full_w * scale_canvas)
        cur_h = int(full_h * scale_canvas)
        cur_dcx = lens_dcx_full * scale_canvas
        cur_dcy = lens_dcy_full * scale_canvas
        K = np.array([
            [focal_full, 0, cur_w / 2.0],
            [0, focal_full, cur_h / 2.0],
            [0, 0, 1]
        ], dtype=np.float32)

        # -------------------------------------------------------------
        # 5. Compensación de Ganancia Fotométrica por Bloques (BlocksGainCompensator)
        # -------------------------------------------------------------
        # Nivelación suave 2D sobre imágenes limpias (sin CLAHE) con viñeteo aplicado,
        # eliminando tanto viñeteo residual como gradientes de contaminación lumínica entre paneles.
        panel_gain_maps: List[Optional[np.ndarray]] = [None] * n
        panel_gains = [1.0] * n
        src_for_gain = clean_imgs_small if (clean_imgs_small is not None and len(clean_imgs_small) == n) else (imgs_small if 'imgs_small' in locals() else None)
        if settings.exposure_comp and src_for_gain is not None:
            try:
                gc_scale = min(0.25, 320.0 / max(1.0, float(max(cur_w, cur_h))))
                gc_w, gc_h = max(32, int(cur_w * gc_scale)), max(32, int(cur_h * gc_scale))
                gc_focal = focal_full * gc_scale
                gc_dcx = cur_dcx * gc_scale
                gc_dcy = cur_dcy * gc_scale
                gc_warper = cv2.PyRotationWarper(proj_type, gc_focal)
                K_gc = np.array([
                    [gc_focal, 0, gc_w / 2.0],
                    [0, gc_focal, gc_h / 2.0],
                    [0, 0, 1]
                ], dtype=np.float32)
                v_amt_gc = getattr(settings, 'vignette_amount', 0.35)
                if getattr(settings, 'lens_config', None) and settings.lens_config.get('apply_vignette'):
                    v_amt_gc = 0.0
                gc_corners, gc_imgs, gc_masks = [], [], []
                max_gc_dim = 0
                for idx_c in range(n):
                    im_sm = cv2.resize(src_for_gain[idx_c], (gc_w, gc_h), interpolation=cv2.INTER_AREA)
                    if v_amt_gc > 0.01:
                        im_f_gc = np.ascontiguousarray(im_sm.astype(np.float32) * (1.0 / 255.0))
                        if HAS_RUST and hasattr(astroloom_rs, "apply_vignette_and_gain_rs"):
                            astroloom_rs.apply_vignette_and_gain_rs(im_f_gc, float(v_amt_gc), 1.0)
                        im_sm = (np.clip(im_f_gc, 0.0, 1.0) * 255.0).astype(np.uint8)
                    c_gc, w_im_gc = _warp_panel_with_distortion(
                        gc_warper, im_sm, K_gc, rmats_corr[idx_c].astype(np.float32),
                        lens_k1, lens_k2, gc_dcx, gc_dcy, cv2.INTER_LINEAR
                    )
                    max_gc_dim = max(max_gc_dim, w_im_gc.shape[0], w_im_gc.shape[1])
                    w_m_gc = (np.max(w_im_gc, axis=2) > 1).astype(np.uint8) * 255
                    gc_corners.append(c_gc)
                    gc_imgs.append(w_im_gc)
                    gc_masks.append(w_m_gc)

                # Limitar bloques a ~6x6 por panel para que BlocksGainCompensator use <2 MB RAM y <30 ms
                bl_size = max(48, int(max_gc_dim // 5))
                if hasattr(cv2, "detail_BlocksGainCompensator") and max_gc_dim <= 1200:
                    gain_comp = cv2.detail_BlocksGainCompensator(bl_size, bl_size, 1)
                else:
                    gain_comp = cv2.detail_GainCompensator()
                gain_comp.feed(gc_corners, gc_imgs, gc_masks)
                m_gains = gain_comp.getMatGains()
                if len(m_gains) == n:
                    for idx_c in range(n):
                        g_arr = np.asarray(m_gains[idx_c], dtype=np.float32)
                        if g_arr.ndim == 2 and (g_arr.shape[0] > 1 or g_arr.shape[1] > 1):
                            panel_gain_maps[idx_c] = np.clip(g_arr, 0.65, 1.55)
                            panel_gains[idx_c] = 1.0
                        else:
                            panel_gains[idx_c] = float(np.clip(g_arr.flat[0], 0.65, 1.55))
                del gc_corners, gc_imgs, gc_masks
            except Exception as e_gc:
                logger.warning(f"Compensador de ganancia por bloques omitido: {e_gc}")
                panel_gain_maps = [None] * n
                panel_gains = [1.0] * n

        if 'imgs_small' in locals():
            del imgs_small
            gc.collect()

        if progress_callback:
            progress_callback(60, f"Calculando partición óptima de costuras ({canvas_w}x{canvas_h}, {canvas_w*canvas_h/1e6:.1f} MP)...")
        logger.info(f"Lienzo proyectado: {canvas_w}x{canvas_h} px ({canvas_w*canvas_h/1e6:.1f} MP, escala={scale_canvas:.3f}).")

        # -------------------------------------------------------------
        # 6. Partición Voronoi y Fusión Multibanda Calibrada
        # -------------------------------------------------------------
        v_scale = 0.25 if max(canvas_w, canvas_h) > 2000 else 1.0
        if v_scale < 1.0:
            vw = max(16, int(round(canvas_w * v_scale)))
            vh = max(16, int(round(canvas_h * v_scale)))
            v_focal = focal_full * v_scale
            v_warper = cv2.PyRotationWarper(proj_type, v_focal)
            v_cur_w = max(8, int(round(cur_w * v_scale)))
            v_cur_h = max(8, int(round(cur_h * v_scale)))
            v_dcx = cur_dcx * v_scale
            v_dcy = cur_dcy * v_scale
            K_v = np.array([
                [v_focal, 0, v_cur_w / 2.0],
                [0, v_focal, v_cur_h / 2.0],
                [0, 0, 1]
            ], dtype=np.float32)
            v_min_x = int(round(min_x * v_scale))
            v_min_y = int(round(min_y * v_scale))
        else:
            vw, vh = canvas_w, canvas_h
            v_warper = warper
            v_cur_w, v_cur_h = cur_w, cur_h
            v_dcx, v_dcy = cur_dcx, cur_dcy
            K_v = np.array([
                [focal_full, 0, cur_w / 2.0],
                [0, focal_full, cur_h / 2.0],
                [0, 0, 1]
            ], dtype=np.float32)
            v_min_x, v_min_y = min_x, min_y

        best_dist_sm = np.zeros((vh, vw), dtype=np.float32)
        best_idx_sm = np.full((vh, vw), -1, dtype=np.int16)
        panel_mask_sm = np.zeros((v_cur_h, v_cur_w), dtype=np.uint8)
        if v_cur_h > 4 and v_cur_w > 4:
            panel_mask_sm[2:-2, 2:-2] = 255
        else:
            panel_mask_sm[:, :] = 255

        for i in range(n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            c_m, w_mask = _warp_panel_with_distortion(
                v_warper, panel_mask_sm, K_v, rmats_corr[i].astype(np.float32),
                lens_k1, lens_k2, v_dcx, v_dcy, cv2.INTER_NEAREST
            )
            dist = cv2.distanceTransform(w_mask, cv2.DIST_L2, 3)
            gx = c_m[0] - v_min_x
            gy = c_m[1] - v_min_y
            h_w, w_w = dist.shape
            x1, x2 = max(0, gx), min(vw, gx + w_w)
            y1, y2 = max(0, gy), min(vh, gy + h_w)
            if x2 > x1 and y2 > y1:
                ix1, ix2 = x1 - gx, x2 - gx
                iy1, iy2 = y1 - gy, y2 - gy
                sub_d = dist[iy1:iy2, ix1:ix2]
                sub_best = best_dist_sm[y1:y2, x1:x2]
                better = sub_d > sub_best
                sub_best[better] = sub_d[better]
                best_idx_sm[y1:y2, x1:x2][better] = i
            del c_m, w_mask, dist

        del best_dist_sm, panel_mask_sm
        use_rust_scatter = HAS_RUST and hasattr(astroloom_rs, "scatter_voronoi_panel_rs")
        if use_rust_scatter:
            best_idx_sm = np.ascontiguousarray(best_idx_sm, dtype=np.int16)
            best_idx_full = None
        else:
            best_idx_full = (
                cv2.resize(best_idx_sm, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)
                if v_scale < 1.0 else best_idx_sm
            )

        # Fusión Multibanda con Desacoplamiento Cielo / Suelo (Anti-Ghosting de horizonte)
        num_bands = max(1, min(6, settings.blend_bands if settings.blend_bands > 0 else 5))
        use_rust_blender = HAS_RUST and hasattr(astroloom_rs, "MultiBandBlenderRs")
        if use_rust_blender:
            blender_sky = astroloom_rs.MultiBandBlenderRs(num_bands)
            blender_sky.prepare(int(canvas_w), int(canvas_h))
        else:
            blender_sky = cv2.detail_MultiBandBlender(0, num_bands)
            blender_sky.prepare((0, 0, canvas_w, canvas_h))
            # Escala segura int16 (CV_16S) con margen de seguridad (headroom) para evitar overflow
            # en la reconstrucción y suma de octavas de la pirámide laplaciana de OpenCV
            BLENDER_SCALE = 8192.0

        has_ground = (sky_masks_sm is not None)
        if has_ground:
            ground_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
            sky_mask_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)

        for i in range(n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")

            if progress_callback:
                prog = int(65 + 25 * (i / n))
                progress_callback(prog, f"Proyectando y fusionando panel {i + 1}/{n}: {os.path.basename(panels_paths[i])}...")

            if getattr(settings, 'preview_scale', 1.0) < 1.0 and clean_imgs_small is not None and i < len(clean_imgs_small):
                img_f = (clean_imgs_small[i].astype(np.float32) / 255.0)
                if img_f.shape[:2] != (cur_h, cur_w):
                    img_f = cv2.resize(img_f, (cur_w, cur_h), interpolation=cv2.INTER_AREA)
            else:
                img_f = load_image_as_float32(panels_paths[i])
                if getattr(settings, "lens_config", None):
                    from core.lens_profiles import apply_lens_correction_to_frame
                    img_f = apply_lens_correction_to_frame(img_f, settings.lens_config)
                if scale_canvas != 1.0:
                    img_f = cv2.resize(img_f, (cur_w, cur_h), interpolation=cv2.INTER_AREA)

            ih, iw = img_f.shape[:2]

            # Compensación adaptativa de caída óptica / viñeteo calibrada y ganancia fotométrica
            lens_vig_active = bool(
                getattr(settings, "lens_config", None) and settings.lens_config.get("apply_vignette")
            )
            v_amt = 0.0 if lens_vig_active else (
                getattr(settings, 'vignette_amount', 0.5) if settings.exposure_comp else 0.0
            )
            p_gain = float(panel_gains[i]) if i < len(panel_gains) else 1.0

            applied_in_rust = False
            if HAS_RUST and hasattr(astroloom_rs, "apply_vignette_and_gain_rs"):
                try:
                    img_f = np.ascontiguousarray(img_f, dtype=np.float32)
                    astroloom_rs.apply_vignette_and_gain_rs(img_f, float(v_amt), p_gain)
                    applied_in_rust = True
                except Exception:
                    applied_in_rust = False

            if not applied_in_rust:
                if v_amt > 0.01:
                    vig_factor = float(v_amt) * 1.0
                    Y_g, X_g = np.ogrid[:ih, :iw]
                    cx_img, cy_img = iw / 2.0, ih / 2.0
                    r_sq = ((X_g - cx_img)**2 + (Y_g - cy_img)**2) / float(cx_img**2 + cy_img**2)
                    vignette_corr = (1.0 + vig_factor * r_sq + 0.05 * (r_sq**2)).astype(np.float32)[..., np.newaxis]
                    img_f = np.clip(img_f * vignette_corr, 0.0, 1.0)

            corner, w_img = _warp_panel_with_distortion(
                warper, img_f, K, rmats_corr[i].astype(np.float32),
                lens_k1, lens_k2, cur_dcx, cur_dcy, cv2.INTER_LINEAR
            )
            del img_f

            if panel_gain_maps[i] is not None:
                h_gm, w_gm = w_img.shape[:2]
                g_smooth = cv2.resize(panel_gain_maps[i], (w_gm, h_gm), interpolation=cv2.INTER_CUBIC)
                g_smooth = np.clip(g_smooth, 0.65, 1.55)
                w_img = np.clip(w_img * g_smooth[..., np.newaxis], 0.0, 1.0)
            elif not applied_in_rust and abs(panel_gains[i] - 1.0) > 1e-4:
                w_img = np.clip(w_img * panel_gains[i], 0.0, 1.0)

            gx = corner[0] - min_x
            gy = corner[1] - min_y
            h_w, w_w = w_img.shape[:2]

            w_mask_sky = None
            if has_ground:
                m_sky_full = cv2.resize(sky_masks_sm[i], (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                _, w_mask_sky = _warp_panel_with_distortion(
                    warper, m_sky_full, K, rmats_corr[i].astype(np.float32),
                    lens_k1, lens_k2, cur_dcx, cur_dcy, cv2.INTER_LINEAR
                )
                del m_sky_full

            if use_rust_scatter:
                w_img_c = np.ascontiguousarray(w_img, dtype=np.float32)
                w_mask_c = np.ascontiguousarray(w_mask_sky, dtype=np.float32) if w_mask_sky is not None else None
                seam_dilated = astroloom_rs.scatter_voronoi_panel_rs(
                    best_idx_sm,
                    w_img_c,
                    int(i),
                    int(gx),
                    int(gy),
                    int(canvas_w),
                    int(canvas_h),
                    w_mask_c,
                    ground_canvas if has_ground else None,
                    sky_mask_canvas if has_ground else None,
                )
                if not use_rust_blender:
                    del w_img_c
                del w_mask_c
            else:
                x1, x2 = max(0, gx), min(canvas_w, gx + w_w)
                y1, y2 = max(0, gy), min(canvas_h, gy + h_w)
                ix1, ix2 = x1 - gx, x2 - gx
                iy1, iy2 = y1 - gy, y2 - gy

                local_seam = np.zeros((h_w, w_w), dtype=np.uint8)
                if x2 > x1 and y2 > y1:
                    local_part = (best_idx_full[y1:y2, x1:x2] == i)
                    local_seam[iy1:iy2, ix1:ix2] = np.where(local_part, 255, 0).astype(np.uint8)
                    if has_ground:
                        ground_canvas[y1:y2, x1:x2][local_part] = w_img[iy1:iy2, ix1:ix2][local_part]
                        sky_mask_canvas[y1:y2, x1:x2][local_part] = w_mask_sky[iy1:iy2, ix1:ix2][local_part]
                seam_dilated = cv2.dilate(local_seam, None)
                del local_seam

            if use_rust_blender:
                w_img_feed = w_img_c if use_rust_scatter else np.ascontiguousarray(w_img, dtype=np.float32)
                seam_feed = np.ascontiguousarray(seam_dilated, dtype=np.uint8)
                blender_sky.feed(w_img_feed, seam_feed, int(gx), int(gy))
                del w_img_feed, seam_feed
                if use_rust_scatter:
                    del w_img_c
            else:
                w_img_16s = (np.clip(w_img, 0.0, 1.0) * BLENDER_SCALE).astype(np.int16)
                blender_sky.feed(w_img_16s, seam_dilated, (gx, gy))
                del w_img_16s
            del seam_dilated, w_mask_sky, w_img
            gc.collect()

        if use_rust_blender:
            stitched_sky = blender_sky.blend()
            del blender_sky
        else:
            dst_sky, _ = blender_sky.blend(None, None)
            stitched_sky = np.clip(dst_sky.astype(np.float32) / BLENDER_SCALE, 0.0, 1.0)
            del blender_sky, dst_sky

        total_mask_sm = (best_idx_sm >= 0).astype(np.uint8) * 255
        total_mask = (
            cv2.resize(total_mask_sm, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)
            if v_scale < 1.0 else total_mask_sm
        )
        del best_idx_sm, best_idx_full, total_mask_sm

        sky_mask_final_pano: Optional[np.ndarray] = None
        if has_ground and np.mean(sky_mask_canvas) <= 0.98:
            if progress_callback:
                progress_callback(92, "Componiendo cielo y suelo con protección de horizonte y follaje...")
            from core.stacking import compose_sky_ground_with_anti_ghosting
            blended_img = compose_sky_ground_with_anti_ghosting(stitched_sky, ground_canvas, sky_mask_canvas, in_place=True)
            if getattr(settings, 'annotate_constellations', False):
                sky_mask_final_pano = sky_mask_canvas
            else:
                del sky_mask_canvas
            del ground_canvas, stitched_sky
        else:
            blended_img = stitched_sky
            if has_ground:
                del ground_canvas, sky_mask_canvas

        blended_img[total_mask == 0] = 0.0
        gc.collect()

    else:
        if 'imgs_small' in locals():
            del imgs_small
            gc.collect()
        # Fallback Homography Projection
        all_corners_x = []
        all_corners_y = []
        for idx in connected_indices:
            H = global_H[idx]
            corners = np.array([
                [0, 0, 1],
                [full_w, 0, 1],
                [full_w, full_h, 1],
                [0, full_h, 1]
            ], dtype=np.float64).T
            transformed = H @ corners
            transformed /= transformed[2, :]
            all_corners_x.extend(transformed[0, :])
            all_corners_y.extend(transformed[1, :])

        min_x = np.floor(np.min(all_corners_x))
        max_x = np.ceil(np.max(all_corners_x))
        min_y = np.floor(np.min(all_corners_y))
        max_y = np.ceil(np.max(all_corners_y))

        canvas_w = int(max_x - min_x)
        canvas_h = int(max_y - min_y)

        base_scale = float(settings.preview_scale) if getattr(settings, 'preview_scale', 1.0) < 1.0 else 1.0
        scale_factor = base_scale
        cur_w_est = canvas_w * scale_factor
        cur_h_est = canvas_h * scale_factor
        if base_scale >= 1.0 and (cur_w_est * cur_h_est > MAX_CANVAS_PIXELS or max(cur_w_est, cur_h_est) > MAX_CANVAS_DIM):
            orig_mp = (canvas_w * canvas_h) / 1e6
            s_mp = np.sqrt(MAX_CANVAS_PIXELS / (cur_w_est * cur_h_est)) if cur_w_est * cur_h_est > MAX_CANVAS_PIXELS else 1.0
            s_dim = float(MAX_CANVAS_DIM) / max(cur_w_est, cur_h_est) if max(cur_w_est, cur_h_est) > MAX_CANVAS_DIM else 1.0
            scale_factor *= min(s_mp, s_dim)
            rescaled_note = f" (reescalada desde {orig_mp:.1f} MP por límite de {MAX_CANVAS_PIXELS // 1_000_000} MP)"

        canvas_w = int(canvas_w * scale_factor)
        canvas_h = int(canvas_h * scale_factor)

        T = np.array([
            [scale_factor, 0, -min_x * scale_factor],
            [0, scale_factor, -min_y * scale_factor],
            [0, 0, 1]
        ], dtype=np.float64)

        accum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
        weight_sum = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
        total_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

        num_conn = len(connected_indices)
        for i, idx in enumerate(connected_indices):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            if progress_callback:
                prog = int(60 + 30 * (i / num_conn))
                progress_callback(prog, f"Proyectando y fusionando panel {i + 1}/{num_conn}...")

            if getattr(settings, 'preview_scale', 1.0) < 1.0 and clean_imgs_small is not None and idx < len(clean_imgs_small):
                img_f = (clean_imgs_small[idx].astype(np.float32) / 255.0)
                h, w = img_f.shape[:2]
                mask_src = np.ones((h, w), dtype=np.uint8) * 255
                S = np.diag([scale_to_full, scale_to_full, 1.0])
                H_final = T @ global_H[idx] @ S
            else:
                img_f = load_image_as_float32(panels_paths[idx])
                h, w = img_f.shape[:2]
                mask_src = np.ones((h, w), dtype=np.uint8) * 255
                H_final = T @ global_H[idx]

            warped_img = cv2.warpPerspective(img_f, H_final, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
            warped_mask = cv2.warpPerspective(mask_src, H_final, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST)
            del img_f, mask_src

            dist = cv2.distanceTransform((warped_mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
            max_d = np.max(dist)
            if max_d > 0:
                dist /= max_d
            dist = np.power(dist, 1.8)
            w_map = dist[..., np.newaxis].astype(np.float32)

            accum += warped_img * w_map
            weight_sum += w_map
            total_mask = cv2.bitwise_or(total_mask, warped_mask)

            del warped_img, warped_mask, dist, w_map
            gc.collect()

        valid_norm = weight_sum > 1e-5
        accum[valid_norm.squeeze()] /= weight_sum[valid_norm.squeeze()]
        blended_img = np.clip(accum, 0.0, 1.0)
        del weight_sum
        gc.collect()

    # 5.5 Deformación de Arco / Curvatura de Horizonte (Bow deformation)
    if abs(settings.arch_curvature) > 1e-4:
        if progress_callback:
            progress_callback(94, "Aplicando deformación de arco y curvatura de horizonte...")
        blended_img = apply_arch_curvature_deformation(blended_img, settings.arch_curvature)
        if total_mask is not None:
            total_mask = apply_arch_curvature_deformation(total_mask, settings.arch_curvature)
        if 'sky_mask_final_pano' in locals() and sky_mask_final_pano is not None:
            sky_mask_final_pano = (
                apply_arch_curvature_deformation((np.clip(sky_mask_final_pano, 0.0, 1.0) * 255.0).astype(np.uint8), settings.arch_curvature).astype(np.float32) / 255.0
            )

    # 5.6 Capa opcional de Constelaciones y Estrellas Nombradas sobre la proyección panorámica
    annotation_rgba = None
    if (
        getattr(settings, 'annotate_constellations', False)
        and cameras is not None
        and rmats_corr is not None
        and plate_sols
        and pano_anchor_idx < len(plate_sols)
        and plate_sols[pano_anchor_idx] is not None
    ):
        try:
            from core.sky_annotations import project_sky_annotations, render_sky_annotations_rgba

            # Promediar R_icrf_to_world sobre los paneles resueltos compensando descentrado (dcx, dcy)
            pp_vec = np.array([lens_dcx_full / max(1.0, focal_full / scale_canvas), lens_dcy_full / max(1.0, focal_full / scale_canvas), 1.0], dtype=np.float64)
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
            curv_val = float(settings.arch_curvature)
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

            mask_for_annot = sky_mask_final_pano if 'sky_mask_final_pano' in locals() else None
            polylines, labels = project_sky_annotations(
                _pano_proj, canvas_w, canvas_h, sky_mask=mask_for_annot, subdivide_steps=10
            )
            annotation_rgba = render_sky_annotations_rgba(canvas_w, canvas_h, polylines, labels)
        except Exception as e_ann:
            logger.warning(f"No se pudo generar capa de anotaciones en panorámica: {e_ann}")
            annotation_rgba = None

    if 'sky_mask_final_pano' in locals() and sky_mask_final_pano is not None:
        del sky_mask_final_pano

    # -------------------------------------------------------------
    # 6. Recorte Automático de Rectángulo Máximo Inscrito
    # -------------------------------------------------------------
    cropped_img = None
    crop_rect = None

    if settings.auto_crop:
        if progress_callback:
            progress_callback(95, "Calculando rectángulo máximo inscrito (auto-recorte)...")

        # Erosión morfológica de seguridad para eliminar muescas de proyección esférica y peldaños
        ksize = max(15, int(min(canvas_w, canvas_h) * 0.004))
        if ksize % 2 == 0:
            ksize += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        eroded_mask = cv2.erode(total_mask, kernel)

        # Fallback a total_mask si la máscara erosionada resultara excesivamente reducida
        mask_for_crop = eroded_mask if np.count_nonzero(eroded_mask) > 1000 else total_mask

        rx, ry, rw, rh = find_maximum_inscribed_rectangle(mask_for_crop)
        crop_rect = (rx, ry, rw, rh)
        cropped_img = blended_img[ry:ry+rh, rx:rx+rw].copy()

    total_time = time.time() - t0
    logger.info(f"Cosido completado: {len(connected_indices)}/{n} paneles integrados en {total_time:.1f}s.")

    if progress_callback:
        progress_callback(100, f"Panorámica completada en {total_time:.1f}s.")

    msg_prefix = "[Borrador Rápido] " if getattr(settings, 'preview_scale', 1.0) < 1.0 else ""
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
    )



def stack_and_stitch_nightscape_panorama(
    grouped_panels: List[List[str]],
    settings: Optional[PanoramaSettings] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None
) -> PanoramaResult:
    """
    Canalización combinada: apila primero cada grupo de tomas por tesela y luego
    cose las imágenes maestras resultantes en la panorámica final.
    """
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
        is_draft = getattr(settings, 'preview_scale', 1.0) < 1.0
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
                    abort_flag=abort_flag
                )

                master_filename = f"master_panel_{idx:03d}.tif"
                master_filepath = os.path.join(temp_dir, master_filename)
                tifffile.imwrite(master_filepath, stacked_img.astype(np.float32), photometric='rgb')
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

        result = stitch_nightscape_panorama(
            panels_paths=master_paths,
            settings=settings,
            progress_callback=remapped_progress,
            abort_flag=abort_flag,
            panels_metadata=master_metas
        )
        return result

    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass


