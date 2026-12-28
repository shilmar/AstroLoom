"""Homografías, rotación SO(3), astrometría, radiante y clasificación de satélites/esporádicos."""
import os
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.meteors.detection import extract_sky_mask
from core.meteors.models import (
    MeteorCandidate,
    ThreadSafeFrameCache,
    _pkg_attr,
    extract_frame_timestamp,
    load_fast_meteor_frame,
    logger,
)
from core.stacking import get_image_dimensions
from core.panorama import (
    build_star_asterisms,
    extract_bright_stars,
    match_star_asterisms,
)


def is_valid_homography_matrix(H: Optional[np.ndarray]) -> bool:
    """Verifica que la homografía astronómica sea matemáticamente sana, invertible y no degenerada."""
    if H is None or not isinstance(H, np.ndarray) or H.shape != (3, 3):
        return False
    if not np.all(np.isfinite(H)):
        return False
    if abs(H[2, 2]) < 1e-5:
        return False
    try:
        det = float(np.linalg.det(H / H[2, 2]))
        # En rotación estelar celeste real, el determinante está próximo a 1.0.
        # Descartamos planos colapsados a líneas (det ≈ 0) o escalados espurios (det > 10).
        return (0.10 <= abs(det) <= 10.0) and not np.isnan(det)
    except Exception as exc:
        logger.warning(f"Homografía inválida al evaluar determinante: {exc}")
        return False


def compute_frame_homography_to_ref(
    img_target: np.ndarray,
    img_ref: Optional[np.ndarray] = None,
    ref_asterisms: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    scale_factor: float = 1.0,
    ground_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Calcula la matriz homográfica 3x3 de transformación estelar que mapea
    coordenadas de la imagen destino a la imagen maestra de referencia.
    Utiliza asterismos estelares invariantes para máxima solidez nocturna.
    Si ref_asterisms está presente, reutiliza los asterismos precalculados de la referencia.
    Escala la matriz homográfica al espacio de coordenadas nativo si scale_factor != 1.0.
    """
    try:
        if ground_mask is not None:
            sky_t = extract_sky_mask(ground_mask, img_target.shape[:2], erode_px=15)
            if sky_t is not None:
                img_target = img_target * (sky_t[..., None] if img_target.ndim == 3 else sky_t)
            if img_ref is not None:
                sky_r = extract_sky_mask(ground_mask, img_ref.shape[:2], erode_px=15)
                if sky_r is not None:
                    img_ref = img_ref * (sky_r[..., None] if img_ref.ndim == 3 else sky_r)

        pts_target = extract_bright_stars(img_target, max_stars=90)

        feats_ref, quads_ref, pts_ref = (None, None, None)
        if ref_asterisms is not None:
            feats_ref, quads_ref, pts_ref = ref_asterisms
        elif img_ref is not None:
            pts_ref = extract_bright_stars(img_ref, max_stars=90)
            if len(pts_ref) >= 6:
                feats_ref, quads_ref = build_star_asterisms(pts_ref)

        if pts_ref is not None and feats_ref is not None and len(pts_target) >= 6 and len(pts_ref) >= 6:
            feats_tgt, quads_tgt = build_star_asterisms(pts_target)
            m_ref, m_tgt, inliers = match_star_asterisms(
                feats_ref, quads_ref, pts_ref,
                feats_tgt, quads_tgt, pts_target,
                tolerance=0.030, min_votes=2
            )
            if inliers >= 4:
                H_down, _ = cv2.findHomography(m_tgt, m_ref, cv2.RANSAC, 2.5)
                if is_valid_homography_matrix(H_down):
                    if abs(scale_factor - 1.0) > 1e-4:
                        S = np.diag([scale_factor, scale_factor, 1.0])
                        S_inv = np.diag([1.0 / scale_factor, 1.0 / scale_factor, 1.0])
                        H_full = S @ H_down @ S_inv
                        if is_valid_homography_matrix(H_full):
                            return (H_full / H_full[2, 2]).astype(np.float32)
                    return H_down.astype(np.float32)

        # Fallback a detector ORB si asterismos no alcanzaron inliers suficientes
        if img_ref is not None:
            orb = cv2.ORB_create(nfeatures=1500)
            g1 = cv2.cvtColor(img_target, cv2.COLOR_RGB2GRAY) if img_target.ndim == 3 else img_target
            g2 = cv2.cvtColor(img_ref, cv2.COLOR_RGB2GRAY) if img_ref.ndim == 3 else img_ref
            u1 = (np.clip(g1, 0, 1) * 255).astype(np.uint8) if g1.dtype != np.uint8 else g1
            u2 = (np.clip(g2, 0, 1) * 255).astype(np.uint8) if g2.dtype != np.uint8 else g2
            kp1, des1 = orb.detectAndCompute(u1, None)
            kp2, des2 = orb.detectAndCompute(u2, None)
            if des1 is not None and des2 is not None and len(des1) > 8 and len(des2) > 8:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(des1, des2)
                if len(matches) >= 6:
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    H_down, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.5)
                    if is_valid_homography_matrix(H_down):
                        if abs(scale_factor - 1.0) > 1e-4:
                            S = np.diag([scale_factor, scale_factor, 1.0])
                            S_inv = np.diag([1.0 / scale_factor, 1.0 / scale_factor, 1.0])
                            H_full = S @ H_down @ S_inv
                            if is_valid_homography_matrix(H_full):
                                return (H_full / H_full[2, 2]).astype(np.float32)
                        return H_down.astype(np.float32)
    except Exception as exc:
        logger.warning(f"Fallo calculando homografía de fotograma a referencia: {exc}")
    return None


def reproject_candidate_to_ref(
    cand: MeteorCandidate,
    H_to_ref: Optional[np.ndarray]
) -> None:
    """Proyecta los puntos extremos de la traza al sistema de coordenadas de la referencia."""
    if H_to_ref is None:
        cand.reprojected_start = cand.start_pt
        cand.reprojected_end = cand.end_pt
        return

    pts = np.array([[cand.start_pt[0], cand.start_pt[1]],
                    [cand.end_pt[0], cand.end_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H_to_ref)
    cand.reprojected_start = (float(warped[0, 0, 0]), float(warped[0, 0, 1]))
    cand.reprojected_end = (float(warped[1, 0, 0]), float(warped[1, 0, 1]))


def homography_from_so3(
    R_i_to_ref: np.ndarray,
    focal_px: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Convierte una rotación relativa SO(3) y focal en píxeles a homografía 3x3 en coordenadas nativas."""
    if focal_px <= 10.0 or width <= 0 or height <= 0:
        return None
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.array(
        [[1.0 / focal_px, 0.0, -cx / focal_px], [0.0, 1.0 / focal_px, -cy / focal_px], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H = K @ np.asarray(R_i_to_ref, dtype=np.float64) @ K_inv
    if not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-6:
        return None
    H_f32 = (H / H[2, 2]).astype(np.float32)
    return H_f32 if is_valid_homography_matrix(H_f32) else None


def predict_so3_at_timestamp(
    solved_poses: Dict[int, np.ndarray],
    timestamps: Dict[int, float],
    ref_idx: int,
    t_target: float,
) -> Optional[np.ndarray]:
    """
    Estima la rotación relativa R_{t_target -> ref} en SO(3) interpolando la velocidad
    angular sidérea observada entre tomas resueltas para cualquier instante continuo t_target.
    """
    t_ref = timestamps.get(ref_idx, 0.0)
    if t_target <= 0.0 or t_ref <= 0.0 or len(solved_poses) < 2:
        return None

    valid_solved = [i for i in solved_poses if timestamps.get(i, 0.0) > 0.0]
    if len(valid_solved) < 2:
        return None

    anchor_a = ref_idx if ref_idx in valid_solved else min(valid_solved, key=lambda i: abs(i - ref_idx))
    anchor_b = max(valid_solved, key=lambda i: abs(timestamps[i] - timestamps[anchor_a]))
    dt_ab = timestamps[anchor_b] - timestamps[anchor_a]
    if abs(dt_ab) < 1.0:
        return None

    R_a = solved_poses[anchor_a]
    R_b = solved_poses[anchor_b]
    rvec_ab, _ = cv2.Rodrigues(R_a.T @ R_b)
    omega_in_a = rvec_ab.flatten() / dt_ab

    R_target_to_a, _ = cv2.Rodrigues(omega_in_a * (float(t_target) - timestamps[anchor_a]))
    if anchor_a == ref_idx:
        return R_target_to_a
    R_ref_to_a, _ = cv2.Rodrigues(omega_in_a * (t_ref - timestamps[anchor_a]))
    return R_ref_to_a.T @ R_target_to_a


def predict_so3_from_timestamps(
    solved_poses: Dict[int, np.ndarray],
    timestamps: Dict[int, float],
    ref_idx: int,
    target_idx: int,
) -> Optional[np.ndarray]:
    """
    Estima la rotación relativa R_{target -> ref} en SO(3) interpolando la velocidad
    angular sidérea observada entre tomas resueltas usando sus sellos temporales EXIF.
    """
    return predict_so3_at_timestamp(solved_poses, timestamps, ref_idx, timestamps.get(target_idx, 0.0))


def _rotation_from_homography(
    H_to_ref: Optional[np.ndarray],
    focal_px: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Recupera la rotación SO(3) más cercana desde una homografía 3x3 y la focal en píxeles."""
    if focal_px <= 10.0 or width <= 0 or height <= 0 or not is_valid_homography_matrix(H_to_ref):
        return None
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.array(
        [[1.0 / focal_px, 0.0, -cx / focal_px], [0.0, 1.0 / focal_px, -cy / focal_px], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    M = K_inv @ np.asarray(H_to_ref, dtype=np.float64) @ K
    det = float(np.linalg.det(M))
    if not np.isfinite(det) or abs(det) < 1e-8:
        return None
    M /= np.cbrt(abs(det)) * (1.0 if det > 0 else -1.0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R if np.all(np.isfinite(R)) else None


def _is_suspicious_static_homography(
    H: np.ndarray,
    dt_sec: float,
    width: int,
    height: int,
) -> bool:
    """Detecta homografías de fallback enganchadas al suelo estático cuando pasó tiempo suficiente para haber giro celeste."""
    if abs(dt_sec) < 45.0:
        return False
    center = np.array([[[width * 0.5, height * 0.5]]], dtype=np.float32)
    warped = cv2.perspectiveTransform(center, H)[0, 0]
    shift_px = float(np.hypot(warped[0] - center[0, 0, 0], warped[1] - center[0, 0, 1]))
    rot_deg = abs(float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))))
    return shift_px < 1.5 and rot_deg < 0.05


def resolve_meteor_homographies(
    files: List[str],
    ref_idx: int,
    target_indices: List[int],
    frame_cache: Any,
    ref_img_scan: np.ndarray,
    scale_ref: float,
    ref_asterisms: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ground_mask: Optional[np.ndarray] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    astrometry_out: Optional[Dict[str, Any]] = None,
) -> Dict[int, Optional[np.ndarray]]:
    """
    Calcula homografías H_{idx -> ref} de alta precisión combinando:
    1. Plate solving astrométrico (SO(3)) a <=1400 px con focal EXIF y cascada de catálogos.
    2. Interpolación temporal SO(3) vía EXIF DateTimeOriginal para tomas sin solución directa.
    3. Asterismos/ORB directos (con máscara de cielo) y encadenamiento adyacente como fallback.
    Si `astrometry_out` no es None, lo rellena con poses SO(3), focal_px y timestamps de la serie.
    """
    homographies_map: Dict[int, Optional[np.ndarray]] = {ref_idx: np.eye(3, dtype=np.float32)}
    needed = sorted(set(i for i in target_indices if 0 <= i < len(files) and i != ref_idx))
    if not needed and astrometry_out is None:
        return homographies_map

    h_ref_full = int(round(ref_img_scan.shape[0] * scale_ref))
    w_ref_full = int(round(ref_img_scan.shape[1] * scale_ref))
    max_dim_full = max(w_ref_full, h_ref_full)

    # Hint inicial de focal desde EXIF (como en sky_annotations.py)
    focal_px_full: Optional[float] = None
    try:
        from core.panorama import extract_panel_metadata
        meta_ref = extract_panel_metadata(files[ref_idx], 0)
        if meta_ref.focal_length_mm and meta_ref.focal_length_mm > 1.0:
            focal_px_full = float(meta_ref.focal_length_mm) * (max_dim_full / 36.0)
    except Exception as exc:
        logger.debug(f"No se pudo leer distancia focal EXIF de referencia: {exc}")

    # Tier 1: Plate solving offline + interpolación temporal EXIF en SO(3)
    try:
        from core.plate_solver import HAS_RUST_PLATE_SOLVER, get_catalog_path, solve_frame
        is_wide = focal_px_full is not None and (focal_px_full / float(max(1, max_dim_full))) < 1.25
        profiles = ("lite", "standard") if is_wide else ("lite", "standard", "deep")
        cat_paths = []
        if HAS_RUST_PLATE_SOLVER:
            for prof in profiles:
                cp = get_catalog_path(prof)
                if cp and cp not in cat_paths:
                    cat_paths.append(cp)
    except Exception as exc:
        logger.warning(f"Error consultando catálogos del plate solver: {exc}")
        cat_paths = []

    solved_poses: Dict[int, np.ndarray] = {}
    timestamps: Dict[int, float] = dict(astrometry_out.get("timestamps") or {}) if astrometry_out is not None else {}
    _ts_lock = threading.Lock()

    def _get_ts(frame_idx: int) -> float:
        with _ts_lock:
            val = timestamps.get(frame_idx, 0.0)
        if val > 0.0:
            return val
        val = extract_frame_timestamp(files[frame_idx])
        if val > 0.0:
            with _ts_lock:
                timestamps[frame_idx] = val
        return val

    if cat_paths:
        def _solve_idx(frame_i: int, img_s: Optional[np.ndarray] = None, sc: Optional[float] = None):
            nonlocal focal_px_full, cat_paths
            if img_s is None or sc is None:
                img_s, sc = frame_cache.get_or_load(files[frame_i])
            hs, ws = img_s.shape[:2]
            sky_u8 = extract_sky_mask(ground_mask, (hs, ws), erode_px=5)
            sky_f32 = sky_u8.astype(np.float32) if sky_u8 is not None else None

            # Reescalar a <= 1400 px con INTER_AREA para limpiar ruido fino (igual que Revelador)
            scale_work = min(1.0, 1400.0 / float(max(1, ws, hs)))
            if scale_work < 0.99:
                ww = max(64, int(round(ws * scale_work)))
                wh = max(64, int(round(hs * scale_work)))
                work_img = cv2.resize(img_s, (ww, wh), interpolation=cv2.INTER_AREA)
                work_mask = cv2.resize(sky_f32, (ww, wh), interpolation=cv2.INTER_LINEAR) if sky_f32 is not None else None
                sc_to_full = (ws * sc) / float(ww)
            else:
                work_img = img_s
                work_mask = sky_f32
                sc_to_full = sc

            f_hint = (focal_px_full / sc_to_full) if (focal_px_full and sc_to_full > 0) else None
            sol = None
            for cp in cat_paths:
                sol = solve_frame(
                    work_img,
                    sky_mask=work_mask,
                    focal_px_hint=f_hint,
                    catalog_path=cp,
                    scale_to_full=sc_to_full,
                    filepath=files[frame_i],
                )
                if sol is not None:
                    cat_paths = [cp]
                    break

            if sol is not None and "rotation_icrf" in sol:
                solved_poses[frame_i] = np.asarray(sol["rotation_icrf"], dtype=np.float64)
                if sol.get("focal_px", 0.0) > 10.0:
                    focal_px_full = float(sol["focal_px"])
            return sol

        if progress_callback:
            progress_callback(82, "Alineando tomas por Plate Solving astrométrico...")

        _solve_idx(ref_idx, ref_img_scan, scale_ref)
        if ref_idx in solved_poses:
            if len(needed) <= 1:
                for idx in needed:
                    _solve_idx(idx)
            else:
                from concurrent.futures import ThreadPoolExecutor
                from core.config_manager import get_config_val
                from core.work_gate import limit_opencv_threads

                ps_lock = threading.Lock()

                def _solve_worker(idx: int):
                    img_f, sc_f = frame_cache.get_or_load(files[idx])
                    sky_f = extract_sky_mask(ground_mask, img_f.shape[:2], erode_px=15)
                    sol_f = None
                    for cp in cat_paths:
                        sol_f = solve_frame(
                            img_f,
                            sky_mask=sky_f,
                            focal_px_hint=focal_px_full,
                            catalog_path=cp,
                            scale_to_full=sc_f,
                            filepath=files[idx],
                        )
                        if sol_f is not None:
                            break
                    if sol_f is not None and "rotation_icrf" in sol_f:
                        with ps_lock:
                            solved_poses[idx] = np.asarray(sol_f["rotation_icrf"], dtype=np.float64)

                n_ps = min(4, max(1, int(get_config_val("cpu_workers", 4) or 4)), len(needed))
                with limit_opencv_threads(1), ThreadPoolExecutor(max_workers=n_ps) as ex:
                    list(ex.map(_solve_worker, needed))

            for idx in needed:
                if idx in solved_poses and focal_px_full:
                    H_so3 = homography_from_so3(
                        solved_poses[ref_idx].T @ solved_poses[idx],
                        focal_px_full, w_ref_full, h_ref_full,
                    )
                    if H_so3 is not None:
                        homographies_map[idx] = H_so3

            # Si alguna toma falló el plate solving (o se pide astrometría completa), asegurar ≥2 anclas SO(3)
            missing_after_ps = [idx for idx in needed if idx not in homographies_map]
            if focal_px_full and (missing_after_ps or (astrometry_out is not None and len(solved_poses) < 2)):
                if len(solved_poses) == 1 and len(files) >= 2:
                    only_idx = next(iter(solved_poses))
                    far_idx = 0 if only_idx >= len(files) // 2 else (len(files) - 1)
                    if far_idx != only_idx:
                        _solve_idx(far_idx)

                if len(solved_poses) >= 2 and missing_after_ps:
                    ts_indices = set(solved_poses.keys()) | {ref_idx} | set(missing_after_ps)
                    for i in ts_indices:
                        _get_ts(i)
                    for idx in missing_after_ps:
                        R_pred = predict_so3_from_timestamps(solved_poses, timestamps, ref_idx, idx)
                        if R_pred is not None:
                            H_pred = homography_from_so3(R_pred, focal_px_full, w_ref_full, h_ref_full)
                            if H_pred is not None:
                                homographies_map[idx] = H_pred

    # Tier 2: Asterismos / ORB directos contra referencia (enmascarando suelo y rechazando enganches estáticos)
    still_missing = [idx for idx in needed if idx not in homographies_map]
    if still_missing:
        if progress_callback:
            progress_callback(84, "Refinando alineación por asterismos estelares...")
        t_ref = _get_ts(ref_idx)

        def _align_direct(idx: int) -> Tuple[int, Optional[np.ndarray]]:
            curr_img, scale_c = frame_cache.get_or_load(files[idx])
            H_dir = _pkg_attr("compute_frame_homography_to_ref", compute_frame_homography_to_ref)(
                img_target=curr_img,
                img_ref=ref_img_scan,
                ref_asterisms=ref_asterisms,
                scale_factor=scale_c,
                ground_mask=ground_mask,
            )
            if H_dir is not None:
                dt = _get_ts(idx) - t_ref if t_ref > 0 else 0.0
                if not _is_suspicious_static_homography(H_dir, dt, w_ref_full, h_ref_full):
                    return idx, H_dir
            return idx, None

        if len(still_missing) == 1:
            idx0, H0 = _align_direct(still_missing[0])
            if H0 is not None:
                homographies_map[idx0] = H0
        else:
            from concurrent.futures import ThreadPoolExecutor
            from core.config_manager import get_config_val
            from core.work_gate import limit_opencv_threads
            n_workers = min(4, max(1, int(get_config_val("cpu_workers", 4) or 4)))
            with limit_opencv_threads(1), ThreadPoolExecutor(max_workers=min(n_workers, len(still_missing))) as ex:
                for idx_res, H_res in ex.map(_align_direct, still_missing):
                    if H_res is not None:
                        homographies_map[idx_res] = H_res

    # Tier 3: Encadenamiento adyacente (idx -> idx±1 -> ... -> ref_idx) para series largas sin solape directo
    still_missing = [idx for idx in needed if idx not in homographies_map]
    if still_missing:
        adj_cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        pairs_needed: List[Tuple[int, int]] = []
        seen_pairs = set()
        for idx in still_missing:
            step = 1 if idx < ref_idx else -1
            cur = idx
            while cur != ref_idx:
                nxt = cur + step
                if (cur, nxt) not in seen_pairs:
                    seen_pairs.add((cur, nxt))
                    pairs_needed.append((cur, nxt))
                if homographies_map.get(nxt) is not None:
                    break
                cur = nxt

        if len(pairs_needed) > 1:
            def _compute_adj(pair: Tuple[int, int]) -> Tuple[Tuple[int, int], Optional[np.ndarray]]:
                c, nx = pair
                img_cur, sc_cur = frame_cache.get_or_load(files[c])
                img_nxt, _ = frame_cache.get_or_load(files[nx])
                return pair, _pkg_attr("compute_frame_homography_to_ref", compute_frame_homography_to_ref)(
                    img_target=img_cur, img_ref=img_nxt, scale_factor=sc_cur, ground_mask=ground_mask,
                )

            from concurrent.futures import ThreadPoolExecutor
            from core.config_manager import get_config_val
            from core.work_gate import limit_opencv_threads
            n_workers = min(4, max(1, int(get_config_val("cpu_workers", 4) or 4)))
            with limit_opencv_threads(1), ThreadPoolExecutor(max_workers=min(n_workers, len(pairs_needed))) as ex:
                for pair, H_step in ex.map(_compute_adj, pairs_needed):
                    adj_cache[pair] = H_step

        for idx in still_missing:
            step = 1 if idx < ref_idx else -1
            H_acc = np.eye(3, dtype=np.float64)
            ok = True
            cur = idx
            while cur != ref_idx:
                nxt = cur + step
                if (cur, nxt) not in adj_cache:
                    img_cur, sc_cur = frame_cache.get_or_load(files[cur])
                    img_nxt, _ = frame_cache.get_or_load(files[nxt])
                    adj_cache[(cur, nxt)] = _pkg_attr("compute_frame_homography_to_ref", compute_frame_homography_to_ref)(
                        img_target=img_cur, img_ref=img_nxt, scale_factor=sc_cur, ground_mask=ground_mask,
                    )
                H_step = adj_cache[(cur, nxt)]
                if H_step is None:
                    ok = False
                    break
                H_acc = H_step.astype(np.float64) @ H_acc
                if nxt in homographies_map and homographies_map[nxt] is not None:
                    H_acc = homographies_map[nxt].astype(np.float64) @ H_acc
                    break
                cur = nxt
            if ok and abs(H_acc[2, 2]) > 1e-6:
                H_f32 = (H_acc / H_acc[2, 2]).astype(np.float32)
                if is_valid_homography_matrix(H_f32):
                    homographies_map[idx] = H_f32

    if astrometry_out is not None:
        for i in range(len(files)):
            _get_ts(i)

        # Fallback sin plate-solving: recuperar SO(3) desde homografías Tier 2/3 y focal EXIF
        if len(solved_poses) < 2 and focal_px_full:
            t_ref_val = timestamps.get(ref_idx, 0.0)
            cand_indices = [
                k for k, H_k in homographies_map.items()
                if k != ref_idx and H_k is not None and abs(timestamps.get(k, 0.0) - t_ref_val) >= 1.0
            ]
            if not cand_indices and len(files) >= 2:
                far_idx = 0 if ref_idx >= len(files) // 2 else (len(files) - 1)
                if far_idx != ref_idx and abs(timestamps.get(far_idx, 0.0) - t_ref_val) >= 1.0:
                    img_far, sc_far = frame_cache.get_or_load(files[far_idx])
                    H_far = _pkg_attr("compute_frame_homography_to_ref", compute_frame_homography_to_ref)(
                        img_target=img_far, img_ref=ref_img_scan, ref_asterisms=ref_asterisms,
                        scale_factor=sc_far, ground_mask=ground_mask,
                    )
                    if H_far is not None and not _is_suspicious_static_homography(
                        H_far, timestamps[far_idx] - t_ref_val, w_ref_full, h_ref_full
                    ):
                        homographies_map[far_idx] = H_far
                        cand_indices = [far_idx]

            if cand_indices:
                best_k = max(cand_indices, key=lambda k: abs(timestamps.get(k, 0.0) - t_ref_val))
                R_best = _rotation_from_homography(homographies_map[best_k], focal_px_full, w_ref_full, h_ref_full)
                if R_best is not None:
                    solved_poses[ref_idx] = np.eye(3, dtype=np.float64)
                    solved_poses[best_k] = R_best

        astrometry_out["solved_poses"] = solved_poses
        astrometry_out["focal_px"] = focal_px_full
        astrometry_out["timestamps"] = timestamps
        astrometry_out["ref_idx"] = ref_idx
        astrometry_out["size_full"] = (w_ref_full, h_ref_full)

    return homographies_map


def build_astrometry_from_homographies(
    files: List[str],
    ref_idx: int,
    homographies_map: Dict[int, Optional[np.ndarray]],
    size_full: Optional[Tuple[int, int]] = None,
    timestamps_hint: Optional[Dict[int, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Reconstruye estado astrométrico SO(3) desde homografías ya calculadas, EXIF focal y timestamps (sesiones legacy)."""
    if not files or not (0 <= ref_idx < len(files)) or not homographies_map:
        return None
    if size_full is None:
        try:
            h_f, w_f = get_image_dimensions(files[ref_idx])
            size_full = (int(w_f), int(h_f))
        except Exception as exc:
            logger.warning(f"No se pudieron leer dimensiones de '{files[ref_idx]}': {exc}")
            return None
    w_full, h_full = int(size_full[0]), int(size_full[1])
    max_dim = max(w_full, h_full)
    focal_px: Optional[float] = None
    try:
        from core.panorama import extract_panel_metadata
        meta_ref = extract_panel_metadata(files[ref_idx], 0)
        if meta_ref.focal_length_mm and meta_ref.focal_length_mm > 1.0:
            focal_px = float(meta_ref.focal_length_mm) * (max_dim / 36.0)
    except Exception as exc:
        logger.debug(f"No se pudo leer distancia focal EXIF al reconstruir astrometría: {exc}")
    if not focal_px:
        return None

    timestamps: Dict[int, float] = dict(timestamps_hint or {})
    for i in range(len(files)):
        if i not in timestamps or timestamps[i] <= 0.0:
            timestamps[i] = extract_frame_timestamp(files[i])

    t_ref = timestamps.get(ref_idx, 0.0)
    cand_indices = [
        k for k, H_k in homographies_map.items()
        if k != ref_idx and H_k is not None and abs(timestamps.get(k, 0.0) - t_ref) >= 1.0
    ]
    if not cand_indices:
        return None
    best_k = max(cand_indices, key=lambda k: abs(timestamps.get(k, 0.0) - t_ref))
    R_best = _rotation_from_homography(homographies_map[best_k], focal_px, w_full, h_full)
    if R_best is None:
        return None

    return {
        "solved_poses": {ref_idx: np.eye(3, dtype=np.float64), best_k: R_best},
        "focal_px": focal_px,
        "timestamps": timestamps,
        "ref_idx": ref_idx,
        "size_full": (w_full, h_full),
    }


def rebase_meteor_homographies(
    files: List[str],
    old_ref_idx: int,
    new_ref_idx: int,
    homographies_map: Dict[int, Optional[np.ndarray]],
    candidates: List[MeteorCandidate],
    ground_mask: Optional[np.ndarray] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    lens_config: Optional[Dict[str, Any]] = None,
) -> Dict[int, Optional[np.ndarray]]:
    """
    Reproyecta un mapa de homografías existente desde `old_ref_idx` hacia `new_ref_idx`
    sin necesidad de reescanear las trazas, actualizando `reprojected_start/end`.
    """
    if old_ref_idx == new_ref_idx or not (0 <= new_ref_idx < len(files)):
        return homographies_map

    if progress_callback:
        progress_callback(5, f"Reproyectando alineación hacia nueva referencia ({os.path.basename(files[new_ref_idx])})...")

    new_ref_img, scale_new = _pkg_attr("load_fast_meteor_frame", load_fast_meteor_frame)(files[new_ref_idx])
    if lens_config is not None:
        from core.lens_profiles import apply_lens_correction_to_frame
        new_ref_img = apply_lens_correction_to_frame(new_ref_img, lens_config)
    frame_cache = ThreadSafeFrameCache(max_items=8, lens_config=lens_config)
    new_map: Dict[int, Optional[np.ndarray]] = {new_ref_idx: np.eye(3, dtype=np.float32)}

    if 0 <= old_ref_idx < len(files):
        pair_map = _pkg_attr("resolve_meteor_homographies", resolve_meteor_homographies)(
            files=files,
            ref_idx=new_ref_idx,
            target_indices=[old_ref_idx],
            frame_cache=frame_cache,
            ref_img_scan=new_ref_img,
            scale_ref=scale_new,
            ground_mask=ground_mask,
            progress_callback=progress_callback,
        )
        H_old_to_new = pair_map.get(old_ref_idx)
        if H_old_to_new is not None:
            H_o2n = H_old_to_new.astype(np.float64)
            for idx, H_i_to_old in homographies_map.items():
                if idx == new_ref_idx or H_i_to_old is None:
                    continue
                H_comp = H_o2n @ H_i_to_old.astype(np.float64)
                if abs(H_comp[2, 2]) > 1e-6:
                    H_f32 = (H_comp / H_comp[2, 2]).astype(np.float32)
                    if is_valid_homography_matrix(H_f32):
                        new_map[idx] = H_f32

    missing_indices = sorted(set(c.frame_index for c in candidates if c.frame_index not in new_map))
    if missing_indices:
        direct_map = _pkg_attr("resolve_meteor_homographies", resolve_meteor_homographies)(
            files=files,
            ref_idx=new_ref_idx,
            target_indices=missing_indices,
            frame_cache=frame_cache,
            ref_img_scan=new_ref_img,
            scale_ref=scale_new,
            ground_mask=ground_mask,
            progress_callback=progress_callback,
        )
        for idx in missing_indices:
            if direct_map.get(idx) is not None:
                new_map[idx] = direct_map[idx]

    for c in candidates:
        reproject_candidate_to_ref(c, new_map.get(c.frame_index))

    return new_map


def compute_virtual_time_homographies(
    astrometry: Optional[Dict[str, Any]],
    homographies_map: Dict[int, Optional[np.ndarray]],
    target_ts: float,
    base_ts: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Dict[int, Optional[np.ndarray]]]:
    """
    Calcula las homografías para un instante continuo `target_ts`:
    - `H_base_to_t`: mapea el cielo desde `base_ts` (o `t_ref` si es None) al instante `target_ts`.
    - `out_map`: mapa `H_{i -> t} = H_{ref -> t} @ H_{i -> ref}` para cada frame de meteoros.
    """
    if not astrometry:
        return None, dict(homographies_map)

    solved_poses = astrometry.get("solved_poses") or {}
    timestamps = astrometry.get("timestamps") or {}
    ref_idx = astrometry.get("ref_idx")
    focal_px = astrometry.get("focal_px")
    size_full = astrometry.get("size_full")
    if ref_idx is None or not focal_px or not size_full or len(solved_poses) < 2:
        return None, dict(homographies_map)

    w_full, h_full = int(size_full[0]), int(size_full[1])
    R_t_to_ref = predict_so3_at_timestamp(solved_poses, timestamps, int(ref_idx), float(target_ts))
    if R_t_to_ref is None:
        return None, dict(homographies_map)

    R_ref_to_t = R_t_to_ref.T
    H_ref_to_t = homography_from_so3(R_ref_to_t, float(focal_px), w_full, h_full)
    if H_ref_to_t is None:
        return None, dict(homographies_map)

    if base_ts is not None:
        R_base_to_ref = predict_so3_at_timestamp(solved_poses, timestamps, int(ref_idx), float(base_ts))
        if R_base_to_ref is None:
            return None, dict(homographies_map)
        H_base_to_t = homography_from_so3(R_ref_to_t @ R_base_to_ref, float(focal_px), w_full, h_full)
    else:
        H_base_to_t = H_ref_to_t

    H_r2t_f64 = H_ref_to_t.astype(np.float64)
    out_map: Dict[int, Optional[np.ndarray]] = {}
    for idx, H_i_to_ref in homographies_map.items():
        if H_i_to_ref is None:
            out_map[idx] = H_ref_to_t if idx == ref_idx else None
            continue
        H_comp = H_r2t_f64 @ H_i_to_ref.astype(np.float64)
        if abs(H_comp[2, 2]) > 1e-6:
            H_f32 = (H_comp / H_comp[2, 2]).astype(np.float32)
            out_map[idx] = H_f32 if is_valid_homography_matrix(H_f32) else None
        else:
            out_map[idx] = None
    if ref_idx not in out_map:
        out_map[int(ref_idx)] = H_ref_to_t

    return H_base_to_t, out_map


def estimate_radiant_intersection(
    candidates: List[MeteorCandidate],
    canvas_shape: Tuple[int, int]
) -> Optional[Tuple[float, float]]:
    """
    Encuentra el punto radiante celeste (x_R, y_R) óptimo mediante mínimos cuadrados
    ortogonales, intersecando las rectas proyectadas hacia atrás de los meteoros confirmados.
    """
    active = [c for c in candidates if c.is_meteor and not c.is_airplane and not c.is_satellite]
    if len(active) < 2:
        return None

    A_mat = []
    B_vec = []

    for c in active:
        p1 = c.reprojected_start or c.start_pt
        p2 = c.reprojected_end or c.end_pt

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = np.hypot(dx, dy)
        if length < 5.0:
            continue

        # Ecuación de la recta: A*x + B*y = C
        # Normalizada: nx*x + ny*y = d
        nx = -dy / length
        ny = dx / length
        d = nx * p1[0] + ny * p1[1]

        A_mat.append([nx, ny])
        B_vec.append(d)

    if len(A_mat) < 2:
        return None

    A = np.array(A_mat, dtype=np.float64)
    B = np.array(B_vec, dtype=np.float64)

    try:
        # Resolver por mínimos cuadrados (A * [x, y]^T = B)
        sol, residuals, rank, s = np.linalg.lstsq(A, B, rcond=None)
        rx, ry = float(sol[0]), float(sol[1])

        # Verificar si el radiante cae dentro de un radio razonable del encuadre
        h, w = canvas_shape[:2]
        if -w <= rx <= 2 * w and -h <= ry <= 2 * h:
            return (rx, ry)
    except Exception as exc:
        logger.debug(f"Fallo estimando punto radiante: {exc}")

    return None


def refine_satellite_classifications(
    candidates: List[MeteorCandidate],
    filter_satellites: bool = True
) -> None:
    """
    Refina la clasificación de satélites mediante dos leyes físicas de alta certidumbre:
    1. Persistencia orbital multicuadro (Propuesta 2): Identifica satélites que recorren
       la misma trayectoria colineal a lo largo de 2 o 3 tomas consecutivas.
    2. Cruces de trazas en el mismo fotograma (Propuesta 3A): Los meteoros no se intersectan
       en la misma exposición; las trazas cruzadas corresponden a satélites o aviones.
    """
    if not candidates:
        return

    n = len(candidates)

    # 1. Persistencia cinemática inter-fotograma (tomas consecutivas t y t+1 / t+2)
    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = candidates[i], candidates[j]
            if abs(c1.frame_index - c2.frame_index) in (1, 2):
                if c1.length_px >= 35.0 and c2.length_px >= 35.0:
                    ang_diff = abs(c1.angle_deg - c2.angle_deg)
                    if ang_diff > 90.0:
                        ang_diff = 180.0 - ang_diff
                    if ang_diff <= 4.5:
                        p1, p2 = c1.start_pt, c1.end_pt
                        dx = p2[0] - p1[0]
                        dy = p2[1] - p1[1]
                        L = float(np.hypot(dx, dy))
                        if L > 1e-4:
                            mb = ((c2.start_pt[0] + c2.end_pt[0]) / 2.0, (c2.start_pt[1] + c2.end_pt[1]) / 2.0)
                            d_perp = abs(dy * mb[0] - dx * mb[1] + p2[0] * p1[1] - p2[1] * p1[0]) / L
                            if d_perp <= 20.0:
                                if c1.is_airplane or c2.is_airplane:
                                    c1.is_airplane = True
                                    c2.is_airplane = True
                                    c1.is_satellite = False
                                    c2.is_satellite = False
                                else:
                                    c1.is_satellite = True
                                    c2.is_satellite = True
                                if filter_satellites:
                                    c1.is_meteor = False
                                    c2.is_meteor = False
                                c1.confidence_score = 0.20
                                c2.confidence_score = 0.20

    # 2. Cruces espaciales dentro del mismo fotograma (forma de X / intersección orbital)
    by_frame: Dict[int, List[MeteorCandidate]] = {}
    for c in candidates:
        by_frame.setdefault(c.frame_index, []).append(c)

    for f_idx, f_cands in by_frame.items():
        nf = len(f_cands)
        for i in range(nf):
            for j in range(i + 1, nf):
                c1, c2 = f_cands[i], f_cands[j]
                if c1.length_px >= 35.0 and c2.length_px >= 35.0:
                    ang_diff = abs(c1.angle_deg - c2.angle_deg)
                    if ang_diff > 90.0:
                        ang_diff = 180.0 - ang_diff
                    if 15.0 <= ang_diff <= 165.0:
                        p1, p2 = c1.start_pt, c1.end_pt
                        q1, q2 = c2.start_pt, c2.end_pt
                        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
                        dx2, dy2 = q2[0] - q1[0], q2[1] - q1[1]
                        a1, b1 = -dy1, dx1
                        c_val1 = -dy1 * p1[0] + dx1 * p1[1]
                        a2, b2 = -dy2, dx2
                        c_val2 = -dy2 * q1[0] + dx2 * q1[1]
                        det = a1 * b2 - a2 * b1
                        if abs(det) > 1e-6:
                            xi = (c_val1 * b2 - c_val2 * b1) / det
                            yi = (a1 * c_val2 - a2 * c_val1) / det
                            l1_sq = dx1 * dx1 + dy1 * dy1
                            l2_sq = dx2 * dx2 + dy2 * dy2
                            t1 = np.clip(((xi - p1[0]) * dx1 + (yi - p1[1]) * dy1) / l1_sq, 0.0, 1.0)
                            dist1 = float(np.hypot(xi - (p1[0] + t1 * dx1), yi - (p1[1] + t1 * dy1)))
                            t2 = np.clip(((xi - q1[0]) * dx2 + (yi - q1[1]) * dy2) / l2_sq, 0.0, 1.0)
                            dist2 = float(np.hypot(xi - (q1[0] + t2 * dx2), yi - (q1[1] + t2 * dy2)))
                            if dist1 <= 200.0 and dist2 <= 200.0:
                                if c1.is_airplane or c2.is_airplane:
                                    c1.is_airplane = True
                                    c2.is_airplane = True
                                    c1.is_satellite = False
                                    c2.is_satellite = False
                                else:
                                    c1.is_satellite = True
                                    c2.is_satellite = True
                                if filter_satellites:
                                    c1.is_meteor = False
                                    c2.is_meteor = False
                                c1.confidence_score = 0.20
                                c2.confidence_score = 0.20


def classify_sporadics(
    candidates: List[MeteorCandidate],
    radiant_pt: Tuple[float, float],
    tolerance_deg: float = 7.0
) -> None:
    """
    Calcula la divergencia angular de cada meteoro respecto al radiante y marca
    como 'esporádico' a aquellos cuya prolongación no converge al punto de fuga.
    """
    rx, ry = radiant_pt
    for c in candidates:
        if not c.is_meteor:
            continue

        p1 = c.reprojected_start or c.start_pt
        p2 = c.reprojected_end or c.end_pt

        # Vector de la traza
        v_trace = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float32)
        norm_t = np.linalg.norm(v_trace)
        if norm_t < 1e-4:
            continue
        v_trace /= norm_t

        # Centro del meteoro
        mx = 0.5 * (p1[0] + p2[0])
        my = 0.5 * (p1[1] + p2[1])

        # Vector desde el radiante hacia el meteoro
        v_rad = np.array([mx - rx, my - ry], dtype=np.float32)
        dist_rad = np.linalg.norm(v_rad)
        c.dist_to_radiant_px = float(dist_rad)

        if dist_rad < 1e-4:
            c.divergence_angle_deg = 0.0
            c.is_sporadic = False
            continue

        v_rad /= dist_rad

        # Ángulo entre el vector del radiante y la dirección del meteoro
        cos_ang = float(np.clip(np.dot(v_rad, v_trace), -1.0, 1.0))
        # El meteoro puede estar orientado de p1 a p2 o viceversa, evaluar ambas direcciones
        ang1 = float(np.degrees(np.arccos(cos_ang)))
        ang2 = abs(180.0 - ang1)
        divergence = min(ang1, ang2)

        c.divergence_angle_deg = divergence
        c.is_sporadic = (divergence > tolerance_deg)
