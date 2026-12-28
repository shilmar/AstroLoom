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

import logging
from typing import Optional, List, Tuple, Dict, Any, Callable

import cv2
import numpy as np

logger = logging.getLogger("AstroLoom.Panorámicas")

import astroloom_rs

HAS_RUST = True




def extract_bright_stars(
    image: np.ndarray,
    max_stars: int = 70,
    min_distance: int = 12
) -> np.ndarray:
    """
    Detecta y extrae centroides subpíxel de las estrellas más brillantes.
    Aísla fuentes puntuales mediante filtrado morfológico Top-Hat y suprime
    nebulosas, gradientes y paisaje terrestre.
    Retorna un array (N, 2) de coordenadas [x, y].
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    if gray.dtype != np.uint8:
        gray_u8 = (np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        gray_u8 = gray

    k_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tophat = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, k_tophat)

    p_thresh = max(18, int(np.percentile(tophat, 98.8)))
    _, thresh_img = cv2.threshold(tophat, p_thresh, 255, cv2.THRESH_TOZERO)

    dil = cv2.dilate(thresh_img, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    peaks = (thresh_img == dil) & (thresh_img > 0)
    ys, xs = np.where(peaks)

    if len(xs) < 4:
        p_thresh = max(10, int(np.percentile(tophat, 97.0)))
        _, thresh_img = cv2.threshold(tophat, p_thresh, 255, cv2.THRESH_TOZERO)
        dil = cv2.dilate(thresh_img, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        peaks = (thresh_img == dil) & (thresh_img > 0)
        ys, xs = np.where(peaks)
        if len(xs) < 4:
            return np.empty((0, 2), dtype=np.float32)

    intensities = tophat[ys, xs]
    sort_idx = np.argsort(intensities)[::-1]
    xs, ys = xs[sort_idx], ys[sort_idx]

    selected = []
    min_dist_sq = min_distance * min_distance
    for x, y in zip(xs, ys):
        too_close = False
        for sx, sy in selected:
            if (x - sx) ** 2 + (y - sy) ** 2 < min_dist_sq:
                too_close = True
                break
        if not too_close:
            selected.append((float(x), float(y)))
            if len(selected) >= max_stars:
                break

    if len(selected) < 4:
        return np.empty((0, 2), dtype=np.float32)

    pts = np.array(selected, dtype=np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray_u8, pts, (3, 3), (-1, -1), criteria)
    return refined.reshape(-1, 2)


def build_star_asterisms(
    pts: np.ndarray,
    k_neighbors: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construye asterismos de 4 estrellas (quads) normalizados respecto a la base de
    máxima separación, invariantes a escala, traslación y rotación 2D.
    Retorna (features (M, 4), quads (M, 4) int32 con índices en pts).
    """
    if len(pts) < 4:
        return np.empty((0, 4), dtype=np.float32), np.empty((0, 4), dtype=np.int32)

    pts_c = np.ascontiguousarray(pts, dtype=np.float32)
    feats, quads_arr = astroloom_rs.build_star_asterisms_rs(pts_c, k_neighbors)
    return feats, np.ascontiguousarray(quads_arr, dtype=np.int32)


def match_star_asterisms(
    feats1: np.ndarray,
    quads1: List[Tuple[int, int, int, int]],
    pts1: np.ndarray,
    feats2: np.ndarray,
    quads2: List[Tuple[int, int, int, int]],
    pts2: np.ndarray,
    tolerance: float = 0.020,
    min_votes: int = 2
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Empareja asterismos de 4 estrellas entre dos paneles mediante árbol k-d en Rust
    y verifica correspondencias con RANSAC rígido/afín.
    """
    if len(feats1) == 0 or len(feats2) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), 0

    quads1_arr = np.ascontiguousarray(quads1, dtype=np.int32)
    quads2_arr = np.ascontiguousarray(quads2, dtype=np.int32)
    feats1_c = np.ascontiguousarray(feats1, dtype=np.float32)
    feats2_c = np.ascontiguousarray(feats2, dtype=np.float32)
    m1, m2 = astroloom_rs.match_star_asterisms_rs(
        feats1_c, quads1_arr, feats2_c, quads2_arr, float(tolerance), int(min_votes)
    )
    if len(m1) < 4:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), 0
    pts1_m = pts1[m1]
    pts2_m = pts2[m2]
    M, inliers = cv2.estimateAffinePartial2D(pts2_m, pts1_m, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if inliers is None or np.sum(inliers) < 4:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), 0
    inl_mask = inliers.ravel() > 0
    return pts1_m[inl_mask], pts2_m[inl_mask], int(np.sum(inl_mask))


def estimate_camera_rotation_from_stars(
    pts1: np.ndarray,
    pts2: np.ndarray,
    w: int,
    h: int,
    focal_px: float
) -> Tuple[Optional[np.ndarray], int]:
    """
    Estima la matriz de rotación 3D en SO(3) entre dos cámaras utilizando los rayos unitarios
    de las estrellas emparejadas sobre la esfera celeste (descomposición SVD de Kabsch-Umeyama).
    Resuelve: ray_1 ≈ R_2_to_1 @ ray_2.
    Retorna (R_2_to_1, num_inliers).
    """
    if len(pts1) < 4 or len(pts2) < 4:
        return None, 0

    r1 = np.column_stack([pts1[:, 0] - w / 2.0, pts1[:, 1] - h / 2.0, np.full(len(pts1), focal_px)])
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)

    r2 = np.column_stack([pts2[:, 0] - w / 2.0, pts2[:, 1] - h / 2.0, np.full(len(pts2), focal_px)])
    r2 /= np.linalg.norm(r2, axis=1, keepdims=True)

    H = r1.T @ r2
    U, S, Vt = np.linalg.svd(H)
    R_est = U @ Vt
    if np.linalg.det(R_est) < 0:
        U[:, -1] *= -1
        R_est = U @ Vt

    dots = np.sum(r1 * (r2 @ R_est.T), axis=1)
    angles = np.arccos(np.clip(dots, -1.0, 1.0))
    inliers = angles < np.radians(1.2)
    n_inliers = int(np.sum(inliers))

    if n_inliers < 4:
        return None, 0

    if n_inliers < len(pts1):
        H_clean = r1[inliers].T @ r2[inliers]
        U, S, Vt = np.linalg.svd(H_clean)
        R_est = U @ Vt
        if np.linalg.det(R_est) < 0:
            U[:, -1] *= -1
            R_est = U @ Vt

    return R_est, n_inliers


def _find_reachable_nodes(start_node: int, edges: Dict[Tuple[int, int], Any]) -> set:
    """Retorna el conjunto de nodos alcanzables desde start_node en el grafo de aristas."""
    visited = {start_node}
    queue = [start_node]
    while queue:
        curr = queue.pop(0)
        for (s, d) in edges.keys():
            if s == curr and d not in visited:
                visited.add(d)
                queue.append(d)
    return visited


def _level_and_center_rotations(
    rmats: List[np.ndarray],
    level_horizon: bool = True,
    half_fov_v_rad: float = 0.65,
    max_elev_deg: float = 76.0,
) -> List[np.ndarray]:
    """
    Nivela el horizonte astronómico/terrestre y centra el barrido en yaw = 0 sobre SO(3).
    Nota: OpenCV PyRotationWarper proyecta p_world = R @ p_cam, por lo que toda rotación
    global de la esfera panorámica DEBE multiplicarse por la izquierda (R_global @ R_i)
    para preservar intacta la alineación relativa entre paneles.
    """
    n = len(rmats)
    if n < 1:
        return []
    try:
        R_step = [r.astype(np.float64) for r in rmats]

        if level_horizon and n >= 2:
            horiz_vecs = []
            cam_ups = []
            opts = [r @ np.array([0.0, 0.0, 1.0]) for r in R_step]
            for r in R_step:
                horiz_vecs.append(r @ np.array([1.0, 0.0, 0.0]))
                cam_ups.append(r @ np.array([0.0, -1.0, 0.0]))
            for i in range(n - 1):
                dz = opts[i + 1] - opts[i]
                nrm = np.linalg.norm(dz)
                if nrm > 1e-4:
                    horiz_vecs.append(dz / nrm)

            if len(horiz_vecs) >= 2:
                _, _, Vt = np.linalg.svd(np.asarray(horiz_vecs, dtype=np.float64))
                zenith = Vt[-1] / max(1e-12, float(np.linalg.norm(Vt[-1])))
                if np.dot(zenith, np.mean(cam_ups, axis=0)) < 0.0:
                    zenith = -zenith

                target_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
                v_rot = np.cross(zenith, target_up)
                sin_a = float(np.linalg.norm(v_rot))
                cos_a = float(np.clip(np.dot(zenith, target_up), -1.0, 1.0))
                if sin_a > 1e-6:
                    k = v_rot / sin_a
                    K_mat = np.array(
                        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
                        dtype=np.float64,
                    )
                    R_align = np.eye(3, dtype=np.float64) + sin_a * K_mat + (1.0 - cos_a) * (K_mat @ K_mat)
                    R_step = [R_align @ r for r in R_step]

        # Centrar acimut medio en yaw = 0 (+Z) para no cruzar la costura ±180° de la esfera
        opts_lvl = [r @ np.array([0.0, 0.0, 1.0]) for r in R_step]
        mean_xz = np.mean([[o[0], o[2]] for o in opts_lvl], axis=0)
        if np.hypot(mean_xz[0], mean_xz[1]) > 1e-5:
            yaw_mid = float(np.arctan2(mean_xz[0], mean_xz[1]))
            cy, sy = np.cos(-yaw_mid), np.sin(-yaw_mid)
            R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
            R_step = [R_yaw @ r for r in R_step]

        # Guardia polar: evitar que bordes superiores rocen el polo ±90° en proyección esférica
        opts_centered = [r @ np.array([0.0, 0.0, 1.0]) for r in R_step]
        elevs = [float(np.arcsin(np.clip(-o[1], -1.0, 1.0))) for o in opts_centered]
        max_lim = np.radians(max_elev_deg)
        max_top = max(elevs) + half_fov_v_rad
        min_bot = min(elevs) - half_fov_v_rad
        if max_top > max_lim:
            pitch_down = min(max_top - max_lim, max(0.0, 0.5 * (max_top + min_bot)))
            if pitch_down > 1e-4:
                cp, sp = np.cos(-pitch_down), np.sin(-pitch_down)
                R_p = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
                R_step = [R_p @ r for r in R_step]
        elif min_bot < -max_lim:
            pitch_up = min(-max_lim - min_bot, max(0.0, -0.5 * (max_top + min_bot)))
            if pitch_up > 1e-4:
                cp, sp = np.cos(pitch_up), np.sin(pitch_up)
                R_p = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
                R_step = [R_p @ r for r in R_step]

        return [r.astype(np.float32) for r in R_step]
    except Exception:
        return [r.astype(np.float32) for r in rmats]


def _unproject_radtan_rays(
    px: np.ndarray,
    py: np.ndarray,
    focal: float,
    k1: float,
    k2: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Desproyecta coordenadas de píxel a rayos unitarios 3D invirtiendo distorsión radial (k1, k2)."""
    dx = (px - cx) * (1.0 / focal)
    dy = (py - cy) * (1.0 / focal)
    rd = np.hypot(dx, dy)
    ru = rd.copy()
    for _ in range(4):
        r2 = ru * ru
        r4 = r2 * r2
        f_val = ru * (1.0 + k1 * r2 + k2 * r4) - rd
        df = np.maximum(1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4, 1e-6)
        ru = ru - f_val / df
    scale = np.where(rd > 1e-9, ru / np.maximum(rd, 1e-9), 1.0)
    vx = dx * scale
    vy = dy * scale
    inv_norm = 1.0 / np.sqrt(vx * vx + vy * vy + 1.0)
    return np.stack([vx * inv_norm, vy * inv_norm, inv_norm], axis=-1)


def _refine_astro_camera_rig(
    R_init: List[np.ndarray],
    pair_matches: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
    full_w: int,
    full_h: int,
    f_init: float,
    k1_init: float = 0.0,
    anchor_idx: Optional[int] = None,
    lock_radial_distortion: bool = False,
) -> Tuple[List[np.ndarray], float, float, float, float, float]:
    """
    Ajuste de haces conjunto (Bundle Adjustment) sobre la esfera celeste:
    optimiza simultáneamente las rotaciones 3D SO(3) de todos los paneles y los
    parámetros intrínsecos compartidos de la lente (focal, k1, k2, dcx, dcy).
    """
    n = len(R_init)
    if anchor_idx is None:
        anchor_idx = n // 2
    r_ref = R_init[anchor_idx].astype(np.float64)
    R_norm = [r_ref.T @ r.astype(np.float64) for r in R_init]

    if not pair_matches:
        return R_norm, float(f_init), float(k1_init), 0.0, 0.0, 0.0

    p_i_list, p_j_list, xa_l, ya_l, xb_l, yb_l, w_l = [], [], [], [], [], [], []
    for i, j, pts_a, pts_b, weights in pair_matches:
        m = len(pts_a)
        if m == 0:
            continue
        p_i_list.append(np.full(m, i, dtype=np.int32))
        p_j_list.append(np.full(m, j, dtype=np.int32))
        xa_l.append(pts_a[:, 0])
        ya_l.append(pts_a[:, 1])
        xb_l.append(pts_b[:, 0])
        yb_l.append(pts_b[:, 1])
        w_l.append(weights)

    if not p_i_list:
        return R_norm, float(f_init), float(k1_init), 0.0, 0.0, 0.0

    p_i = np.concatenate(p_i_list)
    p_j = np.concatenate(p_j_list)
    xa = np.concatenate(xa_l).astype(np.float64)
    ya = np.concatenate(ya_l).astype(np.float64)
    xb = np.concatenate(xb_l).astype(np.float64)
    yb = np.concatenate(yb_l).astype(np.float64)
    sqrt_w = np.sqrt(np.clip(np.concatenate(w_l).astype(np.float64), 0.05, 1.0))

    if len(xa) < 6:
        return R_norm, float(f_init), float(k1_init), 0.0, 0.0, 0.0

    try:
        try:
            import astroloom_rs
            if hasattr(astroloom_rs, "refine_astro_camera_rig_rs"):
                r_stack = np.ascontiguousarray(np.asarray(R_norm, dtype=np.float64))
                r_out_arr, f_out, k1_out, k2_out, dcx_out, dcy_out = astroloom_rs.refine_astro_camera_rig_rs(
                    r_stack,
                    np.ascontiguousarray(p_i, dtype=np.int32),
                    np.ascontiguousarray(p_j, dtype=np.int32),
                    np.ascontiguousarray(xa, dtype=np.float64),
                    np.ascontiguousarray(ya, dtype=np.float64),
                    np.ascontiguousarray(xb, dtype=np.float64),
                    np.ascontiguousarray(yb, dtype=np.float64),
                    np.ascontiguousarray(sqrt_w, dtype=np.float64),
                    float(full_w),
                    float(full_h),
                    float(f_init),
                    float(k1_init),
                    int(anchor_idx),
                    bool(lock_radial_distortion),
                )
                return [r_out_arr[k].copy() for k in range(n)], float(f_out), float(k1_out), float(k2_out), float(dcx_out), float(dcy_out)
        except Exception:
            pass

        rot_indices = [idx for idx in range(n) if idx != anchor_idx]
        fit_intrinsics = len(xa) >= 18

        if fit_intrinsics:
            if lock_radial_distortion:
                x0_list = [float(f_init), 0.0, 0.0, 0.0, 0.0]
                lo_list = [f_init * 0.82, -1e-9, -1e-9, -full_w * 0.04, -full_h * 0.04]
                hi_list = [f_init * 1.18, 1e-9, 1e-9, full_w * 0.04, full_h * 0.04]
            else:
                x0_list = [float(f_init), float(k1_init), 0.0, 0.0, 0.0]
                lo_list = [f_init * 0.82, -0.35, -0.25, -full_w * 0.04, -full_h * 0.04]
                hi_list = [f_init * 1.18, 0.25, 0.25, full_w * 0.04, full_h * 0.04]
        else:
            x0_list, lo_list, hi_list = [], [], []

        for idx in rot_indices:
            rv, _ = cv2.Rodrigues(R_norm[idx])
            x0_list.extend(rv.ravel().tolist())
            lo_list.extend([-np.inf, -np.inf, -np.inf])
            hi_list.extend([np.inf, np.inf, np.inf])

        x0 = np.asarray(x0_list, dtype=np.float64)
        lo_arr = np.asarray(lo_list, dtype=np.float64)
        hi_arr = np.asarray(hi_list, dtype=np.float64)
        cx_base = full_w * 0.5
        cy_base = full_h * 0.5
        base_off = 5 if fit_intrinsics else 0

        def _res_fn(params: np.ndarray) -> np.ndarray:
            if fit_intrinsics:
                f_v, k1_v, k2_v, dcx_v, dcy_v = params[:5]
            else:
                f_v, k1_v, k2_v, dcx_v, dcy_v = float(f_init), float(k1_init), 0.0, 0.0, 0.0
            Rs = [None] * n
            Rs[anchor_idx] = np.eye(3, dtype=np.float64)
            for k_idx, pan_idx in enumerate(rot_indices):
                rv = params[base_off + 3 * k_idx : base_off + 3 * (k_idx + 1)]
                Rs[pan_idx], _ = cv2.Rodrigues(rv)
            Rs_arr = np.asarray(Rs, dtype=np.float64)
            va = _unproject_radtan_rays(xa, ya, f_v, k1_v, k2_v, cx_base + dcx_v, cy_base + dcy_v)
            vb = _unproject_radtan_rays(xb, yb, f_v, k1_v, k2_v, cx_base + dcx_v, cy_base + dcy_v)
            wa = np.einsum("nij,nj->ni", Rs_arr[p_i], va)
            wb = np.einsum("nij,nj->ni", Rs_arr[p_j], vb)
            return ((wa - wb) * (f_v * sqrt_w[:, None])).ravel()

        # Levenberg-Marquardt con ponderación robusta IRLS soft_l1 y proyección de cotas
        f_scale = 1.5
        eps_jac = 1e-6

        def _soft_l1_cost(rv_vec: np.ndarray) -> float:
            z = (rv_vec / f_scale) ** 2
            return float((f_scale ** 2) * np.sum(np.sqrt(1.0 + z) - 1.0))

        x_cur = np.clip(x0, lo_arr, hi_arr)
        r_cur = _res_fn(x_cur)
        cost_cur = _soft_l1_cost(r_cur)
        lam = 1e-3
        n_p = len(x_cur)

        for _ in range(35):
            w_irls = 1.0 / np.sqrt(1.0 + (r_cur / f_scale) ** 2)
            J = np.empty((len(r_cur), n_p), dtype=np.float64)
            for j_col in range(n_p):
                step = eps_jac * max(1.0, abs(x_cur[j_col]))
                if x_cur[j_col] + step > hi_arr[j_col]:
                    step = -step
                xp = x_cur.copy()
                xp[j_col] += step
                J[:, j_col] = (_res_fn(xp) - r_cur) / step

            Jw = J * w_irls[:, None]
            H = Jw.T @ J
            g = Jw.T @ r_cur
            diag = np.maximum(np.diag(H), 1e-6)

            accepted = False
            for _ in range(10):
                A = H + lam * np.diag(diag)
                try:
                    dx = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    dx = -np.linalg.lstsq(A, g, rcond=None)[0]
                x_new = np.clip(x_cur + dx, lo_arr, hi_arr)
                r_new = _res_fn(x_new)
                cost_new = _soft_l1_cost(r_new)
                if cost_new < cost_cur:
                    improvement = cost_cur - cost_new
                    x_cur, r_cur, cost_cur = x_new, r_new, cost_new
                    lam = max(lam * 0.3, 1e-9)
                    accepted = True
                    if improvement < 1e-9 * max(1.0, cost_cur):
                        lam = 0.0
                    break
                lam = min(lam * 5.0, 1e9)
            if not accepted or lam == 0.0:
                break

        if fit_intrinsics:
            f_out, k1_out, k2_out, dcx_out, dcy_out = [float(v) for v in x_cur[:5]]
        else:
            f_out, k1_out, k2_out, dcx_out, dcy_out = float(f_init), float(k1_init), 0.0, 0.0, 0.0

        R_out = [np.eye(3, dtype=np.float64) for _ in range(n)]
        for k_idx, pan_idx in enumerate(rot_indices):
            rv = x_cur[base_off + 3 * k_idx : base_off + 3 * (k_idx + 1)]
            R_out[pan_idx], _ = cv2.Rodrigues(rv)
        return R_out, f_out, k1_out, k2_out, dcx_out, dcy_out
    except Exception as e_ba:
        logger.warning(f"Refinamiento conjunto de haces omitido, usando poses base: {e_ba}")
        return R_norm, float(f_init), float(k1_init), 0.0, 0.0, 0.0


def _warp_panel_with_distortion(
    warper: Any,
    src: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    k1: float = 0.0,
    k2: float = 0.0,
    dcx: float = 0.0,
    dcy: float = 0.0,
    interp: int = cv2.INTER_LINEAR,
) -> Tuple[Tuple[int, int], np.ndarray]:
    """
    Proyecta un panel directamente al lienzo panorámico incorporando el modelo
    de distorsión radial de gran angular (1 + k1*r^2 + k2*r^4) y descentrado (dcx, dcy)
    en una única pasada de remuestreo (sin doble interpolación).
    """
    if abs(k1) < 1e-6 and abs(k2) < 1e-6 and abs(dcx) < 1e-2 and abs(dcy) < 1e-2:
        return warper.warp(src, K, R, interp, cv2.BORDER_CONSTANT)

    h_s, w_s = src.shape[:2]
    roi, xmap, ymap = warper.buildMaps((w_s, h_s), K, R)
    f = np.float32(K[0, 0])
    inv_f = np.float32(1.0 / max(1e-6, float(K[0, 0])))
    cx0 = np.float32(K[0, 2])
    cy0 = np.float32(K[1, 2])

    valid = (xmap >= 0.0) & (ymap >= 0.0)
    xu = (xmap - cx0) * inv_f
    yu = (ymap - cy0) * inv_f
    r2 = xu * xu + yu * yu
    f_dist = f * (np.float32(1.0) + np.float32(k1) * r2 + np.float32(k2) * (r2 * r2))
    x_dist = np.where(valid, np.float32(float(cx0) + dcx) + xu * f_dist, np.float32(-1.0))
    y_dist = np.where(valid, np.float32(float(cy0) + dcy) + yu * f_dist, np.float32(-1.0))
    dst = cv2.remap(src, x_dist, y_dist, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (int(roi[0]), int(roi[1])), dst


def _apply_view_orientation(
    rmats: List[np.ndarray],
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> List[np.ndarray]:
    """
    Aplica una rotación 3D virtual (Pitch, Roll, Yaw) sobre la esfera panorámica
    antes del warp, permitiendo aplanar el horizonte y moldear el arco sin doble remuestreo.
    """
    if abs(pitch_deg) < 1e-3 and abs(roll_deg) < 1e-3 and abs(yaw_deg) < 1e-3:
        return rmats

    p = np.radians(pitch_deg)
    r = np.radians(roll_deg)
    y = np.radians(yaw_deg)

    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    cy, sy = np.cos(y), np.sin(y)

    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

    R_view = R_roll @ R_pitch @ R_yaw
    # OpenCV PyRotationWarper usa p_world = R @ p_cam => rotar la esfera se multiplica por la izquierda
    return [(R_view @ rm.astype(np.float64)).astype(np.float32) for rm in rmats]


def apply_arch_curvature_deformation(image: np.ndarray, curvature: float = 0.0) -> np.ndarray:
    """
    Aplica una deformación parabólica vertical suave (Curvature / Bow warp)
    para nivelar el horizonte y arquear la Vía Láctea.
    Valores negativos (<0) corrigen el efecto cuenco elevando el centro,
    lo que aplana los árboles y acentúa el arco estelar hacia el cenit.
    """
    if abs(curvature) < 1e-4 or image is None or image.size == 0:
        return image

    if HAS_RUST:
        try:
            if image.ndim == 3 and image.dtype == np.float32 and hasattr(astroloom_rs, "apply_arch_curvature_rgb_rs"):
                img_c = np.ascontiguousarray(image)
                return astroloom_rs.apply_arch_curvature_rgb_rs(img_c, float(curvature))
            elif image.ndim == 2 and image.dtype == np.uint8 and hasattr(astroloom_rs, "apply_arch_curvature_mask_rs"):
                mask_c = np.ascontiguousarray(image)
                return astroloom_rs.apply_arch_curvature_mask_rs(mask_c, float(curvature))
        except Exception:
            pass

    # Fallback sin meshgrid (ahorro de memoria 1D broadcasting)
    h, w = image.shape[:2]
    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    nx = (np.arange(w, dtype=np.float32) - w / 2.0) / (w / 2.0)
    dy = np.float32(curvature * h) * (1.0 - nx ** 2)
    map_y = np.arange(h, dtype=np.float32)[:, None] - dy[None, :]
    return cv2.remap(image, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _build_overlap_graph(
    features_list: List[Tuple[List[cv2.KeyPoint], np.ndarray]],
    min_inliers: int = 15,
    ratio_thresh: float = 0.75,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    star_edges_affine: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, int]]] = None
) -> Dict[Tuple[int, int], Tuple[np.ndarray, int]]:
    """
    Construye el grafo 2D de solapamiento entre todas las parejas de imágenes.
    Soporta de forma nativa panorámicas de 1 fila (1D) y matrices multifila (multi-row 2D).
    Retorna un diccionario de aristas: (src_idx, dst_idx) -> (H_src_to_dst, num_inliers).
    """
    n = len(features_list)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    edges = dict(star_edges_affine) if star_edges_affine else {}

    total_pairs = (n * (n - 1)) // 2
    pair_count = 0

    for i in range(n):
        kps_i, desc_i = features_list[i]
        if desc_i is None or len(desc_i) < 10:
            continue

        for j in range(i + 1, n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")

            pair_count += 1
            if progress_callback and pair_count % max(1, total_pairs // 10) == 0:
                prog = int(15 + 35 * (pair_count / max(1, total_pairs)))
                progress_callback(prog, f"Emparejando paneles ({pair_count}/{total_pairs})...")

            if (j, i) in edges and (i, j) in edges:
                continue

            kps_j, desc_j = features_list[j]
            if desc_j is None or len(desc_j) < 10:
                continue

            # Emparejamiento Knn con test de ratio de Lowe
            matches = bf.knnMatch(desc_i, desc_j, k=2)
            good = [m for m, n_match in matches if m.distance < ratio_thresh * n_match.distance]

            if len(good) < min_inliers:
                continue

            pts_i = np.float32([kps_i[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_j = np.float32([kps_j[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            # Estimación robusta con modelo afín / rígido para evitar deformaciones proyectivas singulares
            M, inliers_mask = cv2.estimateAffinePartial2D(pts_j, pts_i, method=cv2.RANSAC, ransacReprojThreshold=8.0)

            if M is not None and inliers_mask is not None:
                n_inliers = int(np.sum(inliers_mask))
                if n_inliers >= min_inliers:
                    H_j_to_i = np.vstack([M, [0, 0, 1]])
                    try:
                        H_i_to_j = np.linalg.inv(H_j_to_i)
                        edges[(j, i)] = (H_j_to_i, n_inliers)
                        edges[(i, j)] = (H_i_to_j, n_inliers)
                    except np.linalg.LinAlgError:
                        pass

    return edges


def _compute_global_homographies(
    n_images: int,
    edges: Dict[Tuple[int, int], Tuple[np.ndarray, int]],
    anchor_idx: Optional[int] = None
) -> Tuple[Dict[int, np.ndarray], int]:
    """
    Calcula las matrices de transformación global de cada imagen hacia el plano del lienzo
    mediante recorrido en anchura (BFS) sobre el grafo de máxima conectividad.
    """
    if anchor_idx is None:
        # Seleccionar automáticamente el nodo que abarca el mayor número de paneles
        best_anchor = n_images // 2
        best_reach = 0
        for cand in range(n_images):
            visited_cand = {cand}
            q_cand = [cand]
            while q_cand:
                c = q_cand.pop(0)
                for (s, d) in edges.keys():
                    if s == c and d not in visited_cand:
                        visited_cand.add(d)
                        q_cand.append(d)
            if len(visited_cand) > best_reach:
                best_reach = len(visited_cand)
                best_anchor = cand
                if best_reach == n_images:
                    break
        anchor_idx = best_anchor

    # Matriz identidad para el panel de referencia
    global_H = {anchor_idx: np.eye(3, dtype=np.float64)}
    visited = {anchor_idx}
    queue = [anchor_idx]

    while queue:
        curr = queue.pop(0)
        curr_H = global_H[curr]

        # Encontrar vecinos conectados ordenados por mayor número de inliers
        neighbors = []
        for (src, dst), (H_src_to_dst, inliers) in edges.items():
            if src == curr and dst not in visited:
                neighbors.append((dst, H_src_to_dst, inliers))

        neighbors.sort(key=lambda x: x[2], reverse=True)

        for nxt, H_curr_to_nxt, _ in neighbors:
            # H_nxt_to_anchor = H_curr_to_anchor * H_nxt_to_curr
            # Donde H_nxt_to_curr = inv(H_curr_to_nxt)
            try:
                H_nxt_to_curr = np.linalg.inv(H_curr_to_nxt)
                global_H[nxt] = curr_H @ H_nxt_to_curr
                visited.add(nxt)
                queue.append(nxt)
            except np.linalg.LinAlgError:
                continue

    return global_H, anchor_idx


