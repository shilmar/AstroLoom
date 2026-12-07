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


from core.panorama.models import PanoramaPanelMetadata, PanoramaSettings, extract_panel_metadata

def save_panorama_session(filepath: str, data: Dict[str, Any]) -> bool:
    """Guarda la sesión del proyecto de panorámica (.panoloom)."""
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False


def load_panorama_session(filepath: str) -> Optional[Dict[str, Any]]:
    """Carga un archivo de sesión de panorámica (.panoloom)."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def group_panel_paths(
    paths: List[str],
    shots_per_panel: int = 0,
    time_threshold_s: float = 15.0
) -> List[List[str]]:
    """
    Agrupa una lista de rutas de archivos en teselas/paneles para apilado previo.
    - Si shots_per_panel > 0: divide en lotes de tamaño exacto.
    - Si shots_per_panel == 0: agrupa automáticamente por saltos de tiempo EXIF.
    """
    if not paths:
        return []
    if shots_per_panel > 0:
        return [paths[i:i + shots_per_panel] for i in range(0, len(paths), shots_per_panel)]

    metas = [extract_panel_metadata(p, idx) for idx, p in enumerate(paths)]
    sorted_pairs = sorted(zip(paths, metas), key=lambda x: (x[1].timestamp, x[0]))

    groups: List[List[str]] = []
    current_group: List[str] = []

    for i, (path, meta) in enumerate(sorted_pairs):
        if not current_group:
            current_group.append(path)
        else:
            prev_meta = sorted_pairs[i - 1][1]
            dt = abs(meta.timestamp - prev_meta.timestamp)
            if dt == 0 and meta.time_str != "--:--:--" and prev_meta.time_str != "--:--:--":
                try:
                    def _to_sec(ts):
                        p = [int(x) for x in ts.split(':')]
                        return p[0] * 3600 + p[1] * 60 + p[2]
                    dt = abs(_to_sec(meta.time_str) - _to_sec(prev_meta.time_str))
                except Exception:
                    dt = 0
            if dt <= time_threshold_s:
                current_group.append(path)
            else:
                groups.append(current_group)
                current_group = [path]

    if current_group:
        groups.append(current_group)

    return groups


def _extract_sky_stars_scaled(
    img: np.ndarray,
    mask_sm: Optional[np.ndarray],
    scale: float,
    sw: int,
    sh: int,
) -> np.ndarray:
    """Extrae centroides estelares distribuidos por celdas 4x4 sin saturar picos ni incluir suelo."""
    from core.panorama.geometry import extract_bright_stars

    sm = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
    # Estirado gamma suave sin recortar por percentil alto para no saturar estrellas ni sesgar hacia el cenit
    u8 = np.clip(np.power(np.clip(gray, 0.0, 1.0), 0.5) * 255.0, 0, 255).astype(np.uint8)

    grid_n = 4 if min(sw, sh) >= 256 else 1
    per_cell = 35 if grid_n == 4 else 200
    pts_list = []
    for r in range(grid_n):
        y0 = r * (sh // grid_n)
        y1 = (r + 1) * (sh // grid_n) if r < grid_n - 1 else sh
        for c in range(grid_n):
            x0 = c * (sw // grid_n)
            x1 = (c + 1) * (sw // grid_n) if c < grid_n - 1 else sw
            if mask_sm is not None and not np.any(mask_sm[y0:y1, x0:x1] > 0):
                continue
            sub = extract_bright_stars(u8[y0:y1, x0:x1], max_stars=per_cell, min_distance=10)
            if len(sub) > 0:
                sub[:, 0] += x0
                sub[:, 1] += y0
                pts_list.append(sub)

    if not pts_list:
        return np.empty((0, 2), dtype=np.float32)

    pts = np.vstack(pts_list)
    if mask_sm is not None and len(pts) > 0:
        ix = np.clip(np.round(pts[:, 0]).astype(int), 0, sw - 1)
        iy = np.clip(np.round(pts[:, 1]).astype(int), 0, sh - 1)
        pts = pts[mask_sm[iy, ix] > 0]
    return pts * (1.0 / scale) if len(pts) > 0 else pts


def _is_valid_homography(H: Optional[np.ndarray], w: int, h: int) -> bool:
    """Comprueba que la homografía sea no degenerada y conserve orientación/escala razonables."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    det_2x2 = float(np.linalg.det(H[:2, :2]))
    if det_2x2 < 0.7 or det_2x2 > 1.4:
        return False
    corners = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]])
    proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if not np.all(np.isfinite(proj)):
        return False
    # Evitar colapsos proyectivos extremos
    span_x = float(np.max(proj[:, 0]) - np.min(proj[:, 0]))
    span_y = float(np.max(proj[:, 1]) - np.min(proj[:, 1]))
    return (0.65 * w <= span_x <= 1.45 * w) and (0.65 * h <= span_y <= 1.45 * h)


def _estimate_sky_homography(
    ref_img: np.ndarray,
    nxt_img: np.ndarray,
    pts_ref: np.ndarray,
    feats_ref: np.ndarray,
    quads_ref: List[Tuple[int, int, int, int]],
    mask_sm: Optional[np.ndarray],
    sky_mask_full: Optional[np.ndarray],
    scale: float,
    sw: int,
    sh: int,
) -> Optional[np.ndarray]:
    """
    Estima la homografía 8-DOF del cielo (nxt -> ref) mediante asterismos estelares
    y refinado denso por vecino más cercano, con respaldo y consenso ORB + Top-Hat.
    """
    from core.panorama.geometry import build_star_asterisms, match_star_asterisms

    fh, fw = ref_img.shape[:2]
    best_H: Optional[np.ndarray] = None
    best_inl = 0

    if len(pts_ref) >= 4 and len(feats_ref) > 0:
        pts_nxt = _extract_sky_stars_scaled(nxt_img, mask_sm, scale, sw, sh)
        if len(pts_nxt) >= 4:
            feats_nxt, quads_nxt = build_star_asterisms(pts_nxt, k_neighbors=7)
            m_ref, m_nxt, n_inl = match_star_asterisms(
                feats_ref, quads_ref, pts_ref,
                feats_nxt, quads_nxt, pts_nxt,
                tolerance=0.028, min_votes=2,
            )
            if n_inl >= 4:
                # Predictor inicial rígido 4-DOF sin deformación de escala espuria
                M_init, _ = cv2.estimateAffinePartial2D(
                    m_nxt, m_ref, method=cv2.RANSAC, ransacReprojThreshold=max(2.5, 1.8 / scale)
                )
                H_cur = None
                if M_init is not None:
                    m_scale = float(np.hypot(M_init[0, 0], M_init[1, 0]))
                    if 0.985 <= m_scale <= 1.015:
                        H_cur = np.vstack([M_init, [0.0, 0.0, 1.0]])
                if H_cur is None:
                    H_try, _ = cv2.findHomography(m_nxt, m_ref, method=cv2.RANSAC, ransacReprojThreshold=max(3.0, 2.0 / scale))
                    if _is_valid_homography(H_try, fw, fh):
                        H_cur = H_try

                if H_cur is not None:
                    reproj_thr = max(1.5, 1.0 / scale)
                    cur_inl = 0
                    for radius in (max(8.0, 4.5 / scale), max(3.5, 2.0 / scale)):
                        pts_proj = cv2.perspectiveTransform(pts_nxt.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
                        diff = pts_proj[:, None, :] - pts_ref[None, :, :]
                        dist_sq = np.sum(diff * diff, axis=2)
                        nn_idx = np.argmin(dist_sq, axis=1)
                        nn_d2 = dist_sq[np.arange(len(pts_proj)), nn_idx]
                        ok = nn_d2 <= (radius * radius)
                        if int(np.sum(ok)) < 8:
                            break
                        H_fine, inl_fine = cv2.findHomography(
                            pts_nxt[ok], pts_ref[nn_idx[ok]],
                            method=cv2.RANSAC, ransacReprojThreshold=reproj_thr, maxIters=5000, confidence=0.995,
                        )
                        n_fine = int(np.sum(inl_fine)) if inl_fine is not None else 0
                        if n_fine >= 6 and _is_valid_homography(H_fine, fw, fh):
                            H_cur = H_fine
                            cur_inl = n_fine
                    if cur_inl >= 6 and _is_valid_homography(H_cur, fw, fh):
                        best_H = H_cur
                        best_inl = cur_inl

    # Respaldo / verificación cruzada con ORB + Top-Hat si asterismos obtuvo pocos inliers
    min_good_inl = max(16, int(0.35 * min(len(pts_ref), 100))) if len(pts_ref) >= 16 else 10
    if best_H is None or best_inl < min_good_inl:
        from core.stacking import detect_sky_stars, refine_star_centroids

        kp_ref, desc_ref, norm_type = detect_sky_stars(ref_img, sky_mask=sky_mask_full)
        kp_nxt, desc_nxt, _ = detect_sky_stars(nxt_img, sky_mask=sky_mask_full)
        if desc_ref is not None and desc_nxt is not None and len(kp_ref) >= 8 and len(kp_nxt) >= 8:
            matches = cv2.BFMatcher(norm_type, crossCheck=False).knnMatch(desc_ref, desc_nxt, k=2)
            good = [m for pair in matches if len(pair) == 2 for m, nm in [pair] if m.distance < 0.78 * nm.distance]
            if len(good) >= 8:
                def _stretched_u8(im: np.ndarray) -> np.ndarray:
                    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                    return np.clip(np.power(np.clip(g, 0.0, 1.0), 0.6) * 255.0, 0, 255).astype(np.uint8)

                dst_pts = refine_star_centroids(_stretched_u8(ref_img), [kp_ref[m.queryIdx] for m in good])
                src_pts = refine_star_centroids(_stretched_u8(nxt_img), [kp_nxt[m.trainIdx] for m in good])
                H_orb, inl_orb = cv2.findHomography(
                    src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=5000, confidence=0.995
                )
                n_orb = int(np.sum(inl_orb)) if inl_orb is not None else 0
                if n_orb > best_inl and n_orb >= 6 and _is_valid_homography(H_orb, fw, fh):
                    best_H = H_orb
                    best_inl = n_orb

    return best_H


def stack_panel_group(
    paths: List[str],
    mount_mode: str = "tripod",
    use_mask: bool = False,
    abort_flag: Optional[Callable[[], bool]] = None
) -> np.ndarray:
    """
    Apila un conjunto de tomas de un mismo panel para generar una tesela maestra de alto SNR.
    - mount_mode: 'tripod' (trípode fijo) o 'tracker' (star tracker).
    - use_mask: Si True, separa cielo y suelo mediante auto-máscara de horizonte y anti-ghosting.
    Retorna un array float32 RGB [0.0, 1.0].
    """
    n = len(paths)
    if n == 0:
        raise ValueError("Lista de tomas vacía para el panel.")
    if n == 1:
        return load_image_as_float32(paths[0])

    ref_img = load_image_as_float32(paths[0])
    h, w = ref_img.shape[:2]

    sky_mask: Optional[np.ndarray] = None
    if use_mask:
        from core.ai_horizon import auto_detect_sky_mask

        sky_mask, _ = auto_detect_sky_mask(ref_img)
        if sky_mask.shape[:2] != (h, w):
            sky_mask = cv2.resize(sky_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    if mount_mode == "tracker":
        # En star tracker, el cielo está quieto respecto al sensor y el suelo se mueve.
        sky_accum = ref_img.astype(np.float32)
        for i in range(1, n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            nxt = load_image_as_float32(paths[i])
            sky_accum += nxt
            del nxt
        stacked_sky = np.clip(sky_accum / float(n), 0.0, 1.0)
        del sky_accum
        if not use_mask:
            del ref_img
            return stacked_sky
        from core.stacking import compose_sky_ground_with_anti_ghosting
        res = compose_sky_ground_with_anti_ghosting(stacked_sky, ref_img, sky_mask)
        del stacked_sky, ref_img
        return np.clip(res, 0.0, 1.0)

    # En trípode fijo: el suelo (si existe) está inmóvil y las estrellas rotan entre tomas.
    from core.panorama.geometry import build_star_asterisms

    ground_accum = ref_img.astype(np.float32) if use_mask else None
    sky_accum = ref_img.astype(np.float32)

    align_scale = min(1.0, 2400.0 / float(max(w, h)))
    sw = max(64, int(round(w * align_scale)))
    sh = max(64, int(round(h * align_scale)))

    mask_sm: Optional[np.ndarray] = None
    if sky_mask is not None:
        raw_bin = (sky_mask > 0.5).astype(np.uint8) * 255
        mask_sm = cv2.resize(raw_bin, (sw, sh), interpolation=cv2.INTER_NEAREST) if align_scale < 1.0 else raw_bin
        eroded = cv2.erode(mask_sm, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        if np.count_nonzero(eroded) >= int(0.05 * sw * sh):
            mask_sm = eroded

    pts_ref = _extract_sky_stars_scaled(ref_img, mask_sm, align_scale, sw, sh)
    feats_ref, quads_ref = build_star_asterisms(pts_ref, k_neighbors=7)

    for i in range(1, n):
        if abort_flag and abort_flag():
            raise InterruptedError("Operación cancelada por el usuario.")
        nxt = load_image_as_float32(paths[i])
        if ground_accum is not None:
            ground_accum += nxt

        H_sky = _estimate_sky_homography(
            ref_img, nxt, pts_ref, feats_ref, quads_ref,
            mask_sm, sky_mask, align_scale, sw, sh,
        )
        if H_sky is not None:
            warped_sky = cv2.warpPerspective(
                nxt, H_sky, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
            )
            sky_accum += warped_sky
            del warped_sky
        else:
            logger.warning(f"Alineación estelar omitida en ráfaga para {os.path.basename(paths[i])}; acumulando sin alinear.")
            sky_accum += nxt
        del nxt

    stacked_sky = np.clip(sky_accum / float(n), 0.0, 1.0)
    del sky_accum, ref_img

    if ground_accum is None or sky_mask is None:
        return stacked_sky

    from core.stacking import compose_sky_ground_with_anti_ghosting
    stacked_ground = np.clip(ground_accum / float(n), 0.0, 1.0)
    del ground_accum
    res = compose_sky_ground_with_anti_ghosting(stacked_sky, stacked_ground, sky_mask)
    del stacked_sky, stacked_ground
    return np.clip(res, 0.0, 1.0)



def estimate_series_vignetting(paths: List[str]) -> float:
    """
    Estima la caída porcentual mediana de luz en bordes y esquinas (0.0 a 1.0)
    a partir del fondo del cielo en una serie panorámica.
    """
    if not paths:
        return 0.35
    step = max(1, len(paths) // 8)
    sample_paths = paths[::step][:8]
    falloffs = []

    for p in sample_paths:
        try:
            ext = os.path.splitext(p)[1].lower()
            im = None
            if ext in ('.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw'):
                try:
                    import rawpy
                    with rawpy.imread(p) as r:
                        th = r.extract_thumb()
                        if th.format == rawpy.ThumbFormat.JPEG:
                            im = cv2.imdecode(np.frombuffer(th.data, np.uint8), cv2.IMREAD_GRAYSCALE)
                except Exception:
                    im = None

            if im is None:
                im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)

            if im is None:
                continue

            small = cv2.resize(im, (120, 180))
            sh, sw = small.shape
            sky = small[:int(sh * 0.75), :]
            # Supresión morfológica de estrellas (filtro mínimo 5x5)
            bg = cv2.erode(sky, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

            cy, cx = sh // 2, sw // 2
            Y, X = np.ogrid[:sky.shape[0], :sw]
            r_norm = np.sqrt((X - cx)**2 + (Y - cy)**2) / np.sqrt(cx**2 + cy**2)

            center_val = float(np.median(bg[r_norm < 0.28]))
            edge_val = float(np.median(bg[(r_norm > 0.65) & (r_norm < 0.95)]))

            if center_val > 5.0:
                # Amortiguar caída medida sobre miniatura con gamma para no sobrecorregir esquinas en float32
                fo = max(0.0, min(0.45, (1.0 - (edge_val / center_val)) * 0.55))
                falloffs.append(fo)
        except Exception:
            continue

    if not falloffs:
        return 0.35
    return float(np.median(falloffs))
