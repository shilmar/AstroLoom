"""Detección de estrellas, alineación de cielo/reflejos en agua, TPS y tarea de registro por toma."""
import os
from typing import Optional

import astroloom_rs
import cv2
import numpy as np

from core.io_utils import is_raw_file as _is_raw_file
from core.stacking.calibration import (
    apply_linear_fit_normalization,
    preprocess_subframe_lp,
)
from core.stacking.io import (
    _load_memmap_master,
    get_raw_cfa_dimensions,
    load_image_as_float32,
    save_frame_float32,
)


_POW_06_LUT = np.clip(
    np.power(np.linspace(0.0, 1.0, 4096, dtype=np.float32), 0.6) * 255.0, 0, 255
).astype(np.uint8)


def build_eroded_star_mask(
    sky_mask: Optional[np.ndarray],
    shape_hw: tuple[int, int],
) -> np.ndarray:
    """Precalcula la máscara binaria uint8 erosionada de cielo para reutilizarla en `detect_sky_stars`."""
    h, w = shape_hw
    if sky_mask is None:
        return np.full((h, w), 255, dtype=np.uint8)
    sm = sky_mask
    if sm.shape[:2] != (h, w):
        sm = cv2.resize(np.squeeze(sm).astype(np.float32, copy=False), (w, h), interpolation=cv2.INTER_LINEAR)
    mask_u8 = ((sm > 0.4) * 255).astype(np.uint8)
    if max(h, w) >= 512:
        sw, sh = max(16, w // 4), max(16, h // 4)
        m_s = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        m_s = cv2.erode(m_s, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        return cv2.resize(m_s, (w, h), interpolation=cv2.INTER_NEAREST)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    return cv2.erode(mask_u8, kernel_erode)


def detect_sky_stars(
    image_rgb: np.ndarray,
    sky_mask: np.ndarray = None,
    max_stars: int = 3500,
    pre_eroded_mask: Optional[np.ndarray] = None,
    return_gray_u8: bool = False,
):
    h, w = image_rgb.shape[:2]

    if pre_eroded_mask is not None and pre_eroded_mask.shape[:2] == (h, w):
        mask_clean = pre_eroded_mask
    else:
        mask_clean = build_eroded_star_mask(sky_mask, (h, w))

    if image_rgb.ndim == 3 and image_rgb.shape[2] == 3 and image_rgb.dtype == np.float32:
        gray_u8, stretched = astroloom_rs.prepare_star_detection_u8_rs(
            np.ascontiguousarray(image_rgb, dtype=np.float32),
            np.ascontiguousarray(mask_clean, dtype=np.uint8),
        )
    else:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
        gray_u8 = np.clip(gray * np.float32(255.0), 0, 255).astype(np.uint8) if return_gray_u8 else None
        masked_gray = cv2.bitwise_and(gray, gray, mask=mask_clean)
        lut_idx = np.clip(masked_gray * np.float32(4095.0), 0, 4095).astype(np.uint16)
        stretched = _POW_06_LUT[lut_idx]

    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    stars_isolated = cv2.morphologyEx(stretched, cv2.MORPH_TOPHAT, kernel_tophat)
    _, stars_thresholded = cv2.threshold(stars_isolated, 15, 255, cv2.THRESH_TOZERO)

    detector = cv2.ORB_create(
        nfeatures=max_stars,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=12,
        fastThreshold=6
    )
    kps, descs = detector.detectAndCompute(stars_thresholded, mask=mask_clean)
    if return_gray_u8:
        return kps, descs, cv2.NORM_HAMMING, gray_u8
    return kps, descs, cv2.NORM_HAMMING


def refine_star_centroids(gray_img: np.ndarray, keypoints: list) -> np.ndarray:
    if not keypoints:
        return np.empty((0, 1, 2), dtype=np.float32)

    pts = np.float32([kp.pt for kp in keypoints]).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.005)
    refined_pts = cv2.cornerSubPix(gray_img, pts, (5, 5), (-1, -1), criteria)
    return refined_pts


def detect_reflection_stars(
    image_rgb: np.ndarray,
    refl_mask: np.ndarray,
    max_stars: int = 800,
    sigma_k: float = 4.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detecta estrellas reflejadas en agua (tenues, suaves y levemente elongadas) mediante
    filtrado gaussiano, resta de fondo local, umbral MAD con piso mínimo y centroides subpíxel.
    """
    if refl_mask is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb.astype(np.float32, copy=False)
    h, w = gray.shape[:2]
    m_f = np.squeeze(refl_mask).astype(np.float32, copy=False)
    if m_f.shape[:2] != (h, w):
        m_f = cv2.resize(m_f, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_u8 = ((m_f > 0.5) * 255).astype(np.uint8)
    mask_clean = cv2.erode(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if np.count_nonzero(mask_clean) < 100:
        mask_clean = mask_u8

    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.1, sigmaY=1.3)
    bg = cv2.GaussianBlur(smooth, (0, 0), sigmaX=14.0, sigmaY=16.0)
    resid = smooth - bg

    valid_vals = resid[mask_clean > 0]
    if valid_vals.size < 50:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    med = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - med)))
    sigma_noise = max(1.4826 * mad, 1e-5)
    thresh = med + max(float(sigma_k) * sigma_noise, 0.004)

    dil = cv2.dilate(resid, np.ones((9, 11), dtype=np.uint8))
    peaks = (resid == dil) & (resid > thresh) & (mask_clean > 0)
    ys, xs = np.where(peaks)
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    fluxes = resid[ys, xs]
    order = np.argsort(-fluxes)[:max_stars]
    ys, xs, fluxes = ys[order], xs[order], fluxes[order]

    pts = []
    kept_flux = []
    for x, y, fl in zip(xs, ys, fluxes):
        if x < 3 or x >= w - 3 or y < 3 or y >= h - 3:
            continue
        patch = np.maximum(0.0, resid[y - 2:y + 3, x - 2:x + 3] - med)
        s = float(np.sum(patch))
        if s <= 1e-6:
            pts.append((float(x), float(y)))
        else:
            py_idx, px_idx = np.mgrid[y - 2:y + 3, x - 2:x + 3]
            pts.append((float(np.sum(px_idx * patch) / s), float(np.sum(py_idx * patch) / s)))
        kept_flux.append(float(fl))

    if not pts:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.array(pts, dtype=np.float32), np.array(kept_flux, dtype=np.float32)


def estimate_mirror_homography_prior(
    H_sky: Optional[np.ndarray],
    refl_mask: Optional[np.ndarray],
    sky_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Estima el prior especular M * H_sky * M respecto al plano medio del agua."""
    if H_sky is None or refl_mask is None:
        return None
    ys_r, _ = np.where(refl_mask > 0.5)
    if ys_r.size < 20:
        return None
    y_refl_top = float(np.percentile(ys_r, 2))
    if sky_mask is not None:
        ys_s, _ = np.where(sky_mask > 0.5)
        if ys_s.size >= 20:
            y_sky_bot = float(np.percentile(ys_s, 98))
            y_water = 0.5 * (y_sky_bot + y_refl_top)
        else:
            y_water = y_refl_top
    else:
        y_water = y_refl_top
    M = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 2.0 * y_water],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    H_prior = M @ np.asarray(H_sky, dtype=np.float64) @ M
    if not np.all(np.isfinite(H_prior)) or abs(H_prior[2, 2]) < 1e-6:
        return None
    return (H_prior / H_prior[2, 2]).astype(np.float32)


def _is_sane_homography(H: Optional[np.ndarray]) -> bool:
    """Valida que una homografía no tenga escala anómala ni colapso proyectivo."""
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-6:
        return False
    Hn = H / H[2, 2]
    det = float(np.linalg.det(Hn[:2, :2]))
    if not (0.82 <= det <= 1.22):
        return False
    return abs(Hn[2, 0]) <= 8e-4 and abs(Hn[2, 1]) <= 8e-4


def _match_reflection_stars(
    ref_pts: np.ndarray,
    curr_pts: np.ndarray,
    H_sky: Optional[np.ndarray],
    refl_mask: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Empareja estrellas reflejadas usando el prior especular de H_sky y asterismos Rust como respaldo."""
    if len(ref_pts) < 6 or len(curr_pts) < 6:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    H_prior = estimate_mirror_homography_prior(H_sky, refl_mask, sky_mask=sky_mask)
    if H_prior is not None:
        try:
            H_inv = np.linalg.inv(H_prior.astype(np.float64))
            pred_curr = cv2.perspectiveTransform(ref_pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
            dmat = np.hypot(
                pred_curr[:, 0:1] - curr_pts[None, :, 0],
                pred_curr[:, 1:2] - curr_pts[None, :, 1],
            )
            best_c = np.argmin(dmat, axis=1)
            best_r = np.argmin(dmat, axis=0)
            pairs_src, pairs_dst = [], []
            for r_i, c_j in enumerate(best_c):
                if best_r[c_j] == r_i and dmat[r_i, c_j] < 45.0:
                    pairs_dst.append(ref_pts[r_i])
                    pairs_src.append(curr_pts[c_j])
            if len(pairs_src) >= 10:
                return np.array(pairs_src, dtype=np.float32), np.array(pairs_dst, dtype=np.float32)
        except Exception:
            pass

    from core.panorama import build_star_asterisms, match_star_asterisms
    r_sub = np.ascontiguousarray(ref_pts[:200], dtype=np.float32)
    c_sub = np.ascontiguousarray(curr_pts[:200], dtype=np.float32)
    r_feats, r_quads = build_star_asterisms(r_sub, k_neighbors=6)
    c_feats, c_quads = build_star_asterisms(c_sub, k_neighbors=6)
    if len(r_feats) == 0 or len(c_feats) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    dst_pts, src_pts, _ = match_star_asterisms(
        r_feats, r_quads, r_sub,
        c_feats, c_quads, c_sub,
        tolerance=0.035,
        min_votes=2,
    )
    return src_pts, dst_pts


def _align_reflection_region(
    frame_rgb: np.ndarray,
    refl_mask: np.ndarray,
    safe_refl: Optional[np.ndarray],
    ref_refl_pts: np.ndarray,
    H_sky: Optional[np.ndarray],
    refl_stats: Optional[dict],
    w: int,
    h: int,
    sky_mask: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], int]:
    """Alinea la región de reflejo en agua de un fotograma con RANSAC + TPS local acotado."""
    if ref_refl_pts is None or len(ref_refl_pts) < 8:
        return None, 0

    curr_pts, _ = detect_reflection_stars(frame_rgb, refl_mask)
    if len(curr_pts) < 8:
        return None, 0

    src_pts, dst_pts = _match_reflection_stars(ref_refl_pts, curr_pts, H_sky, refl_mask, sky_mask=sky_mask)
    if len(src_pts) < 8:
        return None, 0

    H_refl, inliers = cv2.findHomography(
        src_pts.reshape(-1, 1, 2),
        dst_pts.reshape(-1, 1, 2),
        method=cv2.RANSAC,
        ransacReprojThreshold=3.5,
        maxIters=5000,
        confidence=0.995,
    )
    n_inl = int(np.sum(inliers)) if inliers is not None else 0
    if not _is_sane_homography(H_refl) or n_inl < 10:
        return None, 0

    work = frame_rgb.copy()
    if refl_stats is not None and refl_stats.get("linear_fit", True) and "mad" in refl_stats:
        work, _ = apply_linear_fit_normalization(work, refl_stats, sky_mask=refl_mask, in_place=True)

    tps_maps = None
    if inliers is not None and n_inl >= 18:
        inl_mask = inliers.ravel() > 0
        tps_maps = compute_tps_remap_grid(
            src_pts[inl_mask],
            dst_pts[inl_mask],
            H_refl,
            w, h,
            grid_size=24,
            min_inliers=18,
        )

    if safe_refl is not None and np.any(safe_refl == 0):
        sub_f = work[::8, ::8]
        sub_r = safe_refl[::8, ::8] > 0
        refl_fill = (
            np.median(sub_f[sub_r], axis=0).astype(np.float32)
            if np.any(sub_r)
            else np.median(sub_f, axis=(0, 1)).astype(np.float32)
        )
        work[safe_refl == 0] = refl_fill

    if tps_maps is not None:
        warped = cv2.remap(
            work, tps_maps[0], tps_maps[1],
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1.0,
        )
    else:
        warped = cv2.warpPerspective(
            work, H_refl, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=-1.0,
        )
    del work

    if safe_refl is not None:
        if tps_maps is not None:
            warped_mask = cv2.remap(
                safe_refl, tps_maps[0], tps_maps[1],
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        else:
            warped_mask = cv2.warpPerspective(
                safe_refl, H_refl, (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        warped[warped_mask == 0] = -1.0
        del warped_mask

    return np.ascontiguousarray(warped, dtype=np.float32), n_inl


def compute_tps_remap_grid(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    H_matrix: np.ndarray,
    w: int,
    h: int,
    grid_size: int = 24,
    min_inliers: int = 30
) -> tuple[np.ndarray, np.ndarray] | None:
    """Computes dense (map_x, map_y) coordinate grids using regularized Thin-Plate Spline (TPS).
    
    Guarded with spatial cell binning and strict physical limits (< 10.0 px) to prevent divergence.
    """
    src_2d = np.ascontiguousarray(src_pts, dtype=np.float32).reshape(-1, 2)
    dst_2d = np.ascontiguousarray(dst_pts, dtype=np.float32).reshape(-1, 2)
    if len(src_2d) < min_inliers:
        return None

    # Motor nativo fusionado en Rust sin asignación de matrices temporales ni scipy
    return astroloom_rs.compute_tps_remap_grid_rs(
        src_2d,
        dst_2d,
        np.ascontiguousarray(H_matrix, dtype=np.float64),
        int(w), int(h), int(grid_size), int(min_inliers)
    )


def build_sky_exclusion_mask(
    sky_mask: np.ndarray,
    guide_gray: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Construye una máscara binaria (uint8: 1=cielo seguro, 0=suelo/envolvente excluida)
    para las tomas móviles en alineación estelar.
    Si se aporta `guide_gray` (luminancia [0, 1] de la referencia), detecta además puntas
    sub-píxel tenues conectadas a los arbustos antes de aplicar el cierre morfológico y el
    margen contra viento, sin afectar la máscara fina de composición.
    """
    mask_bin = (sky_mask > 0.75).astype(np.uint8)
    if not np.any(mask_bin):
        mask_bin = (sky_mask > 0.5).astype(np.uint8)
    if not np.any(mask_bin == 0):
        return mask_bin

    h, w = sky_mask.shape[:2]
    safe_base = cv2.erode(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    gnd_bin = (mask_bin == 0).astype(np.uint8)

    # Capturar puntas de ramas sub-píxel (hasta ~0.88 del cielo local) solo para exclusión móvil
    if guide_gray is not None and guide_gray.shape[:2] == (h, w) and h >= 64 and w >= 64:
        g_f32 = guide_gray.astype(np.float32, copy=False)
        sh_g, sw_g = max(16, h // 8), max(16, w // 8)
        g_s = cv2.resize(g_f32, (sw_g, sh_g), interpolation=cv2.INTER_AREA)
        g_ns = cv2.morphologyEx(g_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        m_s = cv2.resize(sky_mask.astype(np.float32, copy=False), (sw_g, sh_g), interpolation=cv2.INTER_AREA)
        ps = (m_s > 0.85).astype(np.float32)
        if np.any(ps):
            sig = max(8.0, min(sh_g, sw_g) * 0.05)
            num = cv2.GaussianBlur(g_ns * ps, (0, 0), sigmaX=sig, sigmaY=sig)
            den = cv2.GaussianBlur(ps, (0, 0), sigmaX=sig, sigmaY=sig)
            sky_fb = float(np.median(g_ns[ps > 0.5]))
            local_sky = cv2.resize(
                np.where(den > 1e-3, num / np.maximum(den, 1e-3), sky_fb),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            gnd_val = float(np.median(g_f32[gnd_bin > 0]))
            contrast = np.maximum(0.0, local_sky - gnd_val)
            tip_reach = max(25, min(95, int(round(0.016 * max(h, w)))))
            d_g = cv2.distanceTransform(1 - gnd_bin, cv2.DIST_L2, 5)
            g_sm = cv2.GaussianBlur(g_f32, (3, 3), sigmaX=0.7)
            tip_cand = (d_g > 0) & (d_g <= tip_reach) & (contrast > 0.01) & (g_sm <= gnd_val + contrast * 0.88)
            if np.any(tip_cand):
                conn_w = cv2.morphologyEx(
                    ((gnd_bin > 0) | tip_cand).astype(np.uint8),
                    cv2.MORPH_CLOSE,
                    np.ones((3, 3), np.uint8),
                )
                n_lbl, labels = cv2.connectedComponents(conn_w, connectivity=8)
                g_lbls = np.unique(labels[gnd_bin > 0])
                lut = np.zeros(n_lbl, dtype=bool)
                lut[g_lbls[g_lbls > 0]] = True
                gnd_bin = np.where(lut[labels] & tip_cand, np.uint8(1), gnd_bin)

    close_r = max(4, min(44, int(round(0.0075 * max(h, w)))))
    pad_r = max(2, min(18, int(round(0.003 * max(h, w)))))

    if close_r >= 10 and h >= 256 and w >= 256:
        sw, sh = max(16, w // 4), max(16, h // 4)
        gnd_s = (cv2.resize(gnd_bin.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.05).astype(np.uint8)
        r_s = max(2, close_r // 4)
        p_s = max(1, pad_r // 4)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_s + 1, 2 * r_s + 1))
        k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p_s + 1, 2 * p_s + 1))
        gnd_s = cv2.morphologyEx(gnd_s, cv2.MORPH_CLOSE, k_close)
        gnd_s = cv2.dilate(gnd_s, k_pad)
        gnd_env = cv2.resize(gnd_s.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    else:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
        k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_r + 1, 2 * pad_r + 1))
        gnd_closed = cv2.morphologyEx(gnd_bin, cv2.MORPH_CLOSE, k_close)
        gnd_env = cv2.dilate(gnd_closed, k_pad) > 0

    safe_sky = np.where(gnd_env, np.uint8(0), safe_base)
    if not np.any(safe_sky):
        return safe_base if np.any(safe_base) else mask_bin
    return safe_sky


def estimate_smooth_sky_background(frame_rgb: np.ndarray, safe_sky: np.ndarray) -> Optional[np.ndarray]:
    """
    Estima un modelo suave 2D de baja frecuencia del fondo celeste (polución lumínica/viñeteo)
    en coordenadas de cámara usando exclusivamente píxeles de cielo abierto (`safe_sky > 0`).
    Retorna un array pequeño float32 (sh, sw, C) o None si no hay cielo suficiente.
    """
    h, w, c = frame_rgb.shape
    scale = max(1, min(h, w) // 100)
    sh, sw = max(16, h // scale), max(16, w // scale)

    small_img = cv2.resize(frame_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    safe_s = cv2.resize(safe_sky.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    valid_s = (safe_s > 0.9).astype(np.float32)
    if float(np.sum(valid_s)) < 25.0:
        valid_s = (safe_s > 0.5).astype(np.float32)
    if float(np.sum(valid_s)) < 16.0:
        return None

    k_star = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sigma = max(6.0, min(sh, sw) * 0.10)
    den = cv2.GaussianBlur(valid_s, (0, 0), sigmaX=sigma, sigmaY=sigma)

    bg_low = np.empty((sh, sw, c), dtype=np.float32)
    valid_bool = valid_s > 0.5
    for ch in range(c):
        ch_ns = cv2.morphologyEx(small_img[..., ch], cv2.MORPH_OPEN, k_star)
        sky_med = float(np.median(ch_ns[valid_bool]))
        num = cv2.GaussianBlur(ch_ns * valid_s, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bg_low[..., ch] = np.where(den > 1e-3, num / np.maximum(den, 1e-3), sky_med)
    return bg_low


def apply_sky_gradient_offset(
    frame_rgb: np.ndarray,
    bg_low: np.ndarray,
    anchor: np.ndarray,
    sign: float = -1.0,
    min_val: Optional[float] = -0.45,
) -> np.ndarray:
    """
    Aplica in-place canal a canal `frame += sign * (upsample(bg_low) - anchor)`.
    Con `sign=-1.0` nivela el gradiente atmosférico 2D antes del warp; con `sign=+1.0`
    restaura el gradiente natural de la toma de referencia tras el apilado.
    """
    h, w, c = frame_rgb.shape
    if c == 3 and frame_rgb.dtype == np.float32 and frame_rgb.flags["C_CONTIGUOUS"]:
        astroloom_rs.subframe_bg_offset_inplace_rs(
            frame_rgb,
            np.ascontiguousarray(bg_low, dtype=np.float32),
            [float(anchor[0]), float(anchor[1]), float(anchor[2])],
            float(sign),
            float(min_val) if min_val is not None else None,
            None,
        )
        return frame_rgb

    for ch in range(c):
        bg_ch = cv2.resize(bg_low[..., ch], (w, h), interpolation=cv2.INTER_LINEAR)
        bg_ch -= float(anchor[ch])
        if sign < 0.0:
            np.subtract(frame_rgb[..., ch], bg_ch, out=frame_rgb[..., ch])
        else:
            np.add(frame_rgb[..., ch], bg_ch, out=frame_rgb[..., ch])
        del bg_ch
        if min_val is not None:
            np.maximum(frame_rgb[..., ch], float(min_val), out=frame_rgb[..., ch])
    return frame_rgb


def align_single_light_task(args: tuple) -> dict:
    (
        idx, path, total_lights, temp_dir, mode,
        p_md, p_mf, p_mb, p_mask, p_ref_gray,
        ref_kps_pts, ref_desc, norm_type,
        w, h, lp_method, lp_strength, ref_stats
    ) = args[:18]
    use_ram_buffer = bool(args[18]) if len(args) > 18 else False
    lens_config = args[19] if len(args) > 19 else None
    p_safe_sky = args[20] if len(args) > 20 else None
    ref_bg_anchor = args[21] if len(args) > 21 else None
    refl_ctx = args[22] if len(args) > 22 else None
    calib_pedestals = args[23] if len(args) > 23 else None
    dark_pedestal, bias_pedestal = calib_pedestals if calib_pedestals is not None else (None, None)
    need_stack_ground = (
        bool(args[24])
        if len(args) > 24
        else (mode == "fixed_tripod" and (p_mask is not None or refl_ctx is not None))
    )
    shared_ctx = args[25] if len(args) > 25 and isinstance(args[25], dict) else {}
    icc_profile = shared_ctx.get("icc_profile")
    pre_eroded_mask = shared_ctx.get("pre_eroded_mask")
    shared_raw_shape = shared_ctx.get("raw_shape")

    filename = os.path.basename(path)
    res = {
        "idx": idx,
        "filename": filename,
        "success": False,
        "error": None,
        "sky_data": None,
        "gnd_data": None,
        "refl_data": None,
        "inliers": 0,
        "refl_inliers": 0,
        "dx": 0.0,
        "dy": 0.0,
        "fit_scale": None,
        "fit_offset": None
    }

    opened_mmaps = []

    def _resolve_master(src, raw_shp):
        if src is None:
            return None
        if isinstance(src, np.ndarray):
            return src
        if isinstance(src, str) and os.path.exists(src):
            mm = _load_memmap_master(src, h, w, raw_shp)
            if isinstance(mm, np.memmap):
                opened_mmaps.append(mm)
            return mm
        return None

    def _resolve_2d(src, dtype):
        if src is None:
            return None
        if isinstance(src, np.ndarray):
            return src
        if isinstance(src, str) and os.path.exists(src):
            mm = np.memmap(src, dtype=dtype, mode='r', shape=(h, w))
            opened_mmaps.append(mm)
            return mm
        return None

    try:
        # Carga en memoria compartida (ThreadPool) o memmap si se recibieron rutas .bin
        raw_shape = (
            shared_raw_shape
            if shared_raw_shape is not None
            else (
                get_raw_cfa_dimensions(path)
                if (_is_raw_file(path) and any(isinstance(x, str) for x in (p_md, p_mf, p_mb)))
                else None
            )
        )
        master_dark = _resolve_master(p_md, raw_shape)
        master_bias = _resolve_master(p_mb, raw_shape)
        master_flat = _resolve_master(p_mf, raw_shape)
        sky_mask = _resolve_2d(p_mask, np.float32)
        ref_gray_src = _resolve_2d(p_ref_gray, np.uint8)
        ref_gray = np.asarray(ref_gray_src) if ref_gray_src is not None else None

        calibrated_frame = load_image_as_float32(
            path,
            color_space=icc_profile,
            master_dark=master_dark,
            master_flat=master_flat,
            master_bias=master_bias,
            dark_pedestal=dark_pedestal,
            bias_pedestal=bias_pedestal,
        )
        del master_dark, master_flat, master_bias

        if lens_config is not None:
            from core.lens_profiles import apply_lens_correction_to_frame
            calibrated_frame = apply_lens_correction_to_frame(calibrated_frame, lens_config)

        det_res = detect_sky_stars(
            calibrated_frame,
            sky_mask=sky_mask,
            pre_eroded_mask=pre_eroded_mask,
            return_gray_u8=True,
        )
        if len(det_res) == 4:
            curr_kp, curr_desc, _, curr_gray = det_res
        else:
            curr_kp, curr_desc, _ = det_res
            curr_gray = None
        if curr_desc is None or len(curr_kp) < 15:
            raise RuntimeError(f"Solo se detectaron {len(curr_kp) if curr_kp else 0} estrellas.")

        bf = cv2.BFMatcher(norm_type, crossCheck=False)
        matches = bf.knnMatch(ref_desc, curr_desc, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]

        if len(good) < 10:
            raise RuntimeError(f"Correspondencias insuficientes con la referencia ({len(good)} pares).")

        if curr_gray is None:
            curr_gray_f32 = cv2.cvtColor(calibrated_frame, cv2.COLOR_RGB2GRAY)
            curr_gray = np.clip(curr_gray_f32 * 255.0, 0, 255).astype(np.uint8)
            del curr_gray_f32

        ref_matched_kps = [cv2.KeyPoint(ref_kps_pts[m.queryIdx][0], ref_kps_pts[m.queryIdx][1], 1.0) for m in good]
        curr_matched_kps = [curr_kp[m.trainIdx] for m in good]

        dst_pts = refine_star_centroids(ref_gray, ref_matched_kps)
        src_pts = refine_star_centroids(curr_gray, curr_matched_kps)
        del curr_gray, ref_gray, curr_kp, curr_desc, matches, good

        H_matrix, inliers = cv2.findHomography(
            src_pts, dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.0,
            maxIters=5000,
            confidence=0.995
        )

        if H_matrix is None or not _is_sane_homography(H_matrix):
            H_aff, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
            if H_aff is None:
                raise RuntimeError("Fallo RANSAC en homografía.")
            H_matrix = np.vstack([H_aff, [0.0, 0.0, 1.0]])
            if not _is_sane_homography(H_matrix):
                raise RuntimeError("Homografía degenerada o fuera de rango físico.")

        num_inliers = int(np.sum(inliers)) if inliers is not None else 0

        # Refinamiento TPS no rígido: solo apto para tomas de cielo profundo (tracker) sin suelo estático.
        # En trípode fijo (fixed_tripod con suelo estático) la escena se compone de suelo estático y cielo móvil;
        # la proyección RANSAC homográfica planar es estrictamente la proyección matemática correcta.
        tps_maps = None
        if mode != "fixed_tripod" and inliers is not None and num_inliers >= 30 and len(src_pts) >= 30:
            inlier_mask = inliers.ravel() > 0
            tps_maps = compute_tps_remap_grid(
                src_pts[inlier_mask],
                dst_pts[inlier_mask],
                H_matrix,
                w, h
            )
        del dst_pts, src_pts, inliers

        # 1. Preservar toma de suelo estática solo si se va a apilar el suelo en trípode fijo
        if mode == "fixed_tripod" and need_stack_ground:
            if use_ram_buffer:
                res["gnd_data"] = calibrated_frame.copy()
            else:
                p_gnd = os.path.join(temp_dir, f"gnd_{idx-1:04d}.bin")
                save_frame_float32(p_gnd, calibrated_frame)
                res["gnd_data"] = p_gnd

        # 1b. Segundo pase opcional para reflejo de estrellas en agua (antes de que LP mutile el frame)
        if refl_ctx is not None and mode == "fixed_tripod":
            p_refl_mask = refl_ctx.get("p_refl_mask")
            p_safe_refl = refl_ctx.get("p_safe_refl")
            ref_refl_pts = refl_ctx.get("ref_refl_pts")
            refl_stats = refl_ctx.get("refl_stats")
            refl_mask_arr = _resolve_2d(p_refl_mask, np.float32)
            if isinstance(p_safe_refl, np.ndarray):
                safe_refl_arr = p_safe_refl
            elif isinstance(p_safe_refl, str) and os.path.exists(p_safe_refl):
                safe_refl_arr = np.fromfile(p_safe_refl, dtype=np.uint8).reshape((h, w))
            else:
                safe_refl_arr = None
            if refl_mask_arr is not None:
                warped_refl, r_inl = _align_reflection_region(
                    calibrated_frame,
                    refl_mask_arr,
                    safe_refl_arr,
                    ref_refl_pts,
                    H_matrix,
                    refl_stats,
                    w, h,
                    sky_mask=sky_mask,
                )
                if warped_refl is not None:
                    res["refl_inliers"] = r_inl
                    if use_ram_buffer:
                        res["refl_data"] = warped_refl
                    else:
                        p_refl = os.path.join(temp_dir, f"refl_{idx-1:04d}.bin")
                        save_frame_float32(p_refl, warped_refl)
                        res["refl_data"] = p_refl
                    del warped_refl
            del refl_mask_arr, safe_refl_arr

        # 2. Preprocesar contaminación lumínica en el fotograma para el CIELO
        calibrated_processed = preprocess_subframe_lp(
            calibrated_frame,
            method=lp_method,
            strength=lp_strength,
            sky_mask=sky_mask,
            ref_stats=ref_stats
        )

        # 2b. Normalización Fotométrica Lineal (Linear Fit) respecto a la referencia
        if ref_stats is not None and ref_stats.get("linear_fit", True) and "mad" in ref_stats:
            calibrated_processed, fit_info = apply_linear_fit_normalization(
                calibrated_processed,
                ref_stats,
                sky_mask=sky_mask,
                in_place=True
            )
            res["fit_scale"] = fit_info["scale"]
            res["fit_offset"] = fit_info["offset"]

        # 3. Envolvente segura del suelo + nivelación de gradiente 2D pre-warp (evita bandas y ringing)
        safe_sky = None
        if isinstance(p_safe_sky, np.ndarray):
            safe_sky = p_safe_sky
        elif isinstance(p_safe_sky, str) and os.path.exists(p_safe_sky):
            safe_sky = np.fromfile(p_safe_sky, dtype=np.uint8).reshape((h, w))
        elif sky_mask is not None:
            safe_sky = build_sky_exclusion_mask(sky_mask)

        if safe_sky is not None:
            sky_fill = None
            if mode == "fixed_tripod" and ref_bg_anchor is not None:
                curr_bg_low = estimate_smooth_sky_background(calibrated_processed, safe_sky)
                if curr_bg_low is not None:
                    apply_sky_gradient_offset(
                        calibrated_processed,
                        curr_bg_low,
                        ref_bg_anchor,
                        sign=-1.0,
                        min_val=-0.45,
                    )
                    sky_fill = np.asarray(ref_bg_anchor, dtype=np.float32)
                    del curr_bg_low
            if np.any(safe_sky == 0):
                if sky_fill is None:
                    sub_f = calibrated_processed[::8, ::8]
                    sub_s = safe_sky[::8, ::8] > 0
                    sky_fill = (
                        np.median(sub_f[sub_s], axis=0).astype(np.float32)
                        if np.any(sub_s)
                        else np.median(sub_f, axis=(0, 1)).astype(np.float32)
                    )
                    del sub_f, sub_s
                calibrated_processed[safe_sky == 0] = sky_fill

        # Warp con BORDER_REPLICATE para evitar ringing contra el centinela -1.0,
        # y acotar a >= -0.45 para que el ringing de Lanczos4/Cubic nunca cruce el umbral -0.5.
        if tps_maps is not None:
            warped = cv2.remap(
                calibrated_processed, tps_maps[0], tps_maps[1],
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )
        else:
            warped = cv2.warpPerspective(
                calibrated_processed, H_matrix, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        np.maximum(warped, -0.45, out=warped)
        del calibrated_processed, calibrated_frame

        # 4. Excluir píxeles fuera de encuadre y el suelo desplazado con centinela exacto -1.0
        validity_src = safe_sky if safe_sky is not None else np.ones((h, w), dtype=np.uint8)
        if tps_maps is not None:
            warped_mask = cv2.remap(
                validity_src, tps_maps[0], tps_maps[1],
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
        else:
            warped_mask = cv2.warpPerspective(
                validity_src, H_matrix, (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
        warped[warped_mask == 0] = -1.0
        del warped_mask, validity_src
        if safe_sky is not None:
            del safe_sky
        del sky_mask

        if use_ram_buffer:
            res["sky_data"] = np.ascontiguousarray(warped, dtype=np.float32)
        else:
            p_sky = os.path.join(temp_dir, f"sky_{idx-1:04d}.bin")
            save_frame_float32(p_sky, warped)
            res["sky_data"] = p_sky

        del warped

        res["success"] = True
        res["inliers"] = num_inliers
        res["dx"] = float(H_matrix[0, 2])
        res["dy"] = float(H_matrix[1, 2])

    except Exception as exc:
        res["error"] = str(exc)
    finally:
        for mm in opened_mmaps:
            if hasattr(mm, "_mmap") and mm._mmap is not None:
                try:
                    mm._mmap.close()
                except Exception:
                    pass
        opened_mmaps.clear()

    return res
