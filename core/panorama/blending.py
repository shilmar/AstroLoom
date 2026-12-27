# core/panorama/blending.py
"""Partición Voronoi, fusión multibanda/homografía, spill de capas y auto-recorte de panorámicas."""

import gc
import os
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

from core.panorama.geometry import _warp_panel_with_distortion
from core.panorama.models import (
    PanoramaSettings,
    find_maximum_inscribed_rectangle,
)
from core.panorama.photometry import apply_photometric_vignette
from core.stacking import compose_sky_ground_with_anti_ghosting, load_image_as_float32


def _spill_panel_layer(
    spill_dir: str,
    idx: int,
    src_path: str,
    rgb_f32: np.ndarray,
    mask_u8: np.ndarray,
    left: int,
    top: int,
) -> Optional[Dict[str, Any]]:
    """Guarda en disco temporal el recorte proyectado (uint16) y máscara de costura (uint8) de un panel."""
    try:
        h_p, w_p = rgb_f32.shape[:2]
        if h_p <= 0 or w_p <= 0:
            return None
        rgb_path = os.path.join(spill_dir, f"panel_{idx:03d}_rgb.npy")
        mask_path = os.path.join(spill_dir, f"panel_{idx:03d}_mask.npy")
        rgb_u16 = np.clip(rgb_f32 * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
        np.save(rgb_path, rgb_u16)
        np.save(mask_path, np.ascontiguousarray(mask_u8, dtype=np.uint8))
        stem = os.path.splitext(os.path.basename(src_path))[0]
        return {
            "name": f"Panel {idx + 1:02d} - {stem}",
            "left": int(left),
            "top": int(top),
            "right": int(left + w_p),
            "bottom": int(top + h_p),
            "rgb_path": rgb_path,
            "mask_path": mask_path,
        }
    except OSError:
        return None


def compute_voronoi_partition(
    n: int,
    proj_type: str,
    focal_full: float,
    warper: Any,
    rmats_corr: List[np.ndarray],
    cur_w: int,
    cur_h: int,
    cur_dcx: float,
    cur_dcy: float,
    lens_k1: float,
    lens_k2: float,
    min_x: int,
    min_y: int,
    canvas_w: int,
    canvas_h: int,
    abort_flag: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, float]:
    """Calcula la partición Voronoi por mapa de distancias a escala reducida o 1:1."""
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
        K_v = np.array(
            [[v_focal, 0, v_cur_w / 2.0], [0, v_focal, v_cur_h / 2.0], [0, 0, 1]],
            dtype=np.float32,
        )
        v_min_x = int(round(min_x * v_scale))
        v_min_y = int(round(min_y * v_scale))
    else:
        vw, vh = canvas_w, canvas_h
        v_warper = warper
        v_cur_w, v_cur_h = cur_w, cur_h
        v_dcx, v_dcy = cur_dcx, cur_dcy
        K_v = np.array(
            [[focal_full, 0, cur_w / 2.0], [0, focal_full, cur_h / 2.0], [0, 0, 1]],
            dtype=np.float32,
        )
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
            v_warper,
            panel_mask_sm,
            K_v,
            rmats_corr[i].astype(np.float32),
            lens_k1,
            lens_k2,
            v_dcx,
            v_dcy,
            cv2.INTER_NEAREST,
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
    return np.ascontiguousarray(best_idx_sm, dtype=np.int16), v_scale


def blend_3d_warped_panels(
    panels_paths: List[str],
    settings: PanoramaSettings,
    warper: Any,
    K: np.ndarray,
    rmats_corr: List[np.ndarray],
    best_idx_sm: np.ndarray,
    v_scale: float,
    scale_canvas: float,
    cur_w: int,
    cur_h: int,
    cur_dcx: float,
    cur_dcy: float,
    lens_k1: float,
    lens_k2: float,
    min_x: int,
    min_y: int,
    canvas_w: int,
    canvas_h: int,
    panel_gains_rgb: np.ndarray,
    joint_vig_a: float,
    joint_vig_b: float,
    use_joint_vig: bool,
    lens_vig_active: bool,
    clean_imgs_small: Optional[List[np.ndarray]] = None,
    sky_masks_sm: Optional[List[np.ndarray]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    load_image_fn: Callable[[str], np.ndarray] = load_image_as_float32,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[Dict[str, Any]], Optional[str]]:
    """Proyecta y fusiona paneles 3D mediante MultiBandBlenderRs con desacoplamiento cielo/suelo."""
    n = len(panels_paths)
    num_bands = max(1, min(6, settings.blend_bands if settings.blend_bands > 0 else 5))
    blender_sky = astroloom_rs.MultiBandBlenderRs(num_bands)
    blender_sky.prepare(int(canvas_w), int(canvas_h))
    panel_spill_dir: Optional[str] = tempfile.mkdtemp(prefix="astroloom_spill_pano_")
    panel_layers: List[Dict[str, Any]] = []

    has_ground = sky_masks_sm is not None
    ground_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32) if has_ground else None
    sky_mask_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32) if has_ground else None

    try:
        for i in range(n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")

            if progress_callback:
                prog = int(65 + 25 * (i / n))
                progress_callback(prog, f"Proyectando y fusionando panel {i + 1}/{n}: {os.path.basename(panels_paths[i])}...")

            if getattr(settings, "preview_scale", 1.0) < 1.0 and clean_imgs_small is not None and i < len(clean_imgs_small):
                img_f = clean_imgs_small[i].astype(np.float32) / 255.0
                if img_f.shape[:2] != (cur_h, cur_w):
                    img_f = cv2.resize(img_f, (cur_w, cur_h), interpolation=cv2.INTER_AREA)
            else:
                img_f = load_image_fn(panels_paths[i])
                if getattr(settings, "lens_config", None):
                    from core.lens_profiles import apply_lens_correction_to_frame
                    img_f = apply_lens_correction_to_frame(img_f, settings.lens_config)
                if scale_canvas != 1.0:
                    img_f = cv2.resize(img_f, (cur_w, cur_h), interpolation=cv2.INTER_AREA)

            img_f = np.ascontiguousarray(img_f, dtype=np.float32)
            p_gain_rgb = panel_gains_rgb[i] if i < len(panel_gains_rgb) else (1.0, 1.0, 1.0)
            if use_joint_vig:
                apply_photometric_vignette(img_f, joint_vig_a, joint_vig_b, p_gain_rgb)
            else:
                v_amt = 0.0 if lens_vig_active else (
                    getattr(settings, "vignette_amount", 0.5) if settings.exposure_comp else 0.0
                )
                if v_amt > 0.01:
                    astroloom_rs.apply_vignette_and_gain_rs(img_f, float(v_amt), 1.0)
                apply_photometric_vignette(img_f, 0.0, 0.0, p_gain_rgb)

            corner, w_img = _warp_panel_with_distortion(
                warper,
                img_f,
                K,
                rmats_corr[i].astype(np.float32),
                lens_k1,
                lens_k2,
                cur_dcx,
                cur_dcy,
                cv2.INTER_LINEAR,
            )
            del img_f

            gx = corner[0] - min_x
            gy = corner[1] - min_y

            w_mask_sky = None
            if has_ground and sky_masks_sm is not None:
                m_sky_full = cv2.resize(sky_masks_sm[i], (cur_w, cur_h), interpolation=cv2.INTER_LINEAR)
                _, w_mask_sky = _warp_panel_with_distortion(
                    warper,
                    m_sky_full,
                    K,
                    rmats_corr[i].astype(np.float32),
                    lens_k1,
                    lens_k2,
                    cur_dcx,
                    cur_dcy,
                    cv2.INTER_LINEAR,
                )
                del m_sky_full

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
            del w_mask_c

            seam_feed = np.ascontiguousarray(seam_dilated, dtype=np.uint8)
            if panel_spill_dir is not None:
                entry = _spill_panel_layer(
                    panel_spill_dir, i, panels_paths[i], w_img_c, seam_feed, int(gx), int(gy)
                )
                if entry is not None:
                    panel_layers.append(entry)
            blender_sky.feed(w_img_c, seam_feed, int(gx), int(gy))
            del w_img_c, seam_feed, seam_dilated, w_mask_sky, w_img
            gc.collect()
    except Exception:
        if panel_spill_dir and os.path.isdir(panel_spill_dir):
            shutil.rmtree(panel_spill_dir, ignore_errors=True)
        raise

    stitched_sky = blender_sky.blend()
    del blender_sky

    total_mask_sm = (best_idx_sm >= 0).astype(np.uint8) * 255
    total_mask = (
        cv2.resize(total_mask_sm, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)
        if v_scale < 1.0 else total_mask_sm
    )
    del total_mask_sm

    sky_mask_final_pano: Optional[np.ndarray] = None
    if has_ground and sky_mask_canvas is not None and ground_canvas is not None and np.mean(sky_mask_canvas) <= 0.98:
        if progress_callback:
            progress_callback(92, "Componiendo cielo y suelo con protección de horizonte y follaje...")
        blended_img = compose_sky_ground_with_anti_ghosting(stitched_sky, ground_canvas, sky_mask_canvas, in_place=True)
        if getattr(settings, "annotate_constellations", False):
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
    return blended_img, total_mask, sky_mask_final_pano, panel_layers, panel_spill_dir


def blend_homography_fallback(
    panels_paths: List[str],
    connected_indices: List[int],
    global_H: Dict[int, np.ndarray],
    full_w: int,
    full_h: int,
    scale_to_full: float,
    settings: PanoramaSettings,
    max_canvas_pixels: int,
    max_canvas_dim: int,
    clean_imgs_small: Optional[List[np.ndarray]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    load_image_fn: Callable[[str], np.ndarray] = load_image_as_float32,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], Optional[str], int, int, str]:
    """Fusión por homografía 2D ponderada por distancia cuando no hay calibración 3D o es proyección plana."""
    all_corners_x: List[float] = []
    all_corners_y: List[float] = []
    for idx in connected_indices:
        H = global_H[idx]
        corners = np.array(
            [[0, 0, 1], [full_w, 0, 1], [full_w, full_h, 1], [0, full_h, 1]],
            dtype=np.float64,
        ).T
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

    base_scale = float(settings.preview_scale) if getattr(settings, "preview_scale", 1.0) < 1.0 else 1.0
    scale_factor = base_scale
    cur_w_est = canvas_w * scale_factor
    cur_h_est = canvas_h * scale_factor
    rescaled_note = ""
    if base_scale >= 1.0 and (cur_w_est * cur_h_est > max_canvas_pixels or max(cur_w_est, cur_h_est) > max_canvas_dim):
        orig_mp = (canvas_w * canvas_h) / 1e6
        s_mp = np.sqrt(max_canvas_pixels / (cur_w_est * cur_h_est)) if cur_w_est * cur_h_est > max_canvas_pixels else 1.0
        s_dim = float(max_canvas_dim) / max(cur_w_est, cur_h_est) if max(cur_w_est, cur_h_est) > max_canvas_dim else 1.0
        scale_factor *= min(s_mp, s_dim)
        rescaled_note = f" (reescalada desde {orig_mp:.1f} MP por límite de {max_canvas_pixels // 1_000_000} MP)"

    canvas_w = int(canvas_w * scale_factor)
    canvas_h = int(canvas_h * scale_factor)

    T = np.array(
        [[scale_factor, 0, -min_x * scale_factor], [0, scale_factor, -min_y * scale_factor], [0, 0, 1]],
        dtype=np.float64,
    )

    accum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    weight_sum = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
    total_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    panel_spill_dir: Optional[str] = tempfile.mkdtemp(prefix="astroloom_spill_pano_")
    panel_layers: List[Dict[str, Any]] = []

    num_conn = len(connected_indices)
    try:
        for i, idx in enumerate(connected_indices):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            if progress_callback:
                prog = int(60 + 30 * (i / num_conn))
                progress_callback(prog, f"Proyectando y fusionando panel {i + 1}/{num_conn}...")

            if getattr(settings, "preview_scale", 1.0) < 1.0 and clean_imgs_small is not None and idx < len(clean_imgs_small):
                img_f = clean_imgs_small[idx].astype(np.float32) / 255.0
                h, w = img_f.shape[:2]
                mask_src = np.ones((h, w), dtype=np.uint8) * 255
                S = np.diag([scale_to_full, scale_to_full, 1.0])
                H_final = T @ global_H[idx] @ S
            else:
                img_f = load_image_fn(panels_paths[idx])
                h, w = img_f.shape[:2]
                mask_src = np.ones((h, w), dtype=np.uint8) * 255
                H_final = T @ global_H[idx]

            warped_img = cv2.warpPerspective(img_f, H_final, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
            warped_mask = cv2.warpPerspective(mask_src, H_final, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST)
            del img_f, mask_src

            bx, by, bw, bh = cv2.boundingRect((warped_mask > 127).astype(np.uint8))
            if bw > 0 and bh > 0 and panel_spill_dir is not None:
                entry = _spill_panel_layer(
                    panel_spill_dir,
                    i,
                    panels_paths[idx],
                    warped_img[by:by + bh, bx:bx + bw],
                    warped_mask[by:by + bh, bx:bx + bw],
                    bx,
                    by,
                )
                if entry is not None:
                    panel_layers.append(entry)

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
    except Exception:
        if panel_spill_dir and os.path.isdir(panel_spill_dir):
            shutil.rmtree(panel_spill_dir, ignore_errors=True)
        raise

    valid_norm = weight_sum > 1e-5
    accum[valid_norm.squeeze()] /= weight_sum[valid_norm.squeeze()]
    blended_img = np.clip(accum, 0.0, 1.0)
    del weight_sum
    gc.collect()
    return blended_img, total_mask, panel_layers, panel_spill_dir, canvas_w, canvas_h, rescaled_note


def apply_auto_crop_inscribed(
    blended_img: np.ndarray,
    total_mask: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Calcula el rectángulo máximo inscrito tras erosión de seguridad y devuelve el recorte."""
    canvas_h, canvas_w = total_mask.shape[:2]
    ksize = max(15, int(min(canvas_w, canvas_h) * 0.004))
    if ksize % 2 == 0:
        ksize += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    eroded_mask = cv2.erode(total_mask, kernel)
    mask_for_crop = eroded_mask if np.count_nonzero(eroded_mask) > 1000 else total_mask
    rx, ry, rw, rh = find_maximum_inscribed_rectangle(mask_for_crop)
    return blended_img[ry:ry + rh, rx:rx + rw].copy(), (rx, ry, rw, rh)
