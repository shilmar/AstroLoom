"""Fusión fotométrica de flujo neto, caché proxy de tiempo virtual y exportación PSD multicapa."""
import gc
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

from core.meteors.astrometry import compute_virtual_time_homographies
from core.meteors.models import (
    HAS_PYTOSHOP,
    HAS_RUST,
    MeteorCandidate,
    _pkg_attr,
    load_fast_meteor_frame,
    logger,
)
from core.stacking import get_image_dimensions, load_image_as_float32


def _load_meteor_source_frame(
    filepath: str,
    lens_config: Optional[Dict[str, Any]],
    last_loaded: Optional[Tuple[str, np.ndarray]],
) -> Tuple[np.ndarray, Tuple[str, np.ndarray]]:
    """Carga una toma nativa en float32 y aplica rectificado óptico si está activo, reutilizando el último frame."""
    if last_loaded is not None and last_loaded[0] == filepath:
        return last_loaded[1], last_loaded
    src_img = load_image_as_float32(filepath)
    if lens_config is not None:
        from core.lens_profiles import apply_lens_correction_to_frame
        src_img = apply_lens_correction_to_frame(src_img, lens_config)
    return src_img, (filepath, src_img)


def _prepare_ground_mask(
    ground_mask: Optional[np.ndarray],
    target_hw: Tuple[int, int],
    feather_px: int = 10,
) -> Optional[np.ndarray]:
    """Normaliza la máscara de horizonte a float32 [0, 1] donde 1.0=suelo y 0.0=cielo."""
    if ground_mask is None or ground_mask.size == 0:
        return None
    g_raw = ground_mask.astype(np.float32)
    if g_raw.ndim == 3:
        g_raw = cv2.cvtColor(g_raw, cv2.COLOR_RGB2GRAY)
    max_g = float(np.max(g_raw))
    if max_g > 1.05:
        g_raw /= (65535.0 if max_g > 255.0 else 255.0)
    h_m = g_raw.shape[0]
    top_mean = float(np.mean(g_raw[:max(1, int(h_m * 0.15)), :]))
    bot_mean = float(np.mean(g_raw[-max(1, int(h_m * 0.15)):, :]))
    gmask = (1.0 - g_raw) if (top_mean >= bot_mean) else g_raw
    if gmask.shape[:2] != target_hw:
        gmask = cv2.resize(gmask, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    if feather_px > 0:
        k = 2 * feather_px + 1
        gmask = cv2.GaussianBlur(gmask, (k, k), feather_px / 2.0)
    return np.clip(gmask, 0.0, 1.0)


def _compute_sky_fill_value(
    img: np.ndarray,
    gmask: Optional[np.ndarray],
    upper_dark: bool = False,
) -> Any:
    """Estima la mediana del cielo (cerca del horizonte o cielo superior oscuro para bordes)."""
    if upper_dark:
        h = img.shape[0]
        top_slice = img[:max(1, h // 3), ::4]
        if gmask is not None:
            top_g = gmask[:max(1, h // 3), ::4]
            sky_top = top_slice[top_g < 0.25]
            if sky_top.size >= 32:
                val = np.percentile(sky_top, 10, axis=0)
                return tuple(float(v) for v in np.atleast_1d(val)) if img.ndim == 3 else float(val)
        val = np.percentile(top_slice, 10, axis=(0, 1) if img.ndim == 3 else None)
        return tuple(float(v) for v in np.atleast_1d(val)) if img.ndim == 3 else float(val)

    if gmask is not None:
        band = (gmask > 0.05) & (gmask < 0.45)
        if np.sum(band) < 64:
            band = (gmask < 0.5)
        if np.any(band):
            med = np.median(img[band], axis=0)
            return tuple(float(v) for v in np.atleast_1d(med)) if img.ndim == 3 else float(med)
    med = np.median(img[::4, ::4], axis=(0, 1) if img.ndim == 3 else None)
    return tuple(float(v) for v in np.atleast_1d(med)) if img.ndim == 3 else float(med)


def warp_sky_to_time(
    base_image: np.ndarray,
    H_sky: Optional[np.ndarray],
    ground_mask: Optional[np.ndarray] = None,
    feather_px: int = 10,
    interpolation: int = cv2.INTER_LANCZOS4,
) -> np.ndarray:
    """Rota solo la región del cielo mediante `H_sky`, manteniendo el paisaje estático bajo `ground_mask`."""
    base_f = np.ascontiguousarray(base_image, dtype=np.float32)
    if H_sky is None or np.allclose(H_sky, np.eye(3, dtype=np.float32), atol=1e-4):
        return base_f.copy()

    h, w = base_f.shape[:2]
    gmask = _prepare_ground_mask(ground_mask, (h, w), feather_px=feather_px)
    sky_fill = _compute_sky_fill_value(base_f, gmask, upper_dark=False)
    border_fill = _compute_sky_fill_value(base_f, gmask, upper_dark=True)
    if gmask is not None:
        sky_src = base_f.copy()
        fill_arr = np.asarray(sky_fill, dtype=np.float32)
        sky_src[gmask > 0.25] = fill_arr
    else:
        sky_src = base_f

    warped = cv2.warpPerspective(
        sky_src, H_sky, (w, h),
        flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=border_fill,
    )
    if gmask is not None:
        g3 = gmask[..., None] if warped.ndim == 3 else gmask
        warped = warped * (1.0 - g3) + base_f * g3
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def _extract_meteor_net_patch(
    src_img: np.ndarray,
    cand: MeteorCandidate,
    feather_px: int = 10,
    coord_scale: float = 1.0,
) -> Optional[Tuple[int, int, int, int, np.ndarray, np.ndarray]]:
    """Aísla el parche diferencial y su máscara de cápsula con puerta de ruido MAD."""
    h_src, w_src = src_img.shape[:2]
    f_px = max(1, int(round(feather_px * coord_scale))) if feather_px > 0 else 0
    pad = max(12 if coord_scale < 0.99 else 24, int(round(cand.thickness_px * coord_scale * 2.0)) + f_px)
    x1, y1, x2, y2 = cand.bbox
    x1_p = max(0, int(np.floor(x1 * coord_scale)) - pad)
    y1_p = max(0, int(np.floor(y1 * coord_scale)) - pad)
    x2_p = min(w_src, int(np.ceil(x2 * coord_scale)) + pad)
    y2_p = min(h_src, int(np.ceil(y2 * coord_scale)) + pad)

    patch = src_img[y1_p:y2_p, x1_p:x2_p]
    if patch.size == 0:
        return None

    p_start = (int(round(cand.start_pt[0] * coord_scale - x1_p)), int(round(cand.start_pt[1] * coord_scale - y1_p)))
    p_end = (int(round(cand.end_pt[0] * coord_scale - x1_p)), int(round(cand.end_pt[1] * coord_scale - y1_p)))
    thick = max(4 if coord_scale < 0.99 else 6, int(round(cand.thickness_px * coord_scale * 1.5)) + (2 if coord_scale < 0.99 else 4))

    if patch.ndim == 3 and patch.shape[2] == 3 and HAS_RUST and hasattr(astroloom_rs, "extract_meteor_net_patch_rs"):
        delta, mask_final = astroloom_rs.extract_meteor_net_patch_rs(
            np.ascontiguousarray(patch, dtype=np.float32),
            (float(p_start[0]), float(p_start[1])),
            (float(p_end[0]), float(p_end[1])),
            float(thick),
            float(f_px),
        )
        return x1_p, y1_p, x2_p, y2_p, delta, mask_final

    mask_capsule_f = astroloom_rs.compute_meteor_capsule_mask_rs(
        patch.shape[0], patch.shape[1],
        (float(p_start[0]), float(p_start[1])),
        (float(p_end[0]), float(p_end[1])),
        float(thick),
        float(f_px),
    )
    mask_capsule = (mask_capsule_f > 0.5).astype(np.uint8)

    is_sky = (mask_capsule == 0)
    if np.sum(is_sky) > 25:
        bg_src = np.percentile(patch[is_sky], 30, axis=0)
    else:
        bg_src = np.percentile(patch, 25, axis=(0, 1) if patch.ndim > 2 else 0)

    delta = patch - bg_src
    delta_lum = delta.squeeze() if delta.ndim == 3 else delta
    sky_delta_lum = delta_lum[is_sky] if np.sum(is_sky) > 25 else delta_lum

    neg_sky = sky_delta_lum[sky_delta_lum < 0]
    if len(neg_sky) > 10:
        sigma_sky = float(1.4826 * np.median(np.abs(neg_sky)))
    else:
        sigma_sky = float(np.std(sky_delta_lum)) if sky_delta_lum.size > 0 else 0.003

    noise_floor = max(2.0 * sigma_sky, 0.003)
    noise_ceil = max(3.5 * sigma_sky, 0.008)
    mask_gate = np.clip((delta_lum - noise_floor) / max(noise_ceil - noise_floor, 1e-5), 0.0, 1.0)
    mask_final = cv2.GaussianBlur(mask_capsule_f * mask_gate, (3, 3), 0.8)
    return x1_p, y1_p, x2_p, y2_p, delta.astype(np.float32), mask_final.astype(np.float32)


def _resolve_candidate_flux_boost(
    cand_id: int,
    cand_boost: float,
    global_boost: float,
    flux_boost_map: Optional[Dict[int, float]] = None,
) -> float:
    """Combina el multiplicador global con el ajuste individual del candidato (>= 0)."""
    if flux_boost_map is not None and cand_id in flux_boost_map:
        per_cand = float(flux_boost_map[cand_id])
    else:
        per_cand = float(cand_boost)
    return max(0.0, float(global_boost) * max(0.0, per_cand))


def compose_meteor_shower_image(
    base_image: np.ndarray,
    candidates: List[MeteorCandidate],
    homographies_map: Dict[int, Optional[np.ndarray]],
    boost_flux: float = 1.0,
    include_sporadics: bool = False,
    ground_mask: Optional[np.ndarray] = None,
    feather_px: int = 10,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    lens_config: Optional[Dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    reprojected_override: Optional[Dict[int, Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    flux_boost_map: Optional[Dict[int, float]] = None,
) -> np.ndarray:
    """
    Funde los meteoros aprobados sobre la imagen base limpia. Aísla el flujo fotométrico
    neto de cada traza (restando el pedestal de cielo local) y la deforma geométricamente
    al sistema de coordenadas de referencia sin acumular ruido estocástico de fondo.
    Si `lens_config` está activo, rectifica cada fotograma fuente para igualar `c.bbox` y `base_image`.
    """
    out_img = base_image.copy().astype(np.float32)
    h_out, w_out = out_img.shape[:2]

    active = [c for c in candidates if c.is_meteor and (include_sporadics or not c.is_sporadic)]
    if not active:
        active = [c for c in candidates if c.is_meteor]

    total = len(active)
    if total == 0:
        return out_img

    # Agrupar por filepath para decodificar cada RAW como máximo una vez (productor-consumidor acotado)
    grouped_files: List[Tuple[str, List[MeteorCandidate]]] = []
    by_fp_idx: Dict[str, int] = {}
    for c in active:
        if c.filepath in by_fp_idx:
            grouped_files[by_fp_idx[c.filepath]][1].append(c)
        else:
            by_fp_idx[c.filepath] = len(grouped_files)
            grouped_files.append((c.filepath, [c]))

    from concurrent.futures import ThreadPoolExecutor
    from core.work_gate import estimate_frame_work_bytes, get_global_work_gate

    work_gate = get_global_work_gate()
    frame_weight = estimate_frame_work_bytes(w_out, h_out, channels=3, working_multiplier=3.0)

    def _produce_file_patches(item: Tuple[str, List[MeteorCandidate]]):
        fp, cands_in_file = item
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Operación cancelada por el usuario.")
        with work_gate.hold(frame_weight, cancel_check=cancel_check):
            src_img, _ = _load_meteor_source_frame(fp, lens_config, None)
            extracted_list = []
            for cand in cands_in_file:
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Operación cancelada por el usuario.")
                ext = _extract_meteor_net_patch(src_img, cand, feather_px=feather_px)
                if ext is not None:
                    extracted_list.append((cand, ext))
            del src_img
            return extracted_list

    def _consume_extracted(c: MeteorCandidate, extracted) -> None:
        nonlocal out_img
        x1_p, y1_p, x2_p, y2_p, delta, mask_final = extracted

        # Posición equivalente en la imagen base para igualación exacta de pedestal
        pad = max(24, int(round(c.thickness_px * 2.0)) + feather_px)
        if reprojected_override and c.id in reprojected_override:
            p1_ref, p2_ref = reprojected_override[c.id]
        else:
            p1_ref = c.reprojected_start or c.start_pt
            p2_ref = c.reprojected_end or c.end_pt
        margin = pad + 16
        bx1 = max(0, int(min(p1_ref[0], p2_ref[0]) - margin))
        by1 = max(0, int(min(p1_ref[1], p2_ref[1]) - margin))
        bx2 = min(w_out, int(max(p1_ref[0], p2_ref[0]) + margin))
        by2 = min(h_out, int(max(p1_ref[1], p2_ref[1]) + margin))
        base_patch = out_img[by1:by2, bx1:bx2]
        if base_patch.size == 0:
            return
        if base_patch.size > 25:
            bg_base = np.percentile(base_patch, 30, axis=(0, 1) if base_patch.ndim > 2 else 0)
        else:
            # Submuestreo 8x para evitar particionar 45 MP completos cuando roza el borde
            sample_out = out_img[::8, ::8] if min(h_out, w_out) >= 64 else out_img
            bg_base = np.percentile(sample_out, 30, axis=(0, 1) if sample_out.ndim > 2 else 0)

        eff_boost = _resolve_candidate_flux_boost(
            c.id, getattr(c, "flux_boost", 1.0), boost_flux, flux_boost_map
        )
        patch_calibrated = bg_base + delta * eff_boost

        H = homographies_map.get(c.frame_index)
        if H is not None:
            T = np.eye(3, dtype=np.float32)
            T[0, 2] = x1_p
            T[1, 2] = y1_p
            H_combined = H @ T

            if HAS_RUST and hasattr(astroloom_rs, "blend_meteor_capsule_lighten_rs") and out_img.ndim == 3:
                astroloom_rs.blend_meteor_capsule_lighten_rs(
                    out_img,
                    np.ascontiguousarray(patch_calibrated, dtype=np.float32),
                    np.ascontiguousarray(mask_final, dtype=np.float32),
                    np.ascontiguousarray(H_combined, dtype=np.float32),
                    int(x1_p),
                    int(y1_p)
                )
            else:
                warped_patch = cv2.warpPerspective(
                    patch_calibrated, H_combined, (w_out, h_out),
                    flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
                )
                warped_mask = cv2.warpPerspective(
                    mask_final, H_combined, (w_out, h_out),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
                )
                warped_mask_3d = warped_mask[..., None] if warped_mask.ndim == 2 and out_img.ndim == 3 else warped_mask
                excess = np.maximum(0.0, warped_patch - out_img)
                out_img += warped_mask_3d * excess
                del warped_patch, warped_mask
        else:
            if HAS_RUST and hasattr(astroloom_rs, "blend_meteor_capsule_lighten_rs") and out_img.ndim == 3:
                astroloom_rs.blend_meteor_capsule_lighten_rs(
                    out_img,
                    np.ascontiguousarray(patch_calibrated, dtype=np.float32),
                    np.ascontiguousarray(mask_final, dtype=np.float32),
                    None,
                    int(x1_p),
                    int(y1_p)
                )
            else:
                warped_patch = np.zeros_like(out_img)
                warped_patch[y1_p:y2_p, x1_p:x2_p] = patch_calibrated
                warped_mask = np.zeros((h_out, w_out), dtype=np.float32)
                warped_mask[y1_p:y2_p, x1_p:x2_p] = mask_final
                warped_mask_3d = warped_mask[..., None] if warped_mask.ndim == 2 and out_img.ndim == 3 else warped_mask
                excess = np.maximum(0.0, warped_patch - out_img)
                out_img += warped_mask_3d * excess
                del warped_patch, warped_mask

    done_cands = 0
    if len(grouped_files) == 1:
        try:
            for c, ext in _produce_file_patches(grouped_files[0]):
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Operación cancelada por el usuario.")
                if progress_callback:
                    progress_callback(int((done_cands / total) * 100), f"Fundiendo meteoro {done_cands + 1}/{total}...")
                _consume_extracted(c, ext)
                done_cands += 1
        except InterruptedError:
            raise
        except Exception as exc:
            logger.warning(f"Error componiendo fotograma de meteoros, se omite: {exc}")
    else:
        n_prod = min(2, len(grouped_files))
        with ThreadPoolExecutor(max_workers=n_prod) as prod_exec:
            futs = [prod_exec.submit(_produce_file_patches, grouped_files[i]) for i in range(n_prod)]
            next_idx = n_prod
            while futs:
                fut = futs.pop(0)
                if next_idx < len(grouped_files) and not (cancel_check is not None and cancel_check()):
                    futs.append(prod_exec.submit(_produce_file_patches, grouped_files[next_idx]))
                    next_idx += 1
                try:
                    extracted_list = fut.result()
                except InterruptedError:
                    for rem in futs:
                        rem.cancel()
                    raise
                except Exception as exc:
                    logger.warning(f"Error componiendo fotograma de meteoros, se omite: {exc}")
                    continue
                for c, ext in extracted_list:
                    if cancel_check is not None and cancel_check():
                        for rem in futs:
                            rem.cancel()
                        raise InterruptedError("Operación cancelada por el usuario.")
                    if progress_callback:
                        progress_callback(int((done_cands / total) * 100), f"Fundiendo meteoro {done_cands + 1}/{total}...")
                    try:
                        _consume_extracted(c, ext)
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        logger.warning(f"Error componiendo fotograma de meteoros, se omite: {exc}")
                    done_cands += 1

    gmask = _prepare_ground_mask(ground_mask, out_img.shape[:2], feather_px=feather_px)
    if gmask is not None:
        if gmask.ndim == 2 and out_img.ndim == 3:
            gmask = gmask[..., None]
        out_img = out_img * (1.0 - gmask) + base_image * gmask

    return np.clip(out_img, 0.0, 1.0)


def build_meteor_proxy_cache(
    base_image: np.ndarray,
    candidates: List[MeteorCandidate],
    homographies_map: Optional[Dict[int, Optional[np.ndarray]]] = None,
    ground_mask: Optional[np.ndarray] = None,
    lens_config: Optional[Dict[str, Any]] = None,
    size_full: Optional[Tuple[int, int]] = None,
    max_dim: int = 1200,
    feather_px: int = 10,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Precompone en memoria una capa proxy O(1) (<=1200 px) con margen exterior en `ref_idx`:
    - `proxy_sky_src` + `proxy_base`: cielo y paisaje estático.
    - `shower_flux_pad` / `sporadic_flux_pad`: todos los meteoros activos ya proyectados en `ref_idx`
      (incluyendo trazas fuera de campo para que entren al rotar sin recalcular por tick).
    """
    from concurrent.futures import ThreadPoolExecutor

    base_f = np.ascontiguousarray(base_image, dtype=np.float32)
    h_b, w_b = base_f.shape[:2]
    w_full, h_full = size_full if size_full else (w_b, h_b)

    if max(h_b, w_b) > max_dim:
        s_b = float(max_dim) / float(max(h_b, w_b))
        w_p = max(64, int(round(w_b * s_b)))
        h_p = max(64, int(round(h_b * s_b)))
        proxy_base = cv2.resize(base_f, (w_p, h_p), interpolation=cv2.INTER_AREA)
    else:
        w_p, h_p = w_b, h_b
        proxy_base = base_f.copy()

    scale_p = float(w_p) / float(max(1, w_full))
    feather_p = max(2, int(round(feather_px * scale_p)))
    gmask_p = _prepare_ground_mask(ground_mask, (h_p, w_p), feather_px=feather_p)
    sky_fill = _compute_sky_fill_value(proxy_base, gmask_p, upper_dark=False)
    border_fill = _compute_sky_fill_value(proxy_base, gmask_p, upper_dark=True)

    if gmask_p is not None:
        proxy_sky_src = proxy_base.copy()
        proxy_sky_src[gmask_p > 0.25] = np.asarray(sky_fill, dtype=np.float32)
    else:
        proxy_sky_src = proxy_base

    # Calcular lienzo ampliado en coordenadas proxy de `ref_idx` para preservar meteoros fuera de campo
    hmap = homographies_map or {}
    margin_lim = 0.75 * float(max(w_p, h_p))
    min_x, min_y = 0.0, 0.0
    max_x, max_y = float(w_p), float(h_p)
    active_cands = [c for c in candidates if c.is_meteor]
    for c in active_cands:
        p1, p2 = c.reprojected_start, c.reprojected_end
        if p1 is None or p2 is None:
            H_c = hmap.get(c.frame_index)
            if H_c is not None:
                pts = np.array([[c.start_pt[0], c.start_pt[1]], [c.end_pt[0], c.end_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)
                wp = cv2.perspectiveTransform(pts, H_c)
                p1 = (float(wp[0, 0, 0]), float(wp[0, 0, 1]))
                p2 = (float(wp[1, 0, 0]), float(wp[1, 0, 1]))
            else:
                p1, p2 = c.start_pt, c.end_pt
        for px, py in ((p1[0] * scale_p, p1[1] * scale_p), (p2[0] * scale_p, p2[1] * scale_p)):
            if np.isfinite(px) and np.isfinite(py) and (-margin_lim <= px <= w_p + margin_lim) and (-margin_lim <= py <= h_p + margin_lim):
                min_x = min(min_x, px - 24.0)
                min_y = min(min_y, py - 24.0)
                max_x = max(max_x, px + 24.0)
                max_y = max(max_y, py + 24.0)

    ox = int(np.floor(min_x))
    oy = int(np.floor(min_y))
    w_pad = min(w_p * 3, max(w_p, int(np.ceil(max_x)) - ox))
    h_pad = min(h_p * 3, max(h_p, int(np.ceil(max_y)) - oy))

    channels = proxy_base.shape[2] if proxy_base.ndim == 3 else 1
    pad_shape = (h_pad, w_pad, channels) if proxy_base.ndim == 3 else (h_pad, w_pad)
    shower_flux_pad = np.zeros(pad_shape, dtype=np.float32)
    sporadic_flux_pad = np.zeros(pad_shape, dtype=np.float32)
    has_shower = False
    has_sporadics = False
    cand_patches: List[Dict[str, Any]] = []

    # Agrupar por archivo y decodificar con load_fast_meteor_frame (half_size 5x-10x más rápido)
    by_file: Dict[str, List[MeteorCandidate]] = {}
    for c in active_cands:
        by_file.setdefault(c.filepath, []).append(c)

    def _extract_file_patches(item: Tuple[str, List[MeteorCandidate]]):
        fp, file_cands = item
        if cancel_check is not None and cancel_check():
            return []
        src_fast, sc_fast = _pkg_attr("load_fast_meteor_frame", load_fast_meteor_frame)(fp, max_dim=max(1600, max_dim))
        if lens_config is not None:
            from core.lens_profiles import apply_lens_correction_to_frame
            src_fast = apply_lens_correction_to_frame(src_fast, lens_config)
        coord_scale = 1.0 / float(max(1e-6, sc_fast))
        out_items = []
        for c in file_cands:
            ext = _extract_meteor_net_patch(src_fast, c, feather_px=feather_px, coord_scale=coord_scale)
            if ext is None:
                continue
            x1_p, y1_p, x2_p, y2_p, delta, mask_final = ext
            m3 = mask_final[..., None] if (delta.ndim == 3 and mask_final.ndim == 2) else mask_final
            net_flux = np.maximum(0.0, delta) * m3
            T_patch_to_full = np.array(
                [[sc_fast, 0.0, float(x1_p) * sc_fast], [0.0, sc_fast, float(y1_p) * sc_fast], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            out_items.append((c, net_flux.astype(np.float32), T_patch_to_full))
        return out_items

    S_p = np.diag([scale_p, scale_p, 1.0])
    T_unpad = np.array([[1.0, 0.0, float(-ox)], [0.0, 1.0, float(-oy)], [0.0, 0.0, 1.0]], dtype=np.float64)

    file_items = list(by_file.items())
    total_files = len(file_items)
    if total_files > 0:
        from core.config_manager import get_config_val
        n_workers = min(max(1, int(get_config_val("cpu_workers", 6) or 6)), 6, total_files)
        done_files = 0

        def _accumulate(extracted_list):
            nonlocal has_shower, has_sporadics
            for c, net_flux, T_patch_to_full in extracted_list:
                H_m = hmap.get(c.frame_index)
                H_m64 = H_m.astype(np.float64) if H_m is not None else np.eye(3, dtype=np.float64)
                H_to_pad = T_unpad @ S_p @ H_m64 @ T_patch_to_full

                ph, pw = net_flux.shape[:2]
                corners = np.array([[[0.0, 0.0]], [[float(pw), 0.0]], [[float(pw), float(ph)]], [[0.0, float(ph)]]], dtype=np.float64)
                wc = cv2.perspectiveTransform(corners, H_to_pad)[:, 0, :]
                if not np.all(np.isfinite(wc)):
                    continue
                rx1 = max(0, int(np.floor(np.min(wc[:, 0]))) - 2)
                ry1 = max(0, int(np.floor(np.min(wc[:, 1]))) - 2)
                rx2 = min(w_pad, int(np.ceil(np.max(wc[:, 0]))) + 2)
                ry2 = min(h_pad, int(np.ceil(np.max(wc[:, 1]))) + 2)
                rw, rh = rx2 - rx1, ry2 - ry1
                if rw <= 1 or rh <= 1:
                    continue

                T_roi = np.array([[1.0, 0.0, float(-rx1)], [0.0, 1.0, float(-ry1)], [0.0, 0.0, 1.0]], dtype=np.float64)
                warped = cv2.warpPerspective(
                    net_flux, (T_roi @ H_to_pad).astype(np.float32), (rw, rh),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                )
                c_boost = max(0.0, float(getattr(c, "flux_boost", 1.0)))
                cand_patches.append({
                    "id": int(c.id),
                    "is_sporadic": bool(c.is_sporadic),
                    "rx1": rx1,
                    "ry1": ry1,
                    "rx2": rx2,
                    "ry2": ry2,
                    "flux": warped.astype(np.float32),
                    "flux_boost": c_boost,
                })
                scaled_warped = warped if abs(c_boost - 1.0) < 1e-6 else (warped * c_boost)
                target_layer = sporadic_flux_pad if c.is_sporadic else shower_flux_pad
                roi = target_layer[ry1:ry2, rx1:rx2]
                np.maximum(roi, scaled_warped, out=roi)
                if c.is_sporadic:
                    has_sporadics = True
                else:
                    has_shower = True

        if n_workers == 1:
            for item in file_items:
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Operación cancelada por el usuario.")
                _accumulate(_extract_file_patches(item))
                done_files += 1
                if progress_callback:
                    progress_callback(int((done_files / total_files) * 100), f"Preparando preview rápido ({done_files}/{total_files})...")
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for res in ex.map(_extract_file_patches, file_items):
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError("Operación cancelada por el usuario.")
                    _accumulate(res)
                    done_files += 1
                    if progress_callback:
                        progress_callback(int((done_files / total_files) * 100), f"Preparando preview rápido ({done_files}/{total_files})...")

    return {
        "proxy_base": proxy_base,
        "proxy_sky_src": proxy_sky_src,
        "gmask_p": gmask_p,
        "sky_fill": sky_fill,
        "border_fill": border_fill,
        "size_p": (w_p, h_p),
        "size_full": (w_full, h_full),
        "scale_p": scale_p,
        "pad_origin": (ox, oy),
        "pad_size": (w_pad, h_pad),
        "shower_flux_pad": shower_flux_pad,
        "sporadic_flux_pad": sporadic_flux_pad,
        "has_shower": has_shower,
        "has_sporadics": has_sporadics,
        "cand_patches": cand_patches,
        "cached_cand_ids": {p["id"] for p in cand_patches},
        "_pad_boost_sig": tuple((p["id"], round(p["flux_boost"], 4)) for p in cand_patches),
    }


def render_meteor_proxy_at_time(
    proxy_cache: Dict[str, Any],
    H_ref_to_t_full: Optional[np.ndarray],
    boost_flux: float = 1.0,
    include_sporadics: bool = True,
    sky_src_override: Optional[np.ndarray] = None,
    H_sky_override_full: Optional[np.ndarray] = None,
    flux_boost_map: Optional[Dict[int, float]] = None,
    active_ids: Optional[set] = None,
) -> np.ndarray:
    """Renderiza en RAM el preview compuesto proxy en O(1) rotando el cielo y la capa precompuesta.

    Si se pasa `sky_src_override` (toma real más cercana al instante virtual), el cielo se toma
    de ese fotograma rotado con `H_sky_override_full` para evitar esquinas negras vacías.
    """
    w_p, h_p = proxy_cache["size_p"]
    scale_p = float(proxy_cache["scale_p"])
    S_p = np.diag([scale_p, scale_p, 1.0])
    S_p_inv = np.diag([1.0 / scale_p, 1.0 / scale_p, 1.0])

    if H_ref_to_t_full is not None and not np.allclose(H_ref_to_t_full, np.eye(3, dtype=np.float32), atol=1e-4):
        H_sky_p = (S_p @ H_ref_to_t_full.astype(np.float64) @ S_p_inv)
    else:
        H_sky_p = np.eye(3, dtype=np.float64)

    sky_src = sky_src_override if sky_src_override is not None else proxy_cache["proxy_sky_src"]
    H_base_full = H_sky_override_full if sky_src_override is not None else H_ref_to_t_full
    if H_base_full is not None and not np.allclose(H_base_full, np.eye(3, dtype=np.float32), atol=1e-4):
        H_base_p = (S_p @ H_base_full.astype(np.float64) @ S_p_inv).astype(np.float32)
        out_img = cv2.warpPerspective(
            sky_src, H_base_p, (w_p, h_p),
            flags=cv2.INTER_LINEAR,
            borderMode=(cv2.BORDER_REPLICATE if sky_src_override is not None else cv2.BORDER_CONSTANT),
            borderValue=proxy_cache["border_fill"],
        )
    else:
        out_img = sky_src.copy()

    ox, oy = proxy_cache["pad_origin"]
    T_pad_to_ref_p = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_pad_to_t = (H_sky_p @ T_pad_to_ref_p).astype(np.float32)

    # Re-componer pads en RAM (<2 ms) solo si cambió algún multiplicador individual o filtro activo
    cand_patches = proxy_cache.get("cand_patches")
    if (flux_boost_map is not None or active_ids is not None) and cand_patches:
        new_sig = tuple(
            (
                p["id"],
                (active_ids is None or p["id"] in active_ids),
                round(max(0.0, float(flux_boost_map.get(p["id"], p["flux_boost"]) if flux_boost_map is not None else p["flux_boost"])), 4),
            )
            for p in cand_patches
        )
        if new_sig != proxy_cache.get("_pad_boost_sig"):
            shower_pad = proxy_cache["shower_flux_pad"]
            sporadic_pad = proxy_cache["sporadic_flux_pad"]
            shower_pad.fill(0.0)
            sporadic_pad.fill(0.0)
            has_sh_now = False
            has_sp_now = False
            for p, (_, is_on, mult) in zip(cand_patches, new_sig):
                if not is_on or mult <= 0.0:
                    continue
                target = sporadic_pad if p["is_sporadic"] else shower_pad
                roi = target[p["ry1"]:p["ry2"], p["rx1"]:p["rx2"]]
                patch_f = p["flux"] if abs(mult - 1.0) < 1e-6 else (p["flux"] * mult)
                np.maximum(roi, patch_f, out=roi)
                if p["is_sporadic"]:
                    has_sp_now = True
                else:
                    has_sh_now = True
            proxy_cache["has_shower"] = has_sh_now
            proxy_cache["has_sporadics"] = has_sp_now
            proxy_cache["_pad_boost_sig"] = new_sig

    has_shower = proxy_cache.get("has_shower", False)
    has_sporadics = proxy_cache.get("has_sporadics", False)
    layers_to_warp = []
    if has_shower:
        layers_to_warp.append(proxy_cache["shower_flux_pad"])
    if has_sporadics and (include_sporadics or not has_shower):
        layers_to_warp.append(proxy_cache["sporadic_flux_pad"])

    if layers_to_warp:
        flux_accum = cv2.warpPerspective(
            layers_to_warp[0], H_pad_to_t, (w_p, h_p),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        if len(layers_to_warp) > 1:
            flux_sp = cv2.warpPerspective(
                layers_to_warp[1], H_pad_to_t, (w_p, h_p),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            )
            np.maximum(flux_accum, flux_sp, out=flux_accum)
        np.maximum(flux_accum, 0.0, out=flux_accum)
        if abs(float(boost_flux) - 1.0) > 1e-6:
            flux_accum *= float(boost_flux)
        out_img += flux_accum

    gmask_p = proxy_cache.get("gmask_p")
    if gmask_p is not None:
        if out_img.ndim == 3 and HAS_RUST and hasattr(astroloom_rs, "blend_sky_ground_inplace_rs"):
            sky_mask_p = proxy_cache.get("_sky_mask_p")
            if sky_mask_p is None:
                sky_mask_p = np.ascontiguousarray(1.0 - gmask_p, dtype=np.float32)
                proxy_cache["_sky_mask_p"] = sky_mask_p
            out_img = np.ascontiguousarray(out_img, dtype=np.float32)
            astroloom_rs.blend_sky_ground_inplace_rs(
                out_img,
                np.ascontiguousarray(proxy_cache["proxy_base"], dtype=np.float32),
                sky_mask_p,
            )
            return out_img
        g3 = gmask_p[..., None] if out_img.ndim == 3 else gmask_p
        out_img = out_img * (1.0 - g3) + proxy_cache["proxy_base"] * g3

    return np.clip(out_img, 0.0, 1.0).astype(np.float32)


# =============================================================================
# 6. EXPORTACIÓN MULTICAPA PSD 
# =============================================================================

def export_meteor_layered_psd(
    output_path: str,
    base_image: np.ndarray,
    candidates: List[MeteorCandidate],
    homographies_map: Dict[int, Optional[np.ndarray]],
    include_sporadics: bool = False,
    boost_flux: float = 1.0,
    lens_config: Optional[Dict[str, Any]] = None,
    return_path: bool = False,
    flux_boost_map: Optional[Dict[int, float]] = None,
) -> Any:
    """
    Exporta la composición en un archivo PSD de 16 bits donde cada
    meteoro se aloja en su propia capa independiente con modo de fusión Trama (Screen).
    """
    if not HAS_PYTOSHOP:
        return None if return_path else False

    try:
        h, w = base_image.shape[:2]
        comp_contiguous = np.ascontiguousarray(np.clip(base_image, 0.0, 1.0), dtype=np.float32)

        # 1. Capa Fondo
        layers = [{
            "name": "Cielo y Suelo Base",
            "top": 0, "left": 0, "bottom": h, "right": w,
            "blend_mode": "norm",
            "opacity": 255,
            "visible": True,
            "rgb": comp_contiguous
        }]

        # 2. Capas individuales por cada meteoro
        active = [c for c in candidates if c.is_meteor and (include_sporadics or not c.is_sporadic)]
        if not active:
            active = [c for c in candidates if c.is_meteor]

        last_loaded: Optional[Tuple[str, np.ndarray]] = None
        for idx, c in enumerate(active):
            try:
                src_img, last_loaded = _load_meteor_source_frame(c.filepath, lens_config, last_loaded)
                extracted = _extract_meteor_net_patch(src_img, c, feather_px=0)
                if extracted is None:
                    continue
                x1_p, y1_p, x2_p, y2_p, delta, mask_final = extracted

                # Flujo neto aislado (0.0 estricto en el fondo del cielo)
                eff_boost = _resolve_candidate_flux_boost(
                    c.id, getattr(c, "flux_boost", 1.0), boost_flux, flux_boost_map
                )
                net_flux = np.maximum(0.0, delta) * eff_boost
                if net_flux.ndim == 3:
                    net_flux = net_flux * mask_final[..., None]
                else:
                    net_flux = net_flux * mask_final

                H = homographies_map.get(c.frame_index)
                pad_layer = 16
                if H is not None:
                    T = np.eye(3, dtype=np.float64)
                    T[0, 2] = float(x1_p)
                    T[1, 2] = float(y1_p)
                    H_c = H.astype(np.float64) @ T
                    ph, pw = net_flux.shape[:2]
                    corners = np.array(
                        [[[0.0, 0.0]], [[float(pw), 0.0]], [[float(pw), float(ph)]], [[0.0, float(ph)]]],
                        dtype=np.float64,
                    )
                    wc = cv2.perspectiveTransform(corners, H_c)[:, 0, :]
                    if not np.all(np.isfinite(wc)):
                        continue
                    rx1 = max(0, int(np.floor(np.min(wc[:, 0]))) - pad_layer)
                    ry1 = max(0, int(np.floor(np.min(wc[:, 1]))) - pad_layer)
                    rx2 = min(w, int(np.ceil(np.max(wc[:, 0]))) + pad_layer + 1)
                    ry2 = min(h, int(np.ceil(np.max(wc[:, 1]))) + pad_layer + 1)
                    rw, rh = rx2 - rx1, ry2 - ry1
                    if rw <= 0 or rh <= 0:
                        continue
                    T_roi = np.array(
                        [[1.0, 0.0, float(-rx1)], [0.0, 1.0, float(-ry1)], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                    warped_roi = cv2.warpPerspective(
                        net_flux,
                        (T_roi @ H_c).astype(np.float32),
                        (rw, rh),
                        flags=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                else:
                    rx1 = max(0, int(x1_p))
                    ry1 = max(0, int(y1_p))
                    rx2 = min(w, int(x2_p))
                    ry2 = min(h, int(y2_p))
                    if rx2 <= rx1 or ry2 <= ry1:
                        continue
                    warped_roi = net_flux[(ry1 - y1_p):(ry2 - y1_p), (rx1 - x1_p):(rx2 - x1_p)]

                # Acotar el tamaño de la capa al área real del meteoro dentro de su ROI
                active_mask = (warped_roi > 0.001)
                if active_mask.ndim == 3:
                    active_mask = np.any(active_mask, axis=2)

                ys, xs = np.where(active_mask)
                if len(ys) == 0:
                    continue

                top = max(0, ry1 + int(np.min(ys)) - pad_layer)
                bottom = min(h, ry1 + int(np.max(ys)) + pad_layer + 1)
                left = max(0, rx1 + int(np.min(xs)) - pad_layer)
                right = min(w, rx1 + int(np.max(xs)) + pad_layer + 1)

                # Copiar región recortada sobre el lienzo acotado (top..bottom, left..right)
                ch_shape = (bottom - top, right - left, warped_roi.shape[2]) if warped_roi.ndim == 3 else (bottom - top, right - left)
                cropped_layer = np.zeros(ch_shape, dtype=np.float32)
                oy0 = max(top, ry1)
                oy1 = min(bottom, ry2)
                ox0 = max(left, rx1)
                ox1 = min(right, rx2)
                cropped_layer[(oy0 - top):(oy1 - top), (ox0 - left):(ox1 - left)] = warped_roi[
                    (oy0 - ry1):(oy1 - ry1), (ox0 - rx1):(ox1 - rx1)
                ]
                m_layer = {
                    "name": f"Meteoro #{c.id:02d} ({c.filename})",
                    "top": top, "left": left, "bottom": bottom, "right": right,
                    "blend_mode": "lite",
                    "opacity": 255,
                    "visible": True,
                    "rgb": np.ascontiguousarray(np.clip(cropped_layer, 0.0, 1.0), dtype=np.float32)
                }
                layers.append(m_layer)
            except Exception as exc:
                logger.warning(f"Capa PSD de meteoro omitida por error: {exc}")
                continue

        from core.psd_export import write_psd_layers
        saved_path = write_psd_layers(
            output_path,
            w,
            h,
            16,
            comp_contiguous,
            layers,
        )
        return saved_path if return_path else True
    except Exception:
        logger.exception("Error exportando PSD de meteoros")
        return None if return_path else False
