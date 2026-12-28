"""Integración Kappa-Sigma en streaming, composición anti-ghosting cielo/suelo/agua y focus stacking."""
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from typing import Callable, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

from core.stacking.io import load_image_as_float32, save_frame_float32


def _load_chunk_flat(source_arrays, y_start: int, y_end: int, w: int, c: int) -> np.ndarray:
    actual_rows = y_end - y_start
    n_frames = len(source_arrays)
    sub_stack = np.empty((n_frames, actual_rows, w, c), dtype=np.float32)
    for i, arr in enumerate(source_arrays):
        sub_stack[i] = arr[y_start:y_end]
    return np.ascontiguousarray(sub_stack.reshape(n_frames, -1), dtype=np.float32)


def _run_chunk_kernel(
    flat_data: np.ndarray,
    actual_rows: int,
    w: int,
    c: int,
    kappa: float,
    lp_method: str,
    lp_strength: float,
    weights_arr: np.ndarray,
    stack_method: str,
) -> np.ndarray:
    if lp_method == "min_rejection" and lp_strength > 1e-4:
        target_p = float(max(5.0, 50.0 - (lp_strength * 40.0)))
        return astroloom_rs.percentile_kernel(flat_data, target_p).reshape((actual_rows, w, c))

    if stack_method == "median":
        return astroloom_rs.median_kernel(flat_data).reshape((actual_rows, w, c))

    if stack_method in ["min", "min_stack", "anti_traffic"]:
        return astroloom_rs.percentile_kernel(flat_data, 10.0).reshape((actual_rows, w, c))

    # Rechazo estricto en CPU (Kappa-Sigma Ponderado en Rust Rayon)
    return astroloom_rs.kappa_sigma_kernel(flat_data, float(kappa), weights_arr).reshape((actual_rows, w, c))


def stream_stack_auto(
    frames_source: list, 
    shape: tuple, 
    chunk_rows: int = 200, 
    kappa: float = 2.2, 
    lp_method: str = "standard",
    lp_strength: float = 0.5,
    weights: np.ndarray = None,
    stack_method: str = "kappa_sigma",
    clip_output: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """
    Motor canónico de integración matemática mediante franjas (chunks)
    alimentando a Rust Rayon sin sobresuscripción y con prefetch I/O acotado.
    """
    h, w, c = shape
    stacked_out = np.zeros((h, w, c), dtype=np.float32)

    is_file_mode = len(frames_source) > 0 and isinstance(frames_source[0], str)
    mms = []

    try:
        if is_file_mode:
            # Mapeo de memoria por archivo una sola vez: cero syscalls de apertura/cierre en las franjas
            mms = [np.memmap(f, dtype=np.float32, mode="r", shape=(h, w, c)) for f in frames_source]
            source_arrays = mms
        else:
            source_arrays = frames_source

        weights_arr = (
            np.ascontiguousarray(weights, dtype=np.float32)
            if weights is not None
            else np.ones(len(source_arrays), dtype=np.float32)
        )
        ranges = [(y, min(y + chunk_rows, h)) for y in range(0, h, chunk_rows)]
        n_ranges = len(ranges)
        use_io_prefetch = is_file_mode and n_ranges > 1

        if use_io_prefetch:
            # 1 hilo prefetch I/O + 1 hilo Rayon evita 4x RAM y contención de hilos
            with ThreadPoolExecutor(max_workers=1) as io_exec:
                y0, y1 = ranges[0]
                next_fut = io_exec.submit(_load_chunk_flat, source_arrays, y0, y1, w, c)
                for idx, (y_start, y_end) in enumerate(ranges):
                    if cancel_check and cancel_check():
                        next_fut.cancel()
                        raise InterruptedError("Apilado cancelado por el usuario.")
                    flat_data = next_fut.result()
                    if idx + 1 < n_ranges and not (cancel_check and cancel_check()):
                        ny0, ny1 = ranges[idx + 1]
                        next_fut = io_exec.submit(_load_chunk_flat, source_arrays, ny0, ny1, w, c)
                    stacked_out[y_start:y_end, :, :] = _run_chunk_kernel(
                        flat_data, y_end - y_start, w, c, kappa, lp_method, lp_strength, weights_arr, stack_method
                    )
                    del flat_data
                    if progress_callback:
                        progress_callback(idx + 1, n_ranges)
        else:
            for idx, (y_start, y_end) in enumerate(ranges):
                if cancel_check and cancel_check():
                    raise InterruptedError("Apilado cancelado por el usuario.")
                flat_data = _load_chunk_flat(source_arrays, y_start, y_end, w, c)
                stacked_out[y_start:y_end, :, :] = _run_chunk_kernel(
                    flat_data, y_end - y_start, w, c, kappa, lp_method, lp_strength, weights_arr, stack_method
                )
                del flat_data
                if progress_callback:
                    progress_callback(idx + 1, n_ranges)

    finally:
        # Cierre explícito de descriptores mapeados para evitar bloqueos WinError 32 en Windows
        for mm in mms:
            if hasattr(mm, "_mmap") and mm._mmap is not None:
                try:
                    mm._mmap.close()
                except Exception:
                    pass
        del mms

    gc.collect()
    if clip_output:
        np.clip(stacked_out, 0.0, 1.0, out=stacked_out)
    return stacked_out


def compute_sky_ground_sdf(
    sky_mask: np.ndarray,
    shape_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula `(raw_mask, sdf)` una sola vez para reutilizar en series/time-lapse sin repetir distanceTransform."""
    h, w = shape_hw
    if sky_mask.dtype == np.float32:
        if sky_mask.size and (float(np.min(sky_mask)) < 0.0 or float(np.max(sky_mask)) > 1.0):
            raw_mask = np.clip(sky_mask, 0.0, 1.0)
        else:
            raw_mask = sky_mask
    else:
        raw_mask = np.clip(sky_mask.astype(np.float32), 0.0, 1.0)
    if raw_mask.shape[:2] != (h, w):
        raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    bin_mask = (raw_mask > 0.5).astype(np.uint8)
    dist_to_gnd = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    bin_mask ^= 1
    dist_to_sky = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    del bin_mask
    dist_to_gnd -= dist_to_sky  # >0 en cielo, <0 en suelo
    del dist_to_sky
    return raw_mask, dist_to_gnd


def compose_sky_ground_with_anti_ghosting(
    sky_stacked: np.ndarray,
    ground_layer: np.ndarray,
    sky_mask: np.ndarray,
    enable_anti_ghosting: bool = True,
    boundary_radius: int = 25,
    tree_sensitivity: float = 0.5,
    in_place: bool = False,
    precomputed_sdf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Composición avanzada cielo/suelo con transición óptica y protección de follaje fino.
    Erradica ramas fantasma manteniendo la silueta del suelo nítida y sin halos oscuros.
    
    :param sky_stacked: Array float32 (H, W, 3) con el cielo integrado y alineado a estrellas.
    :param ground_layer: Array float32 (H, W, 3) con el suelo estático integrado o de referencia.
    :param sky_mask: Array float32 (H, W) donde 1.0 = cielo y 0.0 = suelo.
    :param enable_anti_ghosting: Si es False, aplica fusión por difuminado gausiano convencional.
    :param boundary_radius: Radio en píxeles de la franja de seguridad en el cielo (ej. 10 a 25 px).
    :param tree_sensitivity: Factor de modulación de silueta vegetal [0.1 a 1.0].
    :param in_place: Si es True, escribe el resultado sobre `sky_stacked` (nunca muta `sky_mask`).
    :param precomputed_sdf: SDF precalculado con `compute_sky_ground_sdf` (evita recalcular `distanceTransform`).
    """
    h, w = sky_stacked.shape[:2]
    if not enable_anti_ghosting:
        if sky_mask.dtype == np.float32:
            raw_mask = np.clip(sky_mask, 0.0, 1.0) if (sky_mask.size and (float(np.min(sky_mask)) < 0.0 or float(np.max(sky_mask)) > 1.0)) else sky_mask
        else:
            raw_mask = np.clip(sky_mask.astype(np.float32), 0.0, 1.0)
        if raw_mask.shape[:2] != (h, w):
            raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        smooth_mask = cv2.GaussianBlur(raw_mask, (5, 5), sigmaX=0.8)
        mask_3d = smooth_mask[..., np.newaxis]
        return (sky_stacked * mask_3d) + (ground_layer * (1.0 - mask_3d))

    if precomputed_sdf is not None and precomputed_sdf.shape[:2] == (h, w):
        if sky_mask.dtype == np.float32:
            raw_mask = np.clip(sky_mask, 0.0, 1.0) if (sky_mask.size and (float(np.min(sky_mask)) < 0.0 or float(np.max(sky_mask)) > 1.0)) else sky_mask
        else:
            raw_mask = np.clip(sky_mask.astype(np.float32), 0.0, 1.0)
        if raw_mask.shape[:2] != (h, w):
            raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        sdf = precomputed_sdf
    else:
        raw_mask, sdf = compute_sky_ground_sdf(sky_mask, (h, w))

    if in_place and hasattr(astroloom_rs, "compose_sky_ground_sdf_inplace_rs"):
        sky_c = np.ascontiguousarray(sky_stacked, dtype=np.float32)
        astroloom_rs.compose_sky_ground_sdf_inplace_rs(
            sky_c,
            np.ascontiguousarray(ground_layer, dtype=np.float32),
            np.ascontiguousarray(sdf, dtype=np.float32),
            np.ascontiguousarray(raw_mask, dtype=np.float32),
            float(boundary_radius),
            float(tree_sensitivity)
        )
        return sky_c
    return astroloom_rs.compose_sky_ground_sdf_rs(
        np.ascontiguousarray(sky_stacked, dtype=np.float32),
        np.ascontiguousarray(ground_layer, dtype=np.float32),
        np.ascontiguousarray(sdf, dtype=np.float32),
        np.ascontiguousarray(raw_mask, dtype=np.float32),
        float(boundary_radius),
        float(tree_sensitivity)
    )


def compose_three_region_with_anti_ghosting(
    sky_stacked: np.ndarray,
    ground_layer: Optional[np.ndarray],
    sky_mask: Optional[np.ndarray],
    refl_stacked: Optional[np.ndarray] = None,
    refl_mask: Optional[np.ndarray] = None,
    enable_anti_ghosting: bool = True,
    boundary_radius: int = 25,
    tree_sensitivity: float = 0.5,
    in_place: bool = False,
) -> np.ndarray:
    """
    Composición de hasta 3 regiones (cielo, suelo estático y reflejo en agua) reutilizando
    `compose_sky_ground_with_anti_ghosting` para proteger siluetas y rocas emergentes.
    """
    if sky_mask is not None and ground_layer is not None:
        base_comp = compose_sky_ground_with_anti_ghosting(
            sky_stacked=sky_stacked,
            ground_layer=ground_layer,
            sky_mask=sky_mask,
            enable_anti_ghosting=enable_anti_ghosting,
            boundary_radius=boundary_radius,
            tree_sensitivity=tree_sensitivity,
            in_place=in_place,
        )
    else:
        base_comp = sky_stacked

    if refl_stacked is None or refl_mask is None:
        return base_comp

    h, w = base_comp.shape[:2]
    rm = np.squeeze(refl_mask).astype(np.float32, copy=False)
    if rm.shape[:2] != (h, w):
        rm = cv2.resize(rm, (w, h), interpolation=cv2.INTER_LINEAR)
    rm = np.clip(rm, 0.0, 1.0)

    if sky_mask is not None:
        sm = np.squeeze(sky_mask).astype(np.float32, copy=False)
        if sm.shape[:2] != (h, w):
            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
        rm = np.minimum(rm, 1.0 - np.clip(sm, 0.0, 1.0))

    if float(np.max(rm)) <= 0.01:
        return base_comp

    # Recortar levemente hacia el interior antes del feather para que smooth_rm sea 0.0
    # donde `refl_stacked` tuvo `cnt_val == 0`, evitando halos oscuros en el perímetro.
    rm_inner = cv2.erode(np.clip((rm - 0.15) / 0.85, 0.0, 1.0), np.ones((3, 3), dtype=np.uint8))
    smooth_rm = cv2.GaussianBlur(rm_inner, (9, 9), sigmaX=1.8)[..., np.newaxis]
    return (refl_stacked * smooth_rm) + (base_comp * (1.0 - smooth_rm))


def _compute_ground_focus_energy(
    img_f32: np.ndarray,
    roi_mask_f32: Optional[np.ndarray] = None,
    precomputed_gray: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Calcula el mapa de nitidez/contraste local (Laplaciana suavizada) restringido al suelo."""
    luma = precomputed_gray if precomputed_gray is not None else cv2.cvtColor(img_f32, cv2.COLOR_RGB2GRAY)
    # Suavizado ligero previo para evitar que el ruido ISO en sombras gane sobre bordes reales
    luma_smooth = cv2.GaussianBlur(luma, (0, 0), sigmaX=1.2)
    lap = np.abs(cv2.Laplacian(luma_smooth, cv2.CV_32F, ksize=3))
    energy = cv2.GaussianBlur(lap, (0, 0), sigmaX=3.5)
    if roi_mask_f32 is not None:
        energy *= roi_mask_f32
    return energy


def _estimate_ground_ecc_affine(
    ref_gray_full: np.ndarray,
    mov_gray_full: np.ndarray,
    roi_u8_full: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Estima matriz afín 2x3 para compensar focus breathing o micro-desplazamiento en trípode."""
    h, w = ref_gray_full.shape[:2]
    max_dim = max(h, w)
    scale = min(1.0, 960.0 / float(max(1, max_dim)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    ref_s = cv2.resize(ref_gray_full, (sw, sh), interpolation=cv2.INTER_AREA)
    mov_s = cv2.resize(mov_gray_full, (sw, sh), interpolation=cv2.INTER_AREA)
    mask_s = None
    if roi_u8_full is not None:
        mask_s = cv2.resize(roi_u8_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
        if np.count_nonzero(mask_s) < 64:
            mask_s = None

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
    try:
        cc, warp = cv2.findTransformECC(
            ref_s, mov_s, warp, cv2.MOTION_AFFINE, criteria, inputMask=mask_s, gaussFiltSize=5
        )
        if not np.isfinite(cc) or cc < 0.30:
            return None
        det = float(warp[0, 0] * warp[1, 1] - warp[0, 1] * warp[1, 0])
        if not (0.85 <= det <= 1.18):
            return None
        if abs(float(warp[0, 2])) > 0.06 * sw or abs(float(warp[1, 2])) > 0.06 * sh:
            return None
        warp[0, 2] /= scale
        warp[1, 2] /= scale
        return warp
    except Exception:
        return None


def focus_stack_ground_frames(
    frames: list,
    sky_mask: Optional[np.ndarray] = None,
    target_shape: Optional[Tuple[int, int]] = None,
    lens_config: Optional[dict] = None,
    align_frames: bool = True,
    pyramid_levels: int = 5,
    temp_dir: Optional[str] = None,
    color_space: str = "srgb",
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """
    Apilado de enfoque (Focus Stacking) para primer plano mediante pirámide Laplaciana
    restringida a la región del suelo `(1 - sky_mask)` con alineación ECC opcional
    para compensar focus breathing en gran angulares luminosos.
    """
    if not frames:
        raise ValueError("Se necesita al menos una toma para Focus Stack de suelo.")

    n_frames = len(frames)

    def _load_one(item) -> np.ndarray:
        if isinstance(item, str):
            arr = load_image_as_float32(item, color_space=color_space)
            if lens_config is not None:
                from core.lens_profiles import apply_lens_correction_to_frame
                arr = apply_lens_correction_to_frame(arr, lens_config)
        else:
            arr = np.asarray(item, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., np.newaxis], 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[..., :3]
        if target_shape is not None and arr.shape[:2] != target_shape:
            arr = cv2.resize(arr, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)

    if n_frames == 1:
        return _load_one(frames[0])

    # Pass 1: cargar referencia, construir ROI de suelo (1 - sky_mask) y calcular ganador por píxel en O(1) RAM
    ref_img = _load_one(frames[0])
    h, w, c = ref_img.shape

    if sky_mask is not None:
        sm = np.squeeze(sky_mask).astype(np.float32, copy=False)
        if sm.shape[:2] != (h, w):
            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
        gnd_roi_f32 = np.clip(1.0 - np.clip(sm, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
        # Banda de seguridad hacia el horizonte para alimentar Min-Horizon / anti-ghosting sin cortes
        roi_u8 = cv2.dilate(
            (gnd_roi_f32 > 0.05).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        )
        eval_roi_f32 = np.maximum(gnd_roi_f32, roi_u8.astype(np.float32))
    else:
        roi_u8 = np.ones((h, w), dtype=np.uint8)
        eval_roi_f32 = np.ones((h, w), dtype=np.float32)

    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY)
    best_energy = _compute_ground_focus_energy(ref_img, eval_roi_f32, precomputed_gray=ref_gray)
    if not align_frames:
        del ref_gray
        ref_gray = None
    winner_idx = np.zeros((h, w), dtype=np.uint16)

    cached_bins: list[Optional[str]] = [None] * n_frames
    warp_matrices: list[Optional[np.ndarray]] = [None] * n_frames

    try:
        if temp_dir and isinstance(frames[0], str):
            p0 = os.path.join(temp_dir, "fstack_0000.bin")
            save_frame_float32(p0, ref_img)
            cached_bins[0] = p0

        if progress_callback:
            progress_callback(1, n_frames * 2, "Analizando foco (1)")

        del ref_img

        # Pass 1 con prefetch I/O de 1 fotograma solapado con ECC + energía de enfoque
        with ThreadPoolExecutor(max_workers=1) as io_exec:
            next_fut = io_exec.submit(_load_one, frames[1]) if n_frames > 1 else None
            for i in range(1, n_frames):
                if cancel_check and cancel_check():
                    if next_fut is not None:
                        next_fut.cancel()
                    raise InterruptedError("Focus Stack cancelado.")

                img_i = next_fut.result()
                next_fut = (
                    io_exec.submit(_load_one, frames[i + 1])
                    if (i + 1 < n_frames and not (cancel_check and cancel_check()))
                    else None
                )
                mov_gray = cv2.cvtColor(img_i, cv2.COLOR_RGB2GRAY)
                if align_frames and ref_gray is not None:
                    warp_m = _estimate_ground_ecc_affine(ref_gray, mov_gray, roi_u8_full=roi_u8)
                    if warp_m is not None:
                        warp_matrices[i] = warp_m
                        img_i = cv2.warpAffine(
                            img_i, warp_m, (w, h),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT_101,
                        )
                        mov_gray = None

                if temp_dir and isinstance(frames[i], str):
                    pi = os.path.join(temp_dir, f"fstack_{i:04d}.bin")
                    save_frame_float32(pi, img_i)
                    cached_bins[i] = pi

                energy_i = _compute_ground_focus_energy(img_i, eval_roi_f32, precomputed_gray=mov_gray)
                del mov_gray
                better = energy_i > best_energy
                np.copyto(best_energy, energy_i, where=better)
                winner_idx[better] = np.uint16(i)

                del img_i, energy_i, better
                if progress_callback:
                    progress_callback(i + 1, n_frames * 2, f"Analizando foco ({i + 1})")

        del best_energy, ref_gray, roi_u8, eval_roi_f32

        if n_frames <= 255:
            winner_idx = cv2.medianBlur(winner_idx.astype(np.uint8), 5).astype(np.uint16)

        # Pass 2: Fusión en Pirámide Laplaciana (Burt-Adelson) acelerada en Rust con prefetch I/O
        max_levels = max(1, int(np.floor(np.log2(max(4, min(h, w))))) - 2)
        levels = max(1, min(int(pyramid_levels), max_levels))

        def _load_aligned_for_blend(idx: int) -> np.ndarray:
            if cached_bins[idx] is not None:
                return np.fromfile(cached_bins[idx], dtype=np.float32).reshape((h, w, c))
            arr = _load_one(frames[idx])
            if warp_matrices[idx] is not None:
                arr = cv2.warpAffine(
                    arr, warp_matrices[idx], (w, h),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            return arr

        active_blend = [i for i in range(n_frames) if np.any(winner_idx == i)]
        blender = astroloom_rs.MultiBandBlenderRs(max(1, levels - 1))
        blender.prepare(w, h)
        fed_any = False
        if active_blend:
            with ThreadPoolExecutor(max_workers=1) as io_exec:
                next_blend_fut = io_exec.submit(_load_aligned_for_blend, active_blend[0])
                for pos, i in enumerate(active_blend):
                    if cancel_check and cancel_check():
                        next_blend_fut.cancel()
                        raise InterruptedError("Focus Stack cancelado.")
                    img_i = next_blend_fut.result()
                    if pos + 1 < len(active_blend) and not (cancel_check and cancel_check()):
                        next_blend_fut = io_exec.submit(_load_aligned_for_blend, active_blend[pos + 1])
                    mask_u8 = (winner_idx == i).astype(np.uint8)
                    blender.feed(np.ascontiguousarray(img_i, dtype=np.float32), mask_u8, 0, 0)
                    fed_any = True
                    del mask_u8, img_i
                    if progress_callback:
                        progress_callback(n_frames + i + 1, n_frames * 2, f"Fusionando ({i + 1})")

        out = blender.blend() if fed_any else _load_one(frames[0])
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
    finally:
        for bin_path in cached_bins:
            if bin_path and os.path.exists(bin_path):
                try:
                    os.remove(bin_path)
                except OSError:
                    pass
