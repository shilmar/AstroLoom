# core/substacking.py
"""
core/substacking.py - Motor Ultrarrápido de Apilado de Ventana Deslizante para Vídeo Time-Lapse
(Sub-stacking / Rolling Stacker) en AstroLoom.

Implementa:
1. Pre-cálculo multihilo concurrente de estrellas y homografías adyacentes O(N).
2. Composición matricial encadenada O(1) con escalado de coordenadas afines para resolución de salida.
3. Pipeline optimizado a la resolución objetivo del vídeo (1080p / 4K / Original):
   aceleración de 10x-20x en deformación Lanczos y transformada de distancias anti-ghosting.
4. Supresión total de árboles/suelo fantasma en el cielo (Ground Exclusion & Warped Mask Weighting):
   neutralización del suelo previo a la rotación estelar y ponderación por máscara deformada.
5. Deformación estelar concurrente multihilo (ThreadPoolExecutor) aprovechando la liberación del GIL en OpenCV.
6. Buffer deslizante FIFO en memoria RAM acotado en O(W).
7. Tratamiento dual de suelo (Suelo limpio temporalmente promediado en trípode fijo o ancla central en slider).
8. Fusión anti-ghosting de horizonte (Min-Horizon) adaptada a la escala de píxel del vídeo.
9. Streaming directo a contenedor MP4 y exportación opcional de cuadros individuales.
"""

import os
import gc
import shutil
import tempfile
import astroloom_rs
import cv2
import time
import numpy as np
from typing import Optional, List, Dict, Any, Callable, Tuple
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from core.stacking import (
    build_eroded_star_mask,
    compute_sky_ground_sdf,
    load_image_as_float32,
    get_image_dimensions,
    detect_sky_stars,
    create_master_dark,
    create_master_flat,
    create_master_bias,
    save_frame_float32,
    compose_sky_ground_with_anti_ghosting,
)
from core.startrails import compute_target_video_dims


def calculate_temporal_weights(window_size: int, mode: str = "gaussian") -> np.ndarray:
    """
    Calcula los pesos normalizados para la ventana temporal de tamaño W.
    """
    mode = str(mode).lower()
    if window_size <= 1:
        return np.array([1.0], dtype=np.float32)

    center = (window_size - 1) / 2.0
    indices = np.arange(window_size, dtype=np.float32)
    dist = np.abs(indices - center)

    if mode == "gaussian":
        sigma = max(0.8, window_size / 3.8)
        weights = np.exp(-0.5 * (dist / sigma) ** 2)
    elif mode == "triangular":
        max_dist = center + 1.0
        weights = np.maximum(0.0, 1.0 - (dist / max_dist))
    else:  # uniform
        weights = np.ones(window_size, dtype=np.float32)

    weights_sum = np.sum(weights)
    if weights_sum > 0:
        weights /= weights_sum
    else:
        weights = np.ones(window_size, dtype=np.float32) / float(window_size)

    return weights.astype(np.float32)


def _detect_single_frame_features(
    idx: int,
    path: str,
    sky_mask: Optional[np.ndarray],
    master_dark: Optional[np.ndarray],
    master_flat: Optional[np.ndarray],
    master_bias: Optional[np.ndarray],
    lens_config: Optional[Dict[str, Any]] = None,
    dark_pedestal: Optional[float] = None,
    bias_pedestal: Optional[float] = None,
    target_dims: Optional[Tuple[int, int]] = None,
    frame_cache_dir: Optional[str] = None,
    cached_frame_paths: Optional[Dict[int, str]] = None,
    pre_eroded_mask: Optional[np.ndarray] = None,
) -> Tuple[int, Optional[List[Any]], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Tarea multihilo: carga y calibra la toma, detecta estrellas en el cielo y devuelve keypoints/descriptores.
    Si se aporta `frame_cache_dir`, guarda el frame calibrado/rectificado/redimensionado en disco para evitar
    decodificar y demosaizar el archivo RAW dos veces.
    """
    try:
        calibrated = load_image_as_float32(
            path,
            master_dark=master_dark,
            master_flat=master_flat,
            master_bias=master_bias,
            dark_pedestal=dark_pedestal,
            bias_pedestal=bias_pedestal,
        )

        if lens_config is not None:
            from core.lens_profiles import apply_lens_correction_to_frame
            calibrated = apply_lens_correction_to_frame(calibrated, lens_config)

        h, w = calibrated.shape[:2]
        if pre_eroded_mask is not None and pre_eroded_mask.shape[:2] == (h, w):
            curr_kps, curr_desc, _ = detect_sky_stars(
                calibrated, sky_mask=None, max_stars=3000, pre_eroded_mask=pre_eroded_mask
            )
        else:
            cur_mask = sky_mask
            if cur_mask is not None and cur_mask.shape[:2] != (h, w):
                cur_mask = cv2.resize(cur_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            curr_kps, curr_desc, _ = detect_sky_stars(calibrated, sky_mask=cur_mask, max_stars=3000)
        curr_gray = (np.clip(cv2.cvtColor(calibrated, cv2.COLOR_RGB2GRAY), 0.0, 1.0) * 255.0).astype(np.uint8)

        if frame_cache_dir is not None and cached_frame_paths is not None and target_dims is not None:
            tw, th = target_dims
            cached_arr = (
                cv2.resize(calibrated, (tw, th), interpolation=cv2.INTER_AREA)
                if (tw != w or th != h)
                else calibrated
            )
            cache_path = os.path.join(frame_cache_dir, f"sub_{idx:05d}.bin")
            save_frame_float32(cache_path, cached_arr)
            cached_frame_paths[idx] = cache_path
            del cached_arr

        del calibrated
        return idx, curr_kps, curr_desc, curr_gray
    except Exception as e:
        print(f"[Substacking] Error al detectar estrellas en toma {idx} ({path}): {e}")
        return idx, None, None, None


def compute_adjacent_homographies(
    files: List[str],
    sky_mask: Optional[np.ndarray] = None,
    master_dark: Optional[np.ndarray] = None,
    master_flat: Optional[np.ndarray] = None,
    master_bias: Optional[np.ndarray] = None,
    cpu_workers: int = 4,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    lens_config: Optional[Dict[str, Any]] = None,
    dark_pedestal: Optional[float] = None,
    bias_pedestal: Optional[float] = None,
    target_dims: Optional[Tuple[int, int]] = None,
    frame_cache_dir: Optional[str] = None,
    cached_frame_paths: Optional[Dict[int, str]] = None,
) -> List[np.ndarray]:
    """
    Calcula la cadena de homografías entre fotogramas consecutivos adyacentes de forma concurrente multihilo:
    H_{0->1}, H_{1->2}, ..., H_{(N-2)->(N-1)}.
    """
    n_files = len(files)
    if n_files < 2:
        return []

    workers = max(1, min(cpu_workers, os.cpu_count() or 4, n_files))
    frame_features: Dict[int, Tuple[List[Any], np.ndarray, np.ndarray]] = {}

    pre_eroded_mask = None
    if sky_mask is not None:
        try:
            h0, w0 = get_image_dimensions(files[0])
            if h0 > 0 and w0 > 0:
                pre_eroded_mask = build_eroded_star_mask(sky_mask, (h0, w0))
        except Exception:
            pre_eroded_mask = None

    if progress_callback:
        progress_callback(5, f"Analizando estrellas en {n_files} tomas ({workers} hilos concurrentes)...")

    # Fase 1: Extracción de características y emparejamiento en ventana deslizante O(workers) RAM
    adjacent_H: List[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_files - 1)]
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    completed_features = 0
    next_pair_idx = 1
    max_in_flight = max(workers * 2, 4)

    def _resolve_ready_pairs():
        nonlocal next_pair_idx
        while next_pair_idx < n_files and (next_pair_idx - 1) in frame_features and next_pair_idx in frame_features:
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            prev_feat = frame_features.pop(next_pair_idx - 1)
            curr_feat = frame_features[next_pair_idx]
            if prev_feat is not None and curr_feat is not None:
                prev_kps, prev_desc, prev_gray = prev_feat
                curr_kps, curr_desc, curr_gray = curr_feat
                try:
                    if len(prev_kps) >= 10 and len(curr_kps) >= 10:
                        matches = bf.knnMatch(prev_desc, curr_desc, k=2)
                        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.82 * pair[1].distance]
                        if len(good) >= 8:
                            ref_pts = np.float32([prev_kps[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                            curr_pts = np.float32([curr_kps[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                            curr_pts_refined, status, _ = cv2.calcOpticalFlowPyrLK(
                                prev_gray, curr_gray, ref_pts, curr_pts,
                                winSize=(21, 21), maxLevel=3,
                                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                                flags=cv2.OPTFLOW_USE_INITIAL_FLOW
                            )
                            valid = (status.flatten() == 1)
                            if np.sum(valid) >= 6:
                                p_src = ref_pts[valid]
                                p_dst = curr_pts_refined[valid]
                                H_est, inliers = cv2.findHomography(p_src, p_dst, cv2.RANSAC, 2.5)
                                if H_est is not None and inliers is not None and np.sum(inliers) >= 6:
                                    adjacent_H[next_pair_idx - 1] = H_est.astype(np.float64)
                except Exception as e:
                    print(f"[Substacking] Advertencia homografía {next_pair_idx-1}->{next_pair_idx}: {e}")
            next_pair_idx += 1

    from core.work_gate import limit_opencv_threads

    with limit_opencv_threads(1), ThreadPoolExecutor(max_workers=workers) as executor:
        in_flight = {}
        next_submit = 0

        while next_submit < n_files and len(in_flight) < max_in_flight:
            fut = executor.submit(
                _detect_single_frame_features,
                next_submit, files[next_submit], sky_mask, master_dark, master_flat, master_bias, lens_config,
                dark_pedestal, bias_pedestal, target_dims, frame_cache_dir, cached_frame_paths, pre_eroded_mask,
            )
            in_flight[fut] = next_submit
            next_submit += 1

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                in_flight.pop(fut, None)
                if abort_flag and abort_flag():
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise InterruptedError("Operación cancelada por el usuario.")

                idx, kps, desc, gray = fut.result()
                if kps is not None and desc is not None and gray is not None:
                    frame_features[idx] = (kps, desc, gray)
                else:
                    frame_features[idx] = None

                _resolve_ready_pairs()

                completed_features += 1
                if progress_callback and completed_features % max(1, n_files // 20) == 0:
                    pct = 5 + int((completed_features / float(n_files)) * 25.0)
                    progress_callback(pct, f"Analizando estrellas: {completed_features}/{n_files} tomas listas")

                if next_submit < n_files:
                    nfut = executor.submit(
                        _detect_single_frame_features,
                        next_submit, files[next_submit], sky_mask, master_dark, master_flat, master_bias, lens_config,
                        dark_pedestal, bias_pedestal, target_dims, frame_cache_dir, cached_frame_paths, pre_eroded_mask,
                    )
                    in_flight[nfut] = next_submit
                    next_submit += 1

    _resolve_ready_pairs()
    frame_features.clear()
    gc.collect()
    return adjacent_H


def chain_homography(adjacent_H: List[np.ndarray], src_idx: int, dst_idx: int) -> np.ndarray:
    """
    Calcula la homografía exacta H_{src -> dst} mediante composición matricial encadenada O(1).
    """
    if src_idx == dst_idx:
        return np.eye(3, dtype=np.float64)

    if src_idx < dst_idx:
        H = np.eye(3, dtype=np.float64)
        for k in range(src_idx, dst_idx):
            H = adjacent_H[k] @ H
        return H
    else:
        H_dst_to_src = chain_homography(adjacent_H, dst_idx, src_idx)
        try:
            return np.linalg.inv(H_dst_to_src)
        except np.linalg.LinAlgError:
            return np.eye(3, dtype=np.float64)


def _warp_single_sky_window_frame(args: Tuple) -> Tuple[int, np.ndarray, Optional[np.ndarray]]:
    """
    Tarea multihilo: Deforma un único fotograma de la ventana con eliminación estricta de suelo fantasma.
    """
    (
        w_pos, idx, target_idx, frame_j, H_scaled,
        tw, th, has_mask, clean_sky_j, mask_2d
    ) = args

    if idx == target_idx or np.allclose(H_scaled, np.eye(3)):
        warped_sky = clean_sky_j if has_mask else frame_j
        warped_mask = mask_2d if has_mask else None
    else:
        src_img = clean_sky_j if has_mask else frame_j
        warped_sky = cv2.warpPerspective(
            src_img, H_scaled, (tw, th),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT
        )
        if has_mask and mask_2d is not None:
            warped_mask = cv2.warpPerspective(
                mask_2d, H_scaled, (tw, th),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )
        else:
            warped_mask = None

    return w_pos, warped_sky, warped_mask


def run_rolling_substack(
    files: List[str],
    output_video_path: str,
    window_size: int = 5,
    stride: int = 1,
    weighting: str = "gaussian",
    ground_mode: str = "temporal_average",
    mask: Optional[np.ndarray] = None,
    use_anti_ghosting: bool = True,
    ag_radius: int = 25,
    ag_sensitivity: float = 0.5,
    dark_files: Optional[List[str]] = None,
    flat_files: Optional[List[str]] = None,
    bias_files: Optional[List[str]] = None,
    video_fps: float = 24.0,
    video_resolution: str = "1080p",
    save_frames: bool = False,
    frames_dir: Optional[str] = None,
    cpu_workers: int = 4,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    frame_preview_callback: Optional[Callable[[int, np.ndarray], None]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    lens_config: Optional[Dict[str, Any]] = None,
    mask_already_lens_corrected: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """
    Ejecuta el pipeline optimizado de Apilado de Ventana Deslizante (Rolling Stacker).
    """
    t_start = time.perf_counter()
    n_files = len(files)
    if n_files < 2:
        raise ValueError("Se requieren al menos 2 tomas para generar un time-lapse por sub-stacking.")

    if window_size % 2 == 0:
        window_size += 1
    window_size = max(1, min(window_size, n_files if n_files % 2 != 0 else n_files - 1))
    half_w = window_size // 2

    # 1. Calibración Master (cancelable y con progreso)
    master_dark = None
    master_flat = None
    master_bias = None
    calib_temp_dir = tempfile.mkdtemp(prefix="astroloom_subcal_")

    if progress_callback:
        progress_callback(2, "Preparando maestros de calibración...")

    def _calib_prog(_pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(3, msg)

    try:
        if abort_flag and abort_flag():
            raise InterruptedError("Operación cancelada por el usuario.")
        if bias_files:
            master_bias = create_master_bias(
                bias_files,
                temp_dir=calib_temp_dir,
                progress_callback=_calib_prog,
                abort_flag=abort_flag,
            )
        if abort_flag and abort_flag():
            raise InterruptedError("Operación cancelada por el usuario.")
        if dark_files:
            master_dark = create_master_dark(
                dark_files,
                temp_dir=calib_temp_dir,
                progress_callback=_calib_prog,
                abort_flag=abort_flag,
            )
        if abort_flag and abort_flag():
            raise InterruptedError("Operación cancelada por el usuario.")
        if flat_files:
            master_flat = create_master_flat(
                flat_files,
                master_dark=master_dark,
                master_bias=master_bias,
                temp_dir=calib_temp_dir,
                progress_callback=_calib_prog,
                abort_flag=abort_flag,
            )
    finally:
        if os.path.exists(calib_temp_dir):
            shutil.rmtree(calib_temp_dir, ignore_errors=True)
    if master_dark is not None:
        # master_dark no tiene bias restado; evitar recalcular su mediana por toma
        master_bias = None

    lens_cfg = dict(lens_config) if isinstance(lens_config, dict) else None
    if lens_cfg is not None and master_flat is not None and lens_cfg.get("apply_vignette", False):
        lens_cfg["apply_vignette"] = False

    # 2. Resolución objetivo del vídeo y factores de escala
    sample_h, sample_w = get_image_dimensions(files[0])
    tw, th = compute_target_video_dims(sample_w, sample_h, video_resolution)
    scale_x = float(tw) / float(sample_w)
    scale_y = float(th) / float(sample_h)
    is_scaled = (tw != sample_w or th != sample_h)

    # Matriz de transformación para reescalar homografías a la resolución de vídeo
    # H_scaled = T @ H_orig @ T_inv
    T_mat = np.diag([scale_x, scale_y, 1.0])
    T_inv = np.diag([1.0 / scale_x, 1.0 / scale_y, 1.0])

    # Reescalar máscara de cielo a la resolución de vídeo de trabajo
    mask_2d = None
    has_mask = False
    if mask is not None:
        mask_2d = mask.astype(np.float32)
        if mask_2d.ndim == 3:
            mask_2d = mask_2d[:, :, 0]
        if lens_cfg is not None and not mask_already_lens_corrected:
            from core.lens_profiles import apply_lens_correction_to_mask
            mask_2d = apply_lens_correction_to_mask(mask_2d, lens_cfg)
            mask = mask_2d
        if mask_2d.shape[:2] != (th, tw):
            mask_2d = cv2.resize(mask_2d, (tw, th), interpolation=cv2.INTER_LINEAR)
        mask_2d = np.clip(mask_2d, 0.0, 1.0)
        has_mask = True

    # Radio anti-ghosting escalado proporcionalmente a la resolución de salida
    ag_radius_scaled = max(3, int(round(ag_radius * scale_x)))

    # 3. Precalcular pedestales CFA y caché temporal en disco (evita decodificar cada RAW dos veces)
    dark_pedestal = (
        float(np.median(master_dark))
        if (master_dark is not None and master_dark.ndim == 2)
        else None
    )
    bias_pedestal = (
        float(np.median(master_bias))
        if (master_bias is not None and master_bias.ndim == 2)
        else None
    )
    frame_cache_dir = None
    cached_frame_paths: Dict[int, str] = {}
    est_cache_bytes = n_files * tw * th * 3 * 4
    try:
        if est_cache_bytes < int(shutil.disk_usage(tempfile.gettempdir()).free * 0.50):
            frame_cache_dir = tempfile.mkdtemp(prefix="astro_sub_")
    except OSError:
        frame_cache_dir = None

    # Pre-cálculo multihilo de homografías adyacentes O(N)
    try:
        adjacent_H = compute_adjacent_homographies(
            files=files,
            sky_mask=mask,
            master_dark=master_dark,
            master_flat=master_flat,
            master_bias=master_bias,
            cpu_workers=cpu_workers,
            progress_callback=progress_callback,
            abort_flag=abort_flag,
            lens_config=lens_cfg,
            dark_pedestal=dark_pedestal,
            bias_pedestal=bias_pedestal,
            target_dims=(tw, th),
            frame_cache_dir=frame_cache_dir,
            cached_frame_paths=cached_frame_paths,
        )
    except Exception:
        if frame_cache_dir and os.path.exists(frame_cache_dir):
            shutil.rmtree(frame_cache_dir, ignore_errors=True)
        raise

    if abort_flag and abort_flag():
        if frame_cache_dir and os.path.exists(frame_cache_dir):
            shutil.rmtree(frame_cache_dir, ignore_errors=True)
        raise InterruptedError("Operación cancelada por el usuario.")

    # 4. Preparación de Salida de Vídeo
    out_dir = os.path.dirname(os.path.abspath(output_video_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if save_frames and frames_dir:
        os.makedirs(frames_dir, exist_ok=True)

    fourcc_options = ['mp4v', 'avc1', 'X264']
    video_writer = None
    for cc in fourcc_options:
        try:
            fourcc = cv2.VideoWriter_fourcc(*cc)
            vw = cv2.VideoWriter(output_video_path, fourcc, float(video_fps), (tw, th))
            if vw.isOpened():
                video_writer = vw
                break
        except Exception:
            continue

    if video_writer is None or not video_writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video_path, fourcc, float(video_fps), (tw, th))
        if not video_writer.isOpened():
            if frame_cache_dir and os.path.exists(frame_cache_dir):
                shutil.rmtree(frame_cache_dir, ignore_errors=True)
            raise RuntimeError(f"No se pudo inicializar el codificador de vídeo para '{output_video_path}'.")

    # 5. Bucle de Ventana Deslizante con FIFO Buffer a resolución de trabajo
    frame_cache: Dict[int, np.ndarray] = {}
    clean_sky_cache: Dict[int, np.ndarray] = {}
    sky_sel = (mask_2d > 0.5) if (has_mask and mask_2d is not None) else None
    has_sky_pixels = bool(sky_sel is not None and np.any(sky_sel))
    mask_3d = mask_2d[..., np.newaxis] if (has_mask and mask_2d is not None) else None
    precomputed_sdf = None
    if has_mask and mask_2d is not None and use_anti_ghosting:
        mask_2d, precomputed_sdf = compute_sky_ground_sdf(mask_2d, (th, tw))
    target_indices = list(range(0, n_files, max(1, stride)))
    total_frames_to_write = len(target_indices)

    weights_base = calculate_temporal_weights(window_size, mode=weighting)
    written_count = 0

    from core.io_utils import AsyncVideoFrameWriter
    from core.work_gate import limit_opencv_threads

    warp_workers = max(1, min(window_size, cpu_workers, os.cpu_count() or 4))
    executor_warp = ThreadPoolExecutor(max_workers=warp_workers)
    async_writer = AsyncVideoFrameWriter(video_writer, maxsize=3, jpeg_quality=95)
    cv_limit_ctx = limit_opencv_threads(1)
    cv_limit_ctx.__enter__()

    try:
        for t_idx, target_idx in enumerate(target_indices):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")

            w_start = max(0, target_idx - half_w)
            w_end = min(n_files - 1, target_idx + half_w)
            curr_window_indices = list(range(w_start, w_end + 1))
            k_window = len(curr_window_indices)

            # Evicción de fotogramas del caché que ya no se usarán
            keys_to_evict = [k for k in frame_cache.keys() if k < w_start]
            for k in keys_to_evict:
                del frame_cache[k]
                clean_sky_cache.pop(k, None)
                old_bin = cached_frame_paths.pop(k, None)
                if old_bin and os.path.exists(old_bin):
                    try:
                        os.remove(old_bin)
                    except OSError:
                        pass

            # Reutilizar frames pre-decodificados (evita segundo demosaicing RAW) o cargar bajo demanda
            for idx in curr_window_indices:
                if idx not in frame_cache:
                    bin_path = cached_frame_paths.get(idx)
                    if bin_path and os.path.exists(bin_path):
                        f_cal = np.fromfile(bin_path, dtype=np.float32).reshape((th, tw, 3))
                    else:
                        f_cal = load_image_as_float32(
                            files[idx],
                            master_dark=master_dark,
                            master_flat=master_flat,
                            master_bias=master_bias,
                            dark_pedestal=dark_pedestal,
                            bias_pedestal=bias_pedestal,
                        )
                        if lens_cfg is not None:
                            from core.lens_profiles import apply_lens_correction_to_frame
                            f_cal = apply_lens_correction_to_frame(f_cal, lens_cfg)
                        if is_scaled:
                            f_cal = cv2.resize(f_cal, (tw, th), interpolation=cv2.INTER_AREA)
                        f_cal = f_cal.astype(np.float32, copy=False)
                    frame_cache[idx] = f_cal
                    if has_mask and mask_3d is not None and sky_sel is not None:
                        sky_bg = (
                            np.median(f_cal[sky_sel], axis=0)
                            if has_sky_pixels
                            else np.array([0.05, 0.05, 0.05], dtype=np.float32)
                        )
                        clean_sky_cache[idx] = (f_cal * mask_3d) + (sky_bg * (1.0 - mask_3d))

            if k_window == window_size:
                local_weights = weights_base
            else:
                local_weights = calculate_temporal_weights(k_window, mode=weighting)

            anchor_frame = frame_cache[target_idx]

            # Preparar tareas de deformación concurrente
            warp_tasks = []
            for w_pos, idx in enumerate(curr_window_indices):
                frame_j = frame_cache[idx]
                H_j_to_target = chain_homography(adjacent_H, idx, target_idx)
                # Escalar homografía a la resolución de vídeo
                H_scaled = T_mat @ H_j_to_target @ T_inv if is_scaled else H_j_to_target
                clean_sky_j = clean_sky_cache.get(idx) if has_mask else None

                warp_tasks.append((
                    w_pos, idx, target_idx, frame_j, H_scaled,
                    tw, th, has_mask, clean_sky_j, mask_2d
                ))

            # Ejecución concurrente multihilo de las deformaciones Lanczos
            warp_results = list(executor_warp.map(_warp_single_sky_window_frame, warp_tasks))

            # Acumulación de Cielo y Suelo en una pasada Rust FMA in-place
            sky_accum = np.zeros((th, tw, 3), dtype=np.float32)
            sky_weight_accum = np.zeros((th, tw, 1), dtype=np.float32)
            want_gnd_avg = (ground_mode == "temporal_average")
            ground_accum = np.zeros((th, tw, 3), dtype=np.float32) if want_gnd_avg else None
            gnd_weight_sum = 0.0

            for w_pos, warped_sky, warped_mask in warp_results:
                w = float(local_weights[w_pos])
                idx = curr_window_indices[w_pos]
                frame_j = frame_cache[idx]

                astroloom_rs.accumulate_weighted_window_inplace_rs(
                    sky_accum,
                    sky_weight_accum,
                    np.ascontiguousarray(warped_sky, dtype=np.float32),
                    w,
                    warped_mask=(
                        np.ascontiguousarray(warped_mask, dtype=np.float32)
                        if (has_mask and warped_mask is not None)
                        else None
                    ),
                    ground_accum=ground_accum,
                    frame_j=(np.ascontiguousarray(frame_j, dtype=np.float32) if want_gnd_avg else None),
                )
                if want_gnd_avg:
                    gnd_weight_sum += w

            # Normalización in-place del cielo
            np.divide(sky_accum, np.maximum(sky_weight_accum, 1e-5), out=sky_accum)
            sky_final = sky_accum

            # Normalización del suelo
            if want_gnd_avg and ground_accum is not None and gnd_weight_sum > 0:
                ground_accum /= gnd_weight_sum
            else:
                ground_accum = anchor_frame

            # Fusión final de Cielo y Suelo con Anti-Ghosting adaptado (SDF precalculado + in-place)
            if has_mask and mask_2d is not None:
                final_composite = compose_sky_ground_with_anti_ghosting(
                    sky_final, ground_accum, mask_2d,
                    enable_anti_ghosting=use_anti_ghosting,
                    boundary_radius=ag_radius_scaled,
                    tree_sensitivity=ag_sensitivity,
                    in_place=True,
                    precomputed_sdf=precomputed_sdf,
                )
            else:
                final_composite = sky_final

            final_composite = np.clip(final_composite, 0.0, 1.0)

            # Escritura asíncrona en contenedor de vídeo (cola acotada)
            bgr_u8 = (final_composite * 255.0).astype(np.uint8)
            bgr_u8 = cv2.cvtColor(bgr_u8, cv2.COLOR_RGB2BGR)
            frame_file = (
                os.path.join(frames_dir, f"frame_{written_count:05d}.jpg")
                if (save_frames and frames_dir)
                else None
            )
            async_writer.write(bgr_u8, frame_file)

            written_count += 1

            if frame_preview_callback and (written_count % 2 == 1 or written_count == total_frames_to_write):
                try:
                    frame_preview_callback(written_count, final_composite)
                except Exception:
                    pass

            if progress_callback:
                pct = 30 + int((written_count / float(total_frames_to_write)) * 70.0)
                elapsed = time.perf_counter() - t_start
                fps_rate = written_count / max(0.1, elapsed)
                rem_frames = total_frames_to_write - written_count
                eta_s = rem_frames / max(0.01, fps_rate)
                progress_callback(
                    pct,
                    f"Generando vídeo ({written_count}/{total_frames_to_write} cuadros) "
                    f"— {fps_rate:.1f} fps (ETA: {eta_s:.0f}s)"
                )

    finally:
        cv_limit_ctx.__exit__(None, None, None)
        executor_warp.shutdown(wait=False, cancel_futures=True)
        try:
            async_writer.close()
        finally:
            if video_writer is not None:
                video_writer.release()
        frame_cache.clear()
        clean_sky_cache.clear()
        if frame_cache_dir and os.path.exists(frame_cache_dir):
            shutil.rmtree(frame_cache_dir, ignore_errors=True)
        gc.collect()

    t_total = time.perf_counter() - t_start

    stats = {
        "total_frames": written_count,
        "window_size": window_size,
        "stride": stride,
        "weighting": weighting,
        "ground_mode": ground_mode,
        "elapsed_seconds": t_total,
        "output_video": output_video_path,
        "resolution": f"{tw}x{th}",
        "fps": video_fps
    }

    return output_video_path, stats
