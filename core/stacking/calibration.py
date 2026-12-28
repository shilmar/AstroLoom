"""Calibración CFA/RGB (Bias, Dark, Flat), preprocesado LP y normalización lineal."""
from concurrent.futures import ThreadPoolExecutor
import gc
import os
import tempfile
import threading
from typing import Any

import astroloom_rs
import cv2
import numpy as np
import rawpy

from core.io_utils import is_raw_file as _is_raw_file
from core.stacking.io import get_image_dimensions, get_raw_cfa_dimensions, load_image_as_float32
from core.work_gate import estimate_frame_work_bytes, get_global_work_gate


def _median_stack_chunked(
    file_paths: list,
    chunk_size: int = 500,
    temp_dir: str = None,
    progress_callback: Any = None,
    abort_flag: Any = None,
    progress_label: str = "calibración",
) -> np.ndarray:
    """
    Calcula la mediana de una lista de tomas en disco sin cargar todas a la vez en RAM.
    Vuelca cada toma a un binario temporal y lee por franjas horizontales.
    Si las tomas son RAW, opera directamente sobre la matriz monocroma del sensor (CFA 2D).
    """
    if not file_paths:
        return None
    if abort_flag and abort_flag():
        raise InterruptedError("Procesamiento cancelado por el usuario.")

    is_cfa = _is_raw_file(file_paths[0])
    if len(file_paths) == 1:
        if progress_callback:
            progress_callback(10, f"Cargando {progress_label} (1/1): {os.path.basename(file_paths[0])}")
        if is_cfa:
            with rawpy.imread(file_paths[0]) as raw:
                return raw.raw_image.astype(np.float32)
        return load_image_as_float32(file_paths[0])

    if is_cfa:
        h, w = get_raw_cfa_dimensions(file_paths[0])
        c = 1
    else:
        h, w = get_image_dimensions(file_paths[0])
        c = 3

    work_dir = temp_dir if (temp_dir and os.path.isdir(temp_dir)) else tempfile.gettempdir()
    tmp_files = []
    created_files = []
    created_lock = threading.Lock()
    pid = os.getpid()
    n_total = len(file_paths)

    try:
        # 1. Volcar cada imagen a binario en disco en paralelo (multi-hilo en CPU acotado por WorkGate)
        work_gate = get_global_work_gate()
        calib_weight = estimate_frame_work_bytes(w, h, channels=c, working_multiplier=2.0)

        def _process_calib_frame(item):
            i, p = item
            if abort_flag and abort_flag():
                raise InterruptedError("Procesamiento cancelado por el usuario.")
            if progress_callback:
                progress_callback(
                    int(5 + (i / n_total) * 15),
                    f"Cargando {progress_label} ({i + 1}/{n_total}): {os.path.basename(p)}",
                )
            with work_gate.hold(calib_weight):
                if abort_flag and abort_flag():
                    raise InterruptedError("Procesamiento cancelado por el usuario.")
                tmp_p = os.path.join(work_dir, f"calib_tmp_{pid}_{i:04d}.bin")
                if is_cfa:
                    # raw.raw_image es una vista respaldada por el búfer C de libraw:
                    # volcar a disco ANTES de salir del `with` evita use-after-free y ahorra una copia en RAM.
                    with rawpy.imread(p) as raw:
                        np.ascontiguousarray(raw.raw_image, dtype=np.uint16).tofile(tmp_p)
                else:
                    img = load_image_as_float32(p)
                    img.tofile(tmp_p)
                    del img
                with created_lock:
                    created_files.append(tmp_p)
                return tmp_p

        max_workers = min(4, max(1, (os.cpu_count() or 4) - 1), len(file_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            tmp_files = list(executor.map(_process_calib_frame, enumerate(file_paths)))

        # 2. Asignar matriz final
        shape_master = (h, w) if is_cfa else (h, w, c)
        master = np.empty(shape_master, dtype=np.float32)
        n_frames = len(tmp_files)

        # 3. Mediana por bloques de filas con mapeo de memoria directo y prefetch I/O acotado
        # (uint16 en CFA -> 50% menos I/O y RAM)
        shape_mm = (h, w) if is_cfa else (h, w, c)
        mm_dtype = np.uint16 if is_cfa else np.float32
        mms = [np.memmap(tf, dtype=mm_dtype, mode="r", shape=shape_mm) for tf in tmp_files]
        ranges = [(y, min(h, y + chunk_size)) for y in range(0, h, chunk_size)]

        def _load_calib_chunk(y1: int, y2: int, memmaps: list) -> np.ndarray:
            chunk_rows = y2 - y1
            if is_cfa:
                chunk_buf = np.empty((n_frames, chunk_rows, w), dtype=np.uint16)
                for f_idx, mm in enumerate(memmaps):
                    chunk_buf[f_idx] = mm[y1:y2]
                return np.ascontiguousarray(chunk_buf.reshape(n_frames, -1), dtype=np.uint16)
            chunk_buf = np.empty((n_frames, chunk_rows, w, c), dtype=np.float32)
            for f_idx, mm in enumerate(memmaps):
                chunk_buf[f_idx] = mm[y1:y2]
            return np.ascontiguousarray(chunk_buf.reshape(n_frames, -1), dtype=np.float32)

        def _write_median_chunk(y1: int, y2: int, flat_chunk: np.ndarray) -> None:
            chunk_rows = y2 - y1
            if is_cfa:
                master[y1:y2] = np.asarray(astroloom_rs.median_kernel_u16(flat_chunk)).reshape((chunk_rows, w))
            else:
                master[y1:y2] = np.asarray(astroloom_rs.median_kernel(flat_chunk)).reshape((chunk_rows, w, c))

        try:
            if len(ranges) > 1:
                with ThreadPoolExecutor(max_workers=1) as io_exec:
                    next_fut = io_exec.submit(_load_calib_chunk, ranges[0][0], ranges[0][1], mms)
                    for idx, (y1, y2) in enumerate(ranges):
                        if abort_flag and abort_flag():
                            next_fut.cancel()
                            raise InterruptedError("Procesamiento cancelado por el usuario.")
                        flat_chunk = next_fut.result()
                        if idx + 1 < len(ranges) and not (abort_flag and abort_flag()):
                            ny1, ny2 = ranges[idx + 1]
                            next_fut = io_exec.submit(_load_calib_chunk, ny1, ny2, mms)
                        _write_median_chunk(y1, y2, flat_chunk)
                        del flat_chunk
            else:
                for y1, y2 in ranges:
                    if abort_flag and abort_flag():
                        raise InterruptedError("Procesamiento cancelado por el usuario.")
                    flat_chunk = _load_calib_chunk(y1, y2, mms)
                    _write_median_chunk(y1, y2, flat_chunk)
                    del flat_chunk
        finally:
            for mm in mms:
                if hasattr(mm, "_mmap") and mm._mmap is not None:
                    try:
                        mm._mmap.close()
                    except Exception:
                        pass
            del mms

    finally:
        # Limpieza de temporales (incluyendo los creados antes de una cancelación)
        for tf in set(tmp_files) | set(created_files):
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except Exception:
                    pass
        gc.collect()

    return master


def create_master_bias(
    bias_paths: list,
    temp_dir: str = None,
    progress_callback: Any = None,
    abort_flag: Any = None,
) -> np.ndarray:
    if not bias_paths:
        return None
    return _median_stack_chunked(
        bias_paths,
        chunk_size=500,
        temp_dir=temp_dir,
        progress_callback=progress_callback,
        abort_flag=abort_flag,
        progress_label="bias",
    )


def create_master_dark(
    dark_paths: list,
    temp_dir: str = None,
    progress_callback: Any = None,
    abort_flag: Any = None,
) -> np.ndarray:
    if not dark_paths:
        return None
    master_dark = _median_stack_chunked(
        dark_paths,
        chunk_size=500,
        temp_dir=temp_dir,
        progress_callback=progress_callback,
        abort_flag=abort_flag,
        progress_label="dark",
    )
    gc.collect()
    return master_dark


def create_master_flat(
    flat_paths: list,
    master_dark: np.ndarray = None,
    master_bias: np.ndarray = None,
    temp_dir: str = None,
    progress_callback: Any = None,
    abort_flag: Any = None,
) -> np.ndarray:
    if not flat_paths:
        return None
    pedestal = master_bias if master_bias is not None else master_dark
    master_flat = _median_stack_chunked(
        flat_paths,
        chunk_size=500,
        temp_dir=temp_dir,
        progress_callback=progress_callback,
        abort_flag=abort_flag,
        progress_label="flat",
    )

    if pedestal is not None and pedestal.shape == master_flat.shape:
        np.subtract(master_flat, pedestal, out=master_flat)
    elif master_flat.ndim == 2 and _is_raw_file(flat_paths[0]):
        # Si no hay bias/dark maestro para el flat, sustraer el pedestal de nivel negro del sensor
        try:
            with rawpy.imread(flat_paths[0]) as r_sample:
                bl_arr = getattr(r_sample, "black_level_per_channel", None)
                raw_colors = getattr(r_sample, "raw_colors", None)
                if bl_arr is not None and len(bl_arr) >= 4 and raw_colors is not None:
                    for r_idx in (0, 1):
                        for c_idx in (0, 1):
                            ch_idx = int(raw_colors[r_idx, c_idx])
                            b_level = float(bl_arr[ch_idx if ch_idx < len(bl_arr) else 0])
                            if b_level > 0.0:
                                master_flat[r_idx::2, c_idx::2] -= b_level
                elif bl_arr is not None and len(bl_arr) > 0:
                    b_level = float(bl_arr[0])
                    if b_level > 0.0:
                        master_flat -= b_level
        except Exception:
            pass

    if master_flat.ndim == 2:
        # Normalizar cada uno de los 4 canales de la matriz Bayer 2x2 de forma independiente a media 1.0
        # para que la respuesta espectral del panel de flats no distorsione el balance cromático (RGB) del sensor
        for r_idx in (0, 1):
            for c_idx in (0, 1):
                sub = master_flat[r_idx::2, c_idx::2]
                norm_val = float(np.mean(sub))
                if norm_val > 1e-5:
                    sub /= norm_val
                else:
                    sub.fill(1.0)
    else:
        for ch in range(master_flat.shape[2]):
            channel_data = master_flat[:, :, ch]
            norm_val = float(np.mean(channel_data))
            if norm_val > 1e-5:
                channel_data /= norm_val
            else:
                channel_data.fill(1.0)

    gc.collect()
    return master_flat


def calibrate_light(
    light_img: np.ndarray,
    master_dark: np.ndarray = None,
    master_flat: np.ndarray = None,
    master_bias: np.ndarray = None,
    dark_pedestal: float = None,
    bias_pedestal: float = None,
) -> np.ndarray:
    """Aplica calibración con operaciones in-place."""
    if light_img.ndim == 3:
        if (master_dark is not None and master_dark.ndim == 2) or \
           (master_flat is not None and master_flat.ndim == 2) or \
           (master_bias is not None and master_bias.ndim == 2):
            # Ya fue calibrado en fotositos del sensor (CFA) antes del debayering
            return light_img

    if master_dark is not None:
        np.subtract(light_img, master_dark, out=light_img)
        if master_bias is not None:
            # Si master_dark ya tiene bias restado (mediana cercana a 0 frente a bias), restar también master_bias
            dark_med = float(dark_pedestal) if dark_pedestal is not None else float(np.median(master_dark))
            bias_med = float(bias_pedestal) if bias_pedestal is not None else float(np.median(master_bias))
            if abs(dark_med) < 0.25 * max(1e-4, abs(bias_med)):
                np.subtract(light_img, master_bias, out=light_img)
    elif master_bias is not None:
        np.subtract(light_img, master_bias, out=light_img)

    if master_flat is not None:
        safe_flat = np.where(master_flat > 1e-4, master_flat, 1.0)
        np.divide(light_img, safe_flat, out=light_img)
        del safe_flat

    return light_img


def preprocess_subframe_lp(
    frame_rgb: np.ndarray,
    method: str = "standard",
    strength: float = 0.5,
    sky_mask: np.ndarray = None,
    ref_stats: dict = None,
) -> np.ndarray:
    """
    Aplica sustracción de gradiente o normalización local in-place canal por canal.
    Pico de asignación en memoria < 95 MiB (cero arrays 3D duplicados).
    """
    if strength <= 1e-4 or method in ["standard", "min_rejection"]:
        return frame_rgb

    h, w, c = frame_rgb.shape

    if method == "sequator_subtraction":
        # 1. Estimar fondo a baja resolución (miniatura < 1 MB)
        scale = max(1, min(h, w) // 120)
        sh, sw = max(16, h // scale), max(16, w // scale)
        small_img = cv2.resize(frame_rgb, (sw, sh), interpolation=cv2.INTER_AREA)

        sm_mask = None
        if sky_mask is not None:
            sm_mask = cv2.resize(np.squeeze(sky_mask).astype(np.float32), (sw, sh), interpolation=cv2.INTER_NEAREST)

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        bg_low = np.zeros_like(small_img)
        for ch in range(c):
            ch_data = small_img[..., ch].copy()
            # Si hay suelo, rellenar el suelo con la mediana del cielo para que no arrastre a la baja el fondo del cielo cerca del horizonte
            sky_sel = (sm_mask > 0.75) if (sm_mask is not None and np.any(sm_mask > 0.75)) else (sm_mask > 0.5 if sm_mask is not None else None)
            if sm_mask is not None and sky_sel is not None and np.any(~sky_sel) and np.any(sky_sel):
                sky_val = float(np.median(ch_data[sky_sel]))
                ch_data[~sky_sel] = sky_val
            opened = cv2.morphologyEx(ch_data, cv2.MORPH_OPEN, k_open)
            del ch_data
            sigma = max(5.0, min(sh, sw) / 10.0)
            bg_low[..., ch] = cv2.GaussianBlur(opened, (0, 0), sigmaX=sigma, sigmaY=sigma)
        del small_img, sm_mask

        # 2. Pedestal por submuestreo rápido (4.5 MB en lugar de ordenar 280 MB)
        sub_sample = frame_rgb[::8, ::8]
        if sky_mask is not None:
            sm_sub = (sky_mask[::8, ::8] > 0.5)
            if np.any(sm_sub):
                pedestal = np.percentile(sub_sample[sm_sub], 5, axis=0)
            else:
                pedestal = np.percentile(sub_sample, 5, axis=(0, 1))
        else:
            pedestal = np.percentile(sub_sample, 5, axis=(0, 1))
        del sub_sample

        # 3. Sustracción in-place en una sola pasada RGB contigua en Rust (cero planos 2D full-res)
        if c == 3 and frame_rgb.dtype == np.float32 and frame_rgb.flags["C_CONTIGUOUS"]:
            astroloom_rs.subframe_bg_offset_inplace_rs(
                frame_rgb,
                np.ascontiguousarray(bg_low, dtype=np.float32),
                [float(pedestal[0]), float(pedestal[1]), float(pedestal[2])],
                float(-strength),
                0.0,
                1.0,
            )
        else:
            for ch in range(c):
                bg_ch = cv2.resize(bg_low[..., ch], (w, h), interpolation=cv2.INTER_LINEAR)
                ped_val = float(pedestal[ch])

                delta = (bg_ch - ped_val) * strength
                del bg_ch

                frame_rgb[..., ch] -= delta
                del delta
                np.clip(frame_rgb[..., ch], 0.0, 1.0, out=frame_rgb[..., ch])

        del bg_low
        return frame_rgb

    elif method == "local_norm" and ref_stats is not None:
        sub_sample = frame_rgb[::8, ::8]
        if sky_mask is not None:
            sm_sub = sky_mask[::8, ::8] > 0.5
            curr_median = np.median(sub_sample[sm_sub], axis=0) if np.any(sm_sub) else np.median(sub_sample, axis=(0, 1))
        else:
            curr_median = np.median(sub_sample, axis=(0, 1))
        del sub_sample

        target_median = ref_stats.get('median', curr_median)
        diff = (target_median - curr_median) * strength

        if c == 3 and frame_rgb.dtype == np.float32 and frame_rgb.flags["C_CONTIGUOUS"]:
            if any(abs(float(diff[ch])) > 1e-6 for ch in range(3)):
                astroloom_rs.apply_affine_clamp_inplace_rs(
                    frame_rgb,
                    [1.0, 1.0, 1.0],
                    [float(diff[0]), float(diff[1]), float(diff[2])],
                )
        else:
            for ch in range(c):
                d_val = float(diff[ch])
                if abs(d_val) > 1e-6:
                    frame_rgb[..., ch] += d_val
                    np.clip(frame_rgb[..., ch], 0.0, 1.0, out=frame_rgb[..., ch])

        return frame_rgb

    return frame_rgb


def compute_sky_background_stats(frame: np.ndarray, sky_mask: np.ndarray = None) -> dict:
    """
    Calcula la mediana y la dispersión (MAD) robusta del cielo por canal (RGB).
    Utiliza submuestreo de paso 8 y filtra por la máscara de cielo si está presente.
    """
    sub = frame[::8, ::8]
    if sky_mask is not None:
        sm_sub = sky_mask[::8, ::8] > 0.5
        if np.count_nonzero(sm_sub) >= 100:
            pts = sub[sm_sub]
        else:
            pts = sub.reshape(-1, sub.shape[-1])
    else:
        pts = sub.reshape(-1, sub.shape[-1])

    med = np.median(pts, axis=0).astype(np.float32)
    mad = np.median(np.abs(pts - med), axis=0).astype(np.float32)
    return {"median": med, "mad": mad}


def apply_linear_fit_normalization(
    frame: np.ndarray,
    ref_stats: dict,
    sky_mask: np.ndarray = None,
    in_place: bool = True
) -> tuple:
    """
    Normalización Fotométrica Lineal (Linear Fit / Scale & Zero-Offset):
    I'_k = a_k * I_k + b_k
    donde a = MAD_ref / MAD_k y b = MED_ref - a * MED_k.
    Iguala el pedestal de fondo y la dispersión del cielo respecto a la referencia antes de Kappa-Sigma.
    """
    curr_stats = compute_sky_background_stats(frame, sky_mask)
    ref_med = ref_stats["median"]
    ref_mad = ref_stats["mad"]
    curr_med = curr_stats["median"]
    curr_mad = curr_stats["mad"]

    # Factor de escala acotado para estabilidad numérica [0.2, 5.0]
    scale = np.clip(ref_mad / np.maximum(curr_mad, 1e-6), 0.2, 5.0).astype(np.float32)
    offset = (ref_med - scale * curr_med).astype(np.float32)

    out = frame if in_place else frame.copy()
    if out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]:
        if any(abs(float(scale[ch]) - 1.0) > 1e-4 or abs(float(offset[ch])) > 1e-5 for ch in range(3)):
            astroloom_rs.apply_affine_clamp_inplace_rs(
                out,
                [float(scale[0]), float(scale[1]), float(scale[2])],
                [float(offset[0]), float(offset[1]), float(offset[2])],
            )
    else:
        for ch in range(frame.shape[-1]):
            a = float(scale[ch])
            b = float(offset[ch])
            if abs(a - 1.0) > 1e-4 or abs(b) > 1e-5:
                ch_view = out[..., ch]
                np.multiply(ch_view, a, out=ch_view)
                np.add(ch_view, b, out=ch_view)
                np.clip(ch_view, 0.0, 1.0, out=ch_view)

    return out, {"scale": scale, "offset": offset}
