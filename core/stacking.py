# core/stacking.py
import os

# Configuración de hilos OpenMP para LibRaw y bibliotecas numéricas nativas
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))

import gc
import cv2
import numpy as np
import rawpy
import tifffile
import tempfile
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, Optional, List, Tuple, Any
from core.banding import suppress_cmos_banding
from core.work_gate import get_global_work_gate, estimate_frame_work_bytes

# Aceleración nativa en Rust vía PyO3 / Rayon (máxima prioridad)
try:
    import astroloom_rs
    HAS_RUST = True
except ImportError:
    HAS_RUST = False

# Indicador de compatibilidad (Numba purgado en favor de astroloom_rs en Rust)
HAS_NUMBA = False


def _is_raw_file(filepath: str) -> bool:
    ext = os.path.splitext(filepath)[1].lower()
    return ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']


def scan_raw_batch_metadata(file_paths: list[str]) -> dict[str, dict]:
    """
    Escaneo concurrente multihilo de metadatos de archivos RAW e imágenes en Rust (Fase 17).
    Lee exclusivamente las cabeceras binarias (dimensiones de sensor, nivel de negro, temperatura, WB).
    """
    if not file_paths:
        return {}
    if HAS_RUST and hasattr(astroloom_rs, "scan_raw_batch_metadata_rs"):
        try:
            return astroloom_rs.scan_raw_batch_metadata_rs([str(p) for p in file_paths])
        except Exception:
            pass

    results = {}
    for p in file_paths:
        p_str = str(p)
        try:
            ext = os.path.splitext(p_str)[1].lower()
            if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
                with rawpy.imread(p_str) as raw:
                    raw_h, raw_w = raw.sizes.raw_height, raw.sizes.raw_width
                    h, w = raw.sizes.height, raw.sizes.width
                    if getattr(raw.sizes, 'flip', 0) in [5, 6, 7, 8]:
                        w, h = h, w
                    bl = float(raw.black_level_per_channel[0]) if hasattr(raw, 'black_level_per_channel') else 512.0
                    wb = [float(x) for x in raw.camera_whitebalance[:3]] if hasattr(raw, 'camera_whitebalance') else [2.0, 1.0, 1.5]
                    results[p_str] = {
                        "filepath": p_str,
                        "is_valid": True,
                        "is_raw": True,
                        "width": w,
                        "height": h,
                        "raw_width": raw_w,
                        "raw_height": raw_h,
                        "black_level": bl,
                        "white_balance": wb,
                        "color_temp": 5500,
                        "make": "",
                        "model": "",
                        "iso": None,
                        "exposure_time": None,
                        "orientation": getattr(raw.sizes, 'flip', 1),
                        "error": None,
                    }
            else:
                h, w = get_image_dimensions(p_str)
                results[p_str] = {
                    "filepath": p_str,
                    "is_valid": h > 0 and w > 0,
                    "is_raw": False,
                    "width": w,
                    "height": h,
                    "raw_width": w,
                    "raw_height": h,
                    "black_level": 0.0,
                    "white_balance": [1.0, 1.0, 1.0],
                    "color_temp": 5500,
                    "make": "",
                    "model": "",
                    "iso": None,
                    "exposure_time": None,
                    "orientation": 1,
                    "error": None,
                }
        except Exception as e:
            results[p_str] = {
                "filepath": p_str,
                "is_valid": False,
                "is_raw": _is_raw_file(p_str),
                "width": 0,
                "height": 0,
                "raw_width": 0,
                "raw_height": 0,
                "black_level": 0.0,
                "white_balance": [1.0, 1.0, 1.0],
                "color_temp": 5500,
                "make": "",
                "model": "",
                "iso": None,
                "exposure_time": None,
                "orientation": 1,
                "error": str(e),
            }
    return results


def get_raw_cfa_dimensions(filepath: str) -> tuple[int, int]:
    """Obtiene (alto, ancho) de la matriz pura del sensor (CFA) sin rotación ni interpolación."""
    if HAS_RUST and hasattr(astroloom_rs, "scan_raw_batch_metadata_rs"):
        try:
            meta = astroloom_rs.scan_raw_batch_metadata_rs([filepath])
            if filepath in meta:
                info = meta[filepath]
                if info.get("is_valid") and info.get("raw_height", 0) > 0 and info.get("raw_width", 0) > 0:
                    return int(info["raw_height"]), int(info["raw_width"])
        except Exception:
            pass
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
        with rawpy.imread(filepath) as raw:
            return raw.sizes.raw_height, raw.sizes.raw_width
    return get_image_dimensions(filepath)


def load_image_as_float32(
    filepath: str, 
    color_space: str = None,
    master_dark: np.ndarray = None,
    master_flat: np.ndarray = None,
    master_bias: np.ndarray = None,
    demosaic_algorithm: Any = None
) -> np.ndarray:
    """
    Carga imágenes optimizando memoria con operaciones in-place y espacio de color configurado.
    Soporta calibración matemática en el espacio de fotositos del sensor (CFA) antes del debayering.
    """
    if color_space is None:
        from core.config_manager import get_config_val
        color_space = get_config_val("icc_profile", "srgb")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()

    if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
        from core.icc_manager import get_rawpy_colorspace
        raw_cs = get_rawpy_colorspace(color_space)

        with rawpy.imread(filepath) as raw:
            # Calibración pre-debayer sobre el sensor (CFA) si hay tomas maestras
            if master_dark is not None or master_flat is not None or master_bias is not None:
                has_dark_2d = master_dark is not None and master_dark.ndim == 2
                has_bias_2d = master_bias is not None and master_bias.ndim == 2
                dark_ped = float(np.median(master_dark)) if has_dark_2d else 0.0
                bias_ped = float(np.median(master_bias)) if has_bias_2d else 0.0
                black_ped = float(raw.black_level_per_channel[0]) if hasattr(raw, 'black_level_per_channel') else float(np.median(raw.raw_image))
                # Si el master_dark ya tiene el bias restado (mediana ~ 0), aplicar también master_bias;
                # si no (mediana ~ black_level), master_dark ya incluye el patrón de bias.
                dark_already_bias_sub = has_dark_2d and has_bias_2d and abs(dark_ped) < 0.25 * max(1.0, abs(bias_ped))
                apply_bias_2d = has_bias_2d and (not has_dark_2d or dark_already_bias_sub)

                if HAS_RUST and hasattr(astroloom_rs, "calibrate_raw_cfa_inplace_rs"):
                    astroloom_rs.calibrate_raw_cfa_inplace_rs(
                        raw.raw_image,
                        master_dark=np.ascontiguousarray(master_dark, dtype=np.float32) if has_dark_2d else None,
                        master_flat=np.ascontiguousarray(master_flat, dtype=np.float32) if (master_flat is not None and master_flat.ndim == 2) else None,
                        master_bias=np.ascontiguousarray(master_bias, dtype=np.float32) if apply_bias_2d else None,
                        black_level=black_ped,
                        dark_pedestal=dark_ped,
                        bias_pedestal=bias_ped if apply_bias_2d else 0.0,
                    )
                else:
                    cfa = raw.raw_image.astype(np.float32)

                    # 1. Sustracción de exceso térmico / píxeles calientes sin perder el pedestal negro del sensor
                    if has_dark_2d:
                        cfa -= (master_dark - dark_ped)
                    if apply_bias_2d:
                        cfa -= (master_bias - bias_ped)

                    # 2. Corrección de Flat en espacio CFA sobre señal óptica
                    if master_flat is not None and master_flat.ndim == 2:
                        black_pedestal = float(raw.black_level_per_channel[0]) if hasattr(raw, 'black_level_per_channel') else float(np.median(cfa))
                        signal = cfa - black_pedestal
                        safe_flat = np.where(master_flat > 1e-4, master_flat, 1.0)
                        signal /= safe_flat
                        cfa = signal + black_pedestal
                        del signal, safe_flat

                    # Inyectar matriz corregida en el buffer C++ de LibRaw
                    raw.raw_image[:] = np.clip(np.round(cfa), 0, 65535).astype(np.uint16)
                    del cfa

            rgb = raw.postprocess(
                gamma=(2.222, 4.5),
                no_auto_bright=True,
                output_bps=16,
                use_camera_wb=True,
                output_color=raw_cs,
                demosaic_algorithm=(demosaic_algorithm if demosaic_algorithm is not None else rawpy.DemosaicAlgorithm.AHD),
                fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off,
                median_filter_passes=0,
                adjust_maximum_thr=0.0
            )
            img_f32 = rgb.astype(np.float32)
            del rgb
            img_f32 *= np.float32(1.0 / 65535.0)
            return img_f32

    elif ext in ['.fits', '.fit', '.fts']:
        from core.fits_io import read_fits, get_fits_bitpix
        data = read_fits(filepath)
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3 and data.shape[0] in [3, 4]:
            data = np.transpose(data[:3], (1, 2, 0))
        bitpix = get_fits_bitpix(filepath)
        if bitpix == 8:
            data = data / 255.0
        elif bitpix == 16:
            data = data / 65535.0
        elif bitpix == 32:
            d_max = float(np.nanmax(data)) if data.size else 0.0
            if d_max > 65535.0:
                data = data / 4294967295.0
            elif d_max > 1.05:
                data = data / 65535.0
        else:
            d_min = float(np.nanmin(data)) if data.size else 0.0
            d_max = float(np.nanmax(data)) if data.size else 0.0
            if d_max > 1.05 or d_min < -0.05:
                if d_min >= -0.05 and d_max <= 65535.0:
                    data = data / 65535.0
                else:
                    data = (data - d_min) / (d_max - d_min + 1e-8)
        res = np.clip(data, 0.0, 1.0).astype(np.float32, copy=False)

    elif ext == '.xisf':
        from xisf import XISF
        raw = XISF.read(filepath)
        if np.issubdtype(raw.dtype, np.integer):
            data = raw.astype(np.float32)
            data /= np.float32(np.iinfo(raw.dtype).max)
        else:
            data = np.array(raw, dtype=np.float32, copy=True)
            d_min, d_max = float(data.min()), float(data.max())
            if d_max > 1.05 or d_min < 0.0:
                data -= d_min
                data /= (d_max - d_min + 1e-8)
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3 and data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.ndim == 3 and data.shape[2] > 3:
            data = data[..., :3]
        res = np.clip(data, 0.0, 1.0)

    elif ext in ['.tif', '.tiff']:
        raw_tiff = tifffile.imread(filepath)
        orig_dtype = raw_tiff.dtype
        data = raw_tiff.astype(np.float32)
        del raw_tiff
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        if orig_dtype == np.uint8:
            data /= 255.0
            res = np.clip(data, 0.0, 1.0)
        elif orig_dtype == np.uint16:
            data /= 65535.0
            res = np.clip(data, 0.0, 1.0)
        elif np.issubdtype(orig_dtype, np.integer):
            data /= float(np.iinfo(orig_dtype).max)
            res = np.clip(data, 0.0, 1.0)
        else:
            d_max = float(np.nanmax(data)) if data.size else 0.0
            d_min = float(np.nanmin(data)) if data.size else 0.0
            if d_max > 255.0 and d_min >= 0.0 and d_max <= 65535.0:
                data /= 65535.0
            res = np.clip(data, 0.0, 1.0)

        # Si se solicita un espacio de color destino y el TIFF tiene perfil ICC incrustado, convertir
        if color_space is not None:
            from core.icc_manager import (
                extract_icc_profile,
                identify_colorspace_from_icc,
                convert_colorspace,
                normalize_colorspace_name
            )
            embedded_icc = extract_icc_profile(filepath)
            if embedded_icc:
                src_cs = identify_colorspace_from_icc(embedded_icc)
                target_cs = normalize_colorspace_name(color_space)
                if src_cs != target_cs:
                    res = convert_colorspace(res, src_space=src_cs, dst_space=target_cs)

    else:
        bgr = cv2.imread(filepath, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"No se pudo leer el archivo: {filepath}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        del bgr
        rgb *= np.float32(1.0 / 255.0)
        res = rgb

    # Calibración para imágenes no-RAW que ya vienen desmosaizadas
    if (master_dark is not None or master_flat is not None or master_bias is not None) and res.ndim == 3:
        res = calibrate_light(res, master_dark=master_dark, master_flat=master_flat, master_bias=master_bias)

    return res


def get_image_dimensions(filepath: str) -> tuple[int, int]:
    """Obtiene (alto, ancho) de forma rápida sin procesar la matriz completa."""
    if HAS_RUST and hasattr(astroloom_rs, "scan_raw_batch_metadata_rs"):
        try:
            meta = astroloom_rs.scan_raw_batch_metadata_rs([filepath])
            if filepath in meta:
                info = meta[filepath]
                if info.get("is_valid") and info.get("height", 0) > 0 and info.get("width", 0) > 0:
                    return int(info["height"]), int(info["width"])
        except Exception:
            pass
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
        with rawpy.imread(filepath) as raw:
            h, w = raw.sizes.height, raw.sizes.width
            if raw.sizes.flip in [5, 6, 7, 8]:
                return w, h
            return h, w
    elif ext in ['.fits', '.fit', '.fts']:
        try:
            from core.fits_io import get_fits_dimensions
            return get_fits_dimensions(filepath)
        except Exception:
            pass
    elif ext == '.xisf':
        try:
            from xisf import XISF
            geom = XISF(filepath).get_images_metadata()[0]["geometry"]
            return int(geom[1]), int(geom[0])
        except Exception:
            pass
    else:
        info = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if info is not None:
            return info.shape[0], info.shape[1]
    
    img = load_image_as_float32(filepath)
    h, w = img.shape[:2]
    del img
    return h, w


# =========================================================================
# CALIBRACIÓN: STREAMING DIRECTO A DISCO Y MEDIANA POR FRANJAS
# =========================================================================

def _median_stack_chunked(file_paths: list, chunk_size: int = 500, temp_dir: str = None) -> np.ndarray:
    """
    Calcula la mediana de una lista de tomas en disco sin cargar todas a la vez en RAM.
    Vuelca cada toma a un binario temporal y lee por franjas horizontales.
    Si las tomas son RAW, opera directamente sobre la matriz monocroma del sensor (CFA 2D).
    """
    if not file_paths:
        return None

    is_cfa = _is_raw_file(file_paths[0])
    if len(file_paths) == 1:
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
    pid = os.getpid()

    try:
        # 1. Volcar cada imagen a binario en disco en paralelo (multi-hilo en CPU acotado por WorkGate)
        work_gate = get_global_work_gate()
        calib_weight = estimate_frame_work_bytes(w, h, channels=c, working_multiplier=2.0)

        def _process_calib_frame(item):
            i, p = item
            with work_gate.hold(calib_weight):
                if is_cfa:
                    with rawpy.imread(p) as raw:
                        img = raw.raw_image.astype(np.float32)
                else:
                    img = load_image_as_float32(p)
                tmp_p = os.path.join(work_dir, f"calib_tmp_{pid}_{i:04d}.bin")
                img.tofile(tmp_p)
                del img
                return tmp_p

        max_workers = min(4, max(1, (os.cpu_count() or 4) - 1), len(file_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            tmp_files = list(executor.map(_process_calib_frame, enumerate(file_paths)))

        # 2. Asignar matriz final
        shape_master = (h, w) if is_cfa else (h, w, c)
        master = np.empty(shape_master, dtype=np.float32)
        n_frames = len(tmp_files)

        # 3. Mediana por bloques de filas con mapeo de memoria directo
        shape_mm = (h, w) if is_cfa else (h, w, c)
        mms = [np.memmap(tf, dtype=np.float32, mode="r", shape=shape_mm) for tf in tmp_files]
        try:
            for y1 in range(0, h, chunk_size):
                y2 = min(h, y1 + chunk_size)
                chunk_rows = y2 - y1

                if is_cfa:
                    chunk_buf = np.empty((n_frames, chunk_rows, w), dtype=np.float32)
                    for f_idx, mm in enumerate(mms):
                        chunk_buf[f_idx] = mm[y1:y2]

                    flat_chunk = np.ascontiguousarray(chunk_buf.reshape(n_frames, -1), dtype=np.float32)
                    if HAS_RUST:
                        master[y1:y2] = np.asarray(astroloom_rs.median_kernel(flat_chunk)).reshape((chunk_rows, w))
                    else:
                        master[y1:y2] = np.median(chunk_buf, axis=0).astype(np.float32)
                else:
                    chunk_buf = np.empty((n_frames, chunk_rows, w, c), dtype=np.float32)
                    for f_idx, mm in enumerate(mms):
                        chunk_buf[f_idx] = mm[y1:y2]

                    flat_chunk = np.ascontiguousarray(chunk_buf.reshape(n_frames, -1), dtype=np.float32)
                    if HAS_RUST:
                        master[y1:y2] = np.asarray(astroloom_rs.median_kernel(flat_chunk)).reshape((chunk_rows, w, c))
                    else:
                        master[y1:y2] = np.median(chunk_buf, axis=0).astype(np.float32)
                del chunk_buf
        finally:
            for mm in mms:
                if hasattr(mm, "_mmap") and mm._mmap is not None:
                    try:
                        mm._mmap.close()
                    except Exception:
                        pass
            del mms

    finally:
        # Limpieza de temporales
        for tf in tmp_files:
            if os.path.exists(tf):
                try:
                    os.remove(tf)
                except Exception:
                    pass
        gc.collect()

    return master


def create_master_bias(bias_paths: list, temp_dir: str = None) -> np.ndarray:
    if not bias_paths:
        return None
    return _median_stack_chunked(bias_paths, chunk_size=500, temp_dir=temp_dir)


def create_master_dark(dark_paths: list, master_bias: np.ndarray = None, temp_dir: str = None) -> np.ndarray:
    if not dark_paths:
        return None
    master_dark = _median_stack_chunked(dark_paths, chunk_size=500, temp_dir=temp_dir)
    if master_bias is not None and master_bias.shape == master_dark.shape:
        np.subtract(master_dark, master_bias, out=master_dark)
    gc.collect()
    return master_dark


def create_master_flat(flat_paths: list, master_dark: np.ndarray = None, master_bias: np.ndarray = None, temp_dir: str = None) -> np.ndarray:
    if not flat_paths:
        return None
    pedestal = master_bias if master_bias is not None else master_dark
    master_flat = _median_stack_chunked(flat_paths, chunk_size=500, temp_dir=temp_dir)

    if pedestal is not None and pedestal.shape == master_flat.shape:
        np.subtract(master_flat, pedestal, out=master_flat)
    elif master_flat.ndim == 2 and _is_raw_file(flat_paths[0]):
        # Si no hay bias/dark maestro para el flat, sustraer el pedestal de nivel negro del sensor
        try:
            with rawpy.imread(flat_paths[0]) as r_sample:
                b_level = float(r_sample.black_level_per_channel[0])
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
    master_bias: np.ndarray = None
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
    deband: bool = False
) -> np.ndarray:
    """
    Aplica sustracción de gradiente o normalización local in-place canal por canal.
    Pico de asignación en memoria < 95 MiB (cero arrays 3D duplicados).
    """
    if deband:
        frame_rgb = suppress_cmos_banding(frame_rgb, direction="horizontal", amount=1.0, sky_mask=sky_mask)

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

        # 3. Sustracción in-place uniforme en la copia de cielo (el suelo se preserva aparte y se excluye del warp,
        # por lo que atenuar delta con un blur de máscara dejaría huecos luminosos sin restar entre ramas)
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
    for ch in range(frame.shape[-1]):
        a = float(scale[ch])
        b = float(offset[ch])
        if abs(a - 1.0) > 1e-4 or abs(b) > 1e-5:
            ch_view = out[..., ch]
            np.multiply(ch_view, a, out=ch_view)
            np.add(ch_view, b, out=ch_view)
            np.clip(ch_view, 0.0, 1.0, out=ch_view)

    return out, {"scale": scale, "offset": offset}


def detect_sky_stars(image_rgb: np.ndarray, sky_mask: np.ndarray = None, max_stars: int = 3500):
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    if sky_mask is not None:
        mask_u8 = ((sky_mask > 0.4) * 255).astype(np.uint8)
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        mask_clean = cv2.erode(mask_u8, kernel_erode)
    else:
        mask_clean = np.full((h, w), 255, dtype=np.uint8)

    masked_gray = cv2.bitwise_and(gray, gray, mask=mask_clean)
    stretched = np.clip(np.power(masked_gray, 0.6) * 255.0, 0, 255).astype(np.uint8)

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


def save_frame_float32(filepath: str, img_float32: np.ndarray):
    raw_data = np.ascontiguousarray(img_float32, dtype=np.float32)
    with open(filepath, "wb") as f:
        f.write(raw_data.tobytes())
    del raw_data


class StorageModeDecision(tuple):
    """
    Decisión de estrategia de almacenamiento intermedio.
    Compatible tanto con desempaquetado de tupla (use_ram, description),
    acceso a propiedades (.use_ram, .description), como evaluación booleana (if decision:).
    """
    def __new__(cls, use_ram: bool, description: str):
        return super().__new__(cls, (use_ram, description))

    @property
    def use_ram(self) -> bool:
        return self[0]

    @property
    def description(self) -> str:
        return self[1]

    def __bool__(self) -> bool:
        return self[0]


def evaluate_storage_mode(
    strategy: str,
    num_frames: int,
    h: int,
    w: int,
    c: int,
    has_ground: bool,
    has_reflection: bool = False,
) -> StorageModeDecision:
    """
    Determina de forma dinámica y segura si usar memoria RAM (True) o Caché en Disco .bin (False).
    Calcula la huella de memoria en base a las dimensiones, número de fotogramas y regiones activas.
    """
    bytes_per_frame = h * w * c * 4  # float32 = 4 bytes por elemento
    multiplier = 1 + int(bool(has_ground)) + int(bool(has_reflection))
    estimated_total_bytes = num_frames * bytes_per_frame * multiplier
    est_gb = estimated_total_bytes / (1024 ** 3)

    try:
        from core.system_info import get_system_memory
        mem = get_system_memory()
        free_bytes = mem.available
        free_gb = free_bytes / (1024 ** 3)
    except Exception:
        free_bytes = None
        free_gb = 0.0

    if strategy == "disk":
        return StorageModeDecision(False, f"Caché en Disco SSD ({est_gb:.1f} GB estimados, forzado en Ajustes)")

    if strategy == "ram":
        if free_bytes is not None and estimated_total_bytes > (free_bytes * 0.85):
            return StorageModeDecision(False, f"Caché en Disco SSD (RAM insuficiente: se requieren {est_gb:.1f} GB y solo hay {free_gb:.1f} GB libres)")
        ram_txt = f"{free_gb:.1f} GB libres" if free_bytes else "RAM disponible"
        return StorageModeDecision(True, f"Memoria RAM Ultra-rápida ({est_gb:.1f} GB requeridos / {ram_txt})")

    # Modo "auto" (por defecto)
    if free_bytes is not None:
        if estimated_total_bytes < (free_bytes * 0.70):
            return StorageModeDecision(True, f"Memoria RAM Automática ({est_gb:.1f} GB requeridos < 70% de {free_gb:.1f} GB libres)")
        else:
            return StorageModeDecision(False, f"Caché en Disco SSD Automático ({est_gb:.1f} GB requeridos superan 70% de {free_gb:.1f} GB libres)")

    return StorageModeDecision(False, "Caché en Disco SSD (No se pudo medir RAM libre)")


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


def _load_memmap_master(path: str, h: int, w: int, raw_shape: tuple = None) -> Optional[np.ndarray]:
    """Mapea en memoria un archivo binario maestro identificando si es CFA 2D o RGB 3D."""
    if not path or not os.path.exists(path):
        return None
    try:
        file_bytes = os.path.getsize(path)
        total_floats = file_bytes // 4
        if raw_shape and total_floats == (raw_shape[0] * raw_shape[1]):
            return np.memmap(path, dtype=np.float32, mode='r', shape=raw_shape)
        elif total_floats == (h * w * 3):
            return np.memmap(path, dtype=np.float32, mode='r', shape=(h, w, 3))
        elif total_floats == (h * w):
            return np.memmap(path, dtype=np.float32, mode='r', shape=(h, w))
    except Exception:
        pass
    return None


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

    try:
        # Carga instantánea por mapeo de memoria sin ocupar memoria en heap
        raw_shape = get_raw_cfa_dimensions(path) if _is_raw_file(path) else None
        master_dark = _load_memmap_master(p_md, h, w, raw_shape)
        master_bias = _load_memmap_master(p_mb, h, w, raw_shape) if (p_mb and os.path.exists(p_mb) and master_dark is None) else None
        master_flat = _load_memmap_master(p_mf, h, w, raw_shape)
        sky_mask = np.memmap(p_mask, dtype=np.float32, mode='r', shape=(h, w)) if (p_mask and os.path.exists(p_mask)) else None
        ref_gray = np.asarray(np.memmap(p_ref_gray, dtype=np.uint8, mode='r', shape=(h, w))) if (p_ref_gray and os.path.exists(p_ref_gray)) else None

        calibrated_frame = load_image_as_float32(
            path,
            master_dark=master_dark,
            master_flat=master_flat,
            master_bias=master_bias
        )
        del master_dark, master_flat, master_bias

        if lens_config is not None:
            from core.lens_profiles import apply_lens_correction_to_frame
            calibrated_frame = apply_lens_correction_to_frame(calibrated_frame, lens_config)

        curr_kp, curr_desc, _ = detect_sky_stars(calibrated_frame, sky_mask=sky_mask)
        if curr_desc is None or len(curr_kp) < 15:
            raise RuntimeError(f"Solo se detectaron {len(curr_kp) if curr_kp else 0} estrellas.")

        bf = cv2.BFMatcher(norm_type, crossCheck=False)
        matches = bf.knnMatch(ref_desc, curr_desc, k=2)
        good = [m for m, n in matches if len((m, n)) == 2 and m.distance < 0.78 * n.distance]

        if len(good) < 10:
            raise RuntimeError(f"Correspondencias insuficientes con la referencia ({len(good)} pares).")

        # Conversión directa y ligera a escala de grises (24 MB en lugar de 300 MB)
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

        if H_matrix is None:
            H_aff, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
            if H_aff is None:
                raise RuntimeError("Fallo RANSAC en homografía.")
            H_matrix = np.vstack([H_aff, [0.0, 0.0, 1.0]])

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

        # 1. Preservar toma de suelo estática para trípode fijo 100% limpia de sustracciones
        if mode == "fixed_tripod":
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
            refl_mask_arr = (
                np.memmap(p_refl_mask, dtype=np.float32, mode='r', shape=(h, w))
                if (p_refl_mask and os.path.exists(p_refl_mask)) else None
            )
            safe_refl_arr = (
                np.fromfile(p_safe_refl, dtype=np.uint8).reshape((h, w))
                if (p_safe_refl and os.path.exists(p_safe_refl)) else None
            )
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
        if p_safe_sky and os.path.exists(p_safe_sky):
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

        # Warp optico exacto del frame de cielo procesado (TPS Lanczos4 o Homografia Cubica)
        if tps_maps is not None:
            warped = cv2.remap(
                calibrated_processed, tps_maps[0], tps_maps[1],
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=-1.0
            )
        else:
            warped = cv2.warpPerspective(
                calibrated_processed, H_matrix, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=-1.0
            )
        del calibrated_processed, calibrated_frame

        # 4. Excluir el suelo desplazado para que NUNCA contamine el cielo apilado
        if safe_sky is not None:
            if tps_maps is not None:
                warped_mask = cv2.remap(
                    safe_sky, tps_maps[0], tps_maps[1],
                    interpolation=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
            else:
                warped_mask = cv2.warpPerspective(
                    safe_sky, H_matrix, (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0
                )
            warped[warped_mask == 0] = -1.0
            del warped_mask, safe_sky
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

    return res


# =========================================================================
# MOTOR DE INTEGRACIÓN ROBUSTO (KAPPA-SIGMA ESTRICTO)
# =========================================================================

def _process_single_chunk_cpu(args):
    source_arrays, y_start, y_end, w, c, kappa, lp_method, lp_strength = args[:8]
    weights = args[8] if len(args) > 8 else None
    stack_method = args[9] if len(args) > 9 else "kappa_sigma"
    actual_rows = y_end - y_start
    n_frames = len(source_arrays)
    if weights is None:
        weights = np.ones(n_frames, dtype=np.float32)
    else:
        weights = np.asarray(weights, dtype=np.float32)

    # Slicing directo de memoria (idéntico para matrices en RAM o archivos np.memmap en disco)
    sub_stack = np.empty((n_frames, actual_rows, w, c), dtype=np.float32)
    for i, arr in enumerate(source_arrays):
        sub_stack[i] = arr[y_start:y_end]

    chunk_result = np.empty((actual_rows, w, c), dtype=np.float32)

    if lp_method == "min_rejection" and lp_strength > 1e-4:
        target_p = float(max(5.0, 50.0 - (lp_strength * 40.0)))
        flat_data = np.ascontiguousarray(sub_stack.reshape(n_frames, -1), dtype=np.float32)
        chunk_result = None
        if HAS_RUST:
            try:
                chunk_result = astroloom_rs.percentile_kernel(flat_data, target_p).reshape((actual_rows, w, c))
            except Exception:
                chunk_result = None

        if chunk_result is None:
            chunk_result = np.empty((actual_rows, w, c), dtype=np.float32)
            for ch in range(c):
                channel_data = sub_stack[:, :, :, ch].reshape((n_frames, -1))
                masked = np.where(channel_data > -0.5, channel_data, np.nan)
                res = np.nanpercentile(masked, target_p, axis=0)
                res = np.nan_to_num(res, nan=0.0)
                chunk_result[:, :, ch] = res.reshape((actual_rows, w))
        del sub_stack
        return y_start, y_end, chunk_result

    if stack_method == "median":
        flat_data = np.ascontiguousarray(sub_stack.reshape(n_frames, -1), dtype=np.float32)
        chunk_result = None
        if HAS_RUST:
            try:
                chunk_result = astroloom_rs.median_kernel(flat_data).reshape((actual_rows, w, c))
            except Exception:
                chunk_result = None

        if chunk_result is None:
            chunk_result = np.empty((actual_rows, w, c), dtype=np.float32)
            for ch in range(c):
                channel_data = sub_stack[:, :, :, ch].reshape((n_frames, -1))
                valid_mask = channel_data > -0.5
                ch_masked = np.where(valid_mask, channel_data, np.nan)
                chunk_result[:, :, ch] = np.nan_to_num(np.nanmedian(ch_masked, axis=0), nan=0.0).reshape((actual_rows, w))
        del sub_stack
        return y_start, y_end, chunk_result

    if stack_method in ["min", "min_stack", "anti_traffic"]:
        target_p = 10.0
        flat_data = np.ascontiguousarray(sub_stack.reshape(n_frames, -1), dtype=np.float32)
        chunk_result = None
        if HAS_RUST:
            try:
                chunk_result = astroloom_rs.percentile_kernel(flat_data, target_p).reshape((actual_rows, w, c))
            except Exception:
                chunk_result = None

        if chunk_result is None:
            chunk_result = np.empty((actual_rows, w, c), dtype=np.float32)
            for ch in range(c):
                channel_data = sub_stack[:, :, :, ch].reshape((n_frames, -1))
                valid_mask = channel_data > -0.5
                ch_masked = np.where(valid_mask, channel_data, np.nan)
                chunk_result[:, :, ch] = np.nan_to_num(np.nanpercentile(ch_masked, target_p, axis=0), nan=0.0).reshape((actual_rows, w))
        del sub_stack
        return y_start, y_end, chunk_result

    # Rechazo estricto en CPU (Kappa-Sigma Ponderado)
    flat_data = np.ascontiguousarray(sub_stack.reshape(n_frames, -1), dtype=np.float32)
    weights_arr = np.ascontiguousarray(weights, dtype=np.float32)
    chunk_result = None
    if HAS_RUST:
        try:
            chunk_result = astroloom_rs.kappa_sigma_kernel(flat_data, float(kappa), weights_arr).reshape((actual_rows, w, c))
        except Exception:
            chunk_result = None

    if chunk_result is None:
        chunk_result = np.empty((actual_rows, w, c), dtype=np.float32)
        for ch in range(c):
            channel_data = sub_stack[:, :, :, ch].reshape((n_frames, -1))
            valid_mask = channel_data > -0.5
            cur_mask = valid_mask.copy()

            for _it in range(3):
                ch_masked = np.where(cur_mask, channel_data, np.nan)
                med = np.nanmedian(ch_masked, axis=0)
                abs_diff = np.abs(ch_masked - med)
                mad = np.nanmedian(abs_diff, axis=0)
                sigma = 1.4826 * mad + 1e-6

                low = med - kappa * sigma
                high = med + kappa * sigma

                in_range = valid_mask & (channel_data >= low) & (channel_data <= high)
                if _it < 2 and n_frames >= 5:
                    cnt_cur = np.sum(cur_mask, axis=0)
                    cnt_next = np.sum(in_range, axis=0)
                    can_refine = (cnt_cur >= 5) & (cnt_next >= 3) & (cnt_next < cnt_cur)
                    if not np.any(can_refine):
                        break
                    cur_mask = np.where(can_refine[np.newaxis, :], in_range, cur_mask)
                else:
                    break

            w_mat = weights.reshape((n_frames, 1))
            weighted_vals = np.where(in_range, channel_data * w_mat, 0.0)
            sums = np.sum(weighted_vals, axis=0)
            w_sums = np.sum(np.where(in_range, w_mat, 0.0), axis=0)

            fallback = w_sums == 0
            w_sums[fallback] = 1.0
            res = sums / w_sums

            med_fallback = np.nan_to_num(med, nan=0.0)
            res[fallback] = med_fallback[fallback]

            chunk_result[:, :, ch] = res.reshape((actual_rows, w))

    del sub_stack
    return y_start, y_end, chunk_result


def stream_stack_auto(
    frames_source: list, 
    shape: tuple, 
    chunk_rows: int = 200, 
    kappa: float = 2.2, 
    max_workers: int = None,
    lp_method: str = "standard",
    lp_strength: float = 0.5,
    weights: np.ndarray = None,
    stack_method: str = "kappa_sigma",
    clip_output: bool = True,
) -> np.ndarray:
    """
    Motor canónico de integración matemática mediante franjas (chunks) 
    y paralelización multi-hilo en CPU con acceso unificado a memoria.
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

        weights_arr = np.ascontiguousarray(weights, dtype=np.float32) if weights is not None else np.ones(len(source_arrays), dtype=np.float32)
        tasks = []
        for y in range(0, h, chunk_rows):
            y_end = min(y + chunk_rows, h)
            tasks.append((source_arrays, y, y_end, w, c, kappa, lp_method, lp_strength, weights_arr, stack_method))

        if max_workers is None:
            max_workers = max(1, min(4, (os.cpu_count() or 4) - 1))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for y_start, y_end, chunk_data in executor.map(_process_single_chunk_cpu, tasks):
                stacked_out[y_start:y_end, :, :] = chunk_data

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


def compose_sky_ground_with_anti_ghosting(
    sky_stacked: np.ndarray,
    ground_layer: np.ndarray,
    sky_mask: np.ndarray,
    enable_anti_ghosting: bool = True,
    boundary_radius: int = 25,
    tree_sensitivity: float = 0.5,
    in_place: bool = False,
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
    """
    h, w = sky_stacked.shape[:2]
    if sky_mask.dtype == np.float32:
        raw_mask = sky_mask if in_place else np.clip(sky_mask, 0.0, 1.0)
        if in_place:
            np.clip(raw_mask, 0.0, 1.0, out=raw_mask)
    else:
        raw_mask = np.clip(sky_mask.astype(np.float32), 0.0, 1.0)
    if raw_mask.shape[:2] != (h, w):
        raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    if not enable_anti_ghosting:
        smooth_mask = cv2.GaussianBlur(raw_mask, (5, 5), sigmaX=0.8)
        mask_3d = smooth_mask[..., np.newaxis]
        return (sky_stacked * mask_3d) + (ground_layer * (1.0 - mask_3d))

    bin_mask = (raw_mask > 0.5).astype(np.uint8)
    dist_to_gnd = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    bin_mask ^= 1
    dist_to_sky = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    del bin_mask
    dist_to_gnd -= dist_to_sky  # >0 en cielo, <0 en suelo
    del dist_to_sky
    sdf = dist_to_gnd

    if HAS_RUST:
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

    # 1. Transición óptica guiada por luminancia (sin halos claros en hojas ni ramas lavadas)
    optical_feather = 2.5
    w_linear = np.clip((sdf / (2.0 * optical_feather)) + 0.5, 0.0, 1.0)
    w_smooth = 0.5 - 0.5 * np.cos(np.pi * w_linear)

    lum_gnd = cv2.cvtColor(ground_layer, cv2.COLOR_RGB2GRAY) if ground_layer.ndim == 3 else ground_layer
    gnd_sky_global = float(np.median(lum_gnd[raw_mask > 0.6])) if np.any(raw_mask > 0.6) else 0.15
    gnd_ref_val = float(np.median(lum_gnd[raw_mask < 0.4])) if np.any(raw_mask < 0.4) else 0.02

    n_bins = 16
    bin_w = max(1, (w + n_bins - 1) // n_bins)
    gnd_sky_map = np.empty(w, dtype=np.float32)
    for b in range(n_bins):
        x0, x1 = b * bin_w, min(w, (b + 1) * bin_w)
        if x0 >= x1:
            continue
        col_gnd_sky = lum_gnd[:, x0:x1][raw_mask[:, x0:x1] > 0.6]
        gnd_sky_map[x0:x1] = float(np.median(col_gnd_sky)) if len(col_gnd_sky) > 0 else gnd_sky_global

    contrast_map = gnd_sky_map[np.newaxis, :] - gnd_ref_val
    edge_band = (sdf > -2.5) & (sdf < 2.5) & (contrast_map > 0.015)
    if np.any(edge_band):
        alpha_phys = np.clip((lum_gnd - gnd_ref_val) / np.maximum(contrast_map, 0.015), 0.0, 1.0)
        w_smooth = np.where(
            edge_band,
            np.where(sdf < 0.0, np.minimum(w_smooth, alpha_phys), np.maximum(w_smooth, alpha_phys)),
            w_smooth,
        )

    # 2. Protección de follaje fino en la franja de seguridad del cielo
    rad = max(4, int(boundary_radius))
    in_safety_band = (sdf > 0) & (sdf <= rad)

    if np.any(in_safety_band) and tree_sensitivity > 0.05:
        lum_sky = cv2.cvtColor(sky_stacked, cv2.COLOR_RGB2GRAY) if sky_stacked.ndim == 3 else sky_stacked

        # Una rama fina en ground_layer es fotométricamente similar al suelo y mucho más oscura que el cielo local
        sens = float(np.clip(tree_sensitivity, 0.1, 1.0))
        thresh = gnd_ref_val + np.maximum(contrast_map, 0.0) * (0.20 + 0.30 * sens)
        dark_branch_mask = in_safety_band & (lum_gnd < thresh) & (lum_gnd < (lum_sky - 0.005))

        if np.any(dark_branch_mask):
            # Suprimir píxeles de ruido aislados de 1 px que no tocan el horizonte ni otro píxel de rama
            db_u8 = dark_branch_mask.astype(np.uint8)
            nbr_sum = cv2.boxFilter(db_u8, ddepth=cv2.CV_16U, ksize=(3, 3), normalize=False)
            dark_branch_clean = dark_branch_mask & ((nbr_sum >= 2) | (sdf <= 1.5))
            if np.any(dark_branch_clean):
                branch_f32 = dark_branch_clean.astype(np.float32)
                branch_smooth = cv2.GaussianBlur(branch_f32, (3, 3), sigmaX=0.8)
                branch_cover = np.maximum(branch_f32, branch_smooth)
                w_smooth = np.minimum(w_smooth, 1.0 - branch_cover)

    mask_3d = np.clip(w_smooth, 0.0, 1.0)[..., np.newaxis]
    composite = (sky_stacked * mask_3d) + (ground_layer * (1.0 - mask_3d))
    return composite


def compose_three_region_with_anti_ghosting(
    sky_stacked: np.ndarray,
    ground_layer: np.ndarray,
    sky_mask: Optional[np.ndarray],
    refl_stacked: Optional[np.ndarray] = None,
    refl_mask: Optional[np.ndarray] = None,
    enable_anti_ghosting: bool = True,
    boundary_radius: int = 25,
    tree_sensitivity: float = 0.5,
) -> np.ndarray:
    """
    Composición de hasta 3 regiones (cielo, suelo estático y reflejo en agua) reutilizando
    `compose_sky_ground_with_anti_ghosting` para proteger siluetas y rocas emergentes.
    """
    if sky_mask is not None:
        base_comp = compose_sky_ground_with_anti_ghosting(
            sky_stacked=sky_stacked,
            ground_layer=ground_layer,
            sky_mask=sky_mask,
            enable_anti_ghosting=enable_anti_ghosting,
            boundary_radius=boundary_radius,
            tree_sensitivity=tree_sensitivity,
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

    if temp_dir and isinstance(frames[0], str):
        p0 = os.path.join(temp_dir, "fstack_0000.bin")
        save_frame_float32(p0, ref_img)
        cached_bins[0] = p0

    if progress_callback:
        progress_callback(1, n_frames * 2, "Analizando foco (1)")

    del ref_img

    for i in range(1, n_frames):
        if cancel_check and cancel_check():
            raise InterruptedError("Focus Stack cancelado.")

        img_i = _load_one(frames[i])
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

    # Pass 2: Fusión en Pirámide Laplaciana (Burt-Adelson) acelerada en Rust si está disponible
    max_levels = max(1, int(np.floor(np.log2(max(4, min(h, w))))) - 2)
    levels = max(1, min(int(pyramid_levels), max_levels))
    use_rust_pyr = HAS_RUST and hasattr(astroloom_rs, "MultiBandBlenderRs")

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

    if use_rust_pyr:
        blender = astroloom_rs.MultiBandBlenderRs(max(1, levels - 1))
        blender.prepare(w, h)
        fed_any = False
        for i in range(n_frames):
            if cancel_check and cancel_check():
                raise InterruptedError("Focus Stack cancelado.")

            mask_u8 = (winner_idx == i).astype(np.uint8)
            if not np.any(mask_u8):
                if progress_callback:
                    progress_callback(n_frames + i + 1, n_frames * 2, f"Fusionando ({i + 1})")
                continue

            img_i = _load_aligned_for_blend(i)
            blender.feed(np.ascontiguousarray(img_i, dtype=np.float32), mask_u8, 0, 0)
            fed_any = True
            del mask_u8, img_i
            if progress_callback:
                progress_callback(n_frames + i + 1, n_frames * 2, f"Fusionando ({i + 1})")

        out = blender.blend() if fed_any else _load_one(frames[0])
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

    def _build_gaussian_pyr(arr: np.ndarray) -> list[np.ndarray]:
        gp = [arr]
        cur = arr
        for _ in range(levels - 1):
            cur = cv2.pyrDown(cur)
            gp.append(cur)
        return gp

    def _build_laplacian_pyr(arr: np.ndarray) -> list[np.ndarray]:
        gp = _build_gaussian_pyr(arr)
        lp = []
        for lv in range(levels - 1):
            hl, wl = gp[lv].shape[:2]
            up = cv2.pyrUp(gp[lv + 1], dstsize=(wl, hl))
            lp.append(gp[lv] - up)
        lp.append(gp[-1])
        return lp

    acc_lap: Optional[list[np.ndarray]] = None
    acc_weight: Optional[list[np.ndarray]] = None

    for i in range(n_frames):
        if cancel_check and cancel_check():
            raise InterruptedError("Focus Stack cancelado.")

        mask_i = (winner_idx == i).astype(np.float32)
        if not np.any(mask_i):
            if progress_callback:
                progress_callback(n_frames + i + 1, n_frames * 2, f"Fusionando ({i + 1})")
            continue

        img_i = _load_aligned_for_blend(i)
        gp_m = _build_gaussian_pyr(mask_i)
        lp_img = _build_laplacian_pyr(img_i)
        del mask_i, img_i

        if acc_lap is None:
            acc_lap = [lp_img[lv] * gp_m[lv][..., np.newaxis] for lv in range(levels)]
            acc_weight = [gp_m[lv].copy() for lv in range(levels)]
        else:
            for lv in range(levels):
                acc_lap[lv] += lp_img[lv] * gp_m[lv][..., np.newaxis]
                acc_weight[lv] += gp_m[lv]

        del gp_m, lp_img
        if progress_callback:
            progress_callback(n_frames + i + 1, n_frames * 2, f"Fusionando ({i + 1})")

    if acc_lap is None or acc_weight is None:
        return _load_one(frames[0])

    for lv in range(levels):
        w_lv = np.maximum(acc_weight[lv], 1e-6)[..., np.newaxis]
        acc_lap[lv] /= w_lv

    out = acc_lap[-1]
    for lv in range(levels - 2, -1, -1):
        hl, wl = acc_lap[lv].shape[:2]
        out = cv2.pyrUp(out, dstsize=(wl, hl)) + acc_lap[lv]

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
