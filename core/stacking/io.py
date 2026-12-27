"""Carga de imágenes RAW/TIFF/FITS/XISF en float32, dimensiones y gestión de almacenamiento."""
import os
from typing import Any, Optional

import astroloom_rs
import cv2
import numpy as np
import rawpy
import tifffile

from core.io_utils import RAW_EXTENSIONS, imread_unicode, is_raw_file as _is_raw_file

HAS_RUST = True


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
            if ext in RAW_EXTENSIONS:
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
    if ext in RAW_EXTENSIONS:
        with rawpy.imread(filepath) as raw:
            return raw.sizes.raw_height, raw.sizes.raw_width
    return get_image_dimensions(filepath)


def load_image_as_float32(
    filepath: str, 
    color_space: str = None,
    master_dark: np.ndarray = None,
    master_flat: np.ndarray = None,
    master_bias: np.ndarray = None,
    demosaic_algorithm: Any = None,
    dark_pedestal: Optional[float] = None,
    bias_pedestal: Optional[float] = None,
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

    if ext in RAW_EXTENSIONS:
        from core.icc_manager import get_rawpy_colorspace
        raw_cs = get_rawpy_colorspace(color_space)

        with rawpy.imread(filepath) as raw:
            # Calibración pre-debayer sobre el sensor (CFA) si hay tomas maestras
            if master_dark is not None or master_flat is not None or master_bias is not None:
                has_dark_2d = master_dark is not None and master_dark.ndim == 2
                has_bias_2d = master_bias is not None and master_bias.ndim == 2
                dark_ped = (
                    float(dark_pedestal)
                    if (has_dark_2d and dark_pedestal is not None)
                    else (float(np.median(master_dark)) if has_dark_2d else 0.0)
                )
                bias_ped = (
                    float(bias_pedestal)
                    if (has_bias_2d and bias_pedestal is not None)
                    else (float(np.median(master_bias)) if has_bias_2d else 0.0)
                )
                bl_arr = getattr(raw, 'black_level_per_channel', None)
                if bl_arr is not None and len(bl_arr) >= 4:
                    black_ped = float(np.mean(bl_arr[:4]))
                elif bl_arr is not None and len(bl_arr) > 0:
                    black_ped = float(bl_arr[0])
                else:
                    black_ped = float(np.median(raw.raw_image))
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
                        bl_arr = getattr(raw, 'black_level_per_channel', None)
                        raw_colors = getattr(raw, 'raw_colors', None)
                        if bl_arr is not None and len(bl_arr) >= 4 and raw_colors is not None:
                            signal = cfa.copy()
                            for r_idx in (0, 1):
                                for c_idx in (0, 1):
                                    ch_idx = int(raw_colors[r_idx, c_idx])
                                    signal[r_idx::2, c_idx::2] -= float(bl_arr[ch_idx if ch_idx < len(bl_arr) else 0])
                            safe_flat = np.where(master_flat > 1e-4, master_flat, 1.0)
                            signal /= safe_flat
                            for r_idx in (0, 1):
                                for c_idx in (0, 1):
                                    ch_idx = int(raw_colors[r_idx, c_idx])
                                    signal[r_idx::2, c_idx::2] += float(bl_arr[ch_idx if ch_idx < len(bl_arr) else 0])
                            cfa = signal
                            del signal, safe_flat
                        else:
                            black_pedestal = float(bl_arr[0]) if (bl_arr is not None and len(bl_arr) > 0) else float(np.median(cfa))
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
        from core.fits_io import read_fits_with_bitpix
        data, bitpix = read_fits_with_bitpix(filepath)
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3 and data.shape[0] in [3, 4]:
            data = np.transpose(data[:3], (1, 2, 0))
        if bitpix == 8:
            data = data / 255.0
        elif bitpix == 16:
            # FITS BITPIX=16 con signo sin BZERO=32768 trae valores en [-32768, 32767]
            if data.size and float(np.nanmin(data)) < 0.0:
                data = (data + 32768.0) / 65535.0
            else:
                data = data / 65535.0
        elif bitpix == 32:
            p_hi = float(np.nanpercentile(data, 99.5)) if data.size else 0.0
            if p_hi > 65535.0:
                data = data / 4294967295.0
            elif p_hi > 2.0:
                data = data / 65535.0
        else:
            # FITS float (-32/-64): escala fija determinista inmune a rayos cósmicos (sin min-max por toma)
            p_hi = float(np.nanpercentile(data, 99.5)) if data.size else 0.0
            if p_hi > 65535.0:
                data = data / 4294967295.0
            elif p_hi > 2.0:
                data = data / 65535.0
        res = np.clip(np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32, copy=False)

    elif ext == '.xisf':
        from xisf import XISF
        raw = XISF.read(filepath)
        if np.issubdtype(raw.dtype, np.integer):
            data = raw.astype(np.float32)
            data /= np.float32(np.iinfo(raw.dtype).max)
        else:
            data = np.array(raw, dtype=np.float32, copy=True)
            # Escala fija determinista para XISF float (preserva fotometría relativa entre tomas)
            p_hi = float(np.nanpercentile(data, 99.5)) if data.size else 0.0
            if p_hi > 65535.0:
                data /= np.float32(4294967295.0)
            elif p_hi > 2.0:
                data /= np.float32(65535.0)
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3 and data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.ndim == 3 and data.shape[2] > 3:
            data = data[..., :3]
        res = np.clip(np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    elif ext in ['.tif', '.tiff']:
        embedded_icc = None
        with tifffile.TiffFile(filepath) as tif:
            raw_tiff = tif.asarray()
            if color_space is not None and tif.pages:
                tag = tif.pages[0].tags.get(34675)  # Tag 34675: InterColorProfile
                if tag is not None and tag.value:
                    embedded_icc = bytes(tag.value)
        orig_dtype = raw_tiff.dtype
        data = raw_tiff.astype(np.float32)
        del raw_tiff
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        elif data.ndim == 3 and data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.ndim == 3 and data.shape[2] > 3:
            data = np.ascontiguousarray(data[..., :3])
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
        if color_space is not None and embedded_icc:
            from core.icc_manager import (
                identify_colorspace_from_icc,
                convert_colorspace,
                normalize_colorspace_name
            )
            src_cs = identify_colorspace_from_icc(embedded_icc)
            target_cs = normalize_colorspace_name(color_space)
            if src_cs != target_cs:
                res = convert_colorspace(res, src_space=src_cs, dst_space=target_cs)

    else:
        bgr = imread_unicode(filepath, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"No se pudo leer el archivo: {filepath}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        del bgr
        rgb *= np.float32(1.0 / 255.0)
        res = rgb

    # Calibración para imágenes no-RAW que ya vienen desmosaizadas
    if (master_dark is not None or master_flat is not None or master_bias is not None) and res.ndim == 3:
        from core.stacking.calibration import calibrate_light
        res = calibrate_light(
            res,
            master_dark=master_dark,
            master_flat=master_flat,
            master_bias=master_bias,
            dark_pedestal=dark_pedestal,
            bias_pedestal=bias_pedestal,
        )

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
    if ext in RAW_EXTENSIONS:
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
        info = imread_unicode(filepath, cv2.IMREAD_UNCHANGED)
        if info is not None:
            return info.shape[0], info.shape[1]
    
    img = load_image_as_float32(filepath)
    h, w = img.shape[:2]
    del img
    return h, w


def save_frame_float32(filepath: str, img_float32: np.ndarray):
    raw_data = np.ascontiguousarray(img_float32, dtype=np.float32)
    with open(filepath, "wb") as f:
        raw_data.tofile(f)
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
    collection_bytes = num_frames * bytes_per_frame * multiplier
    # Reservar arrays de salida (cielo/suelo/reflejo) y 2 franjas de prefetch en stream_stack_auto
    output_bytes = bytes_per_frame * multiplier
    chunk_bytes = min(h, 200) * w * c * 4 * max(1, num_frames)
    estimated_total_bytes = collection_bytes + output_bytes + (2 * chunk_bytes)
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
