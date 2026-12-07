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



@dataclass
class PanoramaPanelMetadata:
    """Metadatos de cada tesela o panel que compone la panorámica."""
    filepath: str
    filename: str
    index: int = 0
    row: int = 0
    col: int = 0
    width: int = 0
    height: int = 0
    focal_length_mm: Optional[float] = None
    iso: Optional[int] = None
    exposure_s: Optional[float] = None
    time_str: str = "--:--:--"
    timestamp: float = 0.0
    is_included: bool = True


@dataclass
class PanoramaSettings:
    """Configuración del proceso de cosido panorámico."""
    projection: str = "spherical"          # "spherical", "cylindrical", "plane"
    astro_mode: bool = True                # Pre-realce CLAHE para cielo oscuro y suelo
    confidence_thresh: float = 0.45        # Umbral de confianza / Lowe ratio (0.3 a 0.8)
    min_inliers: int = 6                   # Mínimo número de puntos coincidentes (6 para noche)
    blend_mode: str = "multiband"          # "multiband" (pirámide laplaciana), "feather" (degradado suave)
    blend_bands: int = 5                   # Niveles de la pirámide laplaciana (5 para transición imperceptible)
    exposure_comp: bool = True             # Compensación de ganancia / viñeteo
    wave_correction: bool = True           # Nivelación horizontal de horizonte
    auto_crop: bool = True                 # Recorte automático del rectángulo máximo inscrito
    layout_mode: str = "auto"              # "auto" (grafo 2D) o "grid" (asistente matriz MxN)
    grid_rows: int = 1
    grid_cols: int = 1
    focal_length_override: Optional[float] = None  # Focal en mm si no está en EXIF
    burst_stacking: bool = False           # Activar apilado previo por panel
    shots_per_panel: int = 0               # 0 = auto por tiempo, >0 = tomas fijas por panel
    mount_mode: str = "tripod"             # "tripod" (trípode fijo) o "tracker" (star tracker)
    use_auto_mask: bool = True             # Desacoplamiento cielo/suelo con auto-máscara IA y anti-ghosting
    burst_use_mask: Optional[bool] = None  # Separar cielo/suelo en apilado ráfaga (None = hereda use_auto_mask)
    vignette_amount: float = 0.5           # Fuerza de compensación de viñeteo (0.0 a 1.0)
    star_matching: bool = True             # Alineación guiada por identificación de estrellas (asterismos)
    use_plate_solving: bool = True         # Plate solving local offline (catálogo ALCAT001)
    plate_catalog_profile: str = "lite"    # Perfil de catálogo: "lite", "standard", "deep"
    view_pitch_deg: float = 0.0            # Inclinación 3D de la esfera de proyección (-45° a +45°)
    lens_config: Optional[Dict[str, Any]] = None  # Perfil óptico (.lcp) para rectificado previo
    view_roll_deg: float = 0.0             # Rotación / nivelación 3D del horizonte (-20° a +20°)
    view_yaw_deg: float = 0.0              # Centrado horizontal 3D de la panorámica (-60° a +60°)
    arch_curvature: float = 0.0            # Deformación de arco / curvatura de horizonte (-0.25 a +0.25)
    preview_scale: float = 1.0             # 1.0 = alta resolución completa, <1.0 (ej. 0.25) = borrador rápido
    max_canvas_mp: int = 0                 # 0 = Auto según RAM, >0 = límite en MP, <0 = sin límite
    annotate_constellations: bool = False  # Generar capa RGBA de constelaciones y estrellas nombradas


@dataclass
class PanoramaResult:
    """Resultado del cosido panorámico."""
    image: np.ndarray                      # Imagen cosida completa float32 RGB [0.0, 1.0]
    cropped_image: Optional[np.ndarray]    # Imagen tras auto-recorte (o None si no aplica)
    crop_rect: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    mask: np.ndarray                       # Máscara binaria del área cosida (uint8 0/255)
    panels_stitched: int
    total_panels: int
    resolution: Tuple[int, int]            # (ancho, alto)
    projection: str
    processing_time_s: float
    message: str = "Éxito"
    annotation_rgba: Optional[np.ndarray] = None  # Capa RGBA uint8 de constelaciones y estrellas


def _get_system_ram_gb() -> Tuple[Optional[float], Optional[float]]:
    """Devuelve (ram_total_gb, ram_disponible_gb) usando API nativa sin dependencias externas."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024 ** 3), stat.ullAvailPhys / (1024 ** 3)
        elif os.path.exists("/proc/meminfo"):
            total_kb, avail_kb = None, None
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
            if total_kb is not None:
                avail = avail_kb if avail_kb is not None else int(total_kb * 0.5)
                return total_kb / (1024 ** 2), avail / (1024 ** 2)
    except Exception:
        pass
    return None, None


def resolve_max_canvas_limits(max_canvas_mp: int = 0) -> Tuple[int, int]:
    """Calcula (max_pixels, max_dim) seguro según configuración y RAM del equipo (~75 MB/MP pico tras optimización)."""
    if max_canvas_mp < 0:
        return 10_000_000_000, 65_000
    if max_canvas_mp > 0:
        max_pixels = int(max_canvas_mp) * 1_000_000
        max_dim = max(24_000, min(65_000, int(np.sqrt(max_pixels) * 3)))
        return max_pixels, max_dim

    import sys
    _pkg = sys.modules.get("core.panorama")
    _ram_fn = getattr(_pkg, "_get_system_ram_gb", _get_system_ram_gb) if _pkg is not None else _get_system_ram_gb
    total_gb, avail_gb = _ram_fn()
    if total_gb is None or avail_gb is None:
        return 65_000_000, 24_000

    effective_gb = min(total_gb * 0.60, max(avail_gb * 0.75, total_gb * 0.35))
    auto_mp = max(65, min(320, int(effective_gb * 1024.0 / 75.0)))
    max_pixels = auto_mp * 1_000_000
    max_dim = max(24_000, min(65_000, int(np.sqrt(max_pixels) * 3)))
    return max_pixels, max_dim


def extract_panel_metadata(filepath: str, index: int = 0) -> PanoramaPanelMetadata:
    """
    Extrae la información esencial de cada panel (focal, tiempo de captura, dimensiones, etc.).
    Soporta archivos RAW (NEF, CR2, CR3, ARW, DNG), TIFF y JPG.
    """
    filename = os.path.basename(filepath)
    meta = PanoramaPanelMetadata(
        filepath=filepath,
        filename=filename,
        index=index
    )

    # 1. Dimensiones rápidas
    try:
        h, w = get_image_dimensions(filepath)
        meta.width = w
        meta.height = h
    except Exception:
        meta.width = 1920
        meta.height = 1080

    ext = os.path.splitext(filepath)[1].lower()

    # 2. RAW / TIFF mediante tifffile (acceso rápido a etiquetas EXIF sub-IFD)
    if ext in ['.nef', '.cr2', '.dng', '.tif', '.tiff', '.raw', '.arw']:
        try:
            with tifffile.TiffFile(filepath) as tif:
                if tif.pages:
                    p = tif.pages[0]
                    # Fecha tag 306 (DateTime) o tag 36867 (DateTimeOriginal)
                    dt_val = None
                    if 306 in p.tags:
                        dt_val = str(p.tags[306].value)
                    elif 36867 in p.tags:
                        dt_val = str(p.tags[36867].value)
                    if dt_val:
                        parts = dt_val.split()
                        if len(parts) >= 2:
                            meta.time_str = parts[1]

                    # EXIF sub-IFD (tag 34665)
                    if 34665 in p.tags:
                        exif = p.tags[34665].value
                        if isinstance(exif, dict):
                            focal = exif.get("FocalLengthIn35mmFilm") or exif.get("FocalLength")
                            if focal:
                                if isinstance(focal, (tuple, list)) and len(focal) == 2:
                                    meta.focal_length_mm = float(focal[0]) / max(1.0, float(focal[1]))
                                else:
                                    meta.focal_length_mm = float(focal)

                            iso = exif.get("ISOSpeedRatings") or exif.get("PhotographicSensitivity")
                            if iso:
                                if isinstance(iso, (tuple, list)):
                                    meta.iso = int(iso[0])
                                else:
                                    meta.iso = int(iso)

                            exp = exif.get("ExposureTime")
                            if exp:
                                if isinstance(exp, (tuple, list)) and len(exp) == 2:
                                    meta.exposure_s = float(exp[0]) / max(0.0001, float(exp[1]))
                                else:
                                    meta.exposure_s = float(exp)
        except Exception:
            pass

    # 3. Fallback con PIL para JPG o archivos estándar
    if meta.focal_length_mm is None or meta.time_str == "--:--:--":
        try:
            with Image.open(filepath) as img:
                exif_data = img._getexif()
                if exif_data:
                    exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_data.items()}
                    focal = exif.get("FocalLengthIn35mmFilm") or exif.get("FocalLength")
                    if focal and meta.focal_length_mm is None:
                        if isinstance(focal, (tuple, list)) and len(focal) == 2:
                            meta.focal_length_mm = float(focal[0]) / max(1.0, float(focal[1]))
                        else:
                            meta.focal_length_mm = float(focal)

                    dt = exif.get("DateTimeOriginal") or exif.get("DateTime")
                    if dt and meta.time_str == "--:--:--":
                        parts = str(dt).split()
                        if len(parts) >= 2:
                            meta.time_str = parts[1]

                    if meta.iso is None:
                        meta.iso = exif.get("ISOSpeedRatings")
        except Exception:
            pass

    # 4. Fallback de fecha por fecha de modificación
    if meta.time_str == "--:--:--":
        try:
            mtime = os.path.getmtime(filepath)
            meta.timestamp = float(mtime)
            meta.time_str = time.strftime("%H:%M:%S", time.localtime(mtime))
        except Exception:
            pass

    return meta


def find_maximum_inscribed_rectangle(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Calcula el rectángulo de área máxima completamente contenido dentro de la máscara binaria
    utilizando el algoritmo O(H x W) basado en histogramas acumulativos.
    Garantiza un auto-recorte perfecto eliminando al 100% los bordes negros irregulares.
    Retorna (x, y, ancho, alto).
    """
    mask_u8 = np.ascontiguousarray(mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8) * 255)
    return astroloom_rs.find_max_inscribed_rect_rs(mask_u8)


