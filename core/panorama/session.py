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

    if not use_mask:
        # Apilado directo ultrarrápido (Smart Mean) para ráfagas cortas
        accum = ref_img.astype(np.float32)
        for i in range(1, n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            nxt = load_image_as_float32(paths[i])
            accum += nxt
            del nxt
        res = accum / float(n)
        del accum
        return np.clip(res, 0.0, 1.0)

    # Con separación inteligente cielo / suelo
    from core.ai_horizon import auto_detect_sky_mask
    from core.stacking import compose_sky_ground_with_anti_ghosting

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
        res = compose_sky_ground_with_anti_ghosting(stacked_sky, ref_img, sky_mask)
        del stacked_sky, ref_img
        return np.clip(res, 0.0, 1.0)

    else:
        # En trípode fijo: el suelo está inmóvil y las estrellas se desplazan.
        ground_accum = ref_img.astype(np.float32)
        sky_accum = ref_img.astype(np.float32)

        sift_scale = min(1.0, 1600.0 / float(max(w, h)))
        sw_sift = max(64, int(round(w * sift_scale)))
        sh_sift = max(64, int(round(h * sift_scale)))
        inv_sift_scale = 1.0 / sift_scale

        sky_bin_full = (sky_mask > 0.5).astype(np.uint8) * 255
        sky_bin = (
            cv2.resize(sky_bin_full, (sw_sift, sh_sift), interpolation=cv2.INTER_NEAREST)
            if sift_scale < 1.0 else sky_bin_full
        )
        del sky_bin_full
        sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.01)
        ref_sm = cv2.resize(ref_img, (sw_sift, sh_sift), interpolation=cv2.INTER_AREA) if sift_scale < 1.0 else ref_img
        ref_gray = (cv2.cvtColor(ref_sm, cv2.COLOR_RGB2GRAY) * 255.0).astype(np.uint8)
        del ref_sm
        kps_ref, descs_ref = sift.detectAndCompute(ref_gray, mask=sky_bin)
        del ref_gray
        bf = cv2.BFMatcher(cv2.NORM_L2)

        for i in range(1, n):
            if abort_flag and abort_flag():
                raise InterruptedError("Operación cancelada por el usuario.")
            nxt = load_image_as_float32(paths[i])
            ground_accum += nxt

            warped_sky = None
            if descs_ref is not None and len(descs_ref) >= 8:
                nxt_sm = cv2.resize(nxt, (sw_sift, sh_sift), interpolation=cv2.INTER_AREA) if sift_scale < 1.0 else nxt
                nxt_gray = (cv2.cvtColor(nxt_sm, cv2.COLOR_RGB2GRAY) * 255.0).astype(np.uint8)
                del nxt_sm
                kps_nxt, descs_nxt = sift.detectAndCompute(nxt_gray, mask=sky_bin)
                del nxt_gray
                if descs_nxt is not None and len(descs_nxt) >= 8:
                    matches = bf.knnMatch(descs_ref, descs_nxt, k=2)
                    good = [m for m, nm in matches if m.distance < 0.75 * nm.distance]
                    if len(good) >= 6:
                        pts_ref = np.float32([kps_ref[m.queryIdx].pt for m in good])
                        pts_nxt = np.float32([kps_nxt[m.trainIdx].pt for m in good])
                        M, inliers = cv2.estimateAffinePartial2D(pts_nxt, pts_ref, method=cv2.RANSAC)
                        if M is not None:
                            M_full = M.copy()
                            M_full[0, 2] *= inv_sift_scale
                            M_full[1, 2] *= inv_sift_scale
                            warped_sky = cv2.warpAffine(nxt, M_full, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

            if warped_sky is not None:
                sky_accum += warped_sky
                del warped_sky
            else:
                sky_accum += nxt
            del nxt

        stacked_ground = np.clip(ground_accum / float(n), 0.0, 1.0)
        stacked_sky = np.clip(sky_accum / float(n), 0.0, 1.0)
        del ground_accum, sky_accum, ref_img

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
