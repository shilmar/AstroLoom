# core/meteors.py
"""
core/meteors.py - Motor de Procesado y Composición de Lluvias de Meteoros para AstroLoom.

Proporciona algoritmos científicos para:
1. Detección automática de trazas transitorias y bólidos mediante substracción temporal diferencial.
2. Discriminación de falsos positivos (aviones por balizas estroboscópicas y satélites).
3. Registro y reproyección astronómica homográfica de cada meteoro hacia el sistema de
   coordenadas de la toma de referencia (compensando la rotación diurna terrestre).
4. Estimación del punto radiante celeste y clasificación de bólidos pertenecientes a la lluvia vs. esporádicos.
5. Fusión fotométrica de flujo neto sin acumulación de ruido de fondo sobre el cielo apilado.
6. Guardado y restauración de sesiones completas de lluvia de meteoros (.astrometeor).
"""

import os
import gc
import json
import logging
import time
import zipfile
import tempfile
import threading
from typing import Optional, List, Tuple, Dict, Any, Callable
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
import tifffile

import astroloom_rs

HAS_RUST = True
HAS_PYTOSHOP = True

from core.stacking import load_image_as_float32, get_image_dimensions
from core.panorama import extract_bright_stars, build_star_asterisms, match_star_asterisms

logger = logging.getLogger("AstroLoom.Meteors")


# =============================================================================
# 1. MODELOS DE DATOS Y CONFIGURACIÓN
# =============================================================================


@dataclass
class MeteorCandidate:
    id: int
    frame_index: int
    filepath: str
    filename: str
    timestamp: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)          # (x1, y1, x2, y2)
    start_pt: Tuple[float, float] = (0.0, 0.0)             # (x, y) en fotograma original
    end_pt: Tuple[float, float] = (0.0, 0.0)               # (x, y) en fotograma original
    length_px: float = 0.0
    thickness_px: float = 0.0
    angle_deg: float = 0.0                                 # Orientación en grados (0 a 180)
    peak_flux: float = 0.0                                 # Brillo máximo alcanzado
    mean_flux: float = 0.0
    is_meteor: bool = True                                 # Incluido por defecto si parece meteoro
    is_sporadic: bool = False                              # Si no converge al radiante
    is_airplane: bool = False                              # Balizas estroboscópicas detectadas
    is_satellite: bool = False                             # Traza recta sin perfil meteórico
    confidence_score: float = 0.85
    reprojected_start: Optional[Tuple[float, float]] = None # En coordenadas de la toma de referencia
    reprojected_end: Optional[Tuple[float, float]] = None
    dist_to_radiant_px: Optional[float] = None
    divergence_angle_deg: Optional[float] = None
    line_continuity: float = 1.0                           # Fracción [0.0, 1.0] de iluminación continua a lo largo del haz
    flux_boost: float = 1.0                                # Multiplicador individual de brillo (preserva el gradiente)


@dataclass
class MeteorSessionConfig:
    shower_name: str = "Perseidas"
    ref_frame_idx: int = 0
    sensitivity_sigma: float = 4.2        # Sensibilidad de detección (3.0 a 6.0)
    min_length_px: float = 24.0           # Longitud mínima de la traza para ser candidata
    max_length_px: float = 2500.0         # Longitud máxima
    filter_airplanes: bool = True         # Descarte automático de balizas rojas/verdes
    filter_satellites: bool = True        # Descarte de trazas uniformes ultra-largas
    radiant_tolerance_deg: float = 7.0    # Tolerancia de divergencia hacia el radiante
    include_sporadics: bool = False       # Si se incluyen o excluyen meteoros esporádicos en el compuesto
    boost_flux: float = 1.0               # Multiplicador de realce de brillo de meteoros
    feather_px: int = 12                  # Radio de desvanecimiento suave de bordes del parche


# =============================================================================
# 2. EXTRACCIÓN DE METADATOS Y TIMESTAMP EXIF
# =============================================================================

def extract_frame_timestamp(filepath: str) -> float:
    """Extrae la fecha y hora de captura desde EXIF/FITS/RAW (incluyendo NEF/CR3/ARW) o mtime."""
    from core.exif_utils import read_fast_exif

    exif = read_fast_exif(
        filepath,
        require=("timestamp",),
        allow_fits=True,
        allow_raw_other=True,
    )
    ts_val = exif.get("timestamp")
    if ts_val is not None and float(ts_val) > 0.0:
        return float(ts_val)
    try:
        return os.path.getmtime(filepath)
    except Exception as exc:
        logger.debug(f"No se pudo leer mtime de '{filepath}': {exc}")
        return 0.0


# =============================================================================
# 3. CARGA ULTRA-RÁPIDA DE TOMAS DE METEOROS
# =============================================================================

def load_fast_meteor_frame(filepath: str, max_dim: int = 2400) -> Tuple[np.ndarray, float]:
    """
    Carga ultra-rápida de una toma para detección y cribado de trazas.
    En archivos RAW usa decodificación directa en binning (half_size=True, 8-bit),
    proporcionando una aceleración de 5x a 10x respecto a la interpolación AHD completa.
    Devuelve la imagen RGB float32 [0.0, 1.0] y el factor de escala respecto a resolución nativa.
    """
    from core.io_utils import RAW_EXTENSIONS, load_raw_half_size
    ext = os.path.splitext(filepath)[1].lower()

    if ext in RAW_EXTENSIONS:
        try:
            # Con half_size=True, rawpy decodifica en un factor 2:1 exacto en ambos ejes
            # tras aplicar la orientación EXIF (flip), garantizando consistencia absoluta de escala.
            rgb = load_raw_half_size(filepath, output_bps=8)
            scale_factor = 2.0
            img_f32 = rgb.astype(np.float32) / 255.0
            return img_f32, scale_factor
        except Exception as exc:
            logger.debug(f"Fallback desde half_size RAW para '{filepath}': {exc}")

    # Formatos estándar (TIFF, FITS, JPEG, PNG)
    img = load_image_as_float32(filepath)
    h, w = img.shape[:2]
    scale_factor = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        w_new = max(1, int(round(w * scale)))
        h_new = max(1, int(round(h * scale)))
        img = cv2.resize(img, (w_new, h_new), interpolation=cv2.INTER_AREA)
        scale_factor = float(w) / float(w_new)
    return img, scale_factor


class ThreadSafeFrameCache:
    """Caché LRU concurrente con hilo seguro para tomas de previsualización/escaneo."""
    def __init__(self, max_items: int = 12, lens_config: Optional[Dict[str, Any]] = None):
        self.lock = threading.Lock()
        self.max_items = max_items
        self.lens_config = dict(lens_config) if lens_config else None
        self.cache: Dict[str, Tuple[np.ndarray, float]] = {}
        self.order: List[str] = []

    def get_or_load(self, path: str) -> Tuple[np.ndarray, float]:
        with self.lock:
            if path in self.cache:
                return self.cache[path]

        # Decodificación fuera del lock para liberar concurrencia de otros hilos
        img, scale = load_fast_meteor_frame(path)
        if self.lens_config is not None:
            from core.lens_profiles import apply_lens_correction_to_frame
            img = apply_lens_correction_to_frame(img, self.lens_config)

        with self.lock:
            if path not in self.cache:
                self.cache[path] = (img, scale)
                self.order.append(path)
                while len(self.order) > self.max_items:
                    old = self.order.pop(0)
                    self.cache.pop(old, None)
            return self.cache[path]


# =============================================================================
# 4. DETECCIÓN AUTOMÁTICA DE TRAZAS EN FOTOGRAMAS
# =============================================================================

def merge_collinear_segments(
    segments: List[Tuple[Tuple[float, float], Tuple[float, float], float, float]],
    max_gap: float = 24.0,
    angle_tol: float = 10.0,
    min_seed_len: float = 12.0
) -> List[Tuple[Tuple[float, float], Tuple[float, float], float, float, List[Tuple[float, float]]]]:
    """
    Fusiona segmentos colineales fragmentados por ruido térmico o balizas estroboscópicas
    que pertenezcan a la misma trayectoria cinemática recta.
    """
    if not segments:
        return []
    if HAS_RUST and hasattr(astroloom_rs, "merge_collinear_segments_rs"):
        segs_norm = [
            ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), float(l), float(w))
            for p1, p2, l, w in segments
        ]
        return astroloom_rs.merge_collinear_segments_rs(
            segs_norm,
            float(max_gap),
            float(angle_tol),
            float(min_seed_len),
        )

    items = []
    for p1, p2, l, w in segments:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = float(np.hypot(dx, dy))
        ang = float(np.degrees(np.arctan2(dy, dx))) % 180.0
        items.append({
            'p1': p1, 'p2': p2, 'ang': ang, 'len': length, 'w': w,
            'pts': [p1, p2]
        })

    merged = []
    used = set()
    for i in range(len(items)):
        if i in used:
            continue
        cur = items[i]
        used.add(i)
        track_pts = list(cur['pts'])
        ang_base = cur['ang']
        max_w = cur['w']

        changed = True
        while changed:
            changed = False
            p_arr = np.array(track_pts, dtype=np.float32)
            dists = np.linalg.norm(p_arr[:, None, :] - p_arr[None, :, :], axis=-1)
            im, jm = np.unravel_index(np.argmax(dists), dists.shape)
            p_start = p_arr[im]
            p_end = p_arr[jm]
            curr_len = float(np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]))

            for j in range(len(items)):
                if j in used:
                    continue
                cand = items[j]
                ang_diff = abs(cand['ang'] - ang_base)
                if ang_diff > 90:
                    ang_diff = 180 - ang_diff
                if ang_diff > angle_tol:
                    continue

                d_end1 = float(np.hypot(cand['p1'][0] - p_end[0], cand['p1'][1] - p_end[1]))
                d_end2 = float(np.hypot(cand['p2'][0] - p_end[0], cand['p2'][1] - p_end[1]))
                d_start1 = float(np.hypot(cand['p1'][0] - p_start[0], cand['p1'][1] - p_start[1]))
                d_start2 = float(np.hypot(cand['p2'][0] - p_start[0], cand['p2'][1] - p_start[1]))
                min_d = min(d_end1, d_end2, d_start1, d_start2)

                # Evitar unir dos pequeñas estrellas/ruidos dispersos a través de cielo oscuro
                if min_d > 4.0 and curr_len < min_seed_len and cand['len'] < min_seed_len:
                    continue

                if min_d <= max_gap:
                    track_pts.extend(cand['pts'])
                    used.add(j)
                    max_w = max(max_w, cand['w'])
                    changed = True
                    break

        p_arr = np.array(track_pts, dtype=np.float32)
        dists = np.linalg.norm(p_arr[:, None, :] - p_arr[None, :, :], axis=-1)
        im, jm = np.unravel_index(np.argmax(dists), dists.shape)
        pt_start = (float(p_arr[im][0]), float(p_arr[im][1]))
        pt_end = (float(p_arr[jm][0]), float(p_arr[jm][1]))
        tot_len = float(np.hypot(pt_end[0] - pt_start[0], pt_end[1] - pt_start[1]))
        merged.append((pt_start, pt_end, tot_len, max_w, track_pts))

    return merged


def extract_sky_mask(
    ground_mask: Optional[np.ndarray],
    target_hw: Tuple[int, int],
    erode_px: int = 15,
) -> Optional[np.ndarray]:
    """Convierte una máscara de horizonte/suelo en máscara binaria de cielo (1=cielo, 0=suelo) al tamaño dado."""
    if ground_mask is None or ground_mask.size == 0:
        return None
    h, w = target_hw
    g_raw = ground_mask.astype(np.float32)
    if g_raw.ndim == 3:
        g_raw = cv2.cvtColor(g_raw, cv2.COLOR_RGB2GRAY)
    if np.max(g_raw) > 1.05:
        max_val = 65535.0 if np.max(g_raw) > 255.0 else 255.0
        g_raw /= max_val
    h_m = g_raw.shape[0]
    top_mean = float(np.mean(g_raw[:max(1, int(h_m * 0.15)), :]))
    bot_mean = float(np.mean(g_raw[-max(1, int(h_m * 0.15)):, :]))
    sky_f = (g_raw > 0.5) if (top_mean >= bot_mean) else (g_raw < 0.5)
    sky_mask_u8 = cv2.resize(sky_f.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if erode_px > 1:
        k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
        sky_mask_u8 = cv2.erode(sky_mask_u8, k_safe, borderType=cv2.BORDER_REPLICATE)
    return sky_mask_u8


def detect_streaks_in_frame(
    img_curr: np.ndarray,
    img_bg: np.ndarray,
    filepath: str,
    frame_idx: int,
    start_id: int = 1,
    sensitivity_sigma: float = 4.2,
    min_length_px: float = 24.0,
    max_length_px: float = 2500.0,
    filter_airplanes: bool = True,
    filter_satellites: bool = True,
    scale_factor: float = 1.0,
    ground_mask: Optional[np.ndarray] = None
) -> List[MeteorCandidate]:
    """
    Detecta trazas transitorias calculando la diferencia fotométrica positiva respecto
    a la imagen de fondo estelar. Analiza la geometría, perfil de brillo y firma espectral.
    Escala automáticamente las coordenadas candidatas al espacio de resolución nativo.
    Inmune al desplazamiento estelar por rotación terrestre gracias a estimación de ruido robusta (MAD).
    """
    h, w = img_curr.shape[:2]
    # 1. Luminancia en escala de grises
    if img_curr.ndim == 3:
        gray_curr = cv2.cvtColor(img_curr, cv2.COLOR_RGB2GRAY)
        gray_bg = cv2.cvtColor(img_bg, cv2.COLOR_RGB2GRAY) if img_bg.ndim == 3 else img_bg
    else:
        gray_curr = img_curr
        gray_bg = img_bg

    if gray_curr.shape != gray_bg.shape:
        gray_bg = cv2.resize(gray_bg, (gray_curr.shape[1], gray_curr.shape[0]), interpolation=cv2.INTER_LINEAR)

    # 2. Estimación robusta del ruido del cielo (inmune a estrellas desplazadas por rotación terrestre)
    c_contig = np.ascontiguousarray(gray_curr, dtype=np.float32)
    b_contig = np.ascontiguousarray(gray_bg, dtype=np.float32)
    diff, _, _, med, mad = astroloom_rs.meteor_positive_diff_and_stats_rs(c_contig, b_contig)
    sigma_robust = float(1.4826 * mad)
    thresh_val = med + (sensitivity_sigma * 0.72) * max(sigma_robust, 0.0025)

    # 3. Procesar máscara de exclusión de suelo / horizonte
    sky_mask_u8 = extract_sky_mask(ground_mask, (h, w), erode_px=15)

    if sky_mask_u8 is not None:
        diff *= sky_mask_u8

    diff_smooth = cv2.GaussianBlur(diff, (3, 3), 0.8)
    _, bin_mask = cv2.threshold(diff_smooth, thresh_val, 255.0, cv2.THRESH_BINARY)
    bin_u8 = bin_mask.astype(np.uint8)

    # Conectar trazas rotas con elemento morfológico elíptico
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bin_closed = cv2.morphologyEx(bin_u8, cv2.MORPH_CLOSE, kernel)
    if sky_mask_u8 is not None:
        bin_closed &= (sky_mask_u8 * 255)

    contours, _ = cv2.findContours(bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fname = os.path.basename(filepath)
    ts = extract_frame_timestamp(filepath)

    raw_segments = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3:
            continue

        rect = cv2.minAreaRect(cnt)
        (cx, cy), (dim1, dim2), angle = rect
        length = max(dim1, dim2)
        width = min(dim1, dim2)
        aspect_ratio = length / max(width, 1.0)

        # Filtrar estrellas y ruido circular (estrellas tienen aspect < 2.0)
        if length >= 6.0 and aspect_ratio >= 2.0:
            if sky_mask_u8 is not None:
                c_ix = int(round(max(0, min(w - 1, cx))))
                c_iy = int(round(max(0, min(h - 1, cy))))
                if sky_mask_u8[c_iy, c_ix] == 0:
                    continue

            box_pts = cv2.boxPoints(rect)
            dists = np.linalg.norm(box_pts[:, None, :] - box_pts[None, :, :], axis=-1)
            im, jm = np.unravel_index(np.argmax(dists), dists.shape)
            pt_a = (float(box_pts[im][0]), float(box_pts[im][1]))
            pt_b = (float(box_pts[jm][0]), float(box_pts[jm][1]))
            raw_segments.append((pt_a, pt_b, length, width))

    # 3. Fusión de segmentos colineales (reunir trazas micro-fragmentadas y balizas de aviones)
    merged_tracks = merge_collinear_segments(raw_segments, max_gap=24.0, angle_tol=10.0, min_seed_len=12.0)

    min_len_eff = min_length_px / scale_factor
    max_len_eff = max_length_px / scale_factor

    candidates = []
    cand_id = start_id

    for pt_a, pt_b, length, width, all_track_pts in merged_tracks:
        if length < min_len_eff or length > max_len_eff:
            continue

        aspect_ratio = length / max(width, 1.0)
        if aspect_ratio < 3.2:
            continue

        if sky_mask_u8 is not None:
            mid_ix = int(round(max(0, min(w - 1, (pt_a[0] + pt_b[0]) / 2.0))))
            mid_iy = int(round(max(0, min(h - 1, (pt_a[1] + pt_b[1]) / 2.0))))
            if sky_mask_u8[mid_iy, mid_ix] == 0:
                continue

            a_ix = int(round(max(0, min(w - 1, pt_a[0]))))
            a_iy = int(round(max(0, min(h - 1, pt_a[1]))))
            b_ix = int(round(max(0, min(w - 1, pt_b[0]))))
            b_iy = int(round(max(0, min(h - 1, pt_b[1]))))
            if sky_mask_u8[a_iy, a_ix] == 0 or sky_mask_u8[b_iy, b_ix] == 0:
                continue

        # 4. Segunda pasada física: Verificación de perfil de línea continua y huecos oscuros
        # Rechaza alineaciones accidentales de estrellas separadas por cielo negro.
        num_samples = max(8, int(round(length)))
        sample_xs = np.linspace(pt_a[0], pt_b[0], num_samples)
        sample_ys = np.linspace(pt_a[1], pt_b[1], num_samples)

        dx_l = pt_b[0] - pt_a[0]
        dy_l = pt_b[1] - pt_a[1]
        l_norm = np.hypot(dx_l, dy_l)
        if l_norm > 1e-4:
            nx = -dy_l / l_norm
            ny = dx_l / l_norm
        else:
            nx, ny = 0.0, 0.0

        v_profile = np.zeros(num_samples, dtype=np.float32)
        max_trans_off = max(1.5, min(float(width) / 2.0, 4.0))
        for offset in np.linspace(-max_trans_off, max_trans_off, 5):
            sx = np.clip(np.round(sample_xs + nx * offset).astype(int), 0, w - 1)
            sy = np.clip(np.round(sample_ys + ny * offset).astype(int), 0, h - 1)
            v_profile = np.maximum(v_profile, diff[sy, sx])

        is_lit = (v_profile > (thresh_val * 0.70))
        lit_indices = np.where(is_lit)[0]
        if len(lit_indices) < 4:
            continue

        internal_lit = is_lit[lit_indices[0]:lit_indices[-1] + 1]
        fill_ratio = float(np.mean(internal_lit))

        max_dark_gap = 0
        curr_gap = 0
        for lit in internal_lit:
            if not lit:
                curr_gap += 1
                if curr_gap > max_dark_gap:
                    max_dark_gap = curr_gap
            else:
                curr_gap = 0

        # Un meteoro o satélite real forma un trazo continuo (> 45% iluminado) sin huecos oscuros internos > 16 px
        if fill_ratio < 0.45 or max_dark_gap > 16:
            continue

        # Extraer bounding box expandido para inspección
        xs = [p[0] for p in all_track_pts]
        ys = [p[1] for p in all_track_pts]
        pad = 12
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w, int(max(xs)) + pad)
        y2 = min(h, int(max(ys)) + pad)

        patch_curr = img_curr[y1:y2, x1:x2]
        patch_diff = diff[y1:y2, x1:x2]

        peak_flux = float(np.max(patch_diff)) if patch_diff.size > 0 else 0.0
        mean_flux = float(np.mean(patch_diff[patch_diff > thresh_val])) if np.any(patch_diff > thresh_val) else peak_flux

        # Determinar ángulo respecto al eje X
        dx = pt_b[0] - pt_a[0]
        dy = pt_b[1] - pt_a[1]
        deg = float(np.degrees(np.arctan2(dy, dx))) % 180.0

        # Discriminador de avión / satélite
        is_plane = False
        is_sat = False
        conf = 0.88

        track_mask = (patch_diff > thresh_val)
        track_px_count = int(np.sum(track_mask))

        if patch_curr.ndim == 3 and track_px_count >= 6:
            # 1. Extraer fondo local en el parche fuera de la traza para contraste cromático diferencial
            non_track = ~track_mask
            if np.sum(non_track) > 20:
                bg_local = np.median(patch_curr[non_track], axis=0)
            else:
                bg_local = np.median(patch_curr, axis=(0, 1))

            r_tr = patch_curr[track_mask, 0]
            g_tr = patch_curr[track_mask, 1]
            b_tr = patch_curr[track_mask, 2]

            # Exceso cromático diferencial sobre el cielo nocturno local (inmune a baja exposición / fotos oscuras)
            d_r = r_tr - bg_local[0]
            d_g = g_tr - bg_local[1]
            d_b = b_tr - bg_local[2]

            chroma_thresh = max(1.8 * sigma_robust, 0.012)

            # Balizas rojas (luz de navegación babor / destello estroboscópico de panza o deriva)
            red_pixels = (d_r > chroma_thresh) & (d_r > 1.35 * np.maximum(d_g, 0.0)) & (d_r > 1.35 * np.maximum(d_b, 0.0))
            n_red = int(np.sum(red_pixels))

            # Balizas verdes (luz de navegación estribor, verde esmeralda ~520nm)
            green_pixels = (d_g > chroma_thresh) & (d_g > 1.25 * np.maximum(d_r, 0.0))
            n_green = int(np.sum(green_pixels))

            # A. Criterio bicolor simultáneo (Firma definitiva de avión: luces de ambas alas/balizas)
            if n_red >= 4 and n_green >= 4:
                is_plane = True
                conf = 0.10

            # B. Criterio de baliza estroboscópica roja pulsante (destellos periódicos de panza/deriva)
            elif n_red >= 6:
                num_s = max(16, int(round(length)))
                xs = np.clip(np.round(np.linspace(pt_a[0], pt_b[0], num_s) - x1).astype(int), 0, patch_curr.shape[1] - 1)
                ys = np.clip(np.round(np.linspace(pt_a[1], pt_b[1], num_s) - y1).astype(int), 0, patch_curr.shape[0] - 1)
                line_r_diff = patch_curr[ys, xs, 0] - bg_local[0]

                # Contar destellos con prominencia real (al menos 35% de caída entre destellos sucesivos)
                peaks = 0
                max_r = float(np.max(line_r_diff))
                if max_r > chroma_thresh:
                    prom_thresh = max_r * 0.35
                    for p_idx in range(2, num_s - 2):
                        val = line_r_diff[p_idx]
                        if val > chroma_thresh:
                            left_min = np.min(line_r_diff[max(0, p_idx - 6):p_idx])
                            right_min = np.min(line_r_diff[p_idx + 1:min(num_s, p_idx + 7)])
                            if (val - left_min >= prom_thresh) and (val - right_min >= prom_thresh):
                                peaks += 1
                if peaks >= 3:
                    is_plane = True
                    conf = 0.15

        # Discriminador de satélites: trazas ultralargas (> 900px) con brillo plano/constante (sin llamarada)
        flare_ratio = peak_flux / max(mean_flux, 1e-4)
        if (length * scale_factor) > 900 and aspect_ratio > 25 and not is_plane:
            # Los satélites tienen brillo uniforme constante (flare_ratio bajo < 2.2)
            # Los meteoros presentan una llamarada terminal de ablación muy pronunciada (flare_ratio >= 2.5)
            if flare_ratio < 2.2:
                is_sat = True
                conf = 0.30

        # Si el usuario DESMARCÓ el filtro (ej. filter_satellites=False o filter_airplanes=False),
        # se respeta su decisión y se mantiene la traza como incluida (is_meteor = True)
        cand_is_meteor = True
        if is_plane and filter_airplanes:
            cand_is_meteor = False
        if is_sat and filter_satellites:
            cand_is_meteor = False

        cand = MeteorCandidate(
            id=cand_id,
            frame_index=frame_idx,
            filepath=filepath,
            filename=fname,
            timestamp=ts,
            bbox=(
                int(round(x1 * scale_factor)),
                int(round(y1 * scale_factor)),
                int(round(x2 * scale_factor)),
                int(round(y2 * scale_factor))
            ),
            start_pt=(float(pt_a[0] * scale_factor), float(pt_a[1] * scale_factor)),
            end_pt=(float(pt_b[0] * scale_factor), float(pt_b[1] * scale_factor)),
            length_px=float(length * scale_factor),
            thickness_px=float(width * scale_factor),
            angle_deg=deg,
            peak_flux=peak_flux,
            mean_flux=mean_flux,
            is_meteor=cand_is_meteor,
            is_airplane=is_plane,
            is_satellite=is_sat,
            confidence_score=conf,
            line_continuity=round(fill_ratio, 2)
        )
        candidates.append(cand)
        cand_id += 1

    return candidates


# =============================================================================
# 5. REPROYECCIÓN ASTRONÓMICA Y ESTIMACIÓN DEL RADIANTE
# =============================================================================

def is_valid_homography_matrix(H: Optional[np.ndarray]) -> bool:
    """Verifica que la homografía astronómica sea matemáticamente sana, invertible y no degenerada."""
    if H is None or not isinstance(H, np.ndarray) or H.shape != (3, 3):
        return False
    if not np.all(np.isfinite(H)):
        return False
    if abs(H[2, 2]) < 1e-5:
        return False
    try:
        det = float(np.linalg.det(H / H[2, 2]))
        # En rotación estelar celeste real, el determinante está próximo a 1.0.
        # Descartamos planos colapsados a líneas (det ≈ 0) o escalados espurios (det > 10).
        return (0.10 <= abs(det) <= 10.0) and not np.isnan(det)
    except Exception as exc:
        logger.warning(f"Homografía inválida al evaluar determinante: {exc}")
        return False


def compute_frame_homography_to_ref(
    img_target: np.ndarray,
    img_ref: Optional[np.ndarray] = None,
    ref_asterisms: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    scale_factor: float = 1.0,
    ground_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Calcula la matriz homográfica 3x3 de transformación estelar que mapea
    coordenadas de la imagen destino a la imagen maestra de referencia.
    Utiliza asterismos estelares invariantes para máxima solidez nocturna.
    Si ref_asterisms está presente, reutiliza los asterismos precalculados de la referencia.
    Escala la matriz homográfica al espacio de coordenadas nativo si scale_factor != 1.0.
    """
    try:
        if ground_mask is not None:
            sky_t = extract_sky_mask(ground_mask, img_target.shape[:2], erode_px=15)
            if sky_t is not None:
                img_target = img_target * (sky_t[..., None] if img_target.ndim == 3 else sky_t)
            if img_ref is not None:
                sky_r = extract_sky_mask(ground_mask, img_ref.shape[:2], erode_px=15)
                if sky_r is not None:
                    img_ref = img_ref * (sky_r[..., None] if img_ref.ndim == 3 else sky_r)

        pts_target = extract_bright_stars(img_target, max_stars=90)

        feats_ref, quads_ref, pts_ref = (None, None, None)
        if ref_asterisms is not None:
            feats_ref, quads_ref, pts_ref = ref_asterisms
        elif img_ref is not None:
            pts_ref = extract_bright_stars(img_ref, max_stars=90)
            if len(pts_ref) >= 6:
                feats_ref, quads_ref = build_star_asterisms(pts_ref)

        if pts_ref is not None and feats_ref is not None and len(pts_target) >= 6 and len(pts_ref) >= 6:
            feats_tgt, quads_tgt = build_star_asterisms(pts_target)
            m_ref, m_tgt, inliers = match_star_asterisms(
                feats_ref, quads_ref, pts_ref,
                feats_tgt, quads_tgt, pts_target,
                tolerance=0.030, min_votes=2
            )
            if inliers >= 4:
                H_down, _ = cv2.findHomography(m_tgt, m_ref, cv2.RANSAC, 2.5)
                if is_valid_homography_matrix(H_down):
                    if abs(scale_factor - 1.0) > 1e-4:
                        S = np.diag([scale_factor, scale_factor, 1.0])
                        S_inv = np.diag([1.0 / scale_factor, 1.0 / scale_factor, 1.0])
                        H_full = S @ H_down @ S_inv
                        if is_valid_homography_matrix(H_full):
                            return (H_full / H_full[2, 2]).astype(np.float32)
                    return H_down.astype(np.float32)

        # Fallback a detector ORB si asterismos no alcanzaron inliers suficientes
        if img_ref is not None:
            orb = cv2.ORB_create(nfeatures=1500)
            g1 = cv2.cvtColor(img_target, cv2.COLOR_RGB2GRAY) if img_target.ndim == 3 else img_target
            g2 = cv2.cvtColor(img_ref, cv2.COLOR_RGB2GRAY) if img_ref.ndim == 3 else img_ref
            u1 = (np.clip(g1, 0, 1) * 255).astype(np.uint8) if g1.dtype != np.uint8 else g1
            u2 = (np.clip(g2, 0, 1) * 255).astype(np.uint8) if g2.dtype != np.uint8 else g2
            kp1, des1 = orb.detectAndCompute(u1, None)
            kp2, des2 = orb.detectAndCompute(u2, None)
            if des1 is not None and des2 is not None and len(des1) > 8 and len(des2) > 8:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(des1, des2)
                if len(matches) >= 6:
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    H_down, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.5)
                    if is_valid_homography_matrix(H_down):
                        if abs(scale_factor - 1.0) > 1e-4:
                            S = np.diag([scale_factor, scale_factor, 1.0])
                            S_inv = np.diag([1.0 / scale_factor, 1.0 / scale_factor, 1.0])
                            H_full = S @ H_down @ S_inv
                            if is_valid_homography_matrix(H_full):
                                return (H_full / H_full[2, 2]).astype(np.float32)
                        return H_down.astype(np.float32)
    except Exception as exc:
        logger.warning(f"Fallo calculando homografía de fotograma a referencia: {exc}")
    return None


def reproject_candidate_to_ref(
    cand: MeteorCandidate,
    H_to_ref: Optional[np.ndarray]
) -> None:
    """Proyecta los puntos extremos de la traza al sistema de coordenadas de la referencia."""
    if H_to_ref is None:
        cand.reprojected_start = cand.start_pt
        cand.reprojected_end = cand.end_pt
        return

    pts = np.array([[cand.start_pt[0], cand.start_pt[1]],
                    [cand.end_pt[0], cand.end_pt[1]]], dtype=np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H_to_ref)
    cand.reprojected_start = (float(warped[0, 0, 0]), float(warped[0, 0, 1]))
    cand.reprojected_end = (float(warped[1, 0, 0]), float(warped[1, 0, 1]))


def homography_from_so3(
    R_i_to_ref: np.ndarray,
    focal_px: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Convierte una rotación relativa SO(3) y focal en píxeles a homografía 3x3 en coordenadas nativas."""
    if focal_px <= 10.0 or width <= 0 or height <= 0:
        return None
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.array(
        [[1.0 / focal_px, 0.0, -cx / focal_px], [0.0, 1.0 / focal_px, -cy / focal_px], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H = K @ np.asarray(R_i_to_ref, dtype=np.float64) @ K_inv
    if not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-6:
        return None
    H_f32 = (H / H[2, 2]).astype(np.float32)
    return H_f32 if is_valid_homography_matrix(H_f32) else None


def predict_so3_at_timestamp(
    solved_poses: Dict[int, np.ndarray],
    timestamps: Dict[int, float],
    ref_idx: int,
    t_target: float,
) -> Optional[np.ndarray]:
    """
    Estima la rotación relativa R_{t_target -> ref} en SO(3) interpolando la velocidad
    angular sidérea observada entre tomas resueltas para cualquier instante continuo t_target.
    """
    t_ref = timestamps.get(ref_idx, 0.0)
    if t_target <= 0.0 or t_ref <= 0.0 or len(solved_poses) < 2:
        return None

    valid_solved = [i for i in solved_poses if timestamps.get(i, 0.0) > 0.0]
    if len(valid_solved) < 2:
        return None

    anchor_a = ref_idx if ref_idx in valid_solved else min(valid_solved, key=lambda i: abs(i - ref_idx))
    anchor_b = max(valid_solved, key=lambda i: abs(timestamps[i] - timestamps[anchor_a]))
    dt_ab = timestamps[anchor_b] - timestamps[anchor_a]
    if abs(dt_ab) < 1.0:
        return None

    R_a = solved_poses[anchor_a]
    R_b = solved_poses[anchor_b]
    rvec_ab, _ = cv2.Rodrigues(R_a.T @ R_b)
    omega_in_a = rvec_ab.flatten() / dt_ab

    R_target_to_a, _ = cv2.Rodrigues(omega_in_a * (float(t_target) - timestamps[anchor_a]))
    if anchor_a == ref_idx:
        return R_target_to_a
    R_ref_to_a, _ = cv2.Rodrigues(omega_in_a * (t_ref - timestamps[anchor_a]))
    return R_ref_to_a.T @ R_target_to_a


def predict_so3_from_timestamps(
    solved_poses: Dict[int, np.ndarray],
    timestamps: Dict[int, float],
    ref_idx: int,
    target_idx: int,
) -> Optional[np.ndarray]:
    """
    Estima la rotación relativa R_{target -> ref} en SO(3) interpolando la velocidad
    angular sidérea observada entre tomas resueltas usando sus sellos temporales EXIF.
    """
    return predict_so3_at_timestamp(solved_poses, timestamps, ref_idx, timestamps.get(target_idx, 0.0))


def _rotation_from_homography(
    H_to_ref: Optional[np.ndarray],
    focal_px: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Recupera la rotación SO(3) más cercana desde una homografía 3x3 y la focal en píxeles."""
    if focal_px <= 10.0 or width <= 0 or height <= 0 or not is_valid_homography_matrix(H_to_ref):
        return None
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.array(
        [[1.0 / focal_px, 0.0, -cx / focal_px], [0.0, 1.0 / focal_px, -cy / focal_px], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    M = K_inv @ np.asarray(H_to_ref, dtype=np.float64) @ K
    det = float(np.linalg.det(M))
    if not np.isfinite(det) or abs(det) < 1e-8:
        return None
    M /= np.cbrt(abs(det)) * (1.0 if det > 0 else -1.0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R if np.all(np.isfinite(R)) else None


def _is_suspicious_static_homography(
    H: np.ndarray,
    dt_sec: float,
    width: int,
    height: int,
) -> bool:
    """Detecta homografías de fallback enganchadas al suelo estático cuando pasó tiempo suficiente para haber giro celeste."""
    if abs(dt_sec) < 45.0:
        return False
    center = np.array([[[width * 0.5, height * 0.5]]], dtype=np.float32)
    warped = cv2.perspectiveTransform(center, H)[0, 0]
    shift_px = float(np.hypot(warped[0] - center[0, 0, 0], warped[1] - center[0, 0, 1]))
    rot_deg = abs(float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))))
    return shift_px < 1.5 and rot_deg < 0.05


def resolve_meteor_homographies(
    files: List[str],
    ref_idx: int,
    target_indices: List[int],
    frame_cache: Any,
    ref_img_scan: np.ndarray,
    scale_ref: float,
    ref_asterisms: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ground_mask: Optional[np.ndarray] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    astrometry_out: Optional[Dict[str, Any]] = None,
) -> Dict[int, Optional[np.ndarray]]:
    """
    Calcula homografías H_{idx -> ref} de alta precisión combinando:
    1. Plate solving astrométrico (SO(3)) a <=1400 px con focal EXIF y cascada de catálogos.
    2. Interpolación temporal SO(3) vía EXIF DateTimeOriginal para tomas sin solución directa.
    3. Asterismos/ORB directos (con máscara de cielo) y encadenamiento adyacente como fallback.
    Si `astrometry_out` no es None, lo rellena con poses SO(3), focal_px y timestamps de la serie.
    """
    homographies_map: Dict[int, Optional[np.ndarray]] = {ref_idx: np.eye(3, dtype=np.float32)}
    needed = sorted(set(i for i in target_indices if 0 <= i < len(files) and i != ref_idx))
    if not needed and astrometry_out is None:
        return homographies_map

    h_ref_full = int(round(ref_img_scan.shape[0] * scale_ref))
    w_ref_full = int(round(ref_img_scan.shape[1] * scale_ref))
    max_dim_full = max(w_ref_full, h_ref_full)

    # Hint inicial de focal desde EXIF (como en sky_annotations.py)
    focal_px_full: Optional[float] = None
    try:
        from core.panorama import extract_panel_metadata
        meta_ref = extract_panel_metadata(files[ref_idx], 0)
        if meta_ref.focal_length_mm and meta_ref.focal_length_mm > 1.0:
            focal_px_full = float(meta_ref.focal_length_mm) * (max_dim_full / 36.0)
    except Exception as exc:
        logger.debug(f"No se pudo leer distancia focal EXIF de referencia: {exc}")

    # Tier 1: Plate solving offline + interpolación temporal EXIF en SO(3)
    try:
        from core.plate_solver import HAS_RUST_PLATE_SOLVER, get_catalog_path, solve_frame
        is_wide = focal_px_full is not None and (focal_px_full / float(max(1, max_dim_full))) < 1.25
        profiles = ("lite", "standard") if is_wide else ("lite", "standard", "deep")
        cat_paths = []
        if HAS_RUST_PLATE_SOLVER:
            for prof in profiles:
                cp = get_catalog_path(prof)
                if cp and cp not in cat_paths:
                    cat_paths.append(cp)
    except Exception as exc:
        logger.warning(f"Error consultando catálogos del plate solver: {exc}")
        cat_paths = []

    solved_poses: Dict[int, np.ndarray] = {}
    timestamps: Dict[int, float] = dict(astrometry_out.get("timestamps") or {}) if astrometry_out is not None else {}
    _ts_lock = threading.Lock()

    def _get_ts(frame_idx: int) -> float:
        with _ts_lock:
            val = timestamps.get(frame_idx, 0.0)
        if val > 0.0:
            return val
        val = extract_frame_timestamp(files[frame_idx])
        if val > 0.0:
            with _ts_lock:
                timestamps[frame_idx] = val
        return val

    if cat_paths:
        def _solve_idx(frame_i: int, img_s: Optional[np.ndarray] = None, sc: Optional[float] = None):
            nonlocal focal_px_full, cat_paths
            if img_s is None or sc is None:
                img_s, sc = frame_cache.get_or_load(files[frame_i])
            hs, ws = img_s.shape[:2]
            sky_u8 = extract_sky_mask(ground_mask, (hs, ws), erode_px=5)
            sky_f32 = sky_u8.astype(np.float32) if sky_u8 is not None else None

            # Reescalar a <= 1400 px con INTER_AREA para limpiar ruido fino (igual que Revelador)
            scale_work = min(1.0, 1400.0 / float(max(1, ws, hs)))
            if scale_work < 0.99:
                ww = max(64, int(round(ws * scale_work)))
                wh = max(64, int(round(hs * scale_work)))
                work_img = cv2.resize(img_s, (ww, wh), interpolation=cv2.INTER_AREA)
                work_mask = cv2.resize(sky_f32, (ww, wh), interpolation=cv2.INTER_LINEAR) if sky_f32 is not None else None
                sc_to_full = (ws * sc) / float(ww)
            else:
                work_img = img_s
                work_mask = sky_f32
                sc_to_full = sc

            f_hint = (focal_px_full / sc_to_full) if (focal_px_full and sc_to_full > 0) else None
            sol = None
            for cp in cat_paths:
                sol = solve_frame(
                    work_img,
                    sky_mask=work_mask,
                    focal_px_hint=f_hint,
                    catalog_path=cp,
                    scale_to_full=sc_to_full,
                    filepath=files[frame_i],
                )
                if sol is not None:
                    cat_paths = [cp]
                    break

            if sol is not None and "rotation_icrf" in sol:
                solved_poses[frame_i] = np.asarray(sol["rotation_icrf"], dtype=np.float64)
                if sol.get("focal_px", 0.0) > 10.0:
                    focal_px_full = float(sol["focal_px"])
            return sol

        if progress_callback:
            progress_callback(82, "Alineando tomas por Plate Solving astrométrico...")

        _solve_idx(ref_idx, ref_img_scan, scale_ref)
        if ref_idx in solved_poses:
            for idx in needed:
                _solve_idx(idx)
                if idx in solved_poses and focal_px_full:
                    H_so3 = homography_from_so3(
                        solved_poses[ref_idx].T @ solved_poses[idx],
                        focal_px_full, w_ref_full, h_ref_full,
                    )
                    if H_so3 is not None:
                        homographies_map[idx] = H_so3

            # Si alguna toma falló el plate solving (o se pide astrometría completa), asegurar ≥2 anclas SO(3)
            missing_after_ps = [idx for idx in needed if idx not in homographies_map]
            if focal_px_full and (missing_after_ps or (astrometry_out is not None and len(solved_poses) < 2)):
                if len(solved_poses) == 1 and len(files) >= 2:
                    only_idx = next(iter(solved_poses))
                    far_idx = 0 if only_idx >= len(files) // 2 else (len(files) - 1)
                    if far_idx != only_idx:
                        _solve_idx(far_idx)

                if len(solved_poses) >= 2 and missing_after_ps:
                    ts_indices = set(solved_poses.keys()) | {ref_idx} | set(missing_after_ps)
                    for i in ts_indices:
                        _get_ts(i)
                    for idx in missing_after_ps:
                        R_pred = predict_so3_from_timestamps(solved_poses, timestamps, ref_idx, idx)
                        if R_pred is not None:
                            H_pred = homography_from_so3(R_pred, focal_px_full, w_ref_full, h_ref_full)
                            if H_pred is not None:
                                homographies_map[idx] = H_pred

    # Tier 2: Asterismos / ORB directos contra referencia (enmascarando suelo y rechazando enganches estáticos)
    still_missing = [idx for idx in needed if idx not in homographies_map]
    if still_missing:
        if progress_callback:
            progress_callback(84, "Refinando alineación por asterismos estelares...")
        t_ref = _get_ts(ref_idx)

        def _align_direct(idx: int) -> Tuple[int, Optional[np.ndarray]]:
            curr_img, scale_c = frame_cache.get_or_load(files[idx])
            H_dir = compute_frame_homography_to_ref(
                img_target=curr_img,
                img_ref=ref_img_scan,
                ref_asterisms=ref_asterisms,
                scale_factor=scale_c,
                ground_mask=ground_mask,
            )
            if H_dir is not None:
                dt = _get_ts(idx) - t_ref if t_ref > 0 else 0.0
                if not _is_suspicious_static_homography(H_dir, dt, w_ref_full, h_ref_full):
                    return idx, H_dir
            return idx, None

        if len(still_missing) == 1:
            idx0, H0 = _align_direct(still_missing[0])
            if H0 is not None:
                homographies_map[idx0] = H0
        else:
            from concurrent.futures import ThreadPoolExecutor
            from core.config_manager import get_config_val
            n_workers = max(1, int(get_config_val("cpu_workers", 8) or 8))
            with ThreadPoolExecutor(max_workers=min(n_workers, len(still_missing))) as ex:
                for idx_res, H_res in ex.map(_align_direct, still_missing):
                    if H_res is not None:
                        homographies_map[idx_res] = H_res

    # Tier 3: Encadenamiento adyacente (idx -> idx±1 -> ... -> ref_idx) para series largas sin solape directo
    still_missing = [idx for idx in needed if idx not in homographies_map]
    if still_missing:
        adj_cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        if len(still_missing) > 1:
            pairs_needed: List[Tuple[int, int]] = []
            seen_pairs = set()
            for idx in still_missing:
                step = 1 if idx < ref_idx else -1
                cur = idx
                while cur != ref_idx:
                    nxt = cur + step
                    if (cur, nxt) not in seen_pairs:
                        seen_pairs.add((cur, nxt))
                        pairs_needed.append((cur, nxt))
                    if homographies_map.get(nxt) is not None:
                        break
                    cur = nxt

            def _compute_adj(pair: Tuple[int, int]) -> Tuple[Tuple[int, int], Optional[np.ndarray]]:
                c, nx = pair
                img_cur, sc_cur = frame_cache.get_or_load(files[c])
                img_nxt, _ = frame_cache.get_or_load(files[nx])
                return pair, compute_frame_homography_to_ref(
                    img_target=img_cur, img_ref=img_nxt, scale_factor=sc_cur, ground_mask=ground_mask,
                )

            from concurrent.futures import ThreadPoolExecutor
            from core.config_manager import get_config_val
            n_workers = max(1, int(get_config_val("cpu_workers", 8) or 8))
            with ThreadPoolExecutor(max_workers=min(n_workers, len(pairs_needed))) as ex:
                for pair, H_step in ex.map(_compute_adj, pairs_needed):
                    adj_cache[pair] = H_step

        for idx in still_missing:
            step = 1 if idx < ref_idx else -1
            H_acc = np.eye(3, dtype=np.float64)
            ok = True
            cur = idx
            while cur != ref_idx:
                nxt = cur + step
                if (cur, nxt) not in adj_cache:
                    img_cur, sc_cur = frame_cache.get_or_load(files[cur])
                    img_nxt, _ = frame_cache.get_or_load(files[nxt])
                    adj_cache[(cur, nxt)] = compute_frame_homography_to_ref(
                        img_target=img_cur, img_ref=img_nxt, scale_factor=sc_cur, ground_mask=ground_mask,
                    )
                H_step = adj_cache[(cur, nxt)]
                if H_step is None:
                    ok = False
                    break
                H_acc = H_step.astype(np.float64) @ H_acc
                if nxt in homographies_map and homographies_map[nxt] is not None:
                    H_acc = homographies_map[nxt].astype(np.float64) @ H_acc
                    break
                cur = nxt
            if ok and abs(H_acc[2, 2]) > 1e-6:
                H_f32 = (H_acc / H_acc[2, 2]).astype(np.float32)
                if is_valid_homography_matrix(H_f32):
                    homographies_map[idx] = H_f32

    if astrometry_out is not None:
        for i in range(len(files)):
            _get_ts(i)

        # Fallback sin plate-solving: recuperar SO(3) desde homografías Tier 2/3 y focal EXIF
        if len(solved_poses) < 2 and focal_px_full:
            t_ref_val = timestamps.get(ref_idx, 0.0)
            cand_indices = [
                k for k, H_k in homographies_map.items()
                if k != ref_idx and H_k is not None and abs(timestamps.get(k, 0.0) - t_ref_val) >= 1.0
            ]
            if not cand_indices and len(files) >= 2:
                far_idx = 0 if ref_idx >= len(files) // 2 else (len(files) - 1)
                if far_idx != ref_idx and abs(timestamps.get(far_idx, 0.0) - t_ref_val) >= 1.0:
                    img_far, sc_far = frame_cache.get_or_load(files[far_idx])
                    H_far = compute_frame_homography_to_ref(
                        img_target=img_far, img_ref=ref_img_scan, ref_asterisms=ref_asterisms,
                        scale_factor=sc_far, ground_mask=ground_mask,
                    )
                    if H_far is not None and not _is_suspicious_static_homography(
                        H_far, timestamps[far_idx] - t_ref_val, w_ref_full, h_ref_full
                    ):
                        homographies_map[far_idx] = H_far
                        cand_indices = [far_idx]

            if cand_indices:
                best_k = max(cand_indices, key=lambda k: abs(timestamps.get(k, 0.0) - t_ref_val))
                R_best = _rotation_from_homography(homographies_map[best_k], focal_px_full, w_ref_full, h_ref_full)
                if R_best is not None:
                    solved_poses[ref_idx] = np.eye(3, dtype=np.float64)
                    solved_poses[best_k] = R_best

        astrometry_out["solved_poses"] = solved_poses
        astrometry_out["focal_px"] = focal_px_full
        astrometry_out["timestamps"] = timestamps
        astrometry_out["ref_idx"] = ref_idx
        astrometry_out["size_full"] = (w_ref_full, h_ref_full)

    return homographies_map


def build_astrometry_from_homographies(
    files: List[str],
    ref_idx: int,
    homographies_map: Dict[int, Optional[np.ndarray]],
    size_full: Optional[Tuple[int, int]] = None,
    timestamps_hint: Optional[Dict[int, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Reconstruye estado astrométrico SO(3) desde homografías ya calculadas, EXIF focal y timestamps (sesiones legacy)."""
    if not files or not (0 <= ref_idx < len(files)) or not homographies_map:
        return None
    if size_full is None:
        try:
            h_f, w_f = get_image_dimensions(files[ref_idx])
            size_full = (int(w_f), int(h_f))
        except Exception as exc:
            logger.warning(f"No se pudieron leer dimensiones de '{files[ref_idx]}': {exc}")
            return None
    w_full, h_full = int(size_full[0]), int(size_full[1])
    max_dim = max(w_full, h_full)
    focal_px: Optional[float] = None
    try:
        from core.panorama import extract_panel_metadata
        meta_ref = extract_panel_metadata(files[ref_idx], 0)
        if meta_ref.focal_length_mm and meta_ref.focal_length_mm > 1.0:
            focal_px = float(meta_ref.focal_length_mm) * (max_dim / 36.0)
    except Exception as exc:
        logger.debug(f"No se pudo leer distancia focal EXIF al reconstruir astrometría: {exc}")
    if not focal_px:
        return None

    timestamps: Dict[int, float] = dict(timestamps_hint or {})
    for i in range(len(files)):
        if i not in timestamps or timestamps[i] <= 0.0:
            timestamps[i] = extract_frame_timestamp(files[i])

    t_ref = timestamps.get(ref_idx, 0.0)
    cand_indices = [
        k for k, H_k in homographies_map.items()
        if k != ref_idx and H_k is not None and abs(timestamps.get(k, 0.0) - t_ref) >= 1.0
    ]
    if not cand_indices:
        return None
    best_k = max(cand_indices, key=lambda k: abs(timestamps.get(k, 0.0) - t_ref))
    R_best = _rotation_from_homography(homographies_map[best_k], focal_px, w_full, h_full)
    if R_best is None:
        return None

    return {
        "solved_poses": {ref_idx: np.eye(3, dtype=np.float64), best_k: R_best},
        "focal_px": focal_px,
        "timestamps": timestamps,
        "ref_idx": ref_idx,
        "size_full": (w_full, h_full),
    }


def rebase_meteor_homographies(
    files: List[str],
    old_ref_idx: int,
    new_ref_idx: int,
    homographies_map: Dict[int, Optional[np.ndarray]],
    candidates: List[MeteorCandidate],
    ground_mask: Optional[np.ndarray] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    lens_config: Optional[Dict[str, Any]] = None,
) -> Dict[int, Optional[np.ndarray]]:
    """
    Reproyecta un mapa de homografías existente desde `old_ref_idx` hacia `new_ref_idx`
    sin necesidad de reescanear las trazas, actualizando `reprojected_start/end`.
    """
    if old_ref_idx == new_ref_idx or not (0 <= new_ref_idx < len(files)):
        return homographies_map

    if progress_callback:
        progress_callback(5, f"Reproyectando alineación hacia nueva referencia ({os.path.basename(files[new_ref_idx])})...")

    new_ref_img, scale_new = load_fast_meteor_frame(files[new_ref_idx])
    if lens_config is not None:
        from core.lens_profiles import apply_lens_correction_to_frame
        new_ref_img = apply_lens_correction_to_frame(new_ref_img, lens_config)
    frame_cache = ThreadSafeFrameCache(max_items=8, lens_config=lens_config)
    new_map: Dict[int, Optional[np.ndarray]] = {new_ref_idx: np.eye(3, dtype=np.float32)}

    if 0 <= old_ref_idx < len(files):
        pair_map = resolve_meteor_homographies(
            files=files,
            ref_idx=new_ref_idx,
            target_indices=[old_ref_idx],
            frame_cache=frame_cache,
            ref_img_scan=new_ref_img,
            scale_ref=scale_new,
            ground_mask=ground_mask,
            progress_callback=progress_callback,
        )
        H_old_to_new = pair_map.get(old_ref_idx)
        if H_old_to_new is not None:
            H_o2n = H_old_to_new.astype(np.float64)
            for idx, H_i_to_old in homographies_map.items():
                if idx == new_ref_idx or H_i_to_old is None:
                    continue
                H_comp = H_o2n @ H_i_to_old.astype(np.float64)
                if abs(H_comp[2, 2]) > 1e-6:
                    H_f32 = (H_comp / H_comp[2, 2]).astype(np.float32)
                    if is_valid_homography_matrix(H_f32):
                        new_map[idx] = H_f32

    missing_indices = sorted(set(c.frame_index for c in candidates if c.frame_index not in new_map))
    if missing_indices:
        direct_map = resolve_meteor_homographies(
            files=files,
            ref_idx=new_ref_idx,
            target_indices=missing_indices,
            frame_cache=frame_cache,
            ref_img_scan=new_ref_img,
            scale_ref=scale_new,
            ground_mask=ground_mask,
            progress_callback=progress_callback,
        )
        for idx in missing_indices:
            if direct_map.get(idx) is not None:
                new_map[idx] = direct_map[idx]

    for c in candidates:
        reproject_candidate_to_ref(c, new_map.get(c.frame_index))

    return new_map


def compute_virtual_time_homographies(
    astrometry: Optional[Dict[str, Any]],
    homographies_map: Dict[int, Optional[np.ndarray]],
    target_ts: float,
    base_ts: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Dict[int, Optional[np.ndarray]]]:
    """
    Calcula las homografías para un instante continuo `target_ts`:
    - `H_base_to_t`: mapea el cielo desde `base_ts` (o `t_ref` si es None) al instante `target_ts`.
    - `out_map`: mapa `H_{i -> t} = H_{ref -> t} @ H_{i -> ref}` para cada frame de meteoros.
    """
    if not astrometry:
        return None, dict(homographies_map)

    solved_poses = astrometry.get("solved_poses") or {}
    timestamps = astrometry.get("timestamps") or {}
    ref_idx = astrometry.get("ref_idx")
    focal_px = astrometry.get("focal_px")
    size_full = astrometry.get("size_full")
    if ref_idx is None or not focal_px or not size_full or len(solved_poses) < 2:
        return None, dict(homographies_map)

    w_full, h_full = int(size_full[0]), int(size_full[1])
    R_t_to_ref = predict_so3_at_timestamp(solved_poses, timestamps, int(ref_idx), float(target_ts))
    if R_t_to_ref is None:
        return None, dict(homographies_map)

    R_ref_to_t = R_t_to_ref.T
    H_ref_to_t = homography_from_so3(R_ref_to_t, float(focal_px), w_full, h_full)
    if H_ref_to_t is None:
        return None, dict(homographies_map)

    if base_ts is not None:
        R_base_to_ref = predict_so3_at_timestamp(solved_poses, timestamps, int(ref_idx), float(base_ts))
        if R_base_to_ref is None:
            return None, dict(homographies_map)
        H_base_to_t = homography_from_so3(R_ref_to_t @ R_base_to_ref, float(focal_px), w_full, h_full)
    else:
        H_base_to_t = H_ref_to_t

    H_r2t_f64 = H_ref_to_t.astype(np.float64)
    out_map: Dict[int, Optional[np.ndarray]] = {}
    for idx, H_i_to_ref in homographies_map.items():
        if H_i_to_ref is None:
            out_map[idx] = H_ref_to_t if idx == ref_idx else None
            continue
        H_comp = H_r2t_f64 @ H_i_to_ref.astype(np.float64)
        if abs(H_comp[2, 2]) > 1e-6:
            H_f32 = (H_comp / H_comp[2, 2]).astype(np.float32)
            out_map[idx] = H_f32 if is_valid_homography_matrix(H_f32) else None
        else:
            out_map[idx] = None
    if ref_idx not in out_map:
        out_map[int(ref_idx)] = H_ref_to_t

    return H_base_to_t, out_map


def estimate_radiant_intersection(
    candidates: List[MeteorCandidate],
    canvas_shape: Tuple[int, int]
) -> Optional[Tuple[float, float]]:
    """
    Encuentra el punto radiante celeste (x_R, y_R) óptimo mediante mínimos cuadrados
    ortogonales, intersecando las rectas proyectadas hacia atrás de los meteoros confirmados.
    """
    active = [c for c in candidates if c.is_meteor and not c.is_airplane and not c.is_satellite]
    if len(active) < 2:
        return None

    A_mat = []
    B_vec = []

    for c in active:
        p1 = c.reprojected_start or c.start_pt
        p2 = c.reprojected_end or c.end_pt

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = np.hypot(dx, dy)
        if length < 5.0:
            continue

        # Ecuación de la recta: A*x + B*y = C
        # Normalizada: nx*x + ny*y = d
        nx = -dy / length
        ny = dx / length
        d = nx * p1[0] + ny * p1[1]

        A_mat.append([nx, ny])
        B_vec.append(d)

    if len(A_mat) < 2:
        return None

    A = np.array(A_mat, dtype=np.float64)
    B = np.array(B_vec, dtype=np.float64)

    try:
        # Resolver por mínimos cuadrados (A * [x, y]^T = B)
        sol, residuals, rank, s = np.linalg.lstsq(A, B, rcond=None)
        rx, ry = float(sol[0]), float(sol[1])

        # Verificar si el radiante cae dentro de un radio razonable del encuadre
        h, w = canvas_shape[:2]
        if -w <= rx <= 2 * w and -h <= ry <= 2 * h:
            return (rx, ry)
    except Exception as exc:
        logger.debug(f"Fallo estimando punto radiante: {exc}")

    return None


def refine_satellite_classifications(
    candidates: List[MeteorCandidate],
    filter_satellites: bool = True
) -> None:
    """
    Refina la clasificación de satélites mediante dos leyes físicas de alta certidumbre:
    1. Persistencia orbital multicuadro (Propuesta 2): Identifica satélites que recorren
       la misma trayectoria colineal a lo largo de 2 o 3 tomas consecutivas.
    2. Cruces de trazas en el mismo fotograma (Propuesta 3A): Los meteoros no se intersectan
       en la misma exposición; las trazas cruzadas corresponden a satélites o aviones.
    """
    if not candidates:
        return

    n = len(candidates)

    # 1. Persistencia cinemática inter-fotograma (tomas consecutivas t y t+1 / t+2)
    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = candidates[i], candidates[j]
            if abs(c1.frame_index - c2.frame_index) in (1, 2):
                if c1.length_px >= 35.0 and c2.length_px >= 35.0:
                    ang_diff = abs(c1.angle_deg - c2.angle_deg)
                    if ang_diff > 90.0:
                        ang_diff = 180.0 - ang_diff
                    if ang_diff <= 4.5:
                        p1, p2 = c1.start_pt, c1.end_pt
                        dx = p2[0] - p1[0]
                        dy = p2[1] - p1[1]
                        L = float(np.hypot(dx, dy))
                        if L > 1e-4:
                            mb = ((c2.start_pt[0] + c2.end_pt[0]) / 2.0, (c2.start_pt[1] + c2.end_pt[1]) / 2.0)
                            d_perp = abs(dy * mb[0] - dx * mb[1] + p2[0] * p1[1] - p2[1] * p1[0]) / L
                            if d_perp <= 20.0:
                                if c1.is_airplane or c2.is_airplane:
                                    c1.is_airplane = True
                                    c2.is_airplane = True
                                    c1.is_satellite = False
                                    c2.is_satellite = False
                                else:
                                    c1.is_satellite = True
                                    c2.is_satellite = True
                                if filter_satellites:
                                    c1.is_meteor = False
                                    c2.is_meteor = False
                                c1.confidence_score = 0.20
                                c2.confidence_score = 0.20

    # 2. Cruces espaciales dentro del mismo fotograma (forma de X / intersección orbital)
    by_frame: Dict[int, List[MeteorCandidate]] = {}
    for c in candidates:
        by_frame.setdefault(c.frame_index, []).append(c)

    for f_idx, f_cands in by_frame.items():
        nf = len(f_cands)
        for i in range(nf):
            for j in range(i + 1, nf):
                c1, c2 = f_cands[i], f_cands[j]
                if c1.length_px >= 35.0 and c2.length_px >= 35.0:
                    ang_diff = abs(c1.angle_deg - c2.angle_deg)
                    if ang_diff > 90.0:
                        ang_diff = 180.0 - ang_diff
                    if 15.0 <= ang_diff <= 165.0:
                        p1, p2 = c1.start_pt, c1.end_pt
                        q1, q2 = c2.start_pt, c2.end_pt
                        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
                        dx2, dy2 = q2[0] - q1[0], q2[1] - q1[1]
                        a1, b1 = -dy1, dx1
                        c_val1 = -dy1 * p1[0] + dx1 * p1[1]
                        a2, b2 = -dy2, dx2
                        c_val2 = -dy2 * q1[0] + dx2 * q1[1]
                        det = a1 * b2 - a2 * b1
                        if abs(det) > 1e-6:
                            xi = (c_val1 * b2 - c_val2 * b1) / det
                            yi = (a1 * c_val2 - a2 * c_val1) / det
                            l1_sq = dx1 * dx1 + dy1 * dy1
                            l2_sq = dx2 * dx2 + dy2 * dy2
                            t1 = np.clip(((xi - p1[0]) * dx1 + (yi - p1[1]) * dy1) / l1_sq, 0.0, 1.0)
                            dist1 = float(np.hypot(xi - (p1[0] + t1 * dx1), yi - (p1[1] + t1 * dy1)))
                            t2 = np.clip(((xi - q1[0]) * dx2 + (yi - q1[1]) * dy2) / l2_sq, 0.0, 1.0)
                            dist2 = float(np.hypot(xi - (q1[0] + t2 * dx2), yi - (q1[1] + t2 * dy2)))
                            if dist1 <= 200.0 and dist2 <= 200.0:
                                if c1.is_airplane or c2.is_airplane:
                                    c1.is_airplane = True
                                    c2.is_airplane = True
                                    c1.is_satellite = False
                                    c2.is_satellite = False
                                else:
                                    c1.is_satellite = True
                                    c2.is_satellite = True
                                if filter_satellites:
                                    c1.is_meteor = False
                                    c2.is_meteor = False
                                c1.confidence_score = 0.20
                                c2.confidence_score = 0.20


def classify_sporadics(
    candidates: List[MeteorCandidate],
    radiant_pt: Tuple[float, float],
    tolerance_deg: float = 7.0
) -> None:
    """
    Calcula la divergencia angular de cada meteoro respecto al radiante y marca
    como 'esporádico' a aquellos cuya prolongación no converge al punto de fuga.
    """
    rx, ry = radiant_pt
    for c in candidates:
        if not c.is_meteor:
            continue

        p1 = c.reprojected_start or c.start_pt
        p2 = c.reprojected_end or c.end_pt

        # Vector de la traza
        v_trace = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float32)
        norm_t = np.linalg.norm(v_trace)
        if norm_t < 1e-4:
            continue
        v_trace /= norm_t

        # Centro del meteoro
        mx = 0.5 * (p1[0] + p2[0])
        my = 0.5 * (p1[1] + p2[1])

        # Vector desde el radiante hacia el meteoro
        v_rad = np.array([mx - rx, my - ry], dtype=np.float32)
        dist_rad = np.linalg.norm(v_rad)
        c.dist_to_radiant_px = float(dist_rad)

        if dist_rad < 1e-4:
            c.divergence_angle_deg = 0.0
            c.is_sporadic = False
            continue

        v_rad /= dist_rad

        # Ángulo entre el vector del radiante y la dirección del meteoro
        cos_ang = float(np.clip(np.dot(v_rad, v_trace), -1.0, 1.0))
        # El meteoro puede estar orientado de p1 a p2 o viceversa, evaluar ambas direcciones
        ang1 = float(np.degrees(np.arccos(cos_ang)))
        ang2 = abs(180.0 - ang1)
        divergence = min(ang1, ang2)

        c.divergence_angle_deg = divergence
        c.is_sporadic = (divergence > tolerance_deg)


# =============================================================================
# 5. FUSIÓN FOTOMÉTRICA DE FLUJO NETO
# =============================================================================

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

    mask_capsule_f = astroloom_rs.compute_meteor_capsule_mask_rs(
        patch.shape[0], patch.shape[1],
        (float(p_start[0]), float(p_start[1])),
        (float(p_end[0]), float(p_end[1])),
        float(thick),
        float(f_px),
    )
    mask_capsule = (mask_capsule_f > 0.5).astype(np.uint8)

    is_sky = (mask_capsule == 0)
    if HAS_RUST and hasattr(astroloom_rs, "estimate_channel_percentile_rs") and patch.ndim == 3:
        bg_src = np.array(astroloom_rs.estimate_channel_percentile_rs(
            np.ascontiguousarray(patch, dtype=np.float32),
            np.ascontiguousarray(mask_capsule, dtype=np.uint8),
            30.0,
        ), dtype=np.float32)
    elif np.sum(is_sky) > 25:
        bg_src = np.percentile(patch[is_sky], 30, axis=0)
    else:
        bg_src = np.percentile(patch, 25, axis=(0, 1) if patch.ndim > 2 else 0)

    delta = patch - bg_src
    if delta.ndim == 3 and delta.shape[2] == 3:
        delta_lum = 0.299 * delta[..., 0] + 0.587 * delta[..., 1] + 0.114 * delta[..., 2]
    else:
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

    last_loaded: Optional[Tuple[str, np.ndarray]] = None
    for idx, c in enumerate(active):
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Operación cancelada por el usuario.")
        if progress_callback:
            progress_callback(int((idx / total) * 100), f"Fundiendo meteoro {idx + 1}/{total}...")

        try:
            src_img, last_loaded = _load_meteor_source_frame(c.filepath, lens_config, last_loaded)
            extracted = _extract_meteor_net_patch(src_img, c, feather_px=feather_px)
            if extracted is None:
                continue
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
            if base_patch.size > 25:
                bg_base = np.percentile(base_patch, 30, axis=(0, 1) if base_patch.ndim > 2 else 0)
            else:
                bg_base = np.percentile(out_img, 30, axis=(0, 1) if out_img.ndim > 2 else 0)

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

            del src_img
        except InterruptedError:
            raise
        except Exception as exc:
            logger.warning(f"Error componiendo fotograma de meteoros, se omite: {exc}")
            continue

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
        src_fast, sc_fast = load_fast_meteor_frame(fp, max_dim=max(1600, max_dim))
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

    # Re-componer pads en RAM (<2 ms) solo si cambió algún multiplicador individual
    cand_patches = proxy_cache.get("cand_patches")
    if flux_boost_map is not None and cand_patches:
        new_sig = tuple(
            (p["id"], round(max(0.0, float(flux_boost_map.get(p["id"], p["flux_boost"]))), 4))
            for p in cand_patches
        )
        if new_sig != proxy_cache.get("_pad_boost_sig"):
            shower_pad = proxy_cache["shower_flux_pad"]
            sporadic_pad = proxy_cache["sporadic_flux_pad"]
            shower_pad.fill(0.0)
            sporadic_pad.fill(0.0)
            for p, (_, mult) in zip(cand_patches, new_sig):
                target = sporadic_pad if p["is_sporadic"] else shower_pad
                roi = target[p["ry1"]:p["ry2"], p["rx1"]:p["rx2"]]
                patch_f = p["flux"] if abs(mult - 1.0) < 1e-6 else (p["flux"] * mult)
                np.maximum(roi, patch_f, out=roi)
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
        out_img = out_img + np.maximum(0.0, flux_accum) * float(boost_flux)

    gmask_p = proxy_cache.get("gmask_p")
    if gmask_p is not None:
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
                if H is not None:
                    T = np.eye(3, dtype=np.float32)
                    T[0, 2] = x1_p
                    T[1, 2] = y1_p
                    H_c = H @ T
                    warped = cv2.warpPerspective(net_flux, H_c, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                else:
                    warped = np.zeros_like(base_image)
                    warped[y1_p:y2_p, x1_p:x2_p] = net_flux

                # Acotar el tamaño de la capa al área real del meteoro para un PSD ligero y manejable
                active_mask = (warped > 0.001)
                if active_mask.ndim == 3:
                    active_mask = np.any(active_mask, axis=2)

                ys, xs = np.where(active_mask)
                if len(ys) == 0:
                    continue

                pad_layer = 16
                top = max(0, int(np.min(ys)) - pad_layer)
                bottom = min(h, int(np.max(ys)) + pad_layer + 1)
                left = max(0, int(np.min(xs)) - pad_layer)
                right = min(w, int(np.max(xs)) + pad_layer + 1)

                cropped_layer = warped[top:bottom, left:right]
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


# =============================================================================
# 7. SERIALIZACIÓN DE SESIÓN (.meteorloom)
# =============================================================================


def _serialize_astrometry(astrometry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not astrometry:
        return None
    return {
        "solved_poses": {
            str(k): (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in (astrometry.get("solved_poses") or {}).items()
        },
        "focal_px": float(astrometry["focal_px"]) if astrometry.get("focal_px") else None,
        "timestamps": {
            str(k): float(v)
            for k, v in (astrometry.get("timestamps") or {}).items()
        },
        "ref_idx": astrometry.get("ref_idx"),
        "size_full": list(astrometry["size_full"]) if astrometry.get("size_full") else None,
    }


def _deserialize_astrometry(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    solved_poses = {
        int(k): np.asarray(v, dtype=np.float64)
        for k, v in (raw.get("solved_poses") or {}).items()
        if v is not None
    }
    timestamps = {
        int(k): float(v)
        for k, v in (raw.get("timestamps") or {}).items()
    }
    size_raw = raw.get("size_full")
    size_full = (int(size_raw[0]), int(size_raw[1])) if (size_raw and len(size_raw) == 2) else None
    return {
        "solved_poses": solved_poses,
        "focal_px": float(raw["focal_px"]) if raw.get("focal_px") else None,
        "timestamps": timestamps,
        "ref_idx": int(raw["ref_idx"]) if raw.get("ref_idx") is not None else None,
        "size_full": size_full,
    }


def _encode_bw_mask_png(mask: np.ndarray) -> bytes:
    """Codifica una máscara [0, 1] como bytes PNG sencillos en escala de grises de 8 bits."""
    m = mask[..., 0] if mask.ndim == 3 else mask
    u8 = (np.clip(m, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise ValueError("No se pudo codificar la máscara a PNG.")
    return buf.tobytes()


def _decode_bw_mask_png(raw: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    max_v = 65535.0 if raw.dtype == np.uint16 else 255.0
    return np.clip(raw.astype(np.float32) / max_v, 0.0, 1.0)


def _load_bw_mask_png(path: str) -> Optional[np.ndarray]:
    """Carga un PNG de máscara (8 o 16 bits) normalizado a float32 [0, 1]."""
    if not path or not os.path.exists(path):
        return None
    from core.io_utils import imread_unicode
    return _decode_bw_mask_png(imread_unicode(path, cv2.IMREAD_UNCHANGED))


def _load_bw_mask_png_bytes(data: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(data, dtype=np.uint8)
    return _decode_bw_mask_png(cv2.imdecode(arr, cv2.IMREAD_UNCHANGED))


def _resolve_mask_path(raw_path: str, project_dir: str) -> Optional[str]:
    if not raw_path:
        return None
    basename = os.path.basename(raw_path)
    candidates = [
        os.path.join(project_dir, raw_path),
        os.path.join(project_dir, "mascaras", basename),
        os.path.join(project_dir, basename),
        raw_path,
    ]
    return next((p for p in candidates if p and os.path.exists(p)), None)


def _read_meteor_masks_from_zip(
    zf: zipfile.ZipFile, data: Dict[str, Any]
) -> Tuple[Optional[np.ndarray], Dict[int, np.ndarray]]:
    """Extrae la máscara de referencia y las máscaras por fotograma desde un ZIP abierto."""
    from core.io_utils import read_zip_entry_limited

    max_mask_bytes = 128 * 1024 * 1024
    names = set(zf.namelist())
    ref_mask: Optional[np.ndarray] = None
    ref_entry = data.get("mask_path", "")
    if ref_entry and ref_entry in names:
        ref_mask = _load_bw_mask_png_bytes(read_zip_entry_limited(zf, ref_entry, max_mask_bytes))

    frame_masks: Dict[int, np.ndarray] = {}
    loaded_cache: Dict[str, Optional[np.ndarray]] = {}
    for k, entry in (data.get("frame_masks") or {}).items():
        if entry in names:
            if entry not in loaded_cache:
                loaded_cache[entry] = _load_bw_mask_png_bytes(
                    read_zip_entry_limited(zf, entry, max_mask_bytes)
                )
            if loaded_cache[entry] is not None:
                frame_masks[int(k)] = loaded_cache[entry]
    return ref_mask, frame_masks


def save_meteor_session(
    filepath: str,
    session_data: Dict[str, Any],
    ref_mask: Optional[np.ndarray] = None,
    frame_masks: Optional[Dict[int, np.ndarray]] = None,
) -> bool:
    """
    Guarda una sesión de lluvia de meteoros en formato .meteorloom
    (contenedor ZIP único con session.json y máscaras PNG 8-bit deduplicadas).
    """
    abs_path = os.path.abspath(filepath)
    project_dir = os.path.dirname(abs_path)
    os.makedirs(project_dir, exist_ok=True)

    payload: Dict[str, Any] = {
        "session_type": "meteors",
        "version": "1.2",
        "files": list(session_data.get("files", [])),
        "excluded_files": list(session_data.get("excluded_files", [])),
        "ref_idx": int(session_data.get("ref_idx", 0)),
        "scanned_files": list(session_data.get("scanned_files", [])),
        "scanned_ref_idx": session_data.get("scanned_ref_idx"),
        "parameters": dict(session_data.get("parameters", {})),
        "radiant_point": (
            list(session_data["radiant_point"])
            if session_data.get("radiant_point") is not None
            else None
        ),
        "candidates": [
            asdict(c) if isinstance(c, MeteorCandidate) else dict(c)
            for c in session_data.get("candidates", [])
        ],
        "homographies": {
            str(k): (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in (session_data.get("homographies") or {}).items()
        },
        "astrometry": _serialize_astrometry(session_data.get("astrometry")),
        "target_time_ts": session_data.get("target_time_ts"),
        "masks_zip": "",
        "mask_path": "",
        "frame_masks": {},
    }

    png_entries: List[Tuple[str, bytes]] = []
    if ref_mask is not None:
        png_entries.append(("mask_ref.png", _encode_bw_mask_png(ref_mask)))
        payload["mask_path"] = "mask_ref.png"

    if frame_masks:
        saved_by_id: Dict[int, str] = {}
        for idx, m in sorted(frame_masks.items()):
            if m is None:
                continue
            arr_id = id(m)
            if arr_id not in saved_by_id:
                entry = f"mask_f{int(idx):04d}.png"
                png_entries.append((entry, _encode_bw_mask_png(m)))
                saved_by_id[arr_id] = entry
            payload["frame_masks"][str(idx)] = saved_by_id[arr_id]

    fd, tmp_path = tempfile.mkstemp(dir=project_dir, prefix=".meteorloom_", suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_path, "w") as zf:
            zf.writestr(
                "session.json",
                json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            # Los PNG ya están comprimidos: ZIP_STORED evita recomprimir sin aportar ganancia
            for entry, png_bytes in png_entries:
                zf.writestr(entry, png_bytes, compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return True


def load_meteor_session(
    filepath: str,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], Dict[int, np.ndarray]]:
    """
    Carga una sesión de lluvia de meteoros (.meteorloom ZIP único o JSON legacy)
    y restaura candidatos, homografías y máscaras PNG asociadas.
    """
    abs_path = os.path.abspath(filepath)
    project_dir = os.path.dirname(abs_path)

    ref_mask: Optional[np.ndarray] = None
    frame_masks: Dict[int, np.ndarray] = {}

    if zipfile.is_zipfile(abs_path):
        from core.io_utils import read_zip_entry_limited

        with zipfile.ZipFile(abs_path, "r") as zf:
            if "session.json" not in zf.namelist():
                raise ValueError("El archivo .meteorloom no contiene un manifiesto session.json válido.")
            data = json.loads(
                read_zip_entry_limited(zf, "session.json", 64 * 1024 * 1024).decode("utf-8")
            )
            if data.get("session_type") != "meteors":
                raise ValueError("El archivo seleccionado no corresponde a una sesión de Lluvia de Meteoros.")
            ref_mask, frame_masks = _read_meteor_masks_from_zip(zf, data)
    else:
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("session_type") != "meteors":
            raise ValueError("El archivo seleccionado no corresponde a una sesión de Lluvia de Meteoros.")

        masks_zip = data.get("masks_zip", "")
        zip_path = _resolve_mask_path(masks_zip, project_dir) if masks_zip else None
        if zip_path and zipfile.is_zipfile(zip_path):
            with zipfile.ZipFile(zip_path, "r") as zf:
                ref_mask, frame_masks = _read_meteor_masks_from_zip(zf, data)
        else:
            ref_mask = _load_bw_mask_png(_resolve_mask_path(data.get("mask_path", ""), project_dir) or "")
            loaded_cache: Dict[str, Optional[np.ndarray]] = {}
            for k, rel_p in (data.get("frame_masks") or {}).items():
                resolved = _resolve_mask_path(rel_p, project_dir)
                if resolved:
                    if resolved not in loaded_cache:
                        loaded_cache[resolved] = _load_bw_mask_png(resolved)
                    if loaded_cache[resolved] is not None:
                        frame_masks[int(k)] = loaded_cache[resolved]

    candidates: List[MeteorCandidate] = []
    for raw_c in data.get("candidates", []):
        c_dict = dict(raw_c)
        if "bbox" in c_dict and c_dict["bbox"] is not None:
            c_dict["bbox"] = tuple(int(x) for x in c_dict["bbox"])
        for pt_key in ("start_pt", "end_pt", "reprojected_start", "reprojected_end"):
            if c_dict.get(pt_key) is not None:
                c_dict[pt_key] = (float(c_dict[pt_key][0]), float(c_dict[pt_key][1]))
        if "flux_boost" in c_dict and c_dict["flux_boost"] is not None:
            c_dict["flux_boost"] = float(np.clip(float(c_dict["flux_boost"]), 0.0, 10.0))
        candidates.append(MeteorCandidate(**c_dict))
    data["candidates"] = candidates

    homographies: Dict[int, Optional[np.ndarray]] = {}
    for k, v in (data.get("homographies") or {}).items():
        homographies[int(k)] = np.asarray(v, dtype=np.float32) if v is not None else None
    data["homographies"] = homographies

    if data.get("radiant_point") is not None:
        rp = data["radiant_point"]
        data["radiant_point"] = (float(rp[0]), float(rp[1]))

    data["astrometry"] = _deserialize_astrometry(data.get("astrometry"))

    return data, ref_mask, frame_masks

