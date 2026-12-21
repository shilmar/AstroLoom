"""Filtros coronales multiescala y radiales (NRGF, FNRGF, MGN, Steerable G2, Larson-Sekanina, SWAP, WOW, NAFE)."""
from typing import (
    Any,
    Dict,
    Optional,
    Tuple,
    Union,
)

import astroloom_rs
import cv2
import numpy as np

HAS_RUST = True
from core.eclipse.hdr import _smoothstep


def _filter_min_blob_size(mask: np.ndarray, min_pixels: int = 6) -> np.ndarray:
    """Conserva únicamente componentes conexas con al menos `min_pixels` píxeles."""
    if min_pixels <= 1 or not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask, dtype=bool)
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_pixels)
    return keep[labels]


def compute_inner_limit_map(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float,
    valid_mask: Optional[np.ndarray] = None,
    rim_share: float = 0.10,
    emission_share: float = 0.05,
) -> Dict[str, Any]:
    """
    Mapa de límite interno para filtros coronales (AEL 1.5.0 `inner_zones`):
    Clasifica desde los datos el borde blanco del limbo (white rim >= 10% sobre parábola de ln L),
    cromosfera y protuberancias (>= 5% de exceso no coronal en blobs >= 6 px) y perlas de Baily,
    devolviendo `core_mask`, `corona_support` y `clean_image` (con neblina H-alfa suavizada).
    Opera sobre una ROI acotada en torno al limbo para mantener latencia < 0.1s incluso en 24 MP.
    """
    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape[:2]
    is_rgb = img.ndim == 3 and img.shape[2] >= 3

    r_min = float(radius_min)
    r_scale = max(r_min / 440.0, 0.10)
    d_fit_lo = max(3.0, 16.0 * r_scale)
    d_fit_hi = max(14.0, 60.0 * r_scale)
    d_noise_lo = max(14.0, 60.0 * r_scale)
    d_noise_hi = max(32.0, 140.0 * r_scale)
    d_prom_max = max(35.0, 160.0 * r_scale)
    d_beads_max = max(10.0, 40.0 * r_scale)
    d_roi_max = max(d_fit_hi, d_noise_hi, d_prom_max, d_beads_max) + 2.0

    # 0. Recortar ROI estricta alrededor del limbo solar (evita calcular sobre 24 MP de cielo vacío)
    roi_rad = r_min + d_roi_max
    x0 = max(0, int(np.floor(float(center_x) - roi_rad)))
    x1 = min(w, int(np.ceil(float(center_x) + roi_rad)) + 1)
    y0 = max(0, int(np.floor(float(center_y) - roi_rad)))
    y1 = min(h, int(np.ceil(float(center_y) + roi_rad)) + 1)

    white_rim = np.zeros((h, w), dtype=bool)
    prominence_core = np.zeros((h, w), dtype=bool)
    beads = np.zeros((h, w), dtype=bool)
    cleaned_haze = np.zeros((h, w), dtype=bool)
    clean_image = np.ascontiguousarray(img.copy(), dtype=np.float32)

    if x1 <= x0 or y1 <= y0:
        domain_full = np.ones((h, w), dtype=bool)
        if valid_mask is not None:
            domain_full &= np.asarray(valid_mask, dtype=bool)
        return {
            "core_mask": ~domain_full,
            "corona_support": domain_full,
            "clean_image": clean_image,
            "white_rim": white_rim,
            "prominence_core": prominence_core,
            "beads": beads,
            "cleaned_haze": cleaned_haze,
        }

    rh, rw = y1 - y0, x1 - x0
    rcx = float(center_x) - x0
    rcy = float(center_y) - y0
    img_roi = img[y0:y1, x0:x1]
    lum_roi = (
        0.2126 * img_roi[..., 0] + 0.7152 * img_roi[..., 1] + 0.0722 * img_roi[..., 2]
        if is_rgb
        else img_roi
    ).astype(np.float32)

    yy = np.arange(rh, dtype=np.float32)[:, None]
    xx = np.arange(rw, dtype=np.float32)[None, :]
    dx_roi = xx - np.float32(rcx)
    dy_roi = yy - np.float32(rcy)
    r_roi = np.hypot(dx_roi, dy_roi)
    d_roi = r_roi - r_min

    domain_roi = d_roi >= 0.0
    if valid_mask is not None:
        domain_roi &= np.asarray(valid_mask[y0:y1, x0:x1], dtype=bool)

    theta_deg = (np.degrees(np.arctan2(dy_roi, dx_roi)) + 360.0) % 360.0

    # 1 y 3. Borde blanco del limbo + medianas de arco para perlas de Baily en Rust
    rim_thresh = float(np.log(1.0 + max(rim_share, 0.01)))
    white_rim_roi, arc_med_roi = astroloom_rs.compute_rim_and_bead_medians_rs(
        np.ascontiguousarray(lum_roi, dtype=np.float32),
        np.ascontiguousarray(d_roi, dtype=np.float32),
        np.ascontiguousarray(theta_deg, dtype=np.float32),
        np.ascontiguousarray(domain_roi, dtype=bool),
        float(d_fit_lo),
        float(d_fit_hi),
        float(d_beads_max),
        float(rim_thresh),
    )

    # 2. Color de la corona, núcleo de protuberancias/cromosfera y limpieza de neblina H-alfa
    prom_core_roi = np.zeros((rh, rw), dtype=bool)
    cleaned_haze_roi = np.zeros((rh, rw), dtype=bool)
    ex_bg = None
    sigma_bg = 0.05

    if is_rgb:
        r_ch = img_roi[..., 0]
        g_ch = img_roi[..., 1]
        b_ch = img_roi[..., 2]
        pos_rgb = domain_roi & (r_ch > 1e-6) & (g_ch > 1e-6) & (b_ch > 1e-6)
        sec10 = np.clip((theta_deg * 0.1).astype(np.int32), 0, 35)

        ln_rg = np.where(pos_rgb, np.log(np.maximum(r_ch, 1e-6) / np.maximum(g_ch, 1e-6)), 0.0)
        ln_bg = np.where(pos_rgb, np.log(np.maximum(b_ch, 1e-6) / np.maximum(g_ch, 1e-6)), 0.0)

        color_band = pos_rgb & (d_roi >= d_fit_lo) & (d_roi <= d_fit_hi)
        ys_cb, xs_cb = np.where(color_band)
        if ys_cb.size > 0:
            rg_cb = ln_rg[ys_cb, xs_cb]
            bg_cb = ln_bg[ys_cb, xs_cb]
            s_cb = sec10[ys_cb, xs_cb]
            global_rg = float(np.percentile(rg_cb, 25))
            global_bg = float(np.median(bg_cb))
            rg_ref = np.full(36, global_rg, dtype=np.float32)
            bg_ref = np.full(36, global_bg, dtype=np.float32)
            ord_cb = np.argsort(s_cb, kind="mergesort")
            cb_bounds = np.searchsorted(s_cb[ord_cb], np.arange(37))
            rg_cb_s = rg_cb[ord_cb]
            bg_cb_s = bg_cb[ord_cb]
            for s in range(36):
                ca, cb = int(cb_bounds[s]), int(cb_bounds[s + 1])
                if cb - ca >= 10:
                    rg_ref[s] = float(np.percentile(rg_cb_s[ca:cb], 25))
                    bg_ref[s] = float(np.median(bg_cb_s[ca:cb]))
        else:
            rg_ref = np.zeros(36, dtype=np.float32)
            bg_ref = np.zeros(36, dtype=np.float32)

        rg_ref_map = rg_ref[sec10]
        bg_ref_map = bg_ref[sec10]

        noise_band = pos_rgb & (d_roi >= d_noise_lo) & (d_roi <= d_noise_hi)
        if np.sum(noise_band) < 30:
            noise_band = pos_rgb & (d_roi >= d_fit_lo) & (d_roi <= d_prom_max)
        if np.sum(noise_band) >= 10:
            dep_rg = ln_rg[noise_band] - rg_ref_map[noise_band]
            dep_bg = ln_bg[noise_band] - bg_ref_map[noise_band]
            sigma_rg = max(float(1.4826 * np.median(np.abs(dep_rg - np.median(dep_rg)))), 0.02)
            sigma_bg = max(float(1.4826 * np.median(np.abs(dep_bg - np.median(dep_bg)))), 0.02)
        else:
            sigma_rg = 0.05
            sigma_bg = 0.05

        prom_zone = pos_rgb & (d_roi <= d_prom_max)
        ex_rg = ln_rg - rg_ref_map
        ex_bg = ln_bg - bg_ref_map

        detected_em = _filter_min_blob_size(prom_zone & (ex_rg > 5.0 * sigma_rg), min_pixels=6)

        r_cor = g_ch * np.exp(rg_ref_map)
        b_cor = g_ch * np.exp(bg_ref_map)
        total_light = np.maximum(r_ch + g_ch + b_ch, 1e-7)
        non_cor_share = (np.maximum(0.0, r_ch - r_cor) + np.maximum(0.0, b_ch - b_cor)) / total_light

        prom_core_roi = _filter_min_blob_size(
            detected_em & (non_cor_share >= float(emission_share)),
            min_pixels=6,
        )
        cleaned_haze_roi = detected_em & (~prom_core_roi)
        if np.any(cleaned_haze_roi):
            clean_image[y0:y1, x0:x1, 0] = np.where(cleaned_haze_roi, np.minimum(r_ch, r_cor), r_ch)
            clean_image[y0:y1, x0:x1, 2] = np.where(cleaned_haze_roi, np.minimum(b_ch, b_cor), b_ch)

    # 3. Perlas de Baily usando las medianas de arco calculadas en Rust
    beads_roi = np.zeros((rh, rw), dtype=bool)
    beads_zone = domain_roi & (d_roi <= d_beads_max)
    if np.any(beads_zone):
        bead_bright = beads_zone & (lum_roi >= 3.0 * np.maximum(arc_med_roi, 1e-6)) & (lum_roi > 1e-4)
        if is_rgb and ex_bg is not None:
            bead_blue = beads_zone & (ex_bg > 5.0 * sigma_bg)
            beads_roi = bead_bright | bead_blue
        else:
            beads_roi = bead_bright

    white_rim[y0:y1, x0:x1] = white_rim_roi
    prominence_core[y0:y1, x0:x1] = prom_core_roi
    beads[y0:y1, x0:x1] = beads_roi
    cleaned_haze[y0:y1, x0:x1] = cleaned_haze_roi

    core_mask = np.ones((h, w), dtype=bool)
    core_mask[y0:y1, x0:x1] = (~domain_roi) | white_rim_roi | prom_core_roi | beads_roi
    # Fuera de la ROI (cielo exterior), solo es core lo que sea inválido en valid_mask
    if valid_mask is not None:
        vm_full = np.asarray(valid_mask, dtype=bool)
        outside_core = ~vm_full
    else:
        outside_core = np.zeros((h, w), dtype=bool)
    # Distancias fuera de la ROI tienen d > d_roi_max > 0 -> no son parte del limbo interior
    core_mask[:y0, :] = outside_core[:y0, :]
    core_mask[y1:, :] = outside_core[y1:, :]
    core_mask[y0:y1, :x0] = outside_core[y0:y1, :x0]
    core_mask[y0:y1, x1:] = outside_core[y0:y1, x1:]

    corona_support = ~core_mask
    if valid_mask is not None:
        corona_support &= np.asarray(valid_mask, dtype=bool)

    return {
        "core_mask": core_mask,
        "corona_support": corona_support,
        "clean_image": clean_image,
        "white_rim": white_rim,
        "prominence_core": prominence_core,
        "beads": beads,
        "cleaned_haze": cleaned_haze,
    }


def display_detail_rings(
    detail: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    center_x: float = 0.0,
    center_y: float = 0.0,
    width_px: float = 2.0,
    min_count: int = 50,
    smooth_bins: int = 3,
    noise_floor: float = 1e-5,
    return_info: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Normaliza y mapea el detalle firmado mediante nivel y dispersión medidos anillo por
    anillo en torno al centro solar.

    1. Calcula mediana y 1.4826·MAD en anillos de ancho width_px (mínimo min_count píxeles).
    2. Suaviza perfiles radiales sobre smooth_bins anillos consecutivos para eliminar escalonamiento.
    3. Interpola linealmente continuo en r y aplica mapeo sigmoidal:
       0.5 + 0.5 * tanh((detail - level(r)) / (2.5 * spread(r)))
    4. Evita que la corona interna se sature a blanco/negro puro al tiempo que conserva
       contraste uniforme a través de todo el radio solar.
    """
    det = np.asarray(detail, dtype=np.float32)
    if det.ndim == 3:
        out = np.empty_like(det)
        for c in range(det.shape[2]):
            out[..., c] = display_detail_rings(
                det[..., c],
                valid_mask=valid_mask,
                center_x=center_x,
                center_y=center_y,
                width_px=width_px,
                min_count=min_count,
                smooth_bins=smooth_bins,
                noise_floor=noise_floor,
                return_info=False
            )
        if return_info:
            return out, {"display": "level and spread per ring (3D)", "ring_width_px": width_px}
        return out

    det_c = np.ascontiguousarray(det, dtype=np.float32)
    mask_c = np.ascontiguousarray(valid_mask.astype(bool)) if valid_mask is not None else None
    res = np.asarray(astroloom_rs.display_detail_rings_rs(
        det_c,
        mask_c,
        float(center_x),
        float(center_y),
        float(width_px),
        int(min_count),
        int(smooth_bins),
        float(noise_floor)
    ), dtype=np.float32)
    if return_info:
        return res, {"display": "level and spread per ring (Rust)", "ring_width_px": width_px}
    return res


def apply_nrgf(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    bin_px: float = 1.0,
    robust: bool = True,
    blend_ratio: float = 0.55,
    radius_min: float = 10.0,
    radius_max_factor: float = 3.5,
    use_detail_rings: bool = False,
    partial_annuli: str = "observed",
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Normalized Radial Gradient Filter (NRGF) con compuerta radial (Radial Gate),
    interpolación radial subpíxel continua y modulación de amplio rango dinámico para
    el máximo estiramiento y contraste de los filamentos coronales ("hilos").

    1. Modela perfiles de brillo radial mediano mu(r) y dispersión sigma(r).
    2. Suaviza e interpola linealmente de forma continua para erradicar cualquier
       escalonamiento o bandas concéntricas.
    3. Detalle normalizado (I - mu) / sigma filtrado bilateralmente (preserva filamentos
       coherentes y anula el ruido de píxel suelto).
    4. Compuerta radial suave que desvanece la modulación a 0.0 hacia radius_max_factor,
       manteniendo el cielo exterior negro aterciopelado y limpio al 100%.
    5. Opcional: normalización anular por anillos (use_detail_rings) para
       evitar saturación a blanco o negro en la corona interna.
    6. Opcional: encadenamiento de sectores angulares (partial_annuli='chain')
       para eliminar saltos en el limbo o recortes de sensor cuando la Luna está descentrada.
    """
    if partial_annuli not in ("observed", "chain"):
        raise ValueError("partial_annuli debe ser 'observed' o 'chain'")

    img_c = np.ascontiguousarray(image, dtype=np.float32)
    if img_c.ndim == 3:
        lum = 0.2126 * img_c[..., 0] + 0.7152 * img_c[..., 1] + 0.0722 * img_c[..., 2]
    else:
        lum = img_c
    lum_c = np.ascontiguousarray(lum, dtype=np.float32)
    vm_c = np.ascontiguousarray(valid_mask, dtype=bool) if valid_mask is not None else None
    raw_detail, sigma_prof, sky_noise = astroloom_rs.compute_nrgf_profiles_and_detail_rs(
        lum_c,
        float(center_x),
        float(center_y),
        float(radius_min),
        float(radius_max_factor),
        bool(robust),
        partial_annuli=partial_annuli,
        valid_mask=vm_c,
    )
    clean_detail = cv2.bilateralFilter(raw_detail, d=7, sigmaColor=0.35, sigmaSpace=4.0)
    if use_detail_rings:
        h_im, w_im = lum.shape[:2]
        y_coords = np.arange(h_im, dtype=np.float32)[:, None]
        x_coords = np.arange(w_im, dtype=np.float32)[None, :]
        disk_mask = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y)) >= float(radius_min)
        if vm_c is not None:
            disk_mask &= vm_c
        rings_norm = display_detail_rings(
            clean_detail,
            valid_mask=disk_mask,
            center_x=float(center_x),
            center_y=float(center_y)
        )
        clean_detail = (rings_norm - 0.5) * 5.0

    return np.asarray(astroloom_rs.apply_nrgf_continuous_rs(
        img_c, clean_detail, sigma_prof, float(sky_noise),
        float(center_x), float(center_y), float(radius_min), float(radius_max_factor), float(blend_ratio)
    ), dtype=np.float32)


def apply_fnrgf(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    fourier_order: int = 4,
    bin_px: float = 1.0,
    robust: bool = True,
    blend_ratio: float = 0.55,
    radius_min: float = 10.0,
    radius_max_factor: float = 3.5,
    use_detail_rings: bool = False,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Fourier Normalizing Radial Graded Filter (FNRGF) (Druckmüllerová, Morgan & Habbal 2011).
    Modela la variación azimutal suave de los streamers y agujeros coronales mediante
    descomposición espectral angular ortogonal libre del efecto de cuadrícula cartesiana:
        B(r, theta) = a0(r) + sum_{k=1}^N [ ak(r) cos(k theta) + bk(r) sin(k theta) ]

    A diferencia de una integración continua sobre píxeles cartesianos (que resuena con la 
    simetría cuádruple de la rejilla cuadrada del sensor creando cruces espurias a 45°),
    este método muestrea la corona en M sectores angulares equiespaciados uniformemente,
    garantizando ortogonalidad trigonométrica exacta y modulando el detalle de filamentos
    de forma relativa para preservar intacto el fondo estelar y la estructura global.
    """
    if image is None:
        return None

    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape[:2]

    # 1. Coordenadas polares para compuerta radial y máscara de disco
    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y))

    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()
    lum = np.ascontiguousarray(lum, dtype=np.float32)

    r_min = max(float(radius_min), 1.0)
    r_max = r_min * max(1.2, float(radius_max_factor))
    vm_c = np.ascontiguousarray(valid_mask, dtype=bool) if valid_mask is not None else None
    disk_mask = r_map >= r_min
    if vm_c is not None:
        disk_mask = disk_mask & vm_c

    # 2-5. Núcleo FNRGF en Rust (sectores angulares, Fourier azimutal, sigma(r) y raw_detail)
    raw_detail, sigma_map, sky_noise = astroloom_rs.compute_fnrgf_detail_rs(
        lum,
        float(center_x),
        float(center_y),
        int(fourier_order),
        float(bin_px),
        float(r_min),
        float(radius_max_factor),
        vm_c,
    )
    clean_detail = cv2.bilateralFilter(raw_detail, d=7, sigmaColor=0.35, sigmaSpace=4.0)

    if use_detail_rings:
        rings_norm = display_detail_rings(
            clean_detail,
            valid_mask=disk_mask,
            center_x=float(center_x),
            center_y=float(center_y)
        )
        detail_factor = np.tanh((rings_norm - 0.5) * 3.0)
    else:
        detail_factor = np.tanh(clean_detail / 2.0)

    # 6. Compuerta radial suave y modulación fotométrica relativa
    gate_start = r_min * (1.0 + (float(radius_max_factor) - 1.0) * 0.70)
    t = np.clip((r_map - gate_start) / max(r_max - gate_start, 1.0), 0.0, 1.0)
    radial_gate = 1.0 - (t * t * (3.0 - 2.0 * t))
    radial_gate = np.where(r_map > r_max, 0.0, radial_gate)

    snr_factor = np.clip((sigma_map - 1.2 * sky_noise) / (sigma_map + 1e-6), 0.0, 1.0)
    blend = float(np.clip(blend_ratio, 0.0, 1.0))
    mod_strength = blend * radial_gate * snr_factor

    # Modo científico 100% mapa de contraste FNRGF
    if blend >= 0.98:
        map_fnrgf = np.clip(0.5 + 0.5 * detail_factor, 0.0, 1.0)
        map_fnrgf = np.where(disk_mask, map_fnrgf, 0.0).astype(np.float32)
        if img.ndim == 3:
            return np.repeat(map_fnrgf[..., None], 3, axis=2)
        return map_fnrgf

    # Modo fotográfico (realce relativo sin black-clipping ni alteración del fondo)
    new_lum = lum * (1.0 + 0.80 * detail_factor * mod_strength)
    new_lum = np.clip(new_lum, 0.0, 1.0)
    new_lum = np.where(disk_mask, new_lum, 0.0).astype(np.float32)

    # 7. Recomposición cromática lineal exacta
    if img.ndim == 3:
        ratio = np.divide(new_lum, np.maximum(lum, 1e-4), out=np.zeros_like(lum), where=lum > 1e-6)
        ratio = np.clip(ratio, 0.0, 4.0)
        result = img * ratio[..., None]
        result = np.where(disk_mask[..., None], result, 0.0)
    else:
        result = new_lum

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def apply_mgn(
    image: np.ndarray,
    sigmas: Tuple[float, ...] = (1.5, 3.0, 6.0, 12.0, 24.0, 48.0),
    k: float = 0.70,
    gamma: float = 2.8,
    blend_ratio: float = 0.50,
    noise_floor: float = 0.003,
    chroma_denoise_sigma: float = 16.0,
    lunar_mask_params: Optional[Tuple[float, float, float]] = None,
    edges: str = "unbiased",
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Multi-scale Gaussian Normalization (MGN - Morgan & Druckmüller 2014) con preservación
    de la corona exterior, denoise cromático local y protección de protuberancias en el limbo.
    Con edges='unbiased' (AEL 1.5.0) sustituye la media simple por ajuste polinómico local de orden 2
    junto a los bordes de la máscara para reducir halos junto al limbo lunar.
    """
    if edges not in ("unbiased", "classic"):
        raise ValueError("edges debe ser 'unbiased' o 'classic'")
    img = np.asarray(image, dtype=np.float32)
    img_c = np.ascontiguousarray(img, dtype=np.float32)
    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()
    lum_c = np.ascontiguousarray(lum, dtype=np.float32)
    h, w = lum_c.shape[:2]

    if lunar_mask_params is not None:
        mcx, mcy, mr = lunar_mask_params
        m_bool = astroloom_rs.create_lunar_mask_rs(h, w, float(mcx), float(mcy), float(mr - 2.5))
    else:
        m_bool = np.ones((h, w), dtype=bool)
    if valid_mask is not None:
        m_bool = np.ascontiguousarray(m_bool & np.asarray(valid_mask, dtype=bool))

    m_f32 = m_bool.astype(np.float32)
    masked_lum = np.where(m_bool, lum_c, 0.0).astype(np.float32)
    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0

    # Invarianza de escala: calcula data_scale y normaliza lum para gamma
    valid_lum = lum_c[m_bool] if np.any(m_bool) else lum_c
    if valid_lum.size > 0:
        min_v = float(np.min(valid_lum))
        max_v = float(np.max(valid_lum))
        data_scale = (max_v - min_v) if (max_v - min_v) > 1e-12 else 1.0
    else:
        min_v = 0.0
        data_scale = 1.0

    norm_lum = np.clip((lum_c - min_v) / data_scale, 0.0, 1.0).astype(np.float32)

    use_local_fit = edges == "unbiased"
    for s in sigmas:
        s_val = float(s)
        num = cv2.GaussianBlur(masked_lum, (0, 0), s_val)
        den = cv2.GaussianBlur(m_f32, (0, 0), s_val)
        mu_map = (
            np.asarray(astroloom_rs.local_fit_mean_order2_rs(lum_c, m_bool, num, den, s_val), dtype=np.float32)
            if use_local_fit
            else None
        )
        d_sq = astroloom_rs.compute_mgn_diff_sq_rs(lum_c, m_bool, num, den, mu_map=mu_map)
        num_v = cv2.GaussianBlur(d_sq, (0, 0), s_val)
        astroloom_rs.combine_mgn_scales_rs(
            acc, lum_c, num, den, num_v, m_bool, float(k), float(noise_floor), float(data_scale), mu_map=mu_map
        )
        total_w += 1.0

    mgn_lum = np.asarray(astroloom_rs.finalize_mgn_lum_rs(
        acc, float(total_w), norm_lum, float(gamma), float(blend_ratio),
        m_bool if lunar_mask_params is not None else None
    ), dtype=np.float32)

    if img.ndim == 3:
        scaled_rgb, chroma = astroloom_rs.compute_mgn_scaled_and_chroma_rs(
            img_c, mgn_lum, lum_c, float(noise_floor)
        )
        if chroma_denoise_sigma > 0.5:
            chroma_smooth = cv2.GaussianBlur(chroma, (0, 0), float(chroma_denoise_sigma))
            denoised_rgb = np.clip(chroma_smooth * mgn_lum[..., None], 0.0, 1.0)
            if lunar_mask_params is not None:
                mcx, mcy, mr = lunar_mask_params
                prom_mask = astroloom_rs.compute_mgn_prominence_mask_rs(
                    scaled_rgb, float(mcx), float(mcy), float(mr * 1.35)
                )
                prom_w = cv2.GaussianBlur(prom_mask, (0, 0), 2.0)
                result = astroloom_rs.blend_mgn_prominences_and_mask_rs(
                    scaled_rgb, denoised_rgb, prom_w, m_bool
                )
            else:
                result = denoised_rgb
        else:
            result = scaled_rgb
            if lunar_mask_params is not None:
                result = np.where(m_bool[..., None], result, 0.0)
    else:
        result = mgn_lum

    return np.asarray(result, dtype=np.float32)


def apply_coronal_highpass(
    image: np.ndarray,
    strength: float = 0.5,
    radius: int = 5,
    radius_min: float = 10.0,
    center_x: float = 0.0,
    center_y: float = 0.0,
    radius_max_factor: float = 2.6,
    use_detail_rings: bool = False,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Realza los filamentos finos mediante filtro de detalle bilateral enmascarado
    dentro de la zona coronal activa para evitar cualquier elevación de ruido en el fondo.
    Soporta normalización por anillos (use_detail_rings) para evitar quemado.
    """
    if strength <= 0.01:
        return image.copy()

    img = np.clip(image, 0.0, 1.0).astype(np.float32)
    h, w = img.shape[:2]
    k = max(3, int(radius) | 1)
    smooth = cv2.bilateralFilter(img, d=k, sigmaColor=0.15, sigmaSpace=k * 1.5)
    detail = img - smooth

    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y))

    r_max = radius_min * max(1.2, float(radius_max_factor))
    gate = (1.0 - _smoothstep(r_map, r_max * 0.8, r_max)) * _smoothstep(r_map, radius_min * 0.95, radius_min * 1.05)
    vm_b = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else None
    if vm_b is not None:
        gate = np.where(vm_b, gate, 0.0)

    if img.ndim == 3:
        gate = gate[..., None]

    if use_detail_rings:
        disk_valid = (r_map >= radius_min * 0.95) & (r_map <= r_max)
        if vm_b is not None:
            disk_valid &= vm_b
        rings_norm = display_detail_rings(detail, valid_mask=disk_valid, center_x=center_x, center_y=center_y)
        norm_detail = (rings_norm - 0.5) * 2.0
        enhanced = img + (norm_detail * float(strength) * gate)
    else:
        enhanced = img + (detail * float(strength) * gate)

    return np.clip(enhanced, 0.0, 1.0).astype(np.float32)


def compute_red_excess_mask(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float,
    radius_max: Optional[float] = None,
    threshold_ratio: float = 1.12,
    dilation_px: int = 6
) -> np.ndarray:
    """
    Detecta protuberancias H-alfa en el limbo solar midiendo el exceso del cociente R/G
    anillo por anillo para evitar artefactos en gradiente rotacional.
    Aplica dilatación elíptica para cubrir el penacho de emisión y evitar réplicas oscuras.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] < 3:
        h, w = img.shape[:2]
        return np.zeros((h, w), dtype=bool)

    h, w = img.shape[:2]
    r_min = max(float(radius_min), 1.0)
    r_max = float(radius_max) if radius_max is not None else (r_min * 1.4)
    r_max = max(r_max, r_min + 1.0)

    rgb_c = np.ascontiguousarray(img[..., :3], dtype=np.float32)
    raw_mask = np.asarray(astroloom_rs.compute_red_excess_mask_rs(
        rgb_c, float(center_x), float(center_y), r_min, r_max, float(threshold_ratio)
    ), dtype=bool)

    if dilation_px > 0 and np.any(raw_mask):
        ksize = 2 * int(dilation_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_DILATE, kernel)
        return dilated.astype(bool)

    return raw_mask


def apply_steerable_g2(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float = 10.0,
    sigmas: Tuple[float, ...] = (1.5, 3.0, 6.0, 12.0),
    blend_ratio: float = 0.50,
    radius_max_factor: float = 3.5,
    use_detail_rings: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Filtro de segunda derivada orientable analítica (Freeman & Adelson 1991)
    guiado por el tensor de estructura local (Weickert 1999).
    Sigue arcos magnéticos y bucles cerrados cerca del limbo y streamers curvados
    con máxima resolución y menos del 50% del grano aleatorio respecto a ACHF.
    """
    img_raw = np.maximum(np.asarray(image, dtype=np.float32), 0.0)
    hdr_scale = max(1.0, float(np.max(img_raw))) if img_raw.size > 0 else 1.0
    img = (img_raw / hdr_scale) if hdr_scale > 1.0 else img_raw
    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()

    h, w = lum.shape[:2]
    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y))

    r_max = radius_min * max(1.2, float(radius_max_factor))
    radial_gate = (1.0 - _smoothstep(r_map, r_max * 0.8, r_max)) * _smoothstep(r_map, radius_min * 0.95, radius_min * 1.05)
    valid_mask_local = (r_map >= radius_min * 0.95) & (r_map <= r_max)
    if valid_mask is not None:
        vm_b = np.asarray(valid_mask, dtype=bool)
        valid_mask_local &= vm_b
        radial_gate = np.where(vm_b, radial_gate, 0.0)

    acc = np.zeros((h, w), dtype=np.float32)
    lum_c = np.ascontiguousarray(lum, dtype=np.float32)

    for s in sigmas:
        s_val = float(s)
        rho = s_val * 2.0

        blur = cv2.GaussianBlur(lum_c, (0, 0), s_val)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

        hxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3)
        hyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3)
        hxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3)

        j11 = cv2.GaussianBlur(gx * gx, (0, 0), rho)
        j22 = cv2.GaussianBlur(gy * gy, (0, 0), rho)
        j12 = cv2.GaussianBlur(gx * gy, (0, 0), rho)

        scale_weight = s_val

        astroloom_rs.accumulate_steerable_g2_rs(
            acc,
            np.ascontiguousarray(hxx, dtype=np.float32),
            np.ascontiguousarray(hyy, dtype=np.float32),
            np.ascontiguousarray(hxy, dtype=np.float32),
            np.ascontiguousarray(j11, dtype=np.float32),
            np.ascontiguousarray(j22, dtype=np.float32),
            np.ascontiguousarray(j12, dtype=np.float32),
            float(scale_weight)
        )

    total_w = sum(sigmas) if sigmas else 1.0
    acc /= max(total_w, 1e-6)

    if use_detail_rings:
        rings_norm = display_detail_rings(
            acc,
            valid_mask=valid_mask_local,
            center_x=center_x,
            center_y=center_y
        )
        clipped_detail = (rings_norm - 0.5) * 2.0
    else:
        s0 = float(np.std(acc[valid_mask_local])) if np.any(valid_mask_local) else 1.0
        clipped_detail = np.tanh(acc / max(s0 * 2.0, 1e-5))

    streamer_mod = clipped_detail * radial_gate * float(np.clip(blend_ratio, 0.0, 1.0))
    # Margen dinámico bilateral: headroom superior para altas luces y headroom inferior
    # proporcional a la luminancia local para evitar clipping destructivo a negro (black clipping)
    upper = np.maximum(1.0 - lum, 0.0)
    lower = np.maximum(lum, 0.0)
    mod_pos = streamer_mod * (0.4 + 0.6 * np.sqrt(upper))
    mod_neg = streamer_mod * lower * (0.3 + 0.7 * np.sqrt(lower))
    final_mod = np.where(streamer_mod > 0, mod_pos, mod_neg)

    new_lum = np.clip(lum + final_mod, 0.0, 1.0)
    new_lum = np.where(r_map >= (radius_min - 2.5), new_lum, 0.0).astype(np.float32)

    if img.ndim == 3:
        ratio = np.divide(new_lum, np.maximum(lum, 1e-4), out=np.zeros_like(lum), where=lum > 1e-6)
        ratio = np.clip(ratio, 0.0, 4.0)
        result = img * ratio[..., None]
        result = np.where((r_map >= (radius_min - 2.5))[..., None], result, 0.0)
    else:
        result = new_lum

    out = np.clip(result, 0.0, 1.0)
    if hdr_scale > 1.0:
        out = out * hdr_scale
    return out.astype(np.float32)


def apply_larson_sekanina(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    delta_theta_deg: float = 1.0,
    blend_ratio: float = 0.50,
    protect_prominences: bool = True,
    radius_min: float = 10.0,
    radius_max_factor: float = 3.5,
    use_detail_rings: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Filtro de gradiente rotacional de Larson–Sekanina (1984) evaluado con interpolación
    cúbica de Keys exacta (a = -0.5) y máscara de protección de protuberancias H-alfa.
    Realza estructuras angulares tenues, chorros y filamentos sin copias fantasma oscuras.
    """
    img_raw = np.maximum(np.asarray(image, dtype=np.float32), 0.0)
    h, w = img_raw.shape[:2]
    vm_bool = None
    if valid_mask is not None:
        vm_bool = np.asarray(valid_mask, dtype=bool)
        if vm_bool.shape != (h, w):
            raise ValueError("valid_mask no coincide con las dimensiones de la imagen")
    scale_src = img_raw[vm_bool] if (vm_bool is not None and np.any(vm_bool)) else img_raw
    hdr_scale = max(1.0, float(np.max(scale_src))) if scale_src.size > 0 else 1.0
    img = (img_raw / hdr_scale) if hdr_scale > 1.0 else img_raw
    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()

    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y))

    prom_mask = None
    if protect_prominences and img.ndim == 3 and img.shape[2] >= 3:
        prom_mask = compute_red_excess_mask(
            img, center_x, center_y, radius_min=radius_min, radius_max=radius_min * 1.4
        )

    def _masked_blur(src: np.ndarray, sigma: float) -> np.ndarray:
        if vm_bool is None:
            return cv2.GaussianBlur(src, (0, 0), sigma)
        w_f = vm_bool.astype(np.float32)
        num = cv2.GaussianBlur(src * w_f, (0, 0), sigma)
        den = cv2.GaussianBlur(w_f, (0, 0), sigma)
        return np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(src), where=den > 1e-6)

    # Suavizado gaussiano multiescala según SNR radial (Larson & Sekanina 1984)
    # Suprime el ruido de disparo y fluctuaciones estocásticas que causan speckles, islas y huecos oscuros
    r_norm = r_map / max(float(radius_min), 1.0)
    g1 = _masked_blur(lum, 1.0)
    g2 = _masked_blur(lum, 2.5)
    w_g = np.clip((r_norm - 1.2) / 1.5, 0.0, 1.0)
    lum_eval = (g1 * (1.0 - w_g) + g2 * w_g).astype(np.float32)

    lum_c = np.ascontiguousarray(lum_eval, dtype=np.float32)
    excl_mask = prom_mask
    if vm_bool is not None:
        excl_mask = (~vm_bool) if excl_mask is None else (excl_mask | (~vm_bool))
    mask_c = np.ascontiguousarray(excl_mask, dtype=bool) if excl_mask is not None else None
    ls = np.asarray(astroloom_rs.compute_larson_sekanina_rs(
        lum_c,
        float(center_x),
        float(center_y),
        float(delta_theta_deg),
        float(radius_min),
        mask_c,
        1e-4
    ), dtype=np.float32)

    r_max = radius_min * max(1.2, float(radius_max_factor))
    radial_gate = (1.0 - _smoothstep(r_map, r_max * 0.8, r_max)) * _smoothstep(r_map, radius_min * 0.95, radius_min * 1.05)
    valid_mask_local = (r_map >= radius_min * 0.95) & (r_map <= r_max)
    if excl_mask is not None:
        valid_mask_local = valid_mask_local & (~excl_mask)

    if use_detail_rings:
        rings_norm = display_detail_rings(
            ls,
            valid_mask=valid_mask_local,
            center_x=center_x,
            center_y=center_y
        )
        clipped_detail = (rings_norm - 0.5) * 2.0
    else:
        s0 = float(np.std(ls[valid_mask_local])) if np.any(valid_mask_local) else 1.0
        clipped_detail = np.tanh(ls / max(s0 * 2.0, 1e-5))

    # Realce asimétrico de crestas (Larson-Sekanina): destaca filamentos y chorros
    # coronales positivos sin sustraer luz destructiva de valles, cavidades o absorciones de nubes
    pos_detail = np.maximum(clipped_detail, 0.0)
    streamer_mod = pos_detail * radial_gate * float(np.clip(blend_ratio, 0.0, 1.0))
    upper = np.maximum(1.0 - lum, 0.0)
    final_mod = streamer_mod * (0.4 + 0.6 * np.sqrt(upper))

    # Compensación de déficit azimutal (nubes y valles difusos): evita colapso a mancha oscura frente a filamentos
    bg_env = _masked_blur(lum, max(float(radius_min) * 0.10, 25.0))
    cloud_deficit = np.maximum(bg_env - lum, 0.0) * radial_gate
    lum_base = lum + 0.50 * cloud_deficit

    new_lum = np.clip(lum_base + final_mod, 0.0, 1.0)
    new_lum[r_map < radius_min] = 0.0

    if img.ndim == 3:
        ratio = np.divide(new_lum, np.maximum(lum, 1e-4), out=np.zeros_like(lum), where=lum > 1e-6)
        ratio = np.clip(ratio, 0.0, 4.0)
        result = img * ratio[..., None]
        result[r_map < radius_min] = 0.0
    else:
        result = new_lum

    out = np.clip(result, 0.0, 1.0)
    if hdr_scale > 1.0:
        out = out * hdr_scale
    return out.astype(np.float32)


def apply_swap_filter(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float = 10.0,
    window_deg: float = 15.0,
    c0: float = 0.75,
    blend_ratio: float = 1.0,
    radius_max_factor: float = 3.5
) -> np.ndarray:
    """
    Filtro de compresión angular y radial SWAP (Seaton et al. 2023, Solar Physics / PROBA2).
    Genera una representación global de alto contraste de la corona solar idéntica a la de
    observatorios espaciales solares, comprimiendo simultáneamente bucles internos y streamers externos.
    """
    img_raw = np.maximum(np.asarray(image, dtype=np.float32), 0.0)
    hdr_scale = max(1.0, float(np.max(img_raw))) if img_raw.size > 0 else 1.0
    img = (img_raw / hdr_scale) if hdr_scale > 1.0 else img_raw
    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()

    h, w = lum.shape[:2]
    max_r = int(np.hypot(max(center_x, w - center_x), max(center_y, h - center_y))) + 2
    n_theta = 1440

    # 1. Mapeo a coordenadas polares (r, theta)
    # cv2.warpPolar con dsize=(max_r, n_theta) asigna cols -> r y rows -> theta.
    # Al transponer (.T), la matriz polar queda con shape (max_r, n_theta)
    # donde las filas corresponden al radio r y las columnas al ángulo theta.
    dst_polar = np.zeros((n_theta, max_r), dtype=np.float32)
    raw_polar = cv2.warpPolar(lum, (max_r, n_theta), (center_x, center_y), max_r, cv2.WARP_POLAR_LINEAR, dst=dst_polar)
    polar = np.nan_to_num(raw_polar.T, copy=False)

    # 2. Mediana móvil a lo largo de theta (columnas) para cada círculo de radio r (filas)
    win = int(round(2.0 * window_deg / 360.0 * n_theta))
    if win % 2 == 0:
        win += 1
    win = max(win, 3)

    polar_c = np.ascontiguousarray(polar, dtype=np.float32)
    f_polar = np.asarray(astroloom_rs.polar_circular_median_filter_rs(polar_c, win), dtype=np.float32)

    # 3. Remapeo inverso a coordenadas cartesianas y suavizado cartesiano (sigma = 4.0 px)
    # f_polar.T tiene shape (n_theta, max_r) como espera WARP_INVERSE_MAP
    dst_cart = np.zeros((h, w), dtype=np.float32)
    cart_f = cv2.warpPolar(np.ascontiguousarray(f_polar.T), (w, h), (center_x, center_y), max_r, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP, dst=dst_cart)
    cart_f = np.nan_to_num(cart_f, copy=False)
    f_bg = cv2.GaussianBlur(cart_f, (0, 0), 4.0)

    # 4. Potencia reducida I / (F + t0)^c0 y compuerta radial continua
    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y))
    mask_solar = (r_map >= max(radius_min - 2.5, 0.0))

    r_max = radius_min * max(1.2, float(radius_max_factor))
    gate_start = radius_min * (1.0 + (float(radius_max_factor) - 1.0) * 0.75)
    t = np.clip((r_map - gate_start) / max(r_max - gate_start, 1.0), 0.0, 1.0)
    radial_gate = 1.0 - (t * t * (3.0 - 2.0 * t))
    radial_gate = np.where(r_map > r_max, 0.0, radial_gate)

    corona_mask = mask_solar & (r_map <= r_max)
    valid_f = f_bg[corona_mask & (f_bg > 0)]
    t0 = float(np.median(valid_f)) if valid_f.size > 0 else 1e-4

    denom = np.power(np.maximum(f_bg + t0, 1e-6), float(c0))
    i_swap = np.where(mask_solar, lum / denom, 0.0).astype(np.float32)

    # 5. Normalización de alto contraste y transición suave hacia el cielo exterior
    c_vals = i_swap[corona_mask & (i_swap > 0)]
    if c_vals.size > 10:
        p_low = float(np.percentile(c_vals, 2.0))
        p_high = float(np.percentile(c_vals, 98.0))
        scaled_c = np.clip((i_swap - p_low) / max(p_high - p_low, 1e-4), 0.0, 1.0)
    else:
        valid_swap = i_swap[mask_solar & (i_swap > 0)]
        med_swap = float(np.median(valid_swap)) if valid_swap.size > 0 else 1.0
        i_norm = np.power(np.maximum(i_swap / max(med_swap, 1e-6), 0.0), 0.25)
        scaled_c = np.clip((i_norm - 0.5) / 1.5, 0.0, 1.0)

    eff_scaled = scaled_c * radial_gate + lum * (1.0 - radial_gate)
    scaled = np.where(mask_solar, eff_scaled, 0.0).astype(np.float32)

    # Recomposición cromática o autónoma
    if img.ndim == 3:
        ratio = np.divide(scaled, np.maximum(lum, 1e-4), out=np.zeros_like(lum), where=lum > 1e-6)
        ratio = np.clip(ratio, 0.0, 4.0)
        swap_rgb = np.clip(img * ratio[..., None], 0.0, 1.0)
        swap_rgb = np.where(mask_solar[..., None], swap_rgb, 0.0)
        blend = float(np.clip(blend_ratio, 0.0, 1.0))
        final = blend * swap_rgb + (1.0 - blend) * img
    else:
        blend = float(np.clip(blend_ratio, 0.0, 1.0))
        final = blend * scaled + (1.0 - blend) * lum

    return np.clip(final, 0.0, 1.0).astype(np.float32)



def apply_wow_edge_aware(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float = 10.0,
    n_scales: int = 7,
    guided: bool = True,
    completeness: Tuple[float, float] = (0.6, 0.995),
    blend_ratio: float = 0.50,
    use_detail_rings: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Filtro WOW bilateral guiado (Wavelet-Optimized Whitening Edge-Aware).
    Descompone la corona en escalas à-trous B3 con pares simétricos y pesos de rango guiados
    para mantener el limbo lunar limpio sin generar halos ni invertir estructuras sutiles.
    Acelerado 100% de forma nativa en Rust con Rayon.
    """
    img_c = np.ascontiguousarray(image, dtype=np.float32)
    vm_c = np.ascontiguousarray(valid_mask, dtype=bool) if valid_mask is not None else None
    lo, hi = completeness
    res = astroloom_rs.apply_wow_edge_aware_rs(
        img_c,
        float(center_x),
        float(center_y),
        float(radius_min),
        int(n_scales),
        bool(guided),
        float(lo),
        float(hi),
        float(blend_ratio),
        bool(use_detail_rings),
        vm_c,
    )
    return np.asarray(res, dtype=np.float32)



def apply_nafe(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_min: float = 10.0,
    sigma: Optional[float] = None,
    n: int = 129,
    level_step: float = 0.01,
    blend_ratio: float = 0.79,
    use_overlay: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Noise Adaptive Fuzzy Equalization (NAFE - Miloslav Druckmüller 2013, ApJS 207, 25).
    Ecualización difusa con compuerta de ruido gaussiana a lo largo del eje de intensidad,
    calculada de forma acelerada mediante niveles de intensidad y convoluciones FFT 2D.
    Acelerado nativamente en Rust con Rayon y realfft.
    """
    img_c = np.ascontiguousarray(image, dtype=np.float32)
    vm_c = np.ascontiguousarray(valid_mask, dtype=bool) if valid_mask is not None else None
    res = astroloom_rs.apply_nafe_rs(
        img_c,
        float(center_x),
        float(center_y),
        float(radius_min),
        float(sigma) if sigma is not None and sigma > 0 else None,
        int(n),
        float(level_step),
        float(blend_ratio),
        bool(use_overlay),
        vm_c,
    )
    return np.asarray(res, dtype=np.float32)
