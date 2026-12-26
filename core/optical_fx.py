# core/optical_fx.py
"""
Modelos físicos de Óptica (Resplandor / Bloom, Halación / Halation y Difusión / Niebla) en luz lineal.

Diferencias clave frente a Orton y Star Diffusion clásicos:
1. Operan en luz lineal (EOTF gamma ~2.2 -> lineal -> inverso) conservando la suma física de energía.
2. Dispersión multi-octava por pirámide O(N) con núcleo estrecho + cola larga (PSF óptica real),
   visible tanto en estrellas puntuales (3–5 px en sensores 24–60 MP) como en focos extensos,
   manteniendo aspecto invariante a la resolución entre Fit, Zoom 1:1 y exportación.
3. Halación simula reflexión en base de película con dispersión espectral más ancha en rojo-naranja.
4. Difusión física (Niebla / Pro-Mist) conserva energía: (1 - alpha) * I + alpha * Scatter(I).
5. Soporte de ámbito/máscara (`sky_mask` con relleno exterior sin sangrado de horizonte,
   `star_isolate` para aislar estrellas puntuales sin contaminación lumínica y `suppress_stars`
   para limitar el efecto a fondo difuso sin inflar estrellas).
"""
from __future__ import annotations

from typing import Optional
import cv2
import numpy as np


def _highlight_gate(
    lin_rgb: np.ndarray,
    threshold_lin: float,
    knee_ratio: float = 0.45,
) -> np.ndarray:
    """Aísla altas luces con compuerta suave (smoothstep) conservando el flujo fotónico real."""
    luma = (
        0.2126 * lin_rgb[..., 0]
        + 0.7152 * lin_rgb[..., 1]
        + 0.0722 * lin_rgb[..., 2]
    )
    thr = max(1e-4, float(threshold_lin))
    knee = max(0.02, thr * float(knee_ratio))
    t = np.clip((luma - (thr - knee)) / (2.0 * knee), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    return np.ascontiguousarray(lin_rgb * gate[..., np.newaxis], dtype=np.float32)


def _compute_star_peak_weight(
    work_rgb: np.ndarray,
    ref_dim: float,
    scale_vs_1_1: float,
) -> np.ndarray:
    """Estima la fracción puntual estelar [0..1] por apertura morfológica (descarta fondo/LP)."""
    h, w = work_rgb.shape[:2]
    luma = (
        0.2126 * work_rgb[..., 0]
        + 0.7152 * work_rgb[..., 1]
        + 0.0722 * work_rgb[..., 2]
    )
    k_size = max(5, int(round(ref_dim * 0.007 * scale_vs_1_1)) | 1)
    k_size = min(k_size, 19)
    if k_size >= 7 and min(h, w) >= 256:
        sw, sh = max(32, w // 2), max(32, h // 2)
        ks = max(3, (k_size // 2) | 1)
        luma_s = cv2.resize(luma, (sw, sh), interpolation=cv2.INTER_AREA)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        diffuse = cv2.resize(cv2.morphologyEx(luma_s, cv2.MORPH_OPEN, kernel), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        diffuse = cv2.morphologyEx(luma, cv2.MORPH_OPEN, kernel)
    return np.clip(luma - diffuse, 0.0, 1.0).astype(np.float32)


def _multiscale_scatter(
    src: np.ndarray,
    base_sigma: float,
    octaves: int = 5,
    decay: float = 0.72,
    gain: float = 1.0,
) -> np.ndarray:
    """Dispersión óptica multi-octava O(N) desde núcleo estrecho hasta velo amplio (PSF)."""
    h, w = src.shape[:2]
    sigma0 = max(0.8, float(base_sigma))

    cur = src
    acc = np.zeros_like(src, dtype=np.float32)
    weight_sum = 0.0
    weight = 1.0

    for k in range(max(1, int(octaves))):
        ch, cw = cur.shape[:2]
        if ch < 4 or cw < 4:
            break
        sig = sigma0 if k == 0 else max(1.2, sigma0 * 0.85)
        sig = min(sig, max(0.8, 0.45 * min(ch, cw)))
        blurred = cv2.GaussianBlur(cur, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
        if (ch, cw) != (h, w):
            up = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            up = blurred
        acc += up * weight
        weight_sum += weight
        weight *= decay

        nh, nw = ch // 2, cw // 2
        if nh < 8 or nw < 8:
            break
        cur = cv2.resize(blurred, (nw, nh), interpolation=cv2.INTER_AREA)

    if weight_sum > 1e-6:
        acc *= float(gain) / weight_sum
    return acc


def apply_physical_optical_fx(
    img_rgb: np.ndarray,
    bloom_strength: float = 0.0,
    halation_strength: float = 0.0,
    diffusion_strength: float = 0.0,
    radius: float = 30.0,
    threshold: float = 0.45,
    halation_warmth: float = 0.65,
    ref_min_dim: Optional[int] = None,
    scale_vs_1_1: float = 1.0,
    sky_mask: Optional[np.ndarray] = None,
    star_isolate: bool = False,
    suppress_stars: bool = False,
) -> np.ndarray:
    """
    Aplica Resplandor (Bloom), Halación (Halation) y Difusión (Niebla) en espacio lineal sobre RGB float32 [0, 1].

    Parámetros:
    - bloom_strength: Intensidad de resplandor multi-octava [0.0, 1.0].
    - halation_strength: Intensidad de halación cálida/rojiza de emulsión [0.0, 1.0].
    - diffusion_strength: Intensidad de difusión conservadora de energía (Niebla / Pro-Mist) [0.0, 1.0].
    - radius: Radio óptico relativo [5.0, 100.0] escalado respecto a ref_min_dim.
    - threshold: Umbral perceptual de altas luces [0.10, 0.95] para Resplandor y Halación.
    - halation_warmth: Desplazamiento espectral hacia rojo-naranja [0.0, 1.0].
    - ref_min_dim: Lado menor de referencia (resolución nativa) para invarianza Fit / 1:1 / Export.
    - scale_vs_1_1: Factor de escala del buffer actual frente al sensor 1:1 (1.0 en 1:1 y export).
    - sky_mask: Máscara 2D opcional [0..1] (1=cielo, 0=suelo); aísla el horizonte sin sangrado y preserva el suelo.
    - star_isolate: Si es True, aísla únicamente estrellas puntuales (ignora contaminación lumínica y fondo difuso).
    - suppress_stars: Si es True, atenúa estrellas puntuales para emitir solo desde estructuras difusas.
    """
    b_str = float(np.clip(bloom_strength, 0.0, 1.0))
    h_str = float(np.clip(halation_strength, 0.0, 1.0))
    d_str = float(np.clip(diffusion_strength, 0.0, 1.0))
    if b_str <= 1e-4 and h_str <= 1e-4 and d_str <= 1e-4:
        return img_rgb

    h, w = img_rgb.shape[:2]
    src_f32 = np.ascontiguousarray(np.clip(img_rgb, 0.0, 1.0), dtype=np.float32)

    m_c: Optional[np.ndarray] = None
    work_rgb = src_f32
    if sky_mask is not None:
        m = np.squeeze(sky_mask).astype(np.float32, copy=False)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        if not np.any(m > 1e-3):
            return img_rgb
        m_c = np.ascontiguousarray(np.clip(m, 0.0, 1.0), dtype=np.float32)
        if np.any(m_c < 0.999):
            from core.masking import pad_outside_mask
            work_rgb = pad_outside_mask(src_f32, m_c)

    # Radio óptico invariante entre Fit (~1600 px), Draft, Zoom 1:1 y Exportación nativa.
    ref_dim = float(ref_min_dim) if (ref_min_dim is not None and ref_min_dim > 0) else float(min(h, w))
    sc = float(np.clip(scale_vs_1_1, 0.05, 1.0))
    ref_scale = max(0.45, (ref_dim / 1600.0) * sc)
    rad_mult = float(np.clip(radius, 5.0, 100.0)) / 30.0
    sigma0 = max(1.0, 1.6 * rad_mult * ref_scale)

    # Conversión a luz lineal física
    lin = np.power(work_rgb, 2.2, dtype=np.float32)
    out_lin = lin.copy()

    # Modulación opcional por estrellas puntuales (cuando no se usan capas StarNet separadas)
    emit_lin = lin
    if star_isolate:
        peaks = _compute_star_peak_weight(work_rgb, ref_dim, sc)
        # Compuerta suave sobre picos puntuales: descarta completamente cúpula de LP y fondo suave
        star_w = np.clip((peaks - 0.04) * 5.0, 0.0, 1.0)
        if m_c is not None:
            star_w = star_w * m_c
        emit_lin = lin * star_w[..., np.newaxis]
    elif suppress_stars:
        peaks = _compute_star_peak_weight(work_rgb, ref_dim, sc)
        atten = 1.0 - np.clip(peaks * 2.5, 0.0, 0.95)
        emit_lin = lin * atten[..., np.newaxis]

    # 1. Difusión física conservadora de energía (Niebla / Pro-Mist)
    if d_str > 1e-4:
        diff_scatter = _multiscale_scatter(emit_lin, base_sigma=max(1.2, sigma0 * 2.2), octaves=4, decay=0.60, gain=1.0)
        if star_isolate:
            # En modo solo estrellas, la difusión actúa suavemente alrededor de las estrellas sin tocar el fondo
            out_lin = out_lin + diff_scatter * (d_str * 1.1)
        else:
            alpha = d_str * 0.50
            out_lin = out_lin * (1.0 - alpha) + diff_scatter * alpha

    thr_clamped = float(np.clip(threshold, 0.10, 0.95))
    thr_lin = thr_clamped ** 2.2

    hi_src = None
    if b_str > 1e-4 or h_str > 1e-4:
        hi_src = _highlight_gate(emit_lin, threshold_lin=thr_lin, knee_ratio=0.45)

    # 2. Resplandor físico (Bloom) multi-octava
    if b_str > 1e-4 and hi_src is not None and float(np.max(hi_src)) > 1e-6:
        bloom_scatter = _multiscale_scatter(hi_src, base_sigma=sigma0, octaves=5, decay=0.75, gain=3.2)
        out_lin = out_lin + bloom_scatter * b_str

    # 3. Halación física (reflexión roja/ámbar en base de película con dispersión cromática)
    if h_str > 1e-4 and hi_src is not None and float(np.max(hi_src)) > 1e-6:
        warm = float(np.clip(halation_warmth, 0.0, 1.0))
        scatter_wide = _multiscale_scatter(hi_src, base_sigma=sigma0 * 1.4, octaves=4, decay=0.72, gain=3.6)
        scatter_tight = _multiscale_scatter(hi_src, base_sigma=max(0.9, sigma0 * 0.7), octaves=3, decay=0.65, gain=2.2)
        g_w = 0.36 * (1.0 - 0.65 * warm)
        b_w = 0.08 * (1.0 - 0.85 * warm)
        hal_rgb = np.empty_like(hi_src)
        hal_rgb[..., 0] = scatter_wide[..., 0] * 1.05 + scatter_tight[..., 0] * 0.35
        hal_rgb[..., 1] = scatter_tight[..., 1] * g_w + scatter_wide[..., 0] * (g_w * 0.45)
        hal_rgb[..., 2] = scatter_tight[..., 2] * b_w
        out_lin = out_lin + hal_rgb * h_str

    # Compresión suave de altas luces > 0.88 en lineal para evitar recortes duros al sumar energía
    knee_hi = 0.88
    over = np.maximum(out_lin - knee_hi, 0.0)
    compressed = np.where(
        out_lin > knee_hi,
        knee_hi + (1.0 - knee_hi) * (over / (over + (1.0 - knee_hi))),
        out_lin,
    )
    out_display = np.power(np.clip(compressed, 0.0, 1.0), 1.0 / 2.2, dtype=np.float32)

    if m_c is not None:
        m3 = m_c[..., np.newaxis]
        out_display = out_display * m3 + src_f32 * (1.0 - m3)

    return np.ascontiguousarray(out_display, dtype=np.float32)
