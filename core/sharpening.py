# core/sharpening.py
"""
core/sharpening.py - Máscara de Enfoque con Detección de Bordes.
Proporciona realce selectivo de altas frecuencias espaciales (USM) con protección de ruido
en zonas homogéneas y cielo nocturno mediante gradientes de Sobel y smoothstep thresholding.
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import cv2
import astroloom_rs

HAS_RUST = True


def _extract_sharpening_luma(image: np.ndarray) -> np.ndarray:
    """Extrae luminancia 2D contigua en float32 [0.0, 1.0] para máscaras y enfoque USM."""
    if image.ndim == 3 and image.shape[2] >= 3:
        luma = 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]
    else:
        luma = image.squeeze() if image.ndim == 3 else image
    return np.ascontiguousarray(np.clip(luma, 0.0, 1.0), dtype=np.float32)


def compute_edge_mask(
    image: np.ndarray,
    masking: float = 0.0,
    sky_mask: Optional[np.ndarray] = None,
    stars_mask: Optional[np.ndarray] = None,
    scope: str = "ground",
    global_p99: Optional[float] = None,
    precomputed_luma: Optional[np.ndarray] = None,
    fit_scale: float = 1.0,
) -> np.ndarray:
    """
    Calcula un mapa de ponderación de bordes [0.0, 1.0] basado en gradientes espaciales.

    Parámetros:
        image: Imagen float32 RGB [H, W, 3] o monocroma [H, W] con rango [0.0, 1.0].
        masking: Umbral de máscara [0.0, 100.0]. 0.0 = máscara blanca (1.0 en todo el fotograma).
        sky_mask: Máscara opcional cielo/suelo (1.0 = cielo, 0.0 = suelo).
        stars_mask: Máscara opcional de estrellas (1.0 = estrellas, 0.0 = fondo).
        scope: Ámbito de confinamiento: 'ground' (solo suelo), 'sky_starless' (cielo sin estrellas),
               o 'global' (todo el fotograma).

    Retorna:
        Matriz bidimensional float32 [H, W] en rango [0.0, 1.0].
    """
    if image is None:
        raise ValueError("image cannot be None")

    # Fast path fusionado en Rust (evita 5+ asignaciones intermedias float32)
    if (
        precomputed_luma is None
        and HAS_RUST
        and hasattr(astroloom_rs, "compute_edge_mask_rs")
        and image.ndim == 3
        and image.shape[2] == 3
    ):
        h, w = image.shape[:2]
        sm_c = None
        if sky_mask is not None and scope in ("ground", "sky_starless"):
            sm = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
            if sm.shape[:2] != (h, w):
                sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
            sm_c = np.ascontiguousarray(sm, dtype=np.float32)
        stm_c = None
        if stars_mask is not None and scope == "sky_starless":
            stm = stars_mask[..., 0] if stars_mask.ndim == 3 else stars_mask
            if stm.shape[:2] != (h, w):
                stm = cv2.resize(stm, (w, h), interpolation=cv2.INTER_LINEAR)
            stm_c = np.ascontiguousarray(stm, dtype=np.float32)
        return astroloom_rs.compute_edge_mask_rs(
            np.ascontiguousarray(image, dtype=np.float32),
            float(masking),
            sm_c,
            stm_c,
            str(scope),
            float(global_p99) if global_p99 is not None else None,
            float(fit_scale),
        )

    # 1. Extracción de luminancia (reutilizable si ya se calculó para USM)
    if precomputed_luma is not None:
        luma = np.ascontiguousarray(precomputed_luma, dtype=np.float32)
    else:
        luma = _extract_sharpening_luma(image)
    h, w = luma.shape[:2]

    # 2. Detección de gradientes horizontales y verticales
    # shortcut: fixed Sobel ksize 3x3 scaled by fit_scale matches Fit preview gradients; upgrade to multiscale Scharr if needed
    s_fit = max(0.25, float(fit_scale))
    luma_grad = cv2.GaussianBlur(luma, (0, 0), sigmaX=0.55 * s_fit, sigmaY=0.55 * s_fit) if s_fit > 1.05 else luma
    gx = cv2.Sobel(luma_grad, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma_grad, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) * (s_fit if s_fit > 1.05 else 1.0)

    # Suavizado gaussiano subpíxel para evitar interpretar ruido térmico aislado como bordes
    blur_sig = 0.8 * s_fit if s_fit > 1.05 else 0.8
    mag_smooth = cv2.GaussianBlur(mag, (0, 0), sigmaX=blur_sig, sigmaY=blur_sig)

    # 3. Rampa de umbralización progresiva (Smoothstep Thresholding)
    if masking <= 1e-4:
        edge_mask = np.ones((h, w), dtype=np.float32)
    else:
        # Referencia robusta al percentil 99.5 de magnitud para escala invariante
        if global_p99 is not None:
            p99 = float(global_p99)
        else:
            mag_sample = mag_smooth[::4, ::4] if mag_smooth.size >= 16384 else mag_smooth
            p99 = float(np.percentile(mag_sample, 99.5)) if mag_sample.size > 0 else 0.5
        m_ref = max(0.08, p99)
        threshold = (float(masking) / 100.0) * m_ref
        trans_width = max(1e-4, 0.15 * m_ref)

        t = np.clip((mag_smooth - threshold) / trans_width, 0.0, 1.0)
        edge_mask = t * t * (3.0 - 2.0 * t)

    # 4. Modulación por ámbito (Scope)
    final_mask = edge_mask.copy()
    if scope == "ground":
        if sky_mask is not None:
            sm = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
            if sm.shape[:2] != (h, w):
                sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
            ground = 1.0 - np.clip(sm, 0.0, 1.0)
            final_mask *= ground
    elif scope == "sky_starless":
        if sky_mask is not None:
            sm = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
            if sm.shape[:2] != (h, w):
                sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
            final_mask *= np.clip(sm, 0.0, 1.0)
        if stars_mask is not None:
            stm = stars_mask[..., 0] if stars_mask.ndim == 3 else stars_mask
            if stm.shape[:2] != (h, w):
                stm = cv2.resize(stm, (w, h), interpolation=cv2.INTER_LINEAR)
            final_mask *= (1.0 - np.clip(stm, 0.0, 1.0))
    # 'global': no-op, applies across entire frame

    return np.ascontiguousarray(np.clip(final_mask, 0.0, 1.0), dtype=np.float32)


def apply_unsharp_mask(
    image: np.ndarray,
    amount: float = 0.0,
    radius: float = 1.0,
    detail: float = 25.0,
    edge_mask: Optional[np.ndarray] = None,
    precomputed_luma: Optional[np.ndarray] = None,
    fit_scale: float = 1.0,
) -> np.ndarray:
    """
    Aplica una máscara de enfoque selectiva basada en luminancia.

    Parámetros:
        image: Imagen float32 RGB [H, W, 3] o [H, W] en [0.0, 1.0].
        amount: Intensidad del enfoque [0.0, 150.0]. 0.0 = sin cambios.
        radius: Radio espacial gaussiano en píxeles [0.5, 3.0].
        detail: Control de amortiguación de halos y ruido [0.0, 100.0].
        edge_mask: Máscara previa opcional [H, W] float32 con valores en [0.0, 1.0].

    Retorna:
        Imagen con enfoque aplicado con el mismo tipo y forma que la entrada.
    """
    if image is None or amount <= 1e-4:
        return image

    is_rgb = image.ndim == 3 and image.shape[2] >= 3
    if (
        precomputed_luma is None
        and is_rgb
        and image.shape[2] == 3
        and HAS_RUST
        and hasattr(astroloom_rs, "apply_unsharp_mask_rs")
    ):
        h, w = image.shape[:2]
        em_c = None
        if edge_mask is not None:
            em = edge_mask[..., 0] if edge_mask.ndim == 3 else edge_mask
            if em.shape[:2] != (h, w):
                em = cv2.resize(em, (w, h), interpolation=cv2.INTER_LINEAR)
            em_c = np.ascontiguousarray(em, dtype=np.float32)
        return astroloom_rs.apply_unsharp_mask_rs(
            np.ascontiguousarray(image, dtype=np.float32),
            float(amount),
            float(radius),
            float(detail),
            em_c,
            float(fit_scale),
        )

    if precomputed_luma is not None:
        luma = np.ascontiguousarray(precomputed_luma, dtype=np.float32)
    elif is_rgb:
        luma = np.ascontiguousarray(0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2], dtype=np.float32)
    else:
        luma = np.ascontiguousarray(image.squeeze() if image.ndim == 3 else image, dtype=np.float32)
    h, w = luma.shape[:2]

    # Componente paso-bajo gaussiana
    sigma = max(0.1, min(12.0, float(radius) * max(0.25, float(fit_scale))))
    luma_blur = cv2.GaussianBlur(luma, (0, 0), sigmaX=sigma, sigmaY=sigma)
    diff = luma - luma_blur

    # Amortiguación de micro-ruido basada en el parámetro Detail
    noise_thresh = (100.0 - float(detail)) / 100.0 * 0.015
    if noise_thresh > 1e-5:
        abs_diff = np.abs(diff)
        diff = np.where(abs_diff < noise_thresh, diff * (abs_diff / noise_thresh), diff)

    strength = float(amount) / 50.0
    delta = diff * strength

    # Ponderación por máscara de bordes
    if edge_mask is not None:
        em = edge_mask[..., 0] if edge_mask.ndim == 3 else edge_mask
        if em.shape[:2] != (h, w):
            em = cv2.resize(em, (w, h), interpolation=cv2.INTER_LINEAR)
        delta *= np.clip(em, 0.0, 1.0)

    # Inyección sin alterar cromaticidad
    if is_rgb:
        delta_3d = delta[..., np.newaxis]
        out = np.clip(image + delta_3d, 0.0, 1.0)
    else:
        out = np.clip(image + delta, 0.0, 1.0)

    return np.ascontiguousarray(out, dtype=np.float32)


def apply_texture_clarity(
    image: np.ndarray,
    strength: float = 0.0,
    radius: float = 3.0,
    sky_mask: Optional[np.ndarray] = None,
    scope: str = "global",
    fit_scale: float = 1.0,
) -> np.ndarray:
    """
    Realza el micro-contraste y la textura local (claridad de textura)
    mediante filtro bilateral edge-preserving modulado por una máscara tonal de medios tonos 4L(1-L).
    Protege los núcleos estelares contra halos y las sombras contra la amplificación de ruido.
    """
    if image is None or abs(strength) < 1e-4:
        return image

    is_rgb = image.ndim == 3 and image.shape[2] >= 3
    r_gf = max(1, min(16, int(round(radius * max(0.25, float(fit_scale))))))

    # Fast path Rust fusionado para alcance global (evita múltiples pasadas NumPy)
    if (
        is_rgb
        and not (sky_mask is not None and scope in ("ground", "sky"))
        and hasattr(astroloom_rs, "apply_texture_clarity_rs")
    ):
        img_c = np.ascontiguousarray(image, dtype=np.float32)
        return astroloom_rs.apply_texture_clarity_rs(img_c, float(strength), radius=r_gf, eps=0.0144)

    if is_rgb:
        luma = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    else:
        luma = image.squeeze() if image.ndim == 3 else image

    luma = np.ascontiguousarray(np.clip(luma, 0.0, 1.0), dtype=np.float32)
    h, w = luma.shape[:2]

    # Máscara campana de medios tonos: 4 * L * (1 - L), nula en sombras y en altas luces
    midtones_mask = np.clip(4.0 * luma * (1.0 - luma), 0.0, 1.0)

    if sky_mask is not None and scope in ("ground", "sky"):
        from core.masking import pad_outside_mask
        sm = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
        if sm.shape[:2] != (h, w):
            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
        sm_c = np.clip(sm, 0.0, 1.0)
        active_m = (1.0 - sm_c) if scope == "ground" else sm_c
        midtones_mask *= active_m
        luma = pad_outside_mask(luma, active_m)

    luma_smooth = astroloom_rs.self_guided_filter_rs(luma, radius=r_gf, eps=0.0144)
    texture = luma - luma_smooth

    factor = float(strength) * 0.85
    delta = texture * factor * midtones_mask

    if is_rgb:
        out = np.clip(image + delta[..., np.newaxis], 0.0, 1.0)
    else:
        out = np.clip(image + delta, 0.0, 1.0)

    return np.ascontiguousarray(out, dtype=np.float32)


def apply_guided_log_clarity_texture(
    image: np.ndarray,
    clarity: float = 0.0,
    texture: float = 0.0,
    sky_mask: Optional[np.ndarray] = None,
    scope: str = "global",
    fit_scale: float = 1.0,
) -> np.ndarray:
    """
    Aplica Claridad (4 bandas de filtro guiado + Guided Upsampling) y Textura (6 sigmas Gaussianas)
    en espacio log2(Y) con trabajo reducido (<=1232px) y preservación cromática.
    """
    if image is None or (abs(float(clarity)) < 1e-4 and abs(float(texture)) < 1e-4):
        return image
    if image.ndim != 3 or image.shape[2] < 3:
        return image

    h, w = image.shape[:2]
    orig_c = np.ascontiguousarray(image[..., :3], dtype=np.float32)
    img_c = orig_c
    mask_c: Optional[np.ndarray] = None
    active_m: Optional[np.ndarray] = None
    if scope != "global" and sky_mask is not None:
        from core.masking import pad_outside_mask
        sm = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
        if sm.shape[:2] != (h, w):
            sm = cv2.resize(sm.astype(np.float32, copy=False), (w, h), interpolation=cv2.INTER_LINEAR)
        mask_c = np.ascontiguousarray(np.clip(sm, 0.0, 1.0), dtype=np.float32)
        active_m = (1.0 - mask_c) if scope == "ground" else mask_c
        img_c = np.ascontiguousarray(pad_outside_mask(orig_c, active_m), dtype=np.float32)

    out = astroloom_rs.apply_guided_log_clarity_texture_rs(
        img_c,
        float(clarity),
        float(texture),
        mask_c,
        str(scope or "global"),
        float(fit_scale),
    )
    if active_m is not None:
        # Restaurar los píxeles originales donde pad_outside_mask reemplazó la zona inactiva (<= 0.05)
        inv = active_m <= 0.05
        if np.any(inv):
            out = np.array(out, dtype=np.float32, copy=True)
            out[inv] = np.clip(orig_c[inv] + (out[inv] - img_c[inv]), 0.0, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32)
