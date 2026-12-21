"""Detección y realce de estructuras oscuras y cavidades coronales."""
from typing import Optional

import astroloom_rs
import numpy as np

HAS_RUST = True
from core.eclipse.hdr import _smoothstep


def _b3_normalized(a: np.ndarray, m: np.ndarray, step: int) -> np.ndarray:
    """
    Convolución separable B3 à-trous 2D normalizada por soporte observado:
    conv(a * m, step) / max(conv(m, step), 1e-20).
    """
    a_c = np.ascontiguousarray(a, dtype=np.float32)
    m_c = np.ascontiguousarray(m, dtype=bool)
    return np.asarray(astroloom_rs.b3_normalized_rs(a_c, m_c, int(step)), dtype=np.float32)



def compute_dark_structure_mask(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius_mask: float,
    radius_max_factor: float = 3.5,
    layers: int = 5,
    denoise_fine_scales: int = 1,
    threshold_sigma: float = 0.0,
    prominence_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Calcula una máscara normalizada [0.0, 1.0] que aísla selectivamente las estructuras
    oscuras (cavidades coronales, canales inter-streamers, valles de absorción).

    Utiliza la descomposición multiescala à-trous B3 acelerada en Rust.
    """
    img = np.maximum(np.asarray(image, dtype=np.float32), 0.0)
    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()

    h, w = lum.shape[:2]
    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_coords - np.float32(center_x), y_coords - np.float32(center_y))

    r_max = radius_mask * max(1.2, float(radius_max_factor))
    disk_valid = (r_map >= radius_mask * 0.98) & (r_map <= r_max * 1.05)

    # 1. Descomposición multiescala à-trous B3 para fondo regional
    current = lum.copy()
    for s in range(max(1, int(layers))):
        step = 1 << s
        current = _b3_normalized(current, disk_valid, step)
    base_smooth = current

    # 2. Suavizado fino de alta frecuencia para descartar ruido de disparo
    if denoise_fine_scales > 0:
        fine = lum.copy()
        for s in range(int(denoise_fine_scales)):
            step = 1 << s
            fine = _b3_normalized(fine, disk_valid, step)
    else:
        fine = lum

    # 3. Aislamiento del residuo de valles / estructuras por debajo del fondo
    dark_delta = np.maximum(0.0, base_smooth - fine)

    # 4. Umbral adaptativo por MAD si se requiere supresión extra de ruido
    if threshold_sigma > 0.0:
        valid_deltas = dark_delta[disk_valid]
        if len(valid_deltas) > 0:
            median_d = np.median(valid_deltas)
            mad = np.median(np.abs(valid_deltas - median_d))
            tau = float(threshold_sigma) * 1.4826 * mad
            dark_delta = np.maximum(0.0, dark_delta - tau)

    # 5. Compuerta radial suave (protege disco lunar interior y cielo exterior)
    radial_gate = (
        (1.0 - _smoothstep(r_map, r_max * 0.85, r_max))
        * _smoothstep(r_map, radius_mask * 0.98, radius_mask * 1.05)
    )
    mask = dark_delta * radial_gate

    # 6. Protección de protuberancias H-alfa cromáticas
    if prominence_mask is not None:
        p_mask = np.clip(prominence_mask.astype(np.float32), 0.0, 1.0)
        mask *= (1.0 - p_mask)

    # Normalización al rango [0, 1] basada en el percentil 99.8 para evitar saturación
    valid_vals = mask[disk_valid]
    if len(valid_vals) > 0:
        p99 = float(np.percentile(valid_vals, 99.8))
        if p99 > 1e-6:
            mask = np.clip(mask / p99, 0.0, 1.0)

    return mask.astype(np.float32)


def apply_dark_structure_enhancement(
    image: np.ndarray,
    amount: float = 0.40,
    center_x: float = 0.0,
    center_y: float = 0.0,
    radius_mask: float = 100.0,
    radius_max_factor: float = 3.5,
    layers: int = 5,
    method: str = "mtf",
    denoise_fine_scales: int = 1,
    threshold_sigma: float = 0.0,
    prominence_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Aplica realce selectivo de estructuras oscuras (Dark Structure Enhancement / DSE)
    sobre la corona solar en espacio float32 [0.0, 1.0].

    Métodos:
      - 'mtf': Ajuste racional de tonos medios (Midtones Transfer Function). Imposible causar black-clipping.
      - 'subtractive': Modulación sustractiva ponderada por la luminancia local.
    """
    if amount <= 0.001:
        return image.copy()

    img_raw = np.maximum(np.asarray(image, dtype=np.float32), 0.0)
    hdr_scale = max(1.0, float(np.max(img_raw))) if img_raw.size > 0 else 1.0
    img = (img_raw / hdr_scale) if hdr_scale > 1.0 else img_raw
    is_rgb = img.ndim == 3 and img.shape[2] == 3

    if is_rgb:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img.copy()

    mask = compute_dark_structure_mask(
        image=lum,
        center_x=center_x,
        center_y=center_y,
        radius_mask=radius_mask,
        radius_max_factor=radius_max_factor,
        layers=layers,
        denoise_fine_scales=denoise_fine_scales,
        threshold_sigma=threshold_sigma,
        prominence_mask=prominence_mask
    )

    amt = float(np.clip(amount, 0.0, 1.0))

    if method == "mtf":
        m = 0.5 + (0.45 * amt * mask)
        m_clamped = np.clip(m, 1e-4, 1.0 - 1e-4).astype(np.float32)
        denom = (2.0 * m_clamped - 1.0) * lum - m_clamped
        denom = np.where(np.abs(denom) < 1e-7, 1e-7, denom)
        lum_new = np.clip((m_clamped - 1.0) * lum / denom, 0.0, 1.0)
    elif method == "subtractive":
        lum_new = np.maximum(0.0, lum * (1.0 - amt * mask))
    else:
        raise ValueError(f"Método de realce desconocido: {method}")

    if is_rgb:
        ratio = lum_new / np.maximum(lum, 1e-6)
        enhanced = np.clip(img * ratio[..., None], 0.0, 1.0)
    else:
        enhanced = np.clip(lum_new, 0.0, 1.0)

    if hdr_scale > 1.0:
        enhanced = enhanced * hdr_scale

    return enhanced.astype(np.float32)
