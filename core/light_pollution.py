# core/light_pollution.py
"""
Módulo de Reducción Paramétrica de Contaminación Lumínica Terrestre.
Modela analíticamente cúpulas de luz generadas por asentamientos urbanos en el horizonte mediante superficies
elípticas/super-gaussianas 2D, con posición de centro (X, Y), radio horizontal/vertical y neutralización cromática
selectiva (vapor de sodio, lámparas de mercurio, LED cálido/frío o color de muestra interactivo).
"""

from typing import Optional, Tuple, Dict
import numpy as np
import cv2
import astroloom_rs

HAS_RUST = True

# Preajustes cromáticos estándar de fuentes de iluminación urbana
LP_PRESET_TINTS: Dict[str, Tuple[float, float, float]] = {
    "neutral": (1.0, 1.0, 1.0),                  # Atenuación neutra monocromática
    "sodium": (1.0, 0.68, 0.22),                 # Vapor de sodio / ámbar intenso (589 nm)
    "warm_led": (1.0, 0.84, 0.52),               # Alumbrado LED urbano cálido (3000K-3500K)
    "cold_led": (0.75, 0.92, 1.0),               # LED frío comercial / vapor de mercurio (5000K+)
}


def compute_light_pollution_dome(
    h: int,
    w: int,
    center_x: float = 0.50,
    center_y: float = 0.90,
    width: float = 0.60,
    height: float = 0.45,
    exponent: float = 2.0,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Calcula una máscara 2D normalizada [0.0, 1.0] que representa el perfil espacial de la cúpula de luz.

    Parámetros:
    - h, w: Dimensiones de la imagen en píxeles.
    - center_x: Posición horizontal del centro de la ciudad en rango normalizado [0.0, 1.0] (0=izq, 1=der).
    - center_y: Posición vertical del centro (horizonte) en rango normalizado [0.0, 1.0] (0=cenit, 1=base).
    - width: Dispersión/radio horizontal (sigma_x) en escala relativa (típicamente 0.10 a 2.00).
    - height: Dispersión/altura vertical hacia el cenit (sigma_y) en escala relativa (0.10 a 1.50).
    - exponent: Forma de la campana (2.0 = Gaussiana clásica, 1.0 = Exponencial puntiaguda, 3.0 = Cúpula aplanada).
    - crop_rect, full_shape: Geometría para alinear la cúpula global en modo Zoom 100% (x1, y1, x2, y2).
    """
    if crop_rect is not None and full_shape is not None and full_shape[0] > 1 and full_shape[1] > 1:
        x1, y1, x2, y2 = crop_rect
        fh, fw = full_shape
        y = np.linspace(y1 / (fh - 1.0), (y2 - 1.0) / (fh - 1.0), h, dtype=np.float32)
        x = np.linspace(x1 / (fw - 1.0), (x2 - 1.0) / (fw - 1.0), w, dtype=np.float32)
    else:
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")

    dx = (xx - center_x) / max(0.01, width)
    dy = (yy - center_y) / max(0.01, height)

    # La cúpula se propaga hacia arriba en el cielo (yy <= center_y).
    # Por debajo del centro de horizonte (yy > center_y), se mantiene el valor máximo para que
    # al modular con la máscara de horizonte no se produzcan saltos ni halos oscuros en la silueta.
    dy = np.where(yy > center_y, 0.0, dy)

    dist_sq = dx**2 + dy**2
    if abs(exponent - 2.0) < 1e-3:
        dome = np.exp(-0.5 * dist_sq * 4.0)
    else:
        dome = np.exp(-0.5 * (dist_sq * 4.0)**(max(0.5, exponent) / 2.0))

    return dome.astype(np.float32)


def apply_parametric_light_pollution(
    img_rgb: np.ndarray,
    strength: float = 0.0,
    center_x: float = 0.50,
    center_y: float = 0.90,
    width: float = 0.60,
    height: float = 0.45,
    tint_rgb: Tuple[float, float, float] = (1.0, 0.68, 0.22),
    tint_strength: float = 0.50,
    sky_mask: Optional[np.ndarray] = None,
    mode: str = "attenuate",
    legacy_1d: bool = False,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Aplica reducción paramétrica 2D de contaminación lumínica en float32 [0.0, 1.0].

    Parámetros:
    - img_rgb: Imagen RGB en float32 [0.0, 1.0] (H, W, 3).
    - strength: Intensidad de reducción en [0.0, 1.0] (0.0 = apagado).
    - center_x, center_y: Coordenadas normalizadas [0.0, 1.0] del foco de la cúpula.
    - width, height: Amplitud horizontal y vertical de la cúpula.
    - tint_rgb: Tinte cromático dominante de la luz parásita (R, G, B).
    - tint_strength: Grado de neutralización cromática (0.0 = neutro, 1.0 = neutralización cromática completa).
    - sky_mask: Máscara de cielo en float32 [0.0, 1.0] (1.0 = cielo, 0.0 = suelo).
    - mode: "attenuate" (atenuación proporcional suave) o "subtractive" (sustracción física del resplandor aditivo).
    - legacy_1d: Si es True, ejecuta el algoritmo de rampa vertical 1D clásica (compatibilidad).
    - crop_rect, full_shape: Parámetros opcionales para preservar la escala espacial global en Zoom 100%.
    """
    if strength <= 1e-4:
        return img_rgb

    h, w = img_rgb.shape[:2]

    # Modo compatible 1D clásico (rampa coseno vertical)
    if legacy_1d:
        if crop_rect is not None and full_shape is not None and full_shape[0] > 1:
            y1, y2 = crop_rect[1], crop_rect[3]
            y_coords = np.linspace(y1 / (full_shape[0] - 1.0), (y2 - 1.0) / (full_shape[0] - 1.0), h, dtype=np.float32)
        else:
            y_coords = np.linspace(0.0, 1.0, h, dtype=np.float32)
        grad_y = np.clip((y_coords - 0.50) / 0.50, 0.0, 1.0)
        curve_1d = 0.5 * (1.0 - np.cos(np.pi * grad_y)) * (strength * 0.70)
        weight_2d = np.tile(curve_1d[:, np.newaxis], (1, w))
        if sky_mask is not None:
            m = np.squeeze(sky_mask).astype(np.float32)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            weight_2d = weight_2d * m
        weight_3d = np.repeat(weight_2d[..., np.newaxis], 3, axis=2)
        attenuated = img_rgb * (1.0 - weight_3d)
        return np.clip(attenuated, 0.0, 1.0).astype(np.float32)

    # Vectorización de tinte cromático normalizado
    t_arr = np.array(tint_rgb, dtype=np.float32)
    max_t = max(1e-4, float(np.max(t_arr)))
    t_norm = t_arr / max_t

    # Ponderación entre neutralidad blanca (1, 1, 1) y tinte cromático
    c_eff = (1.0 - tint_strength) * np.ones(3, dtype=np.float32) + tint_strength * t_norm
    c_eff = c_eff / max(1e-4, float(np.max(c_eff)))

    if (
        HAS_RUST
        and hasattr(astroloom_rs, "apply_parametric_light_pollution_rs")
        and img_rgb.ndim == 3
        and img_rgb.shape[2] == 3
    ):
        mask_2d = None
        if sky_mask is not None:
            mask_2d = np.squeeze(sky_mask).astype(np.float32)
            if mask_2d.shape != (h, w):
                mask_2d = cv2.resize(mask_2d, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_2d = np.ascontiguousarray(mask_2d, dtype=np.float32)
        return astroloom_rs.apply_parametric_light_pollution_rs(
            np.ascontiguousarray(img_rgb, dtype=np.float32),
            float(strength),
            float(center_x),
            float(center_y),
            float(width),
            float(height),
            float(c_eff[0]),
            float(c_eff[1]),
            float(c_eff[2]),
            subtractive=(mode == "subtractive"),
            sky_mask=mask_2d,
            crop_rect=tuple(int(v) for v in crop_rect) if crop_rect is not None else None,
            full_shape=tuple(int(v) for v in full_shape) if full_shape is not None else None,
            exponent=2.0,
        )

    # 1. Campo espacial 2D de la cúpula (respaldo Python)
    dome_2d = compute_light_pollution_dome(
        h, w,
        center_x=center_x,
        center_y=center_y,
        width=width,
        height=height,
        crop_rect=crop_rect,
        full_shape=full_shape
    )

    # 2. Modulación con máscara de cielo si está disponible
    if sky_mask is not None:
        m = np.squeeze(sky_mask).astype(np.float32)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        dome_2d = dome_2d * m

    # Campo ponderado 3D (H, W, 3)
    weight_3d = dome_2d[..., np.newaxis] * c_eff[np.newaxis, np.newaxis, :]

    # 4. Aplicación de la reducción (paridad exacta con apply_parametric_light_pollution_rs)
    if mode == "subtractive":
        # Sustracción física con compresión suave de sombras (preserva estrellas sin recortar negros a 0)
        sub = weight_3d * (0.25 * strength)
        max_sub = np.maximum(img_rgb, 0.0) * 0.85
        sub_eff = (sub * max_sub) / np.maximum(np.sqrt(sub * sub + max_sub * max_sub), 1e-6)
        out = img_rgb - sub_eff
    else:
        # Modo por defecto "attenuate" con protección suave de altas luces/estrellas sobre el horizonte
        lum = np.clip(
            0.2126 * img_rgb[..., 0] + 0.7152 * img_rgb[..., 1] + 0.0722 * img_rgb[..., 2],
            0.0,
            1.0,
        )
        hl_prot = (1.0 - 0.65 * (lum * lum))[..., np.newaxis]
        decay_factor = weight_3d * (strength * 0.75) * hl_prot
        out = img_rgb * (1.0 - decay_factor)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def estimate_light_pollution_center(
    img_rgb: np.ndarray,
    sky_mask: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """
    Analiza la imagen para detectar automáticamente la ubicación más probable del centro de la cúpula de luz
    en el horizonte (X, Y normalizados en [0.0, 1.0]) mediante apertura anti-estrellas y convolución
    normalizada inmune a los ceros de la máscara de suelo y bordes.
    """
    small_h, small_w = 120, 160
    small_img = cv2.resize(img_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)

    lum = (
        0.2126 * small_img[..., 0]
        + 0.7152 * small_img[..., 1]
        + 0.0722 * small_img[..., 2]
    ).astype(np.float32)

    # Apertura morfológica ligera para eliminar estrellas brillantes y reflejos puntuales
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lum_clean = cv2.morphologyEx(lum, cv2.MORPH_OPEN, k_open)

    if sky_mask is not None:
        m = np.squeeze(sky_mask).astype(np.float32)
        small_mask = np.clip(cv2.resize(m, (small_w, small_h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        # Convolución normalizada: el suelo (0) no arrastra el pico hacia arriba lejos del horizonte
        num = cv2.GaussianBlur(lum_clean * small_mask, (25, 25), 7.0, borderType=cv2.BORDER_REPLICATE)
        den = cv2.GaussianBlur(small_mask, (25, 25), 7.0, borderType=cv2.BORDER_REPLICATE)
        valid = (small_mask > 0.35) & (den > 0.15)
        blurred = np.where(valid, num / np.maximum(den, 1e-4), -1.0).astype(np.float32)
    else:
        blurred = cv2.GaussianBlur(lum_clean, (25, 25), 7.0, borderType=cv2.BORDER_REPLICATE)

    # Buscar preferentemente en el 65% inferior (zona cercana al horizonte); respaldo a todo el cielo si es suelo
    start_y = int(small_h * 0.35)
    sub_region = blurred[start_y:, :]
    _, max_val, _, max_loc = cv2.minMaxLoc(sub_region)
    if max_val <= 0.0:
        _, _, _, max_loc = cv2.minMaxLoc(blurred)
        best_x = float(max_loc[0]) / float(max(small_w - 1, 1))
        best_y = float(max_loc[1]) / float(max(small_h - 1, 1))
    else:
        best_x = float(max_loc[0]) / float(max(small_w - 1, 1))
        best_y = float(max_loc[1] + start_y) / float(max(small_h - 1, 1))

    return (
        float(np.clip(best_x, 0.02, 0.98)),
        float(np.clip(best_y, 0.35, 0.98))
    )
