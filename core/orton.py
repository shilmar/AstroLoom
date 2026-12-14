# core/orton.py
"""
Módulo de Efecto Orton Astronómico y Resplandor Específico para Polvo Galáctico (Galactic Dust Glow).
Diseñado específicamente para astrofotografía:
1. Conciencia estelar: opera sobre capas sin estrellas (Starless) o aísla picos puntuales estelares
   mediante filtrado morfológico de alta frecuencia, protegiendo las estrellas para que no se
   hinchen ni pierdan su nitidez puntual.
2. Umbral de emisión: aísla las estructuras de polvo cósmico y nubes moleculares protegiendo
   el fondo negro espacial de volverse lechoso o lavado.
3. Difusión multi-escala: desenfoque compuesto de caída natural (celestial bloom).
4. Coloración cromática: tintes dorado cósmico, neutro, H-alfa rubí y azul de reflexión.
5. Fusión tonal: modos Luz Suave (Soft Light), Trama (Screen) y Aditivo acumulativo.
"""

from typing import Optional, Tuple, Dict
import numpy as np
import cv2
import astroloom_rs

HAS_RUST = True

ORTON_PRESET_TINTS: Dict[str, Tuple[float, float, float]] = {
    "warm_gold": (1.0, 0.85, 0.55),   # Núcleo galáctico (Sagitario/Escorpio) y polvo molecular (Rho Ophiuchi)
    "neutral":   (1.0, 1.0, 1.0),     # Luminancia neutra monocromática sin desviación de balance
    "cool_blue": (0.70, 0.85, 1.0),   # Zonas de reflexión nebular y cúmulos estelares jóvenes
    "halpha":    (1.0, 0.40, 0.65),   # Emisión de hidrógeno ionizado (H-alfa / rubí cósmico)
}


def apply_astronomical_orton(
    img_rgb: np.ndarray,
    strength: float = 0.0,
    radius: float = 40.0,
    threshold: float = 0.05,
    exponent: float = 1.0,
    tint_type: str = "warm_gold",
    custom_tint: Tuple[float, float, float] = (1.0, 0.85, 0.55),
    tint_strength: float = 0.40,
    blend_mode: str = "soft_light",
    sky_mask: Optional[np.ndarray] = None,
    is_starless: bool = False,
    ref_min_dim: Optional[int] = None,
) -> np.ndarray:
    """
    Aplica el Efecto Orton Astronómico y Glow de Polvo Galáctico sobre una imagen RGB en float32 [0.0, 1.0].

    Parámetros:
    - img_rgb: Imagen RGB en float32 [0.0, 1.0] (H, W, 3).
    - strength: Intensidad de fusión del resplandor en [0.0, 1.0] (0.0 = desactivado).
    - radius: Radio del desenfoque difuso en píxeles (sigma espacial, 10.0 a 150.0).
    - threshold: Umbral mínimo de luminancia a partir del cual el polvo y nebulosas emiten resplandor [0.0, 0.50].
    - exponent: Curva de respuesta no lineal del resplandor (1.0 = suave estándar, >1.0 = más concentrado).
    - tint_type: Clave en ORTON_PRESET_TINTS ("warm_gold", "neutral", "cool_blue", "halpha") o "custom".
    - custom_tint: Tupla (R, G, B) utilizada cuando tint_type == "custom".
    - tint_strength: Grado de modulación cromática del resplandor en [0.0, 1.0].
    - blend_mode: "soft_light" (contraste aterciopelado y resplandor en medios tonos),
                  "screen" (velo etéreo luminoso) o "additive" (acumulación fotónica brillante).
    - sky_mask: Máscara 2D de cielo [0.0, 1.0] (1.0 = cielo, 0.0 = suelo) para proteger el paisaje terrestre.
    - is_starless: Si es True, la imagen de entrada ya carece de estrellas (starless desacoplado con StarNet),
                   por lo que no requiere supresión morfológica de estrellas.
    """
    if strength <= 1e-4:
        return img_rgb

    h, w = img_rgb.shape[:2]

    m_c = None
    work_rgb = img_rgb
    if sky_mask is not None:
        from core.masking import pad_outside_mask
        m = np.squeeze(sky_mask).astype(np.float32)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        m_c = np.ascontiguousarray(m, dtype=np.float32)
        work_rgb = pad_outside_mask(img_rgb, m_c)

    # 1. Luminancia perceptiva ponderada
    luma = 0.2126 * work_rgb[..., 0] + 0.7152 * work_rgb[..., 1] + 0.0722 * work_rgb[..., 2]

    # 2. Conciencia estelar: si la imagen tiene estrellas, aislamos la emisión difusa
    if is_starless:
        glow_base = work_rgb
        diffuse_luma = luma
    else:
        # Supresión de picos puntuales estelares mediante filtro morfológico de apertura
        # Kernel elíptico adaptativo según resolución (mínimo 3, máximo 21)
        base_dim = int(ref_min_dim) if ref_min_dim is not None else min(h, w)
        k_size = max(3, int(round(base_dim * 0.005)) | 1)
        k_size = min(k_size, 21)
        if k_size >= 7 and min(h, w) >= 256:
            # Apertura en 0.5x para aislar fondo difuso ~16x más rápido
            sw, sh = max(32, w // 2), max(32, h // 2)
            ks = max(3, (k_size // 2) | 1)
            luma_s = cv2.resize(luma, (sw, sh), interpolation=cv2.INTER_AREA)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
            diffuse_luma = cv2.resize(cv2.morphologyEx(luma_s, cv2.MORPH_OPEN, kernel), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            diffuse_luma = cv2.morphologyEx(luma, cv2.MORPH_OPEN, kernel)

        # Máscara de estrellas puntuales detectadas
        star_peak = np.clip(luma - diffuse_luma, 0.0, 1.0)
        # Atenuamos fuertemente las estrellas puntuales en la fuente del resplandor
        # para que no se hinchen ni formen halos grotescos
        star_attenuation = 1.0 - np.clip(star_peak * 2.0, 0.0, 0.95)
        glow_base = work_rgb * star_attenuation[..., np.newaxis]

    # 3. Puerta de emisión por umbral en Rust
    thr = max(0.0, float(threshold))
    glow_source = astroloom_rs.compute_orton_glow_source_rs(
        np.ascontiguousarray(glow_base, dtype=np.float32),
        np.ascontiguousarray(diffuse_luma, dtype=np.float32),
        float(thr),
        float(exponent)
    )

    # 4. Difusión multi-escala (Celestial Bloom)
    # Combinamos dos componentes gaussianos: uno medio (sigma=radius) y otro amplio (sigma=2.5*radius)
    # para producir una caída exponencial orgánica y realista
    sigma1 = max(1.0, float(radius))
    sigma2 = max(2.5, float(radius * 2.5))

    # Optimizamos el cálculo reduciendo resolución de forma adaptativa según sigma
    min_dim = min(h, w)
    if min_dim > 400 and sigma1 > 12.0:
        scale1 = 0.25
    elif min_dim > 250 and sigma1 > 3.0:
        scale1 = 0.5
    else:
        scale1 = 1.0

    if scale1 < 1.0:
        s1_w = max(64, int(w * scale1))
        s1_h = max(64, int(h * scale1))
        src1 = cv2.resize(glow_source, (s1_w, s1_h), interpolation=cv2.INTER_AREA)
        blur1 = cv2.GaussianBlur(src1, (0, 0), sigmaX=sigma1 * scale1, sigmaY=sigma1 * scale1)

        if min_dim > 512 and sigma2 > 32.0:
            scale2 = 0.125
        elif min_dim > 400 and sigma2 > 12.0:
            scale2 = 0.25
        else:
            scale2 = scale1

        if scale2 < scale1:
            s2_w = max(32, int(w * scale2))
            s2_h = max(32, int(h * scale2))
            src2 = cv2.resize(src1, (s2_w, s2_h), interpolation=cv2.INTER_AREA)
            blur2_s = cv2.GaussianBlur(src2, (0, 0), sigmaX=sigma2 * scale2, sigmaY=sigma2 * scale2)
            blur2 = cv2.resize(blur2_s, (s1_w, s1_h), interpolation=cv2.INTER_LINEAR)
        else:
            blur2 = cv2.GaussianBlur(src1, (0, 0), sigmaX=sigma2 * scale1, sigmaY=sigma2 * scale1)

        small_bloom = (blur1 * 0.65) + (blur2 * 0.35)
        bloom = cv2.resize(small_bloom, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        blur1 = cv2.GaussianBlur(glow_source, (0, 0), sigmaX=sigma1, sigmaY=sigma1)
        blur2 = cv2.GaussianBlur(glow_source, (0, 0), sigmaX=sigma2, sigmaY=sigma2)
        bloom = (blur1 * 0.65) + (blur2 * 0.35)

    # 5. Modulación cromática del Glow
    raw_tint = ORTON_PRESET_TINTS.get(tint_type, custom_tint)
    t_arr = np.array(raw_tint, dtype=np.float32)
    max_t = max(1e-4, float(np.max(t_arr)))
    t_norm = t_arr / max_t

    c_eff = (1.0 - tint_strength) * np.ones(3, dtype=np.float32) + tint_strength * t_norm
    c_eff = c_eff / max(1e-4, float(np.max(c_eff)))

    # Fusión acelerada en Rust sin reservas intermedias
    return astroloom_rs.blend_orton_and_diffusion_rs(
        np.ascontiguousarray(img_rgb, dtype=np.float32),
        np.ascontiguousarray(bloom, dtype=np.float32),
        tint=np.ascontiguousarray(c_eff, dtype=np.float32),
        sky_mask=m_c,
        blend_mode=str(blend_mode),
        strength=float(strength)
    )
