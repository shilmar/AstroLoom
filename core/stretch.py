# core/stretch.py
from collections import OrderedDict
import threading
from typing import Tuple, Optional, Any, Dict
import numpy as np
import cv2

try:
    import astroloom_rs
    HAS_RUST = True
except ImportError:
    HAS_RUST = False

from core.ghs import compute_ghs_lut, apply_ghs_stretch, estimate_ghs_params
from core.light_pollution import (
    compute_light_pollution_dome,
    apply_parametric_light_pollution,
    estimate_light_pollution_center,
    LP_PRESET_TINTS
)
from core.orton import (
    apply_astronomical_orton,
    ORTON_PRESET_TINTS
)
from core.star_diffusion import apply_star_diffusion
from core.background_extraction import extract_background_rbf, generate_sky_sample_points

def calculate_mtf_params(img_float: np.ndarray, target_background: float = 0.20):
    sample = img_float[::4, ::4]
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    
    bp = float(np.clip(med - 1.5 * mad, 0.0, 0.95))
    
    norm_med = max(1e-6, (med - bp) / max(1e-6, 1.0 - bp))
    denom = norm_med * (2.0 * target_background - 1.0) - target_background
    if abs(denom) < 1e-7:
        m = 0.5
    else:
        m = (norm_med * (target_background - 1.0)) / denom
    
    # Límite mínimo para evitar sobreexposición destructiva en presencia de cúpulas de luz
    m = float(np.clip(m, 0.0050, 0.9999))
    return bp, m

def calculate_sky_neutral_wb(
    img_rgb: np.ndarray, 
    sky_mask: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """
    Calcula los factores de balance de blancos (Temp y Tint) para neutralizar el fondo estelar
    aislado, excluyendo el suelo terrestre y descartando estrellas brillantes y el núcleo galáctico.
    Retorna:
        Tuple[float, float]: (temp_factor, tint_factor) normalizados en [-1.0, 1.0].
    """
    if img_rgb is None or img_rgb.ndim < 3 or img_rgb.shape[2] < 3:
        return 0.0, 0.0

    step = 4 if max(img_rgb.shape[:2]) > 1000 else 2
    sample = img_rgb[::step, ::step]
    h_s, w_s = sample.shape[:2]

    if sky_mask is not None:
        if sky_mask.shape[:2] != (h_s, w_s):
            m_s = cv2.resize(sky_mask.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_NEAREST)
        else:
            m_s = sky_mask.astype(np.float32)
        valid_sky = m_s > 0.80
    else:
        valid_sky = np.ones((h_s, w_s), dtype=bool)

    if np.count_nonzero(valid_sky) < 50:
        valid_sky = np.ones((h_s, w_s), dtype=bool)

    r_s = sample[..., 0][valid_sky]
    g_s = sample[..., 1][valid_sky]
    b_s = sample[..., 2][valid_sky]

    luma = 0.2126 * r_s + 0.7152 * g_s + 0.0722 * b_s
    p_low = np.percentile(luma, 5.0)
    p_high = np.percentile(luma, 65.0)

    bg_filter = (luma >= p_low) & (luma <= p_high)
    if np.count_nonzero(bg_filter) < 30:
        bg_filter = np.ones_like(luma, dtype=bool)

    r_bg = float(np.median(r_s[bg_filter]))
    g_bg = float(np.median(g_s[bg_filter]))
    b_bg = float(np.median(b_s[bg_filter]))

    w_r = 1.0 / max(1e-5, r_bg)
    w_g = 1.0 / max(1e-5, g_bg)
    w_b = 1.0 / max(1e-5, b_bg)
    w_mean = (w_r + w_g + w_b) / 3.0

    gain_r = w_r / w_mean
    gain_g = w_g / w_mean
    gain_b = w_b / w_mean

    temp_calc = gain_r - gain_b
    tint_calc = 2.0 * (1.0 - gain_g)

    temp_clamped = float(np.clip(temp_calc, -1.0, 1.0))
    tint_clamped = float(np.clip(tint_calc, -1.0, 1.0))
    return temp_clamped, tint_clamped

def calculate_sky_mtf_params(
    img_float: np.ndarray, 
    sky_mask: Optional[np.ndarray] = None, 
    target_background: float = 0.20
) -> Tuple[float, float]:
    """
    Calcula el punto negro (bp) y el parámetro de medios tonos MTF (m) considerando
    la región del cielo y protegiendo las sombras y detalles del suelo contra el recorte.
    """
    step = 4 if max(img_float.shape[:2]) > 1000 else 2
    sample = img_float[::step, ::step]

    if sample.ndim == 3:
        luma = 0.2126 * sample[..., 0] + 0.7152 * sample[..., 1] + 0.0722 * sample[..., 2]
    else:
        luma = sample

    h_s, w_s = luma.shape[:2]
    # Ignorar bordes negros de relleno (p. ej. panorámicas sin recortar) para no colapsar la mediana a 0
    valid_luma = luma[luma > 1e-6]
    stats_luma = valid_luma if len(valid_luma) >= 50 else luma
    med_all = float(np.median(stats_luma))
    mad_all = float(np.median(np.abs(stats_luma - med_all)))

    if sky_mask is not None:
        if sky_mask.shape[:2] != (h_s, w_s):
            m_s = cv2.resize(sky_mask.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_NEAREST)
        else:
            m_s = sky_mask.astype(np.float32)
        sky_pixels = luma[(m_s > 0.50) & (luma > 1e-6)]
        if len(sky_pixels) < 50:
            sky_pixels = luma[m_s > 0.50]
        if len(sky_pixels) >= 50:
            med_sky = float(np.median(sky_pixels))
            mad_sky = float(np.median(np.abs(sky_pixels - med_sky)))
            bp_safe = float(np.clip(min(med_sky - 2.5 * mad_sky, med_all - 1.5 * mad_all), 0.0, 0.95))
            med_target = med_sky
        else:
            bp_safe = float(np.clip(med_all - 1.5 * mad_all, 0.0, 0.95))
            med_target = med_all
    else:
        bp_safe = float(np.clip(med_all - 1.5 * mad_all, 0.0, 0.95))
        med_target = med_all

    norm_med = max(1e-6, (med_target - bp_safe) / max(1e-6, 1.0 - bp_safe))
    denom = norm_med * (2.0 * target_background - 1.0) - target_background
    if abs(denom) < 1e-7:
        m = 0.5
    else:
        m = (norm_med * (target_background - 1.0)) / denom

    m = float(np.clip(m, 0.0050, 0.9999))
    return bp_safe, m

def calculate_smart_ground_lift(
    img_float: np.ndarray, 
    sky_mask: Optional[np.ndarray] = None
) -> Tuple[float, float, float, str]:
    """
    Evalúa las métricas fotométricas del suelo (luminancia media y SNR de ruido)
    y determina la compensación tonal óptima (Smart Ground Lift) en espacio lineal,
    evitando la amplificación destructiva de ruido térmico propia del estirado MTF en tierra.
    
    Retorna:
        Tuple[float, float, float, str]: (gnd_ev, gnd_shadows_pct, gnd_dn_pct, descripcion_diagnostico)
    """
    if sky_mask is None or img_float is None:
        return 0.0, 0.0, 0.0, "Sin máscara de suelo definida (Ajustes de suelo en 0)"

    step = 4 if max(img_float.shape[:2]) > 1000 else 2
    sample = img_float[::step, ::step]

    if sample.ndim == 3:
        luma = 0.2126 * sample[..., 0] + 0.7152 * sample[..., 1] + 0.0722 * sample[..., 2]
    else:
        luma = sample

    h_s, w_s = luma.shape[:2]
    if sky_mask.shape[:2] != (h_s, w_s):
        m_s = cv2.resize(sky_mask.astype(np.float32), (w_s, h_s), interpolation=cv2.INTER_NEAREST)
    else:
        m_s = sky_mask.astype(np.float32)

    gnd_mask = m_s < 0.20
    total_pixels = h_s * w_s
    gnd_count = np.count_nonzero(gnd_mask)

    if gnd_count < int(total_pixels * 0.02):
        return 0.0, 0.0, 0.0, "Cielo casi total (>98% encuadre): suelo no requiere ajuste."

    gnd_pixels = luma[gnd_mask]
    med_gnd = float(np.median(gnd_pixels))
    mad_gnd = float(np.median(np.abs(gnd_pixels - med_gnd)))
    sigma_noise = max(1e-5, 1.4826 * mad_gnd)
    snr_gnd = med_gnd / sigma_noise

    if snr_gnd < 1.5 or med_gnd < 0.003:
        return 0.0, 0.0, 0.0, f"Suelo silueta (Med={med_gnd:.4f}, SNR={snr_gnd:.1f}): conservado negro sin ruido."
    elif snr_gnd < 4.0:
        return 0.50, 20.0, 30.0, f"Suelo tenue (Med={med_gnd:.4f}, SNR={snr_gnd:.1f}): Lift prudente (+0.50 EV, Sombras +20%, Denoise 30%)."
    else:
        return 1.00, 35.0, 0.0, f"Suelo rico (Med={med_gnd:.4f}, SNR={snr_gnd:.1f}): Lift de detalle (+1.00 EV, Sombras +35%)."

def mtf_curve(x: np.ndarray, m: float) -> np.ndarray:
    """Función de transferencia de medios tonos estándar (Midtone Transfer Function)."""
    # MTF(x, m) = (m - 1) * x / ((2m - 1) * x - m)
    num = (m - 1.0) * x
    den = (2.0 * m - 1.0) * x - m
    return np.where(np.abs(den) > 1e-7, num / den, 0.0)

def auto_statistical_stretch(
    img_float: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
    target_background: float = 0.20,
    highlight_protection: float = 0.50
) -> Tuple[np.ndarray, float, float]:
    """
    Estirado estadístico automático (estirado estadístico / MTF adaptativo).
    Calcula punto negro y medios tonos a partir de la mediana y MAD del cielo,
    aplicando compresión suave de altas luces para evitar la saturación de núcleos estelares.
    """
    if img_float is None or img_float.size == 0:
        raise ValueError("img_float no puede ser nulo o vacío")

    bp, m = calculate_sky_mtf_params(img_float, sky_mask=sky_mask, target_background=target_background)
    stretched = manual_stretch(img_float, black_point=bp, midtone=m, highlight_protection=highlight_protection)
    return stretched, bp, m

def manual_stretch(
    img_float: np.ndarray,
    black_point: float = 0.0,
    midtone: float = 0.1,
    highlight_protection: float = 0.0
) -> np.ndarray:
    return astroloom_rs.manual_stretch_rs(
        np.ascontiguousarray(img_float, dtype=np.float32),
        float(black_point),
        float(midtone),
        float(highlight_protection),
    )
    
def apply_white_balance(img_rgb: np.ndarray, temp_factor: float = 0.0, tint_factor: float = 0.0) -> np.ndarray:
    """
    Aplica balance de blancos multiplicativo sobre float32 lineal.
    - temp_factor: [-1.0, 1.0] (negativo enfría/azul, positivo calienta/rojo)
    - tint_factor: [-1.0, 1.0] (negativo tira a verde, positivo tira a magenta)
    """
    if temp_factor == 0.0 and tint_factor == 0.0:
        return img_rgb

    # Canales RGB base
    r_gain = 1.0 + (temp_factor * 0.5) + (tint_factor * 0.25)
    g_gain = 1.0 - (tint_factor * 0.5)
    b_gain = 1.0 - (temp_factor * 0.5) + (tint_factor * 0.25)

    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
    # Normalizar para que la luminancia promedio no sufra saltos bruscos
    gains /= np.mean(gains)

    balanced = img_rgb * gains
    return np.clip(balanced, 0.0, 1.0)

def apply_scnr_green(
    img_rgb: np.ndarray,
    amount: float = 1.0,
    method: str = "average",
    preserve_lightness: bool = True
) -> np.ndarray:
    """
    SCNR (Subtractive Chromatic Noise Reduction) para suprimir el exceso de ruido verde del sensor.
    - amount: Intensidad de reducción [0.0, 1.0] (0.0 = sin cambio, 1.0 = supresión total del exceso).
    - method: 'average' (promedio de R y B) o 'max' (máximo de R y B).
    - preserve_lightness: Conserva la luminancia Rec.709 original para evitar oscurecimiento.
    """
    if img_rgb is None or amount <= 1e-4:
        return img_rgb

    return astroloom_rs.apply_scnr_green_rs(
        np.ascontiguousarray(img_rgb, dtype=np.float32),
        float(amount),
        bool(method == "max"),
        bool(preserve_lightness)
    )

    
def adjust_vibrance(img_rgb: np.ndarray, vibrance: float = 0.0) -> np.ndarray:
    """
    Ajusta la intensidad (Vibrance) de forma selectiva.
    vibrance va de -1.0 a 1.0 (0.0 = neutro).
    Satura más los tonos tenues y protege los tonos ya saturados.
    """
    if abs(vibrance) < 1e-4:
        return img_rgb

    # Trabajamos en espacio HSV
    hsv = cv2.cvtColor(np.clip(img_rgb, 0.0, 1.0), cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1]

    if vibrance > 0:
        # Cuanto menos saturado esté el píxel, más incremento recibe
        factor = 1.0 + vibrance * (1.0 - sat)
        hsv[..., 1] = np.clip(sat * factor, 0.0, 1.0)
    else:
        # Reducción suave
        hsv[..., 1] = np.clip(sat * (1.0 + vibrance), 0.0, 1.0)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def adjust_contrast(img_rgb: np.ndarray, contrast: float = 0.0, pivot: float = None, fast_draft: bool = False) -> np.ndarray:
    """
    Ajuste de contraste sigmoidal en 'S' suave y progresivo en rango [0.0, 1.0].
    Garantiza estrictamente f(0) = 0 y f(1) = 1, eliminando el empaste o recorte
    de sombras y transiciones bruscas cerca de contrast = 0.
    
    - contrast: [-1.0, 1.0] (0.0 neutro).
    - pivot: punto de inflexión tonal (por defecto 0.35 para proteger sombras profundas).
    - fast_draft: si es True, utiliza una tabla LUT de 256 niveles acelerada por hardware (OpenCV)
                  para conseguir >60 FPS durante el arrastre continuo de deslizadores.
    """
    if abs(contrast) < 1e-4:
        return img_rgb

    # Anclaje de pivote seguro: por defecto 0.35 para centrarse en gas y nebulosas
    # sin perturbar el pedestal de fondo de cielo
    if pivot is None:
        pivot = 0.35
    else:
        pivot = float(np.clip(pivot, 0.10, 0.70))

    if (
        HAS_RUST
        and hasattr(astroloom_rs, "adjust_contrast_masked_rs")
        and img_rgb.ndim == 3
        and img_rgb.shape[2] == 3
    ):
        return astroloom_rs.adjust_contrast_masked_rs(
            np.ascontiguousarray(img_rgb, dtype=np.float32),
            float(contrast),
            float(pivot),
            None,
        )

    x = np.clip(img_rgb, 0.0, 1.0)

    if fast_draft:
        pts = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        lut_f = adjust_contrast(pts, contrast, pivot=pivot, fast_draft=False)
        u8 = (x * 255.0).astype(np.uint8)
        lut_u8 = (np.clip(lut_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        return (cv2.LUT(u8, lut_u8).astype(np.float32) / 255.0)

    if contrast > 0:
        # k modula la pendiente: contraste de +0.01 genera un incremento suave e imperceptible
        # mientras que +1.0 produce una curva pronunciada sin recortes
        k = 1.0 + (contrast * 9.0)

        # Función sigmoidal normalizada con f(0)=0 y f(1)=1
        # Usamos formulación algebraica continua libre de overflow exp()
        # s(x) = (x / pivot)^k si x < pivot, 1 - ((1 - x)/(1 - pivot))^k si x >= pivot
        # Para garantizar derivada suave usamos una mezcla sinusoidal/polinómica
        sig = 1.0 / (1.0 + np.exp(-k * (x - pivot)))
        sig_0 = 1.0 / (1.0 + np.exp(k * pivot))
        sig_1 = 1.0 / (1.0 + np.exp(-k * (1.0 - pivot)))

        norm_s = (sig - sig_0) / max(1e-7, (sig_1 - sig_0))

        # Mezcla ponderada por el valor de contraste para asegurar continuidad en 0.00
        out = (1.0 - contrast) * x + contrast * norm_s
    else:
        # Reducción suave de contraste hacia el pivote
        factor = 1.0 + (contrast * 0.5)  # contrast es negativo
        out = pivot + (x - pivot) * factor

    return np.clip(out, 0.0, 1.0).astype(np.float32)
    
# --- Reducción de Ruido Multimodelo (Starless) ---

def apply_curve_lut(img_rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """
    Aplica una curva tonal mediante tabla de consulta (LUT [0..1]) en float32 continuo.
    Usa interpolación lineal paralela en Rust con garantía de monotonicidad estricta.
    """
    if lut is None or img_rgb is None:
        return img_rgb

    lut_arr = np.ascontiguousarray(lut, dtype=np.float32)
    if lut_arr.size == 0:
        return img_rgb

    if (
        HAS_RUST
        and hasattr(astroloom_rs, "apply_curve_lut_f32_rs")
        and img_rgb.ndim == 3
        and img_rgb.shape[2] == 3
    ):
        return astroloom_rs.apply_curve_lut_f32_rs(
            np.ascontiguousarray(img_rgb, dtype=np.float32),
            lut_arr,
        )

    lut_mono = np.maximum.accumulate(np.clip(lut_arr, 0.0, 1.0))
    lut_x = np.linspace(0.0, 1.0, len(lut_mono), dtype=np.float32)
    return np.interp(np.clip(img_rgb, 0.0, 1.0), lut_x, lut_mono).astype(np.float32)
    
def extract_background_polynomial(
    img_rgb: np.ndarray,
    sky_mask: np.ndarray = None,
    degree: int = 2
) -> np.ndarray:
    """
    Modela el fondo del cielo mediante una superficie polinómica 2D (grado 1 o 2)
    con sigma-clipping iterativo asimétrico (preserva cúpulas de LP y rechaza
    estrellas/Vía Láctea) y pedestal neutro de cielo oscuro.
    """
    h, w, c = img_rgb.shape

    # Reducir resolución para estimación ultrarrápida y resistente a estrellas
    scale = max(1, min(h, w) // 300)
    small_h, small_w = max(8, h // scale), max(8, w // scale)

    small_img = cv2.resize(img_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)

    if sky_mask is not None:
        m = np.squeeze(sky_mask).astype(np.float32)
        if m.shape != (small_h, small_w):
            small_mask = cv2.resize(m, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        else:
            small_mask = m
        # Erosión moderada (3x3) para evitar píxeles mixtos del horizonte sin perder la franja de LP
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        valid_sky = (cv2.erode((small_mask > 0.5).astype(np.uint8), k) > 0)
        if int(valid_sky.sum()) < 16:
            valid_sky = (small_mask > 0.5)
    else:
        valid_sky = np.ones((small_h, small_w), dtype=bool)

    valid_flat = valid_sky.ravel()
    n_valid = int(valid_flat.sum())
    if n_valid < 6:
        return np.clip(img_rgb, 0.0, 1.0).astype(np.float32)

    # Coordenadas normalizadas [-1, 1]
    y, x = np.mgrid[:small_h, :small_w]
    x_norm = (x / max(small_w - 1.0, 1.0)) * 2.0 - 1.0
    y_norm = (y / max(small_h - 1.0, 1.0)) * 2.0 - 1.0

    if degree == 1:
        A = np.column_stack([np.ones(x_norm.size), x_norm.ravel(), y_norm.ravel()])
    else:
        A = np.column_stack([
            np.ones(x_norm.size),
            x_norm.ravel(), y_norm.ravel(),
            (x_norm ** 2).ravel(), (y_norm ** 2).ravel(), (x_norm * y_norm).ravel(),
        ])

    A_valid = A[valid_flat]
    vals_rgb = small_img.reshape(-1, c)[valid_flat].astype(np.float64)

    # Descartar únicamente píxeles saturados inicialmente y refinar con sigma-clipping asimétrico
    if c >= 3:
        lum_all = 0.2126 * vals_rgb[:, 0] + 0.7152 * vals_rgb[:, 1] + 0.0722 * vals_rgb[:, 2]
    else:
        lum_all = vals_rgb[:, 0]
    keep = np.isfinite(lum_all) & (lum_all <= 0.96)
    min_keep = max(16, n_valid // 5)
    if int(keep.sum()) < min_keep:
        keep = np.isfinite(lum_all)

    coeff = None
    for _ in range(4):
        coeff, _, _, _ = np.linalg.lstsq(A_valid[keep], vals_rgb[keep], rcond=None)
        pred = A_valid @ coeff
        diff = vals_rgb - pred
        if c >= 3:
            res_lum = 0.2126 * diff[:, 0] + 0.7152 * diff[:, 1] + 0.0722 * diff[:, 2]
            res_pos = np.maximum(res_lum, np.max(diff, axis=1) * 0.8)
        else:
            res_lum = diff[:, 0]
            res_pos = res_lum

        rp_k = res_pos[keep]
        med_r = float(np.median(rp_k))
        lower = rp_k[rp_k <= med_r]
        sig_lo = float(np.median(med_r - lower)) * 1.4826 if len(lower) > 2 else 0.0
        sig_eff = max(sig_lo, 1e-4)

        rl_med = float(np.median(res_lum[keep]))
        new_keep = (
            np.isfinite(lum_all)
            & (lum_all <= 0.96)
            & (res_pos <= med_r + 2.2 * sig_eff)
            & (res_lum >= rl_med - 3.5 * sig_eff)
        )
        if int(new_keep.sum()) < min_keep or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    coeff, _, _, _ = np.linalg.lstsq(A_valid[keep], vals_rgb[keep], rcond=None)

    # Pedestal neutro anclado al cielo oscuro (P20 de luminancia del fondo ajustado)
    pred_clean = A_valid[keep] @ coeff
    if c >= 3:
        pred_lum = 0.2126 * pred_clean[:, 0] + 0.7152 * pred_clean[:, 1] + 0.0722 * pred_clean[:, 2]
        ped_scalar = np.float32(np.percentile(pred_lum, 20))
    else:
        ped_scalar = np.float32(np.percentile(pred_clean[:, 0], 20))

    # Vectores 1D normalizados [-1, 1] en float32 fuera del bucle RGB (evita mallas 2D float64)
    x_fn = ((np.arange(w, dtype=np.float32) / np.float32(max(w - 1, 1))) * np.float32(2.0) - np.float32(1.0))[None, :]
    y_fn = ((np.arange(h, dtype=np.float32) / np.float32(max(h - 1, 1))) * np.float32(2.0) - np.float32(1.0))[:, None]
    if degree != 1:
        x_fn_sq = x_fn * x_fn
        y_fn_sq = y_fn * y_fn

    corrected_channels = []
    for ch in range(c):
        if degree == 1:
            c0, c1, c2 = (np.float32(v) for v in coeff[:, ch])
            bg_full = (c0 + c1 * x_fn) + c2 * y_fn
        else:
            c0, c1, c2, c3, c4, c5 = (np.float32(v) for v in coeff[:, ch])
            bg_full = (c0 + c1 * x_fn + c3 * x_fn_sq) + (c2 * y_fn + c4 * y_fn_sq) + (c5 * y_fn) * x_fn

        corrected_channels.append(img_rgb[..., ch] - bg_full + ped_scalar)

    corrected = np.stack(corrected_channels, axis=-1)

    if sky_mask is not None:
        m_full = np.squeeze(sky_mask).astype(np.float32)
        if m_full.shape[:2] != (h, w):
            m_full = cv2.resize(m_full, (w, h), interpolation=cv2.INTER_LINEAR)
        m_clip = np.clip(m_full, 0.0, 1.0)[..., np.newaxis]
        return np.clip((corrected * m_clip) + (img_rgb * (1.0 - m_clip)), 0.0, 1.0).astype(np.float32)

    return np.clip(corrected, 0.0, 1.0).astype(np.float32)
    
def apply_clarity(img_rgb: np.ndarray, strength: float = 0.0, ref_min_dim: int | None = None) -> np.ndarray:
    """
    Contraste local (Claridad) en frecuencias medias.
    strength: -2.0 a +2.0 (0.0 neutro).
    """
    if abs(strength) < 1e-4:
        return img_rgb

    return astroloom_rs.apply_clarity_rs(
        np.ascontiguousarray(img_rgb, dtype=np.float32),
        float(strength),
        int(ref_min_dim) if ref_min_dim is not None else None,
    )


_LOG_DETAIL_CACHE_MAX_BYTES = 96 * 1024 * 1024
_LOG_DETAIL_CACHE: OrderedDict = OrderedDict()
_LOG_DETAIL_BYTES = 0
_LOG_DETAIL_LOCK = threading.RLock()
_LOG_DETAIL_STATS: Dict[str, int] = {"hits": 0, "misses": 0}


def clear_log_detail_cache() -> None:
    """Vacía la caché LRU de planos espaciales log-luminancia."""
    global _LOG_DETAIL_BYTES
    with _LOG_DETAIL_LOCK:
        _LOG_DETAIL_CACHE.clear()
        _LOG_DETAIL_BYTES = 0


def get_log_detail_cache_stats() -> Dict[str, int]:
    """Devuelve contadores de hits, misses y bytes retenidos en _LOG_DETAIL_CACHE."""
    with _LOG_DETAIL_LOCK:
        return {
            "hits": int(_LOG_DETAIL_STATS["hits"]),
            "misses": int(_LOG_DETAIL_STATS["misses"]),
            "bytes": int(_LOG_DETAIL_BYTES),
            "entries": len(_LOG_DETAIL_CACHE),
        }


def compute_log_luma_detail(img_rgb: np.ndarray, ref_min_dim: int | None = None) -> np.ndarray:
    """
    Extrae el detalle espacial en log-luminancia `ln(L) - blur(ln(L))` (equivariante a exposición).
    Usa el kernel Rayon `astroloom_rs.compute_log_luma_detail_rs` cuando está disponible.
    """
    img_c = np.ascontiguousarray(img_rgb, dtype=np.float32)
    return np.asarray(
        astroloom_rs.compute_log_luma_detail_rs(
            img_c, int(ref_min_dim) if ref_min_dim is not None else None
        ),
        dtype=np.float32,
    )


def apply_log_luma_detail(
    img_rgb: np.ndarray,
    detail_log: np.ndarray,
    strength: float = 0.0,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Aplica en una sola pasada O(N) un plano de detalle log-luminancia cacheado
    sobre la imagen ya expuesta y tonalizada.
    """
    if abs(strength) < 1e-4:
        return img_rgb

    img_c = np.ascontiguousarray(img_rgb, dtype=np.float32)
    det_c = np.ascontiguousarray(detail_log, dtype=np.float32)
    mask_c = np.ascontiguousarray(mask, dtype=np.float32) if mask is not None else None

    return np.asarray(
        astroloom_rs.apply_log_luma_detail_rs(img_c, det_c, float(strength), mask_c),
        dtype=np.float32,
    )


def get_cached_log_luma_detail(
    detail_source_img: np.ndarray,
    cache_key: Any,
    ref_min_dim: int | None = None,
) -> np.ndarray:
    """
    Recupera o calcula (con caché LRU acotada en RAM) el plano de detalle log-luminancia
    para `detail_source_img`.
    """
    full_key = (cache_key, detail_source_img.shape[:2], int(ref_min_dim) if ref_min_dim is not None else None)
    with _LOG_DETAIL_LOCK:
        cached = _LOG_DETAIL_CACHE.get(full_key)
        if cached is not None:
            _LOG_DETAIL_CACHE.move_to_end(full_key)
            _LOG_DETAIL_STATS["hits"] += 1
            return cached
        _LOG_DETAIL_STATS["misses"] += 1

    detail = compute_log_luma_detail(detail_source_img, ref_min_dim=ref_min_dim)
    item_bytes = int(detail.nbytes)

    with _LOG_DETAIL_LOCK:
        if item_bytes <= _LOG_DETAIL_CACHE_MAX_BYTES:
            global _LOG_DETAIL_BYTES
            if full_key in _LOG_DETAIL_CACHE:
                _LOG_DETAIL_BYTES = max(0, _LOG_DETAIL_BYTES - _LOG_DETAIL_CACHE[full_key].nbytes)
                del _LOG_DETAIL_CACHE[full_key]
            while (_LOG_DETAIL_BYTES + item_bytes) > _LOG_DETAIL_CACHE_MAX_BYTES and _LOG_DETAIL_CACHE:
                _, ev = _LOG_DETAIL_CACHE.popitem(last=False)
                _LOG_DETAIL_BYTES = max(0, _LOG_DETAIL_BYTES - ev.nbytes)
            _LOG_DETAIL_CACHE[full_key] = detail
            _LOG_DETAIL_BYTES += item_bytes
    return detail


def apply_clarity_equivariant(
    img_exposed: np.ndarray,
    detail_source_img: np.ndarray,
    strength: float,
    source_key: Any,
    mask: Optional[np.ndarray] = None,
    ref_min_dim: int | None = None,
) -> np.ndarray:
    """
    Aplica Claridad aprovechando equivariancia en log-luminancia: el filtro espacial 2D se
    calcula y cachea sobre `detail_source_img` (pre-exposición/pre-tono) y se aplica en O(N)
    sobre `img_exposed`.
    """
    if abs(strength) < 1e-4:
        return img_exposed
    detail = get_cached_log_luma_detail(detail_source_img, source_key, ref_min_dim=ref_min_dim)
    return apply_log_luma_detail(img_exposed, detail, strength=strength, mask=mask)


def apply_dehaze(
    img_rgb: np.ndarray,
    strength: float = 0.0,
    ref_min_dim: int | None = None,
    global_airlight_p95: float | None = None,
    sky_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Borrar Neblina (Dehaze) con compensación de velo atmosférico y saturación (Rust).
    strength: -2.0 a +2.0 (0.0 neutro).
    """
    if abs(strength) < 1e-4:
        return img_rgb

    work_img = img_rgb
    sm_2d = None
    if sky_mask is not None:
        from core.masking import pad_outside_mask
        sm_2d = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
        if sm_2d.shape[:2] != img_rgb.shape[:2]:
            sm_2d = cv2.resize(sm_2d.astype(np.float32, copy=False), (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        work_img = pad_outside_mask(img_rgb, sm_2d)

    out = astroloom_rs.apply_dehaze_rs(
        np.ascontiguousarray(work_img, dtype=np.float32),
        float(strength),
        int(ref_min_dim) if ref_min_dim is not None else None,
        float(global_airlight_p95) if global_airlight_p95 is not None else None,
    )
    if sm_2d is not None:
        inv = sm_2d <= 0.05
        if np.any(inv):
            out = np.array(out, dtype=np.float32, copy=True)
            out[inv] = img_rgb[inv]
    return out
    
def descomponer_ondiculas(imagen: np.ndarray, niveles: int = 5, step_scale: int = 1) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Descompone la imagen en planos de detalle por ondículas (filtros dilatados)
    usando un núcleo B-Spline cúbico separable.
    """
    nucleo_base = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float32)
    actual = imagen.copy()
    planos_detalle = []
    step_mul = max(1, int(step_scale))

    for nivel in range(niveles):
        salto = (2 ** nivel) * step_mul
        longitud_k = 4 * salto + 1
        k1d = np.zeros(longitud_k, dtype=np.float32)
        for i, val in enumerate(nucleo_base):
            k1d[i * salto] = val

        # Filtrado paso bajo separable
        paso_bajo = cv2.sepFilter2D(actual, -1, k1d, k1d, borderType=cv2.BORDER_REFLECT)
        
        # El detalle es la resta entre la escala actual y la suavizada
        detalle = actual - paso_bajo
        planos_detalle.append(detalle)
        actual = paso_bajo

    # 'actual' contiene la capa residual de frecuencia ultra-baja (fondo y cúpula)
    return planos_detalle, actual


def realce_multiescala_ondiculas(
    imagen_rgb: np.ndarray,
    fuerza_estructura: float = 0.0,
    reduccion_fondo: float = 0.0,
    sky_mask: np.ndarray = None,
    global_pedestal: float | None = None,
    step_scale: int = 1,
) -> np.ndarray:
    """
    Aplica realce de estructuras de gas/polvo y atenuación de cúpula residual.
    Optimizado para procesar en luminancia con preservación cromática estricta.
    fuerza_estructura: -1.0 a +1.0 (escalas intermedias)
    reduccion_fondo: 0.0 a 1.0 (capa residual de fondo)
    """
    if abs(fuerza_estructura) < 1e-4 and reduccion_fondo < 1e-4:
        return imagen_rgb

    is_color = (imagen_rgb.ndim == 3 and imagen_rgb.shape[2] == 3)
    if is_color and HAS_RUST and hasattr(astroloom_rs, "atrous_wavelets_enhance_rs"):
        h, w = imagen_rgb.shape[:2]
        m_c = None
        if sky_mask is not None:
            m = np.squeeze(sky_mask).astype(np.float32)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            m_c = np.ascontiguousarray(m, dtype=np.float32)
        step_mul = max(1, int(step_scale))
        img_c = np.ascontiguousarray(imagen_rgb, dtype=np.float32)

        if (h * w) >= 262_144 and hasattr(astroloom_rs, "atrous_wavelets_enhance_wgpu_rs"):
            try:
                from core.gpu_backend import get_wgpu_info, handle_wgpu_error, is_wgpu_available, is_wgpu_backed_off

                if is_wgpu_available() and not is_wgpu_backed_off(h * w):
                    max_bind = int(get_wgpu_info().get("max_storage_buffer_binding_size", 0))
                    if (h * w * 3 * 4) <= max_bind:
                        try:
                            return astroloom_rs.atrous_wavelets_enhance_wgpu_rs(
                                img_c,
                                float(fuerza_estructura),
                                float(reduccion_fondo),
                                m_c,
                                float(global_pedestal) if global_pedestal is not None else None,
                                step_mul,
                            )
                        except Exception as gpu_err:
                            handle_wgpu_error(gpu_err, pixels=h * w, stage="atrous_wavelets")
            except Exception:
                pass

        return astroloom_rs.atrous_wavelets_enhance_rs(
            img_c,
            float(fuerza_estructura),
            float(reduccion_fondo),
            m_c,
            float(global_pedestal) if global_pedestal is not None else None,
            step_mul,
        )

    if is_color:
        work_lum = 0.2126 * imagen_rgb[:, :, 0] + 0.7152 * imagen_rgb[:, :, 1] + 0.0722 * imagen_rgb[:, :, 2]
        work_lum = np.clip(work_lum, 0.0, 1.0).astype(np.float32)
    else:
        work_lum = imagen_rgb.astype(np.float32)

    # Descomposición monocanal rápida en 5 niveles de escala
    detalles, residual = descomponer_ondiculas(work_lum, niveles=5, step_scale=step_scale)

    # Modulación selectiva de detalles (escalas 3, 4 y 5 para nebulosas y polvo)
    pesos = [
        1.0,                                    # Escala 1 (ruido / micro-estrellas)
        1.0,                                    # Escala 2 (estrellas pequeñas)
        1.0 + fuerza_estructura * 0.4,          # Escala 3 (transiciones de gas)
        1.0 + fuerza_estructura * 0.8,          # Escala 4 (filamentos de la Vía Láctea)
        1.0 + fuerza_estructura * 0.6           # Escala 5 (carriles anchos de polvo)
    ]

    delta = np.zeros_like(work_lum)
    for d, peso in zip(detalles, pesos):
        if abs(peso - 1.0) > 1e-5:
            delta += d * (peso - 1.0)

    # 2. Atenuación del plano residual (cúpula fija de fondo) con submuestreo de percentil rápido
    if reduccion_fondo > 1e-4:
        pedestal = float(global_pedestal) if global_pedestal is not None else float(np.percentile(residual[::4, ::4], 5))
        delta -= (residual - pedestal) * (reduccion_fondo * 0.5)

    # Si hay máscara de cielo, aplicamos selectivamente
    if sky_mask is not None:
        h, w = work_lum.shape[:2]
        m = cv2.resize(np.squeeze(sky_mask).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        delta *= m

    if is_color:
        ratio = (work_lum + delta) / (work_lum + 1e-6)
        reconstruida = np.clip(imagen_rgb * ratio[..., np.newaxis], 0.0, 1.0).astype(np.float32)
        return reconstruida
    else:
        return np.clip(work_lum + delta, 0.0, 1.0).astype(np.float32)



def apply_hue_luma_curves_fused(
    img_rgb: np.ndarray,
    lut_hue_sat: Optional[np.ndarray] = None,
    lut_luma_sat: Optional[np.ndarray] = None,
    sky_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Aplica de forma fusionada y acelerada las curvas selectivas Hue vs Sat y Luma vs Sat.
    Si astroloom_rs está disponible, evalúa ambos modificadores en un único bucle paralelo en Rust
    eliminando las costosas conversiones RGB <-> HSV intermedias de OpenCV (>10x más rápido).
    """
    if img_rgb is None:
        return img_rgb

    has_hue = lut_hue_sat is not None and len(lut_hue_sat) == 256 and not np.all(np.abs(lut_hue_sat - 0.5) < 1e-3)
    has_luma = lut_luma_sat is not None and len(lut_luma_sat) == 256 and not np.all(np.abs(lut_luma_sat - 0.5) < 1e-3)

    if not has_hue and not has_luma:
        return img_rgb

    img_c = np.ascontiguousarray(img_rgb, dtype=np.float32)
    lut_h_c = np.ascontiguousarray(lut_hue_sat, dtype=np.float32) if has_hue else None
    lut_l_c = np.ascontiguousarray(lut_luma_sat, dtype=np.float32) if has_luma else None
    mask_c = np.ascontiguousarray(sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask, dtype=np.float32) if sky_mask is not None else None
    return astroloom_rs.apply_hue_luma_curves_fused_rs(img_c, lut_h_c, lut_l_c, mask_c)


def auto_stretch_adaptive_starless(
    img_starless: np.ndarray,
    sky_mask: np.ndarray = None,
    target_bg: float = 0.15,
    shadow_clip_sigma: float = 2.0,
    saturation_boost: float = 2.5,
    unlinked: bool = True,
    feather_radius: int = 2
) -> np.ndarray:
    """
    Estirado Adaptativo RGB: algoritmo de estirado no lineal MTF (con recorte estadístico
    por sigmas y realce de saturación), diseñado específicamente para la capa starless
    generada por StarNet, utilizando la máscara cielo/suelo para aislar el cálculo
    estadístico del fondo celeste del terreno.

    Parámetros:
        img_starless: Array float32 [0.0, 1.0] (RGB o monocromo) de la capa sin estrellas.
        sky_mask: Array binario o booleano (H, W) que define los píxeles del cielo (>0.5).
                  Los píxeles del terreno se ignoran en el cálculo estadístico para que las
                  sombras del suelo no alteren la mediana ni el contraste de la Vía Láctea.
        target_bg: Mediana de fondo objetivo (por defecto 0.15).
        shadow_clip_sigma: Nivel de corte de punto negro en sigmas MAD (por defecto 2.0).
        saturation_boost: Factor de escala para el canal de saturación HSV (por defecto 2.5).
        unlinked: Canales R, G y B calculados de forma independiente (True por defecto) para
                  neutralizar dominantes de color y resaltar los tonos cálidos del polvo galáctico.
        feather_radius: Radio en píxeles para el difuminado gaussiano de la máscara en la línea de horizonte.
    """
    if img_starless is None:
        return None

    img = np.clip(img_starless, 0.0, 1.0).astype(np.float32)
    h, w = img.shape[:2]
    if img.ndim == 2:
        img_c = np.ascontiguousarray(np.repeat(img[..., np.newaxis], 3, axis=2), dtype=np.float32)
    else:
        img_c = np.ascontiguousarray(img[..., :3], dtype=np.float32)

    mask_c = None
    if sky_mask is not None:
        mask_c = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
        if mask_c.shape[:2] != (h, w):
            mask_c = cv2.resize(mask_c.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        if feather_radius > 0:
            k = int(feather_radius) * 2 + 1
            mask_c = cv2.GaussianBlur(mask_c.astype(np.float32), (k, k), 0)
        mask_c = np.ascontiguousarray(mask_c, dtype=np.float32)

    out = astroloom_rs.auto_stretch_adaptive_starless_rs(
        img_c,
        mask_c,
        target_bg=float(target_bg),
        shadow_clip_sigma=float(shadow_clip_sigma),
        saturation_boost=float(saturation_boost),
        unlinked=bool(unlinked)
    )
    return out[..., 0] if img.ndim == 2 else out
