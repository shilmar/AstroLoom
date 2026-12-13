"""Operaciones de fusión de capas ráster (Blend Modes y Blend If)."""
from typing import Optional, Tuple, Union

import numpy as np

from core.mask_layers.constants import (
    BLEND_MODE_LUMINOSITY,
    BLEND_MODE_MULTIPLY,
    BLEND_MODE_NORMAL,
    BLEND_MODE_OVERLAY,
    BLEND_MODE_SCREEN,
    BLEND_MODE_SOFT_LIGHT,
    astroloom_rs,
    _use_rust,
)


# =========================================================================
# OPERACIONES DE FUSIÓN DE CAPAS RÁSTER (BLEND MODES)
# =========================================================================

def apply_normal_blend(canvas: np.ndarray, top: np.ndarray, weight: Union[float, np.ndarray]) -> np.ndarray:
    """Mezcla Normal (Sustitución lineal ponderada por opacidad/máscara)."""
    if isinstance(weight, (int, float)):
        if abs(weight - 1.0) < 1e-5:
            return np.clip(top, 0.0, 1.0).astype(np.float32)
        w = float(weight)
    else:
        w = weight[..., np.newaxis] if weight.ndim == 2 else weight
    return np.clip((1.0 - w) * canvas + w * top, 0.0, 1.0).astype(np.float32)


def apply_screen_blend(canvas: np.ndarray, top: np.ndarray, weight: Union[float, np.ndarray]) -> np.ndarray:
    """Mezcla Trama (Screen: 1 - (1 - A)(1 - B * w)). Ideal para estrellas y protuberancias."""
    if isinstance(weight, (int, float)):
        if _use_rust():
            c_c = np.ascontiguousarray(canvas, dtype=np.float32)
            t_c = np.ascontiguousarray(top, dtype=np.float32)
            return np.asarray(astroloom_rs.screen_blend(c_c, t_c, float(weight)), dtype=np.float32)
        w = float(weight)
    else:
        w = weight[..., np.newaxis] if weight.ndim == 2 else weight

    top_w = np.clip(top * w, 0.0, 1.0)
    return np.clip(1.0 - (1.0 - canvas) * (1.0 - top_w), 0.0, 1.0).astype(np.float32)


def apply_luminosity_blend(canvas: np.ndarray, top: np.ndarray, weight: Union[float, np.ndarray]) -> np.ndarray:
    """
    Mezcla de Luminosidad:
    Preserva el tono y saturación de la base (canvas) e inyecta la luminancia del filtro (top).
    Aplica el algoritmo estándar ClipColor para preservar el gamut sin viraje cromático.
    """
    if _use_rust() and hasattr(astroloom_rs, "luminosity_blend_rs") and canvas.ndim == 3 and top.ndim == 3 and canvas.shape == top.shape:
        c_c = np.ascontiguousarray(canvas, dtype=np.float32)
        t_c = np.ascontiguousarray(top, dtype=np.float32)
        if isinstance(weight, (int, float)):
            return np.asarray(astroloom_rs.luminosity_blend_rs(c_c, t_c, float(weight), None), dtype=np.float32)
        elif isinstance(weight, np.ndarray) and weight.ndim == 2 and weight.shape == canvas.shape[:2]:
            m_c = np.ascontiguousarray(weight, dtype=np.float32)
            return np.asarray(astroloom_rs.luminosity_blend_rs(c_c, t_c, 1.0, m_c), dtype=np.float32)

    l_base = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
    if top.ndim == 2:
        l_top = top
    elif top.ndim == 3 and top.shape[2] == 1:
        l_top = top[..., 0]
    else:
        l_top = 0.2126 * top[..., 0] + 0.7152 * top[..., 1] + 0.0722 * top[..., 2]

    # Diferencia de luminancia
    d = (l_top - l_base)[..., np.newaxis]
    c = canvas + d

    # ClipColor W3C standard
    l = l_top[..., np.newaxis]
    n = np.min(c, axis=-1, keepdims=True)
    x = np.max(c, axis=-1, keepdims=True)

    mask_n = (n < 0.0) & (l != n)
    c = np.where(mask_n, l + ((c - l) * l) / np.maximum(l - n, 1e-6), c)

    mask_x = (x > 1.0) & (x != l)
    c = np.where(mask_x, l + ((c - l) * (1.0 - l)) / np.maximum(x - l, 1e-6), c)

    blended = np.clip(c, 0.0, 1.0)

    if isinstance(weight, (int, float)):
        if abs(weight - 1.0) < 1e-5:
            return blended.astype(np.float32)
        w = float(weight)
    else:
        w = weight[..., np.newaxis] if weight.ndim == 2 else weight

    return np.clip((1.0 - w) * canvas + w * blended, 0.0, 1.0).astype(np.float32)


def apply_soft_light_blend(canvas: np.ndarray, top: np.ndarray, weight: Union[float, np.ndarray]) -> np.ndarray:
    """
    Mezcla de Luz Suave (Soft Light - W3C):
    Realza el microcontraste y gradientes coronales sin quemar luces ni empastar sombras.
    """
    if _use_rust() and hasattr(astroloom_rs, "soft_light_blend_rs") and canvas.ndim == 3 and top.ndim == 3 and canvas.shape == top.shape:
        c_c = np.ascontiguousarray(canvas, dtype=np.float32)
        t_c = np.ascontiguousarray(top, dtype=np.float32)
        if isinstance(weight, (int, float)):
            return np.asarray(astroloom_rs.soft_light_blend_rs(c_c, t_c, float(weight), None), dtype=np.float32)
        elif isinstance(weight, np.ndarray) and weight.ndim == 2 and weight.shape == canvas.shape[:2]:
            m_c = np.ascontiguousarray(weight, dtype=np.float32)
            return np.asarray(astroloom_rs.soft_light_blend_rs(c_c, t_c, 1.0, m_c), dtype=np.float32)

    cond = (top <= 0.5)
    c_low = canvas - (1.0 - 2.0 * top) * canvas * (1.0 - canvas)
    sqrt_b = np.sqrt(np.maximum(canvas, 0.0))
    c_high = canvas + (2.0 * top - 1.0) * (sqrt_b - canvas)
    blended = np.clip(np.where(cond, c_low, c_high), 0.0, 1.0)

    if isinstance(weight, (int, float)):
        if abs(weight - 1.0) < 1e-5:
            return blended.astype(np.float32)
        w = float(weight)
    else:
        w = weight[..., np.newaxis] if weight.ndim == 2 else weight

    return np.clip((1.0 - w) * canvas + w * blended, 0.0, 1.0).astype(np.float32)


def apply_overlay_blend(canvas: np.ndarray, top: np.ndarray, weight: Union[float, np.ndarray]) -> np.ndarray:
    """
    Mezcla de Superposición (Overlay):
    Combina Multiplicar y Trama según la luminancia de la base para realce de microestructuras.
    """
    cond = (canvas <= 0.5)
    c_low = 2.0 * canvas * top
    c_high = 1.0 - 2.0 * (1.0 - canvas) * (1.0 - top)
    blended = np.clip(np.where(cond, c_low, c_high), 0.0, 1.0)

    if isinstance(weight, (int, float)):
        if abs(weight - 1.0) < 1e-5:
            return blended.astype(np.float32)
        w = float(weight)
    else:
        w = weight[..., np.newaxis] if weight.ndim == 2 else weight

    return np.clip((1.0 - w) * canvas + w * blended, 0.0, 1.0).astype(np.float32)


def apply_multiply_blend(canvas: np.ndarray, top: np.ndarray, weight: Union[float, np.ndarray]) -> np.ndarray:
    """
    Mezcla de Multiplicación (Multiply):
    Atenúa altas luces y aplica máscaras de densidad o gradientes de atenuación.
    """
    blended = canvas * top
    if isinstance(weight, (int, float)):
        if abs(weight - 1.0) < 1e-5:
            return np.clip(blended, 0.0, 1.0).astype(np.float32)
        w = float(weight)
    else:
        w = weight[..., np.newaxis] if weight.ndim == 2 else weight

    return np.clip((1.0 - w) * canvas + w * blended, 0.0, 1.0).astype(np.float32)


def _eval_blend_if_np(canvas: np.ndarray, top: np.ndarray, blend_if: Tuple[float, ...]) -> Optional[np.ndarray]:
    """Evalúa el factor tonal Blend If en NumPy (paridad con `astroloom_rs/src/blend.rs`)."""
    if len(blend_if) < 9:
        return None
    ch = int(round(float(blend_if[0])))
    u_sh_lo, u_sh_f, u_hi_hi, u_hi_f = float(blend_if[1]), max(0.0, float(blend_if[2])), float(blend_if[3]), max(0.0, float(blend_if[4]))
    t_sh_lo, t_sh_f, t_hi_hi, t_hi_f = float(blend_if[5]), max(0.0, float(blend_if[6])), float(blend_if[7]), max(0.0, float(blend_if[8]))
    if (
        u_sh_lo <= 1e-4 and u_sh_f <= 1e-4 and u_hi_hi >= 1.0 - 1e-4 and u_hi_f <= 1e-4
        and t_sh_lo <= 1e-4 and t_sh_f <= 1e-4 and t_hi_hi >= 1.0 - 1e-4 and t_hi_f <= 1e-4
    ):
        return None

    def _chan(arr: np.ndarray) -> np.ndarray:
        if ch in (1, 2, 3):
            return arr[..., ch - 1]
        return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]

    def _smooth(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def _ramp(v: np.ndarray, sh_lo: float, sh_f: float, hi_hi: float, hi_f: float) -> np.ndarray:
        if sh_lo <= 1e-4 and sh_f <= 1e-4:
            f_sh = 1.0
        elif sh_f <= 1e-5:
            f_sh = (v >= sh_lo).astype(np.float32)
        else:
            f_sh = _smooth(sh_lo, sh_lo + sh_f, v)
        if hi_hi >= 1.0 - 1e-4 and hi_f <= 1e-4:
            f_hi = 1.0
        elif hi_f <= 1e-5:
            f_hi = (v <= hi_hi).astype(np.float32)
        else:
            f_hi = 1.0 - _smooth(hi_hi - hi_f, hi_hi, v)
        return np.clip(f_sh * f_hi, 0.0, 1.0).astype(np.float32)

    return (_ramp(_chan(canvas), u_sh_lo, u_sh_f, u_hi_hi, u_hi_f)
            * _ramp(_chan(top), t_sh_lo, t_sh_f, t_hi_hi, t_hi_f)).astype(np.float32)


def apply_blend_mode(
    canvas: np.ndarray,
    top: np.ndarray,
    blend_mode: str,
    weight: Union[float, np.ndarray] = 1.0,
    blend_if: Optional[Tuple[float, ...]] = None,
) -> np.ndarray:
    """Despacha la operación de fusión seleccionada sobre el lienzo base."""
    mode = (blend_mode or BLEND_MODE_NORMAL).lower()
    bif_arg = list(blend_if) if blend_if is not None else None

    # Aceleración nativa Rayon en Rust (Fase B + Blend If)
    if _use_rust() and hasattr(astroloom_rs, "apply_blend_mode_rs") and canvas.ndim == 3 and top.ndim == 3 and canvas.shape == top.shape:
        c_c = np.ascontiguousarray(canvas, dtype=np.float32)
        t_c = np.ascontiguousarray(top, dtype=np.float32)
        if isinstance(weight, (int, float)):
            return np.asarray(astroloom_rs.apply_blend_mode_rs(c_c, t_c, mode, float(weight), None, bif_arg), dtype=np.float32)
        elif isinstance(weight, np.ndarray) and weight.ndim == 2 and weight.shape == canvas.shape[:2]:
            m_c = np.ascontiguousarray(weight, dtype=np.float32)
            return np.asarray(astroloom_rs.apply_blend_mode_rs(c_c, t_c, mode, 1.0, m_c, bif_arg), dtype=np.float32)

    eff_weight = weight
    if blend_if is not None and canvas.ndim == 3 and top.ndim == 3 and canvas.shape == top.shape:
        bif_w = _eval_blend_if_np(canvas, top, blend_if)
        if bif_w is not None:
            eff_weight = (bif_w * float(weight)) if isinstance(weight, (int, float)) else (weight * bif_w)

    if mode == BLEND_MODE_SCREEN:
        return apply_screen_blend(canvas, top, eff_weight)
    elif mode == BLEND_MODE_LUMINOSITY:
        return apply_luminosity_blend(canvas, top, eff_weight)
    elif mode == BLEND_MODE_SOFT_LIGHT:
        return apply_soft_light_blend(canvas, top, eff_weight)
    elif mode == BLEND_MODE_OVERLAY:
        return apply_overlay_blend(canvas, top, eff_weight)
    elif mode == BLEND_MODE_MULTIPLY:
        return apply_multiply_blend(canvas, top, eff_weight)
    else:
        return apply_normal_blend(canvas, top, eff_weight)
