"""Ajustes locales de capa, curvas PCHIP y fallback NumPy."""
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.masking import pad_outside_mask
from core.stretch import adjust_contrast, apply_curve_lut, apply_white_balance
from core.mask_layers.blending import apply_blend_mode
from core.mask_layers.cache import _compute_mask_roi
from core.mask_layers.constants import (
    BLEND_MODE_NORMAL,
    LIMIT_MASK_GROUND,
    LIMIT_MASK_SKY,
    MASK_TYPE_GROUND,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_SKY,
    astroloom_rs,
    _use_rust,
)
from core.mask_layers.model import MaskLayer


# Fallback vectorizado puro en NumPy/OpenCV con paridad matemática exacta a Rust
def _numpy_fused_layer_adjust(
    orig_img: np.ndarray,
    adj_source: np.ndarray,
    mask: np.ndarray,
    weight_scale: float,
    gain_r: float,
    gain_g: float,
    gain_b: float,
    shadows: float,
    highlights: float,
    has_curve: bool,
    curve_lut: np.ndarray
) -> np.ndarray:
    adj = adj_source.copy()
    if abs(gain_r - 1.0) > 1e-4 or abs(gain_g - 1.0) > 1e-4 or abs(gain_b - 1.0) > 1e-4:
        adj[..., 0] *= gain_r
        adj[..., 1] *= gain_g
        adj[..., 2] *= gain_b
        adj = np.clip(adj, 0.0, 1.0)

    if abs(shadows) > 1e-3:
        lift = (1.0 - adj) ** 2
        adj = adj * (1.0 + shadows * lift)

    if abs(highlights) > 1e-3:
        hi = adj ** 2
        adj = adj + (highlights * hi * 0.4)

    adj = np.clip(adj, 0.0, 1.0)

    if has_curve and curve_lut is not None and len(curve_lut) > 0:
        lut_x = np.linspace(0.0, 1.0, len(curve_lut), dtype=np.float32)
        adj = np.interp(adj, lut_x, curve_lut).astype(np.float32)

    m = mask * weight_scale
    if m.ndim == 2:
        m = m[..., np.newaxis]
    return np.clip(adj * m + orig_img * (1.0 - m), 0.0, 1.0).astype(np.float32)



def pchip_interpolate(xs, ys, x_eval: np.ndarray) -> np.ndarray:
    """
    Interpolación cúbica monótona de Hermite (Fritsch-Carlson 1980 / PCHIP) en NumPy puro.
    Equivalente a scipy.interpolate.PchipInterpolator hasta precisión de máquina (< 1e-12).
    """
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xq = np.asarray(x_eval, dtype=np.float64)
    n = len(x)
    if n < 2:
        return np.full_like(xq, y[0] if n == 1 else 0.0)
    if n == 2:
        return np.interp(xq, x, y)

    hk = np.diff(x)
    mk = np.diff(y) / hk
    d = np.zeros(n, dtype=np.float64)

    same_sign = (mk[:-1] * mk[1:]) > 0.0
    if np.any(same_sign):
        w1 = 2.0 * hk[1:] + hk[:-1]
        w2 = hk[1:] + 2.0 * hk[:-1]
        idx = np.where(same_sign)[0]
        d[idx + 1] = (w1[idx] + w2[idx]) / (w1[idx] / mk[idx] + w2[idx] / mk[idx + 1])

    def _edge_slope(h0: float, h1: float, m0: float, m1: float) -> float:
        slope = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if np.sign(slope) != np.sign(m0):
            return 0.0
        if np.sign(m0) != np.sign(m1) and abs(slope) > abs(3.0 * m0):
            return 3.0 * m0
        return slope

    d[0] = _edge_slope(hk[0], hk[1], mk[0], mk[1])
    d[-1] = _edge_slope(hk[-1], hk[-2], mk[-1], mk[-2])

    idx = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n - 2)
    h = hk[idx]
    t = (xq - x[idx]) / h
    t2 = t * t
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * y[idx]
        + (t3 - 2.0 * t2 + t) * h * d[idx]
        + (-2.0 * t3 + 3.0 * t2) * y[idx + 1]
        + (t3 - t2) * h * d[idx + 1]
    )


def compute_curve_lut_from_points(points: Optional[List[Tuple[float, float]]], resolution: int = 4096) -> np.ndarray:
    """Calcula una tabla LUT interpolada monótona PCHIP en float32 a partir de puntos de control."""
    if not points:
        return np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    pts = sorted(points, key=lambda p: p[0])
    clean_pts = []
    for p in pts:
        if not clean_pts or abs(p[0] - clean_pts[-1][0]) > 1e-4:
            clean_pts.append(p)
    xs = [float(p[0]) for p in clean_pts]
    ys = [float(p[1]) for p in clean_pts]
    if xs[0] > 0.001:
        xs.insert(0, 0.0)
        ys.insert(0, ys[0])
    else:
        xs[0] = 0.0
    if xs[-1] < 0.999:
        xs.append(1.0)
        ys.append(ys[-1])
    else:
        xs[-1] = 1.0
    grid_x = np.linspace(0.0, 1.0, resolution, dtype=np.float32)
    lut_arr = np.clip(pchip_interpolate(xs, ys, grid_x), 0.0, 1.0).astype(np.float32)
    lut_arr = np.maximum.accumulate(lut_arr)  # Monotonía garantizada
    return lut_arr


def apply_pre_curve_adjustments(image_rgb: np.ndarray, layer: MaskLayer, fast_draft: bool = False) -> np.ndarray:
    """
    Aplica secuencialmente los ajustes pre-curva de la capa (Balance de Blancos, Exposición EV,
    Sombras, Luces, Contraste, Saturación) sin aplicar la curva tonal LUT ni ponderación de máscara.
    Útil para alimentar histogramas interactivos de entrada a la curva tonal.
    """
    has_adj = (abs(layer.temp) > 1e-4 or abs(layer.tint) > 1e-4 or 
               abs(layer.exposure) > 1e-3 or abs(layer.shadows) > 1e-3 or 
               abs(layer.highlights) > 1e-3 or abs(layer.contrast) > 1e-3 or 
               abs(layer.saturation - 1.0) > 1e-3)
    if not has_adj:
        return np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    adj = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    # 1. Saturación local primero (paridad con apply_layer_adjustments_fused en Rust)
    if abs(layer.saturation - 1.0) > 1e-3:
        hsv = cv2.cvtColor(adj, cv2.COLOR_RGB2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * layer.saturation, 0.0, 1.0)
        adj = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 2. Balance de blancos local
    if abs(layer.temp) > 1e-4 or abs(layer.tint) > 1e-4:
        adj = apply_white_balance(adj, layer.temp, layer.tint)

    # 3. Exposición local (EV)
    if abs(layer.exposure) > 1e-3:
        adj = adj * (2.0 ** layer.exposure)

    # 4. Sombras locales
    if abs(layer.shadows) > 1e-3:
        lift = (1.0 - np.clip(adj, 0.0, 1.0)) ** 2
        adj = adj * (1.0 + layer.shadows * lift)

    # 5. Luces locales (Highlights)
    if abs(layer.highlights) > 1e-3:
        hi = np.clip(adj, 0.0, 1.0) ** 2
        adj = adj + (layer.highlights * hi * 0.4)

    # 6. Contraste local
    if abs(layer.contrast) > 1e-3:
        adj = adjust_contrast(adj, layer.contrast, fast_draft=fast_draft)

    return np.clip(adj, 0.0, 1.0).astype(np.float32)


def apply_local_adjustments_to_image(
    image_rgb: np.ndarray,
    effective_mask: np.ndarray,
    layer: MaskLayer,
    fast_draft: bool = False
) -> np.ndarray:
    """
    Aplica los controles locales de una capa sobre image_rgb ponderados por effective_mask y opacidad.
    """
    if not layer.enabled or layer.opacity <= 1e-4:
        return image_rgb

    # Ponderación global de la máscara por opacidad
    # Omitir procesamiento costoso si todos los controles locales y curvas están en valores neutros
    has_adj = (abs(layer.temp) > 1e-4 or abs(layer.tint) > 1e-4 or 
               abs(layer.exposure) > 1e-3 or abs(layer.shadows) > 1e-3 or 
               abs(layer.highlights) > 1e-3 or abs(layer.contrast) > 1e-3 or 
               abs(layer.saturation - 1.0) > 1e-3 or not layer.is_curve_identity() or
               getattr(layer, 'sharp_amount', 0.0) > 1e-4 or
               abs(getattr(layer, 'texture_clarity', 0.0)) > 1e-3 or
               abs(getattr(layer, 'clarity_log', 0.0)) > 1e-3 or
               abs(getattr(layer, 'texture_log', 0.0)) > 1e-3)
    if not has_adj:
        return image_rgb

    mask_2d = effective_mask[..., 0] if effective_mask.ndim == 3 else effective_mask
    if mask_2d.shape[:2] != image_rgb.shape[:2]:
        mask_2d = cv2.resize(mask_2d, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Ponderación global de la máscara por opacidad
    # Comprobación ligera sin asignar buffers temporales
    if float(layer.opacity) <= 1e-4 or float(np.max(mask_2d)) * float(layer.opacity) <= 1e-4:
        return image_rgb

    if image_rgb.dtype == np.float32 and image_rgb.flags.c_contiguous:
        orig_c = image_rgb
    else:
        orig_c = np.ascontiguousarray(image_rgb, dtype=np.float32)
    has_curve = not layer.is_curve_identity()
    has_contrast = abs(layer.contrast) > 1e-3
    if has_curve or has_contrast:
        if has_curve:
            if layer.curve_lut is None:
                layer.curve_lut = compute_curve_lut_from_points(layer.curve_points)
            lut = layer.curve_lut.copy()
        else:
            lut = np.linspace(0.0, 1.0, 4096, dtype=np.float32)

        if has_contrast:
            lut = adjust_contrast(lut, layer.contrast, fast_draft=False)
        lut_c = np.ascontiguousarray(np.clip(lut, 0.0, 1.0), dtype=np.float32)
    else:
        lut_c = None

    has_bif = hasattr(layer, "has_blend_if") and layer.has_blend_if()
    bif_tuple = layer.blend_if_tuple() if has_bif else None

    if _use_rust():
        mask_c = np.ones((image_rgb.shape[0], image_rgb.shape[1]), dtype=np.float32) if has_bif else np.ascontiguousarray(mask_2d, dtype=np.float32)
        op_fused = 1.0 if has_bif else float(layer.opacity)

        res = astroloom_rs.apply_layer_adjustments_fused(
            orig_c,
            mask_c,
            lut_c,
            opacity=op_fused,
            exposure=float(layer.exposure),
            contrast=0.0,
            highlights=float(layer.highlights),
            shadows=float(layer.shadows),
            saturation=float(layer.saturation),
            vibrance=0.0,
            temp=float(layer.temp),
            tint=float(layer.tint)
        )
    else:
        adj_src = np.clip(orig_c, 0.0, 1.0).astype(np.float32)
        if abs(layer.saturation - 1.0) > 1e-3:
            hsv = cv2.cvtColor(adj_src, cv2.COLOR_RGB2HSV)
            hsv[..., 1] = np.clip(hsv[..., 1] * layer.saturation, 0.0, 1.0)
            adj_src = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        if abs(layer.temp) > 1e-4 or abs(layer.tint) > 1e-4:
            rg = 1.0 + (layer.temp * 0.5) + (layer.tint * 0.25)
            gg = 1.0 - (layer.tint * 0.5)
            bg = 1.0 - (layer.temp * 0.5) + (layer.tint * 0.25)
            mean_g = (rg + gg + bg) / 3.0
            gains = (rg / mean_g, gg / mean_g, bg / mean_g)
        else:
            gains = (1.0, 1.0, 1.0)
        ev = 2.0 ** layer.exposure if abs(layer.exposure) > 1e-3 else 1.0
        res = _numpy_fused_layer_adjust(
            orig_c,
            adj_src,
            mask_2d,
            float(layer.opacity),
            gains[0] * ev,
            gains[1] * ev,
            gains[2] * ev,
            float(layer.shadows),
            float(layer.highlights),
            lut_c is not None,
            lut_c,
        )

    has_tex_clarity = abs(getattr(layer, 'texture_clarity', 0.0)) > 1e-3
    has_log_ct = (
        abs(getattr(layer, 'clarity_log', 0.0)) > 1e-3
        or abs(getattr(layer, 'texture_log', 0.0)) > 1e-3
    )
    has_sharp = getattr(layer, 'sharp_amount', 0.0) > 1e-3
    if has_tex_clarity or has_log_ct or has_sharp:
        eff_w = np.clip(mask_2d * layer.opacity, 0.0, 1.0)
        pad_px = 0
        if has_tex_clarity:
            pad_px = max(pad_px, 12)
        if has_log_ct:
            pad_px = max(pad_px, 64)
        if has_sharp:
            pad_px = max(pad_px, int(max(8, round(float(layer.sharp_radius) * 4.0))))

        roi = _compute_mask_roi(eff_w, pad_px)
        if roi is not None:
            rx1, ry1, rx2, ry2 = roi
            work_img = np.ascontiguousarray(res[ry1:ry2, rx1:rx2], dtype=np.float32)
            eff_w_roi = np.ascontiguousarray(eff_w[ry1:ry2, rx1:rx2], dtype=np.float32)
            work_w = 1.0 if has_bif else eff_w_roi
        else:
            work_img = res
            eff_w_roi = eff_w
            work_w = 1.0 if has_bif else eff_w

        isolate_horizon = (
            layer.mask_type in (MASK_TYPE_IMAGE_GROUND, MASK_TYPE_GROUND, MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_SKY)
            or getattr(layer, 'limit_mask', 'none') in (LIMIT_MASK_SKY, LIMIT_MASK_GROUND)
        )

        if has_tex_clarity:
            from core.sharpening import apply_texture_clarity
            src_tc = pad_outside_mask(work_img, eff_w_roi) if isolate_horizon else work_img
            c_res = apply_texture_clarity(src_tc, strength=float(layer.texture_clarity))
            work_img = apply_blend_mode(work_img, c_res, BLEND_MODE_NORMAL, work_w)

        if has_log_ct:
            from core.sharpening import apply_guided_log_clarity_texture
            src_lg = pad_outside_mask(work_img, eff_w_roi) if isolate_horizon else work_img
            lg_res = apply_guided_log_clarity_texture(
                src_lg,
                clarity=float(getattr(layer, 'clarity_log', 0.0)),
                texture=float(getattr(layer, 'texture_log', 0.0)),
                scope="global",
            )
            work_img = apply_blend_mode(work_img, lg_res, BLEND_MODE_NORMAL, work_w)

        if has_sharp:
            from core.sharpening import compute_edge_mask, apply_unsharp_mask
            src_sh = pad_outside_mask(work_img, eff_w_roi) if isolate_horizon else work_img
            edge_m = compute_edge_mask(src_sh, masking=float(layer.sharp_masking), scope="global")
            sharp_res = apply_unsharp_mask(
                src_sh,
                amount=float(layer.sharp_amount),
                radius=float(layer.sharp_radius),
                detail=float(layer.sharp_detail),
                edge_mask=edge_m
            )
            work_img = apply_blend_mode(work_img, sharp_res, BLEND_MODE_NORMAL, work_w)

        if roi is not None:
            res = res.copy()
            res[ry1:ry2, rx1:rx2] = work_img
        else:
            res = work_img

    if has_bif and bif_tuple is not None:
        eff_w_bif = np.clip(mask_2d * float(layer.opacity), 0.0, 1.0).astype(np.float32)
        res = apply_blend_mode(orig_c, res, BLEND_MODE_NORMAL, eff_w_bif, blend_if=bif_tuple)
    return res
