"""Cálculo de máscaras 2D (gradientes, luminancia, color, pincel y refinado guiado)."""
from typing import Optional, Tuple

import cv2
import numpy as np

from core.masking import (
    generate_color_range_mask,
    generate_luminance_mask,
    refine_mask_guided_cross,
)
from core.mask_layers.cache import (
    _MAX_REFINED_MASK_BYTES,
    _MAX_REFINED_MASK_CACHE,
    _MAX_STATIC_MASK_BYTES,
    _MAX_STATIC_MASK_CACHE,
    _REFINED_MASK_CACHE,
    _STATIC_MASK_CACHE,
    _array_cache_token,
    _lru_cache_get,
    _lru_cache_put,
    _cache_limit,
)
from core.mask_layers.constants import (
    LIMIT_MASK_GROUND,
    LIMIT_MASK_NONE,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_COLOR,
    MASK_TYPE_CUSTOM,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_GROUND,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    MASK_TYPE_SKY,
    SCOPE_TARGET_ALL,
    SCOPE_TARGET_GROUND,
    SCOPE_TARGET_STARLESS,
    SCOPE_TARGET_STARS,
    astroloom_rs,
    _use_rust,
)
from core.mask_layers.model import MaskLayer


def compute_linear_gradient_py(
    h: int, w: int,
    x0: float, y0: float,
    x1: float, y1: float,
    midpoint: float = 0.5,
    profile: str = "smoothstep",
    span_b: float = 1.0,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """Calcula analíticamente una máscara de gradiente lineal continua en Python/NumPy."""
    if crop_rect is not None and full_shape is not None:
        cx1, cy1, cx2, cy2 = crop_rect
        fh, fw = full_shape
        fh_f = max(1.0, float(fh))
        fw_f = max(1.0, float(fw))
        sx = float(max(1, cx2 - cx1)) / float(max(1, w))
        sy = float(max(1, cy2 - cy1)) / float(max(1, h))
        x_coords = (np.arange(w, dtype=np.float32) * sx + cx1) / fw_f
        y_coords = (np.arange(h, dtype=np.float32) * sy + cy1) / fh_f
        aspect = fw_f / fh_f
    else:
        fh_f = max(1.0, float(h))
        fw_f = max(1.0, float(w))
        x_coords = np.arange(w, dtype=np.float32) / fw_f
        y_coords = np.arange(h, dtype=np.float32) / fh_f
        aspect = fw_f / fh_f

    vx = (x1 - x0) * aspect
    vy = y1 - y0
    len_sq = vx * vx + vy * vy
    if len_sq < 1e-7:
        return np.zeros((h, w), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    dx = (grid_x - x0) * aspect
    dy = grid_y - y0
    proj = (dx * vx + dy * vy) / len_sq

    if profile == "reflected":
        span_b_safe = max(0.01, float(span_b))
        t = np.where(proj >= 0.0, proj, np.abs(proj) / span_b_safe)
        t = np.clip(t, 0.0, 1.0)
        m = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
        return np.clip(m, 0.0, 1.0).astype(np.float32)

    t = np.clip(proj, 0.0, 1.0)

    mid = max(0.01, min(0.99, float(midpoint)))
    if abs(mid - 0.5) > 1e-4:
        mask_low = t < mid
        t_adj = np.empty_like(t)
        t_adj[mask_low] = 0.5 * (t[mask_low] / mid)
        t_adj[~mask_low] = 0.5 + 0.5 * ((t[~mask_low] - mid) / (1.0 - mid))
        t = t_adj

    if profile == "linear":
        m = 1.0 - t
    elif profile == "exponential":
        m = (1.0 - t) ** 2
    else:  # smoothstep
        m = 1.0 - (3.0 * t * t - 2.0 * t * t * t)

    return np.clip(m, 0.0, 1.0).astype(np.float32)


def compute_radial_gradient_py(
    h: int, w: int,
    cx: float, cy: float,
    rx: float, ry: float,
    angle_deg: float = 0.0,
    feather: float = 0.5,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """Calcula analíticamente una máscara de gradiente radial elíptico en Python/NumPy."""
    if crop_rect is not None and full_shape is not None:
        cx1, cy1, cx2, cy2 = crop_rect
        fh, fw = full_shape
        fh_f = max(1.0, float(fh))
        fw_f = max(1.0, float(fw))
        sx = float(max(1, cx2 - cx1)) / float(max(1, w))
        sy = float(max(1, cy2 - cy1)) / float(max(1, h))
        x_coords = (np.arange(w, dtype=np.float32) * sx + cx1) / fw_f
        y_coords = (np.arange(h, dtype=np.float32) * sy + cy1) / fh_f
        aspect = fw_f / fh_f
    else:
        fh_f = max(1.0, float(h))
        fw_f = max(1.0, float(w))
        x_coords = np.arange(w, dtype=np.float32) / fw_f
        y_coords = np.arange(h, dtype=np.float32) / fh_f
        aspect = fw_f / fh_f

    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    dx = grid_x - cx
    dy = grid_y - cy

    rad = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(rad), np.sin(rad)
    inv_aspect = 1.0 / max(1e-5, aspect)
    x_rot = dx * cos_t + (dy * inv_aspect) * sin_t
    y_rot = -(dx * aspect) * sin_t + dy * cos_t

    rx_s = max(1e-5, abs(float(rx)))
    ry_s = max(1e-5, abs(float(ry)))
    d = np.sqrt((x_rot / rx_s) ** 2 + (y_rot / ry_s) ** 2)

    feather_s = max(0.01, min(1.0, float(feather)))
    d_in = max(0.0, 1.0 - feather_s)

    t = np.clip((d - d_in) / feather_s, 0.0, 1.0)
    m = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def compute_layer_mask(
    layer: MaskLayer,
    base_rgb: np.ndarray,
    master_sky_mask: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
) -> np.ndarray:
    """
    Calcula o evalúa la máscara 2D [0.0, 1.0] correspondiente a la capa.
    Aplica inversión si la capa lo requiere. Soporta recorte espacial cuando el visor
    se encuentra en modo Zoom 100%.
    """
    h, w = base_rgb.shape[:2]

    def _slice_or_resize_mask(m_src: np.ndarray) -> np.ndarray:
        if m_src is None:
            return np.zeros((h, w), dtype=np.float32)
        if m_src.shape[:2] == (h, w):
            return m_src.copy()
        if crop_rect is not None and full_image_shape is not None:
            x1, y1, x2, y2 = crop_rect
            h_f, w_f = full_image_shape
            h_m, w_m = m_src.shape[:2]
            sx = w_m / float(w_f)
            sy = h_m / float(h_f)
            mx1 = max(0, min(w_m, int(round(x1 * sx))))
            my1 = max(0, min(h_m, int(round(y1 * sy))))
            mx2 = max(0, min(w_m, int(round(x2 * sx))))
            my2 = max(0, min(h_m, int(round(y2 * sy))))
            m_sub = m_src[my1:my2, mx1:mx2]
            if m_sub.shape[:2] != (h, w):
                return cv2.resize(m_sub, (w, h), interpolation=cv2.INTER_LINEAR)
            return m_sub.copy()
        return cv2.resize(m_src, (w, h), interpolation=cv2.INTER_LINEAR)

    def _eval_brush_mask(default_one: bool) -> np.ndarray:
        tiled = layer.brush_tiled
        if tiled is None:
            return np.ones((h, w), dtype=np.float32) if default_one else np.zeros((h, w), dtype=np.float32)
        h_m, w_m = tiled.shape
        bkey = (
            "brush",
            layer.id,
            tiled.shape,
            int(getattr(layer, "brush_mask_version", 0)),
            h, w,
            crop_rect,
            full_image_shape,
            default_one,
        )
        cached_b = _lru_cache_get(_STATIC_MASK_CACHE, bkey)
        if cached_b is not None:
            return cached_b
        if crop_rect is not None and full_image_shape is not None:
            x1, y1, x2, y2 = crop_rect
            h_f, w_f = full_image_shape
            sx = w_m / float(w_f)
            sy = h_m / float(h_f)
            mx1 = max(0, min(w_m, int(round(x1 * sx))))
            my1 = max(0, min(h_m, int(round(y1 * sy))))
            mx2 = max(mx1 + 1, min(w_m, int(round(x2 * sx))))
            my2 = max(my1 + 1, min(h_m, int(round(y2 * sy))))
            res_b = tiled.extract_region(my1, mx1, my2, mx2, h, w)
        else:
            max_dim = max(h, w)
            res_b = None
            if max_dim <= 800:
                proxy = layer.get_brush_proxy("draft")
                if proxy is not None:
                    res_b = _slice_or_resize_mask(proxy)
            elif max_dim <= 1600:
                proxy = layer.get_brush_proxy("preview")
                if proxy is not None:
                    res_b = _slice_or_resize_mask(proxy)
            if res_b is None:
                res_b = tiled.extract_region(0, 0, h_m, w_m, h, w)
        res_b = np.ascontiguousarray(np.clip(res_b, 0.0, 1.0), dtype=np.float32)
        _lru_cache_put(
            _STATIC_MASK_CACHE,
            "msk",
            bkey,
            res_b,
            _cache_limit("_MAX_STATIC_MASK_CACHE", _MAX_STATIC_MASK_CACHE),
            _cache_limit("_MAX_STATIC_MASK_BYTES", _MAX_STATIC_MASK_BYTES),
        )
        return res_b

    already_clipped = False
    if layer.mask_type == MASK_TYPE_BRUSH:
        m = _eval_brush_mask(default_one=False)
        already_clipped = True

    elif layer.mask_type in (MASK_TYPE_IMAGE_RASTER, MASK_TYPE_IMAGE_STARS):
        m = _eval_brush_mask(default_one=True)
        already_clipped = True

    elif layer.mask_type == MASK_TYPE_GROUND:
        if master_sky_mask is not None:
            m_sky = master_sky_mask[..., 0] if master_sky_mask.ndim == 3 else master_sky_mask
            m_sky = _slice_or_resize_mask(m_sky)
            m = np.clip(1.0 - m_sky, 0.0, 1.0)
        else:
            m = np.ones((h, w), dtype=np.float32)

    elif layer.mask_type == MASK_TYPE_SKY:
        if master_sky_mask is not None:
            m_sky = master_sky_mask[..., 0] if master_sky_mask.ndim == 3 else master_sky_mask
            m = _slice_or_resize_mask(m_sky)
        else:
            m = np.ones((h, w), dtype=np.float32)

    elif layer.mask_type == MASK_TYPE_LUMA:
        m = generate_luminance_mask(
            base_rgb,
            luma_min=layer.luma_min,
            luma_max=layer.luma_max,
            feather=layer.feather,
            invert=False
        )

    elif layer.mask_type == MASK_TYPE_COLOR:
        m = generate_color_range_mask(
            base_rgb,
            target_hue_deg=layer.color_hue,
            hue_tolerance_deg=layer.color_tolerance,
            min_saturation=layer.color_min_sat,
            feather=layer.feather,
            invert=False
        )

    elif layer.mask_type == MASK_TYPE_GRADIENT_LINEAR:
        span_b = 1.0 if getattr(layer, "linear_symmetric", True) else float(getattr(layer, "linear_span_b", 1.0))
        grad_key = (
            h, w, crop_rect, full_image_shape,
            float(layer.linear_p0[0]), float(layer.linear_p0[1]),
            float(layer.linear_p1[0]), float(layer.linear_p1[1]),
            float(layer.linear_midpoint),
            str(layer.linear_profile),
            float(span_b),
            bool(getattr(layer, "linear_symmetric", True))
        )
        if getattr(layer, "_cached_grad_key", None) == grad_key and getattr(layer, "_cached_grad_mask", None) is not None:
            m = layer._cached_grad_mask
            already_clipped = True
        else:
            if _use_rust() and hasattr(astroloom_rs, "compute_linear_gradient_rs"):
                try:
                    m = astroloom_rs.compute_linear_gradient_rs(
                        h, w,
                        float(layer.linear_p0[0]), float(layer.linear_p0[1]),
                        float(layer.linear_p1[0]), float(layer.linear_p1[1]),
                        float(layer.linear_midpoint),
                        str(layer.linear_profile),
                        float(span_b),
                        crop_rect,
                        full_image_shape
                    )
                except Exception:
                    m = compute_linear_gradient_py(
                        h, w,
                        layer.linear_p0[0], layer.linear_p0[1],
                        layer.linear_p1[0], layer.linear_p1[1],
                        layer.linear_midpoint,
                        layer.linear_profile,
                        span_b,
                        crop_rect,
                        full_image_shape
                    )
            else:
                m = compute_linear_gradient_py(
                    h, w,
                    layer.linear_p0[0], layer.linear_p0[1],
                    layer.linear_p1[0], layer.linear_p1[1],
                    layer.linear_midpoint,
                    layer.linear_profile,
                    span_b,
                    crop_rect,
                    full_image_shape
                )
            layer._cached_grad_key = grad_key
            layer._cached_grad_mask = m

    elif layer.mask_type == MASK_TYPE_GRADIENT_RADIAL:
        grad_key = (
            h, w, crop_rect, full_image_shape,
            float(layer.radial_center[0]), float(layer.radial_center[1]),
            float(layer.radial_radius_x), float(layer.radial_radius_y),
            float(layer.radial_angle),
            float(layer.radial_feather)
        )
        if getattr(layer, "_cached_grad_key", None) == grad_key and getattr(layer, "_cached_grad_mask", None) is not None:
            m = layer._cached_grad_mask
            already_clipped = True
        else:
            if _use_rust() and hasattr(astroloom_rs, "compute_radial_gradient_rs"):
                try:
                    m = astroloom_rs.compute_radial_gradient_rs(
                        h, w,
                        float(layer.radial_center[0]), float(layer.radial_center[1]),
                        float(layer.radial_radius_x), float(layer.radial_radius_y),
                        float(layer.radial_angle),
                        float(layer.radial_feather),
                        crop_rect,
                        full_image_shape
                    )
                except Exception:
                    m = compute_radial_gradient_py(
                        h, w,
                        layer.radial_center[0], layer.radial_center[1],
                        layer.radial_radius_x, layer.radial_radius_y,
                        layer.radial_angle,
                        layer.radial_feather,
                        crop_rect,
                        full_image_shape
                    )
            else:
                m = compute_radial_gradient_py(
                    h, w,
                    layer.radial_center[0], layer.radial_center[1],
                    layer.radial_radius_x, layer.radial_radius_y,
                    layer.radial_angle,
                    layer.radial_feather,
                    crop_rect,
                    full_image_shape
                )
            layer._cached_grad_key = grad_key
            layer._cached_grad_mask = m

    elif layer.mask_type == MASK_TYPE_CUSTOM and layer.custom_mask is not None:
        m = _slice_or_resize_mask(layer.custom_mask)
    else:
        m = np.ones((h, w), dtype=np.float32)

    # Restricción espacial de máscara (Edge-Snapping al horizonte / Suelo); Estrellas siempre usa la imagen entera
    limit_mode = LIMIT_MASK_NONE if layer.mask_type == MASK_TYPE_IMAGE_STARS else getattr(layer, "limit_mask", LIMIT_MASK_NONE)
    if limit_mode == LIMIT_MASK_SKY and master_sky_mask is not None:
        m_sky = master_sky_mask[..., 0] if master_sky_mask.ndim == 3 else master_sky_mask
        m_sky = _slice_or_resize_mask(m_sky)
        m = m * np.clip(m_sky, 0.0, 1.0)
        already_clipped = False
    elif limit_mode == LIMIT_MASK_GROUND and master_sky_mask is not None:
        m_sky = master_sky_mask[..., 0] if master_sky_mask.ndim == 3 else master_sky_mask
        m_sky = _slice_or_resize_mask(m_sky)
        m = m * np.clip(1.0 - m_sky, 0.0, 1.0)
        already_clipped = False

    # Inversión de máscara
    if layer.inverted:
        m = 1.0 - m
        already_clipped = False

    # Máscara de capa secundaria opcional (recorte por pincel/horizonte sobre selección base)
    if (
        layer.mask_type in (
            MASK_TYPE_GRADIENT_RADIAL,
            MASK_TYPE_GRADIENT_LINEAR,
            MASK_TYPE_LUMA,
            MASK_TYPE_COLOR,
        )
        and layer.has_brush_mask
    ):
        m = m * np.clip(_eval_brush_mask(default_one=True), 0.0, 1.0)
        already_clipped = False

    # Refinamiento de bordes por Filtro Cruzado Guiado (guided_cross) con caché
    if getattr(layer, "refine_edges", False) and getattr(layer, "refine_strength", 0.0) > 1e-4:
        brush_tiled = getattr(layer, "brush_tiled", None)
        if brush_tiled is not None:
            brush_token = (layer.id, int(getattr(layer, "brush_mask_version", 0)), brush_tiled.shape)
        elif hasattr(layer, "has_brush_mask"):
            brush_token = (bool(layer.has_brush_mask), getattr(layer, "brush_mask_shape", None))
        else:
            brush_token = _array_cache_token(
                getattr(layer, "brush_mask", None),
                getattr(layer, "brush_mask_version", None),
            )

        ref_key = (
            layer.id,
            _array_cache_token(base_rgb, base_version),
            (h, w),
            crop_rect,
            layer.mask_type,
            getattr(layer, "brush_mask_version", 0),
            brush_token,
            _array_cache_token(layer.custom_mask, getattr(layer, "custom_mask_version", None)),
            _array_cache_token(master_sky_mask, sky_mask_version),
            layer.inverted,
            limit_mode,
            round(float(layer.luma_min), 4),
            round(float(layer.luma_max), 4),
            round(float(layer.feather), 4),
            round(float(layer.color_hue), 3),
            round(float(layer.color_tolerance), 3),
            round(float(layer.color_min_sat), 4),
            getattr(layer, "linear_p0", None),
            getattr(layer, "linear_p1", None),
            getattr(layer, "linear_midpoint", None),
            getattr(layer, "linear_profile", None),
            getattr(layer, "linear_symmetric", None),
            getattr(layer, "linear_span_b", None),
            getattr(layer, "radial_center", None),
            getattr(layer, "radial_radius_x", None),
            getattr(layer, "radial_radius_y", None),
            getattr(layer, "radial_angle", None),
            getattr(layer, "radial_feather", None),
            round(float(layer.refine_strength), 4),
            getattr(layer, "refine_radius", None),
        )
        cached_ref = _lru_cache_get(_REFINED_MASK_CACHE, ref_key)
        if cached_ref is not None:
            m = cached_ref
            already_clipped = True
        else:
            m = refine_mask_guided_cross(
                m, base_rgb,
                strength=layer.refine_strength,
                radius=getattr(layer, "refine_radius", None)
            )
            already_clipped = True
            _lru_cache_put(
                _REFINED_MASK_CACHE,
                "ref",
                ref_key,
                m,
                _cache_limit('_MAX_REFINED_MASK_CACHE', _MAX_REFINED_MASK_CACHE),
                _cache_limit('_MAX_REFINED_MASK_BYTES', _MAX_REFINED_MASK_BYTES),
            )

    if already_clipped and m.dtype == np.float32:
        return m
    return np.clip(m, 0.0, 1.0).astype(np.float32)



def compute_effective_layer_mask(
    layer: MaskLayer,
    composite_image: np.ndarray,
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
) -> np.ndarray:
    """
    Calcula la máscara final efectiva considerando su tipo, parámetros e inversión.
    En el modelo de capas el ámbito de afectación lo determina de forma
    natural la posición de la capa en la pila (afecta y lee del lienzo que tiene debajo).
    """
    m_base = compute_layer_mask(
        layer, composite_image,
        master_sky_mask=master_sky_mask,
        crop_rect=crop_rect,
        full_image_shape=full_image_shape,
        base_version=base_version,
        sky_mask_version=sky_mask_version,
    )

    # La máscara espacial de la Capa de Estrellas se aplica sobre stars_image ya aislado, sin star_gate
    if layer.mask_type == MASK_TYPE_IMAGE_STARS or layer.target_scope == SCOPE_TARGET_ALL or not layer.target_scope:
        return m_base

    img_h, img_w = composite_image.shape[:2]
    sky_m = None
    if master_sky_mask is not None:
        sky_m = master_sky_mask[..., 0] if master_sky_mask.ndim == 3 else master_sky_mask
        if sky_m.shape[:2] != (img_h, img_w):
            if crop_rect is not None and full_image_shape is not None:
                x1, y1, x2, y2 = crop_rect
                h_f, w_f = full_image_shape
                h_m, w_m = sky_m.shape[:2]
                sx = w_m / float(w_f)
                sy = h_m / float(h_f)
                sx1 = max(0, min(w_m, int(round(x1 * sx))))
                sy1 = max(0, min(h_m, int(round(y1 * sy))))
                sx2 = max(0, min(w_m, int(round(x2 * sx))))
                sy2 = max(0, min(h_m, int(round(y2 * sy))))
                sky_sub = sky_m[sy1:sy2, sx1:sx2]
                if sky_sub.shape[:2] != (img_h, img_w):
                    sky_m = cv2.resize(sky_sub, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                else:
                    sky_m = sky_sub
            else:
                sky_m = cv2.resize(sky_m, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    if layer.target_scope == SCOPE_TARGET_GROUND and sky_m is not None:
        return np.clip(m_base * (1.0 - sky_m), 0.0, 1.0).astype(np.float32)
    elif layer.target_scope == SCOPE_TARGET_STARLESS and sky_m is not None:
        return np.clip(m_base * sky_m, 0.0, 1.0).astype(np.float32)
    elif layer.target_scope == SCOPE_TARGET_STARS and stars_image is not None:
        st = stars_image
        star_luma = np.mean(st, axis=2) if st.ndim == 3 else st
        t = np.clip((star_luma - 0.02) / (0.15 - 0.02), 0.0, 1.0)
        star_gate = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        if star_gate.shape[:2] != (img_h, img_w):
            star_gate = cv2.resize(star_gate, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(m_base * star_gate, 0.0, 1.0).astype(np.float32)

    return m_base
