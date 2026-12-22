"""Composición multicapa Bottom-Up en CPU y GPU (wgpu)."""
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.stretch import adjust_contrast, apply_curve_lut
from core.mask_layers.adjustments import (
    apply_local_adjustments_to_image,
    apply_pre_curve_adjustments,
    compute_curve_lut_from_points,
)
from core.mask_layers.blending import apply_blend_mode
from core.mask_layers.cache import (
    _MASK_CACHE_LOCK,
    _MAX_STATIC_MASK_BYTES,
    _MAX_STATIC_MASK_CACHE,
    _MAX_SUBCOMPOSITE_BYTES,
    _MAX_SUBCOMPOSITE_CACHE,
    _STATIC_MASK_CACHE,
    _SUBCOMPOSITE_CACHE,
    _array_cache_token,
    _cache_limit,
    _compute_subcomposite_key,
    _lru_cache_get,
    _lru_cache_put,
    _static_mask_cache_get,
    _static_mask_cache_put,
    _static_mask_is_nonempty,
    next_array_version,
    vram_token_id,
)
from core.mask_layers.constants import (
    BLEND_MODE_NORMAL,
    BLEND_MODE_SCREEN,
    LAYER_KIND_IMAGE,
    LIMIT_MASK_GROUND,
    LIMIT_MASK_NONE,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_COLOR,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    SCOPE_TARGET_ALL,
    SCOPE_TARGET_GROUND,
    SCOPE_TARGET_STARLESS,
    SCOPE_TARGET_STARS,
    astroloom_rs,
    _use_rust,
)
from core.mask_layers.masks import compute_effective_layer_mask, compute_layer_mask
from core.mask_layers.model import MaskLayer


_LAYER_LUT_CACHE: Dict[Tuple, np.ndarray] = {}


def _build_layer_lut_c(layer: MaskLayer) -> Optional[np.ndarray]:
    has_curve = not layer.is_curve_identity()
    has_contrast = abs(layer.contrast) > 1e-3
    if not (has_curve or has_contrast):
        return None
    cache_key = (
        round(float(layer.contrast), 6),
        tuple(layer.curve_points) if (has_curve and layer.curve_points) else (),
    )
    with _MASK_CACHE_LOCK:
        cached = _LAYER_LUT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if has_curve:
        if layer.curve_lut is None:
            layer.curve_lut = compute_curve_lut_from_points(layer.curve_points)
        lut = layer.curve_lut.copy()
    else:
        lut = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    if has_contrast:
        lut = adjust_contrast(lut, layer.contrast, fast_draft=False)
    out = np.ascontiguousarray(np.clip(lut, 0.0, 1.0), dtype=np.float32)
    out.setflags(write=False)
    with _MASK_CACHE_LOCK:
        if len(_LAYER_LUT_CACHE) >= 64:
            _LAYER_LUT_CACHE.clear()
        _LAYER_LUT_CACHE[cache_key] = out
    return out


def _layer_has_tonal_adj(layer: MaskLayer) -> bool:
    return (
        abs(layer.temp) > 1e-4
        or abs(layer.tint) > 1e-4
        or abs(layer.exposure) > 1e-3
        or abs(layer.shadows) > 1e-3
        or abs(layer.highlights) > 1e-3
        or abs(layer.contrast) > 1e-3
        or abs(layer.saturation - 1.0) > 1e-3
        or not layer.is_curve_identity()
    )


def _slice_or_resize_2d(
    src: np.ndarray,
    h: int,
    w: int,
    crop_rect: Optional[Tuple[int, int, int, int]],
    full_image_shape: Optional[Tuple[int, int]],
) -> np.ndarray:
    m2 = src[..., 0] if src.ndim == 3 else src
    if m2.shape[:2] == (h, w):
        return np.ascontiguousarray(m2, dtype=np.float32)
    if crop_rect is not None and full_image_shape is not None:
        x1, y1, x2, y2 = crop_rect
        h_f, w_f = full_image_shape
        h_m, w_m = m2.shape[:2]
        sx, sy = w_m / float(w_f), h_m / float(h_f)
        sx1 = max(0, min(w_m, int(round(x1 * sx))))
        sy1 = max(0, min(h_m, int(round(y1 * sy))))
        sx2 = max(0, min(w_m, int(round(x2 * sx))))
        sy2 = max(0, min(h_m, int(round(y2 * sy))))
        sub = m2[sy1:sy2, sx1:sx2]
        if sub.shape[:2] != (h, w):
            sub = cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(sub, dtype=np.float32)
    return np.ascontiguousarray(cv2.resize(m2, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32)


def _try_build_layer_specs(
    composite_image: np.ndarray,
    mask_layers: List[MaskLayer],
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    min_pixels: int = 262_144,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    pipeline_version: int = 2,
) -> Optional[Tuple[np.ndarray, Optional[int], List[Dict[str, Any]]]]:
    """Valida elegibilidad y construye `specs` compartidos para GPU WGSL y CPU Rust fusionado."""
    if composite_image is None or composite_image.ndim != 3 or composite_image.shape[2] != 3:
        return None
    h, w = composite_image.shape[:2]
    if h * w < min_pixels:
        return None
    has_image_layers = any(l.layer_kind == LAYER_KIND_IMAGE for l in mask_layers)
    legacy_top_down = (int(pipeline_version) < 2) and (not has_image_layers)
    ordered = (
        [l for l in mask_layers if l.enabled and float(l.opacity) > 1e-4]
        if legacy_top_down
        else [l for l in reversed(mask_layers) if l.enabled]
    )
    if not ordered:
        return np.ascontiguousarray(composite_image, dtype=np.float32), None, []

    for idx, layer in enumerate(ordered):
        if layer.mask_type == MASK_TYPE_IMAGE_RASTER:
            return None
        if (
            getattr(layer, "sharp_amount", 0.0) > 1e-4
            or abs(getattr(layer, "texture_clarity", 0.0)) > 1e-3
            or abs(getattr(layer, "clarity_log", 0.0)) > 1e-3
            or abs(getattr(layer, "texture_log", 0.0)) > 1e-3
            or (getattr(layer, "refine_edges", False) and getattr(layer, "refine_strength", 0.0) > 1e-4)
        ):
            return None
        if layer.mask_type == MASK_TYPE_IMAGE_STARS:
            if (
                abs(layer.exposure) > 1e-3
                or abs(layer.contrast) > 1e-3
                or abs(layer.saturation - 1.0) > 1e-3
                or layer.has_curve()
            ):
                return None
        elif layer.mask_type == MASK_TYPE_COLOR and (has_image_layers or idx > 0):
            return None
        elif layer.mask_type == MASK_TYPE_LUMA and layer.inverted:
            has_luma_mul = (
                getattr(layer, "limit_mask", LIMIT_MASK_NONE) != LIMIT_MASK_NONE
                or (layer.has_brush_mask if hasattr(layer, "has_brush_mask") else False)
                or (layer.target_scope not in ("", SCOPE_TARGET_ALL))
            )
            if has_luma_mul:
                return None

    try:

        sky_m: Optional[np.ndarray] = None
        gnd_m: Optional[np.ndarray] = None
        sky_ver: Optional[int] = None
        gnd_ver: Optional[int] = None
        sky_tok = _array_cache_token(master_sky_mask, sky_mask_version) if master_sky_mask is not None else None
        has_sky = True
        has_gnd = True
        if master_sky_mask is not None:
            sk_key = ("gpu_sky", sky_tok, h, w, crop_rect, full_image_shape)
            gd_key = ("gpu_gnd", sky_tok, h, w, crop_rect, full_image_shape)
            sky_m, sky_ver = _static_mask_cache_get(sk_key)
            gnd_m, gnd_ver = _static_mask_cache_get(gd_key)
            if sky_m is None or gnd_m is None:
                sky_m = _slice_or_resize_2d(master_sky_mask, h, w, crop_rect, full_image_shape)
                gnd_m = np.ascontiguousarray(np.clip(1.0 - sky_m, 0.0, 1.0), dtype=np.float32)
                max_mc = _cache_limit("_MAX_STATIC_MASK_CACHE", _MAX_STATIC_MASK_CACHE)
                max_mb = _cache_limit("_MAX_STATIC_MASK_BYTES", _MAX_STATIC_MASK_BYTES)
                sky_ver = _static_mask_cache_put(sk_key, sky_m, max_mc, max_mb)
                gnd_ver = _static_mask_cache_put(gd_key, gnd_m, max_mc, max_mb)
            has_sky = _static_mask_is_nonempty(sky_ver, sky_m)
            has_gnd = _static_mask_is_nonempty(gnd_ver, gnd_m)

        base_c = np.ascontiguousarray(composite_image, dtype=np.float32)
        base_key = vram_token_id(base_c, base_version, crop_rect=crop_rect)

        specs: List[Dict[str, Any]] = []
        for layer in ordered:
            if abort_flag and abort_flag():
                return None

            if layer.mask_type in (MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_BASE):
                if layer.mask_type == MASK_TYPE_IMAGE_STARLESS and sky_m is not None and not has_sky:
                    continue
                if _layer_has_tonal_adj(layer):
                    eff_m = sky_m if (layer.mask_type == MASK_TYPE_IMAGE_STARLESS and sky_m is not None) else None
                    eff_ver = sky_ver if eff_m is not None else None
                    bif = layer.blend_if_tuple() if hasattr(layer, "blend_if_tuple") else None
                    specs.append({
                        "blend_mode": BLEND_MODE_NORMAL,
                        "opacity": float(layer.opacity),
                        "exposure": float(layer.exposure),
                        "shadows": float(layer.shadows),
                        "highlights": float(layer.highlights),
                        "saturation": float(layer.saturation),
                        "vibrance": 0.0,
                        "temp": float(layer.temp),
                        "tint": float(layer.tint),
                        "mask": eff_m,
                        "mask_key": vram_token_id(eff_m, eff_ver) if eff_m is not None else None,
                        "top_rgb": None,
                        "curve_lut": _build_layer_lut_c(layer),
                        "blend_if": list(bif) if bif is not None else None,
                    })
                if layer.opacity < 0.999:
                    eff_m = sky_m if (layer.mask_type == MASK_TYPE_IMAGE_STARLESS and sky_m is not None) else None
                    eff_ver = sky_ver if eff_m is not None else None
                    specs.append({
                        "blend_mode": BLEND_MODE_NORMAL,
                        "opacity": float(1.0 - layer.opacity),
                        "zero_gain": True,
                        "mask": eff_m,
                        "mask_key": vram_token_id(eff_m, eff_ver) if eff_m is not None else None,
                    })
                continue

            if layer.mask_type == MASK_TYPE_IMAGE_GROUND:
                if gnd_m is None or not has_gnd:
                    continue
                bif = layer.blend_if_tuple() if hasattr(layer, "blend_if_tuple") else None
                specs.append({
                    "blend_mode": BLEND_MODE_NORMAL,
                    "opacity": float(layer.opacity),
                    "exposure": 0.0,
                    "shadows": 0.0,
                    "highlights": 0.0,
                    "saturation": 1.0,
                    "vibrance": 0.0,
                    "temp": 0.0,
                    "tint": 0.0,
                    "mask": gnd_m,
                    "mask_key": vram_token_id(gnd_m, gnd_ver),
                    "top_rgb": base_c,
                    "top_key": base_key,
                    "blend_if": list(bif) if bif is not None else None,
                })
                if _layer_has_tonal_adj(layer):
                    specs.append({
                        "blend_mode": BLEND_MODE_NORMAL,
                        "opacity": float(layer.opacity),
                        "exposure": float(layer.exposure),
                        "shadows": float(layer.shadows),
                        "highlights": float(layer.highlights),
                        "saturation": float(layer.saturation),
                        "vibrance": 0.0,
                        "temp": float(layer.temp),
                        "tint": float(layer.tint),
                        "mask": gnd_m,
                        "mask_key": vram_token_id(gnd_m, gnd_ver),
                        "top_rgb": None,
                        "curve_lut": _build_layer_lut_c(layer),
                        "blend_if": list(bif) if bif is not None else None,
                    })
                continue

            if layer.mask_type == MASK_TYPE_IMAGE_STARS:
                if stars_image is None or float(layer.opacity) <= 1e-4:
                    continue
                if stars_image.shape[:2] != (h, w):
                    if crop_rect is not None and full_image_shape is not None:
                        x1, y1, x2, y2 = crop_rect
                        h_f, w_f = full_image_shape
                        h_s, w_s = stars_image.shape[:2]
                        sx, sy = w_s / float(w_f), h_s / float(h_f)
                        sx1 = max(0, min(w_s, int(round(x1 * sx))))
                        sy1 = max(0, min(h_s, int(round(y1 * sy))))
                        sx2 = max(0, min(w_s, int(round(x2 * sx))))
                        sy2 = max(0, min(h_s, int(round(y2 * sy))))
                        st_sub = stars_image[sy1:sy2, sx1:sx2]
                        st = cv2.resize(st_sub, (w, h), interpolation=cv2.INTER_LINEAR) if st_sub.shape[:2] != (h, w) else st_sub
                    else:
                        st = cv2.resize(stars_image, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    st = stars_image
                st_c = np.ascontiguousarray(st, dtype=np.float32)

                has_spatial_mask = (
                    (layer.has_brush_mask if hasattr(layer, "has_brush_mask") else (layer.brush_mask is not None))
                    or layer.inverted
                )
                m_st_c = None
                if has_spatial_mask:
                    m_stars = compute_layer_mask(
                        layer, base_c,
                        master_sky_mask=master_sky_mask,
                        crop_rect=crop_rect,
                        full_image_shape=full_image_shape,
                    )
                    m_st_c = np.ascontiguousarray(np.clip(m_stars, 0.0, 1.0), dtype=np.float32)
                bif = layer.blend_if_tuple() if hasattr(layer, "blend_if_tuple") else None
                st_key = vram_token_id(st_c, stars_version, crop_rect=crop_rect) if (st is stars_image) else None
                specs.append({
                    "blend_mode": BLEND_MODE_SCREEN,
                    "opacity": float(layer.opacity),
                    "exposure": 0.0,
                    "shadows": 0.0,
                    "highlights": 0.0,
                    "saturation": 1.0,
                    "vibrance": 0.0,
                    "temp": 0.0,
                    "tint": 0.0,
                    "mask": m_st_c,
                    "mask_key": None,
                    "top_rgb": st_c,
                    "top_key": st_key,
                    "blend_if": list(bif) if bif is not None else None,
                })
                continue

            # Capa de ajuste estándar
            if float(layer.opacity) <= 1e-4 or not _layer_has_tonal_adj(layer):
                continue

            luma_flags = 0
            luma_min = 0.0
            luma_max = 1.0
            luma_feather = 0.08
            m_c: Optional[np.ndarray] = None
            m_ver: Optional[int] = None

            if layer.mask_type == MASK_TYPE_LUMA:
                luma_flags = 1 | (2 if layer.inverted else 0)
                luma_min = float(min(layer.luma_min, layer.luma_max))
                luma_max = float(max(layer.luma_min, layer.luma_max))
                luma_feather = float(max(layer.feather, 1e-4))
                static_m: Optional[np.ndarray] = None
                limit_mode = getattr(layer, "limit_mask", LIMIT_MASK_NONE)
                if limit_mode == LIMIT_MASK_SKY and sky_m is not None:
                    static_m = np.clip(sky_m, 0.0, 1.0)
                elif limit_mode == LIMIT_MASK_GROUND and gnd_m is not None:
                    static_m = gnd_m
                if getattr(layer, "has_brush_mask", False):
                    b_proxy = MaskLayer(
                        id=layer.id,
                        mask_type=MASK_TYPE_BRUSH,
                        brush_mask_version=getattr(layer, "brush_mask_version", 0),
                    )
                    b_proxy.__dict__["_brush_tiled"] = layer.__dict__.get("_brush_tiled")
                    b_m = compute_layer_mask(
                        b_proxy, base_c, master_sky_mask=master_sky_mask,
                        crop_rect=crop_rect, full_image_shape=full_image_shape,
                    )
                    static_m = b_m if static_m is None else (static_m * b_m)
                if layer.target_scope == SCOPE_TARGET_GROUND and gnd_m is not None:
                    static_m = gnd_m if static_m is None else (static_m * gnd_m)
                elif layer.target_scope == SCOPE_TARGET_STARLESS and sky_m is not None:
                    static_m = np.clip(sky_m, 0.0, 1.0) if static_m is None else (static_m * np.clip(sky_m, 0.0, 1.0))
                elif layer.target_scope == SCOPE_TARGET_STARS and stars_image is not None:
                    st_l = np.mean(stars_image, axis=2) if stars_image.ndim == 3 else stars_image
                    t = np.clip((st_l - 0.02) / (0.15 - 0.02), 0.0, 1.0)
                    sg = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
                    if sg.shape[:2] != (h, w):
                        sg = cv2.resize(sg, (w, h), interpolation=cv2.INTER_LINEAR)
                    static_m = sg if static_m is None else (static_m * sg)
                if static_m is not None:
                    m_c = np.ascontiguousarray(np.clip(static_m, 0.0, 1.0), dtype=np.float32)
            else:
                # Cachear la máscara final (gradiente/pincel/cielo/suelo) para reutilizar el mismo buffer VRAM
                grad_sig = (
                    layer.linear_p0, layer.linear_p1, layer.linear_midpoint,
                    layer.linear_profile, getattr(layer, "linear_symmetric", True),
                    getattr(layer, "linear_span_b", 1.0),
                ) if layer.mask_type == "gradient_linear" else (
                    (
                        layer.radial_center, layer.radial_radius_x, layer.radial_radius_y,
                        layer.radial_angle, layer.radial_feather,
                    ) if layer.mask_type == "gradient_radial" else None
                )
                eff_key = (
                    "gpu_eff",
                    layer.id,
                    layer.mask_type,
                    h, w,
                    crop_rect,
                    full_image_shape,
                    sky_tok,
                    layer.inverted,
                    getattr(layer, "limit_mask", LIMIT_MASK_NONE),
                    layer.target_scope,
                    _array_cache_token(stars_image, stars_version) if layer.target_scope == SCOPE_TARGET_STARS else None,
                    int(getattr(layer, "brush_mask_version", 0)),
                    _array_cache_token(layer.custom_mask, getattr(layer, "custom_mask_version", None)),
                    grad_sig,
                ) if layer.mask_type != MASK_TYPE_COLOR else None
                m_c, m_ver = _static_mask_cache_get(eff_key) if eff_key is not None else (None, None)
                if m_c is None:
                    m_eff = compute_effective_layer_mask(
                        layer,
                        base_c,
                        master_sky_mask=master_sky_mask,
                        starless_image=starless_image,
                        stars_image=stars_image,
                        crop_rect=crop_rect,
                        full_image_shape=full_image_shape,
                        base_version=base_version,
                        sky_mask_version=sky_mask_version,
                    )
                    m2 = m_eff[..., 0] if m_eff.ndim == 3 else m_eff
                    if m2.shape[:2] != (h, w):
                        m2 = cv2.resize(m2, (w, h), interpolation=cv2.INTER_LINEAR)
                    m_c = np.ascontiguousarray(m2, dtype=np.float32)
                    if eff_key is not None:
                        m_ver = _static_mask_cache_put(
                            eff_key,
                            m_c,
                            _cache_limit("_MAX_STATIC_MASK_CACHE", _MAX_STATIC_MASK_CACHE),
                            _cache_limit("_MAX_STATIC_MASK_BYTES", _MAX_STATIC_MASK_BYTES),
                        )

            if luma_flags == 0 and m_c is not None and not _static_mask_is_nonempty(m_ver, m_c):
                continue

            bif = layer.blend_if_tuple() if hasattr(layer, "blend_if_tuple") else None
            specs.append({
                "blend_mode": BLEND_MODE_NORMAL,
                "opacity": float(layer.opacity),
                "exposure": float(layer.exposure),
                "shadows": float(layer.shadows),
                "highlights": float(layer.highlights),
                "saturation": float(layer.saturation),
                "vibrance": 0.0,
                "temp": float(layer.temp),
                "tint": float(layer.tint),
                "mask": m_c,
                "mask_key": vram_token_id(m_c, m_ver) if (m_c is not None and m_ver is not None) else None,
                "top_rgb": None,
                "curve_lut": _build_layer_lut_c(layer),
                "blend_if": list(bif) if bif is not None else None,
                "luma_flags": luma_flags,
                "luma_min": luma_min,
                "luma_max": luma_max,
                "luma_feather": luma_feather,
            })

        return base_c, base_key, specs
    except Exception:
        return None


def _dispatch_layer_specs(
    base_c: np.ndarray,
    base_key: Optional[int],
    specs: List[Dict[str, Any]],
    *,
    allow_gpu: bool = True,
    allow_cpu_fused: bool = True,
) -> Optional[np.ndarray]:
    if not specs:
        return base_c.copy()
    if allow_gpu:
        h, w = base_c.shape[:2]
        try:
            from core.gpu_backend import get_wgpu_info, get_wgpu_session, is_wgpu_available, is_wgpu_backed_off
            if is_wgpu_available() and not is_wgpu_backed_off(h * w):
                sess = get_wgpu_session()
                if sess is not None and hasattr(sess, "compose_layers_gpu"):
                    max_bind = int(get_wgpu_info().get("max_storage_buffer_binding_size", 0))
                    if (h * w * 12) <= max_bind:
                        return np.asarray(sess.compose_layers_gpu(base_c, specs, base_key=base_key), dtype=np.float32)
        except Exception as gpu_err:
            try:
                from core.gpu_backend import handle_wgpu_error
                handle_wgpu_error(gpu_err, pixels=h * w, stage="compose_layers")
            except Exception:
                pass
    if allow_cpu_fused and _use_rust() and hasattr(astroloom_rs, "compose_layers_fused_rs"):
        try:
            return np.asarray(astroloom_rs.compose_layers_fused_rs(base_c, specs), dtype=np.float32)
        except Exception:
            pass
    return None


def compose_layers_gpu_if_eligible(
    composite_image: np.ndarray,
    mask_layers: List[MaskLayer],
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    min_pixels: int = 262_144,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    pipeline_version: int = 2,
) -> Optional[np.ndarray]:
    """Compone pilas elegibles en GPU (`compose_layers.wgsl`) con caché VRAM de buffers estáticos."""
    built = _try_build_layer_specs(
        composite_image, mask_layers,
        master_sky_mask=master_sky_mask, starless_image=starless_image, stars_image=stars_image,
        crop_rect=crop_rect, full_image_shape=full_image_shape, abort_flag=abort_flag,
        min_pixels=min_pixels,
        base_version=base_version,
        sky_mask_version=sky_mask_version,
        starless_version=starless_version,
        stars_version=stars_version,
        pipeline_version=pipeline_version,
    )
    if built is None:
        return None
    base_c, base_key, specs = built
    return _dispatch_layer_specs(base_c, base_key, specs, allow_gpu=True, allow_cpu_fused=False)


def compose_layers_cpu_fused_if_eligible(
    composite_image: np.ndarray,
    mask_layers: List[MaskLayer],
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    min_pixels: int = 262_144,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    pipeline_version: int = 2,
) -> Optional[np.ndarray]:
    """Compone pilas elegibles en una sola pasada CPU Rust fusionada (fallback sin GPU)."""
    built = _try_build_layer_specs(
        composite_image, mask_layers,
        master_sky_mask=master_sky_mask, starless_image=starless_image, stars_image=stars_image,
        crop_rect=crop_rect, full_image_shape=full_image_shape, abort_flag=abort_flag,
        min_pixels=min_pixels,
        base_version=base_version,
        sky_mask_version=sky_mask_version,
        starless_version=starless_version,
        stars_version=stars_version,
        pipeline_version=pipeline_version,
    )
    if built is None:
        return None
    base_c, base_key, specs = built
    return _dispatch_layer_specs(base_c, base_key, specs, allow_gpu=False, allow_cpu_fused=True)


def apply_all_mask_layers(
    composite_image: np.ndarray,
    mask_layers: List[MaskLayer],
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    fast_draft: bool = False,
    abort_flag: Optional[Callable[[], bool]] = None,
    use_cache: bool = True,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    pipeline_version: int = 2,
) -> Optional[np.ndarray]:
    """
    Aplica secuencialmente la composición de capas,
    integrando capas de imagen (Fondo Starless, Suelo, Estrellas) y capas de ajuste locales.
    Soporta modo Zoom 100% mediante crop_rect y full_image_shape para alineación exacta 1:1.
    """
    if abort_flag and abort_flag():
        return None
    if not mask_layers:
        return composite_image

    # 6C + P7: Ruta GPU fusionada en VRAM o CPU Rust fusionado de una pasada (sin buffers intermedios)
    built = _try_build_layer_specs(
        composite_image,
        mask_layers,
        master_sky_mask=master_sky_mask,
        starless_image=starless_image,
        stars_image=stars_image,
        crop_rect=crop_rect,
        full_image_shape=full_image_shape,
        abort_flag=abort_flag,
        base_version=base_version,
        sky_mask_version=sky_mask_version,
        starless_version=starless_version,
        stars_version=stars_version,
        pipeline_version=pipeline_version,
    )
    if built is not None:
        fast_res = _dispatch_layer_specs(*built, allow_gpu=True, allow_cpu_fused=True)
        if fast_res is not None:
            return fast_res

    has_image_layers = any(l.layer_kind == LAYER_KIND_IMAGE for l in mask_layers)
    legacy_top_down = (int(pipeline_version) < 2) and (not has_image_layers)
    if legacy_top_down:
        # Compatibilidad v1 (sin capas de imagen): orden top-down legado sin subcomposite cache
        img = composite_image.copy()
        for layer in mask_layers:
            if abort_flag and abort_flag():
                return None
            if not layer.enabled or layer.opacity <= 1e-4:
                continue
            m_eff = compute_effective_layer_mask(
                layer, img,
                master_sky_mask=master_sky_mask,
                starless_image=starless_image,
                stars_image=stars_image,
                crop_rect=crop_rect,
                full_image_shape=full_image_shape,
                base_version=base_version if (img is composite_image) else None,
                sky_mask_version=sky_mask_version,
            )
            img = apply_local_adjustments_to_image(img, m_eff, layer, fast_draft=fast_draft)
        return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)

    # =========================================================================
    # MODO COMPOSITOR MULTICAPA COMPLETO (evaluación Bottom-Up unificada v2)
    # =========================================================================
    # Aceleración incremental: reutilizar prefijo ya compuesto si está en caché (también en Zoom 1:1)
    start_cut = len(mask_layers)
    canvas = None
    if use_cache and len(mask_layers) > 1:
        for cut in range(1, len(mask_layers)):
            if abort_flag and abort_flag():
                return None
            ck = _compute_subcomposite_key(
                composite_image, mask_layers[cut:], master_sky_mask, starless_image, stars_image, crop_rect, fast_draft,
                base_version=base_version,
                sky_mask_version=sky_mask_version,
                starless_version=starless_version,
                stars_version=stars_version,
                full_image_shape=full_image_shape,
                pipeline_version=pipeline_version,
            )
            cached_sub = _lru_cache_get(_SUBCOMPOSITE_CACHE, ck)
            if cached_sub is not None:
                canvas = cached_sub
                start_cut = cut
                break
    hit_subcache = canvas is not None
    if canvas is None:
        canvas = composite_image.copy()

    img_h, img_w = canvas.shape[:2]

    # Máscara 2D de cielo y suelo normalizada
    sky_m = None
    gnd_m = None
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
        gnd_m = np.clip(1.0 - sky_m, 0.0, 1.0).astype(np.float32)

    # Iterar de fondo a cima desde start_cut - 1 hasta la cima (índice 0)
    # Al arrastrar (fast_draft) con un hit previo, evitar contaminar la caché con frames transitorios
    populate_subcache = use_cache and not (fast_draft and hit_subcache)
    for i in range(start_cut - 1, -1, -1):
        if abort_flag and abort_flag():
            return None
        # Poblar la caché de subcomposición (sin copiar: ninguna etapa muta `canvas` in-place)
        if populate_subcache and i + 1 < len(mask_layers):
            ck = _compute_subcomposite_key(
                composite_image, mask_layers[i + 1:], master_sky_mask, starless_image, stars_image, crop_rect, fast_draft,
                base_version=base_version,
                sky_mask_version=sky_mask_version,
                starless_version=starless_version,
                stars_version=stars_version,
                full_image_shape=full_image_shape,
                pipeline_version=pipeline_version,
            )
            if _lru_cache_get(_SUBCOMPOSITE_CACHE, ck) is None:
                _lru_cache_put(
                    _SUBCOMPOSITE_CACHE,
                    "sub",
                    ck,
                    canvas,
                    _cache_limit('_MAX_SUBCOMPOSITE_CACHE', _MAX_SUBCOMPOSITE_CACHE),
                    _cache_limit('_MAX_SUBCOMPOSITE_BYTES', _MAX_SUBCOMPOSITE_BYTES),
                )

        layer = mask_layers[i]
        if not layer.enabled:
            continue

        if layer.mask_type in (MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_BASE):
            # Capa 🖼️ Fondo Base o 🌌 Fondo Starless
            has_adj = (abs(layer.temp) > 1e-4 or abs(layer.tint) > 1e-4 or 
                       abs(layer.exposure) > 1e-3 or abs(layer.contrast) > 1e-3 or 
                       abs(layer.saturation - 1.0) > 1e-3 or abs(layer.shadows) > 1e-3 or 
                       abs(layer.highlights) > 1e-3 or layer.has_curve() or
                       abs(getattr(layer, 'texture_clarity', 0.0)) > 1e-3 or
                       abs(getattr(layer, 'clarity_log', 0.0)) > 1e-3 or
                       abs(getattr(layer, 'texture_log', 0.0)) > 1e-3 or
                       getattr(layer, 'sharp_amount', 0.0) > 1e-4)
            if has_adj:
                eff_starless_m = sky_m if (layer.mask_type == MASK_TYPE_IMAGE_STARLESS and sky_m is not None) else np.ones((img_h, img_w), dtype=np.float32)
                canvas = apply_local_adjustments_to_image(canvas, eff_starless_m, layer, fast_draft=fast_draft)
            if layer.opacity < 0.999:
                if layer.mask_type == MASK_TYPE_IMAGE_STARLESS and sky_m is not None:
                    w = (sky_m * (1.0 - layer.opacity))[..., np.newaxis]
                    canvas = canvas * (1.0 - w)
                else:
                    canvas = canvas * layer.opacity

        elif layer.mask_type == MASK_TYPE_IMAGE_GROUND:
            # Capa 🏞️ Suelo / Terreno
            if gnd_m is not None:
                eff_m = np.clip(gnd_m * layer.opacity, 0.0, 1.0)
                # Si el suelo está encima de las estrellas, restaura el suelo limpio sin estrellas debajo
                canvas = apply_blend_mode(canvas, composite_image, BLEND_MODE_NORMAL, eff_m, blend_if=layer.blend_if_tuple())
                canvas = apply_local_adjustments_to_image(canvas, gnd_m, layer, fast_draft=fast_draft)

        elif layer.mask_type == MASK_TYPE_IMAGE_STARS:
            # Capa ⭐ Estrellas (ajustes locales preservan balance B-V espectral sin mutar layer)
            if stars_image is not None and layer.opacity > 1e-4:
                if stars_image.shape[:2] != (img_h, img_w):
                    if crop_rect is not None and full_image_shape is not None:
                        x1, y1, x2, y2 = crop_rect
                        h_f, w_f = full_image_shape
                        h_s, w_s = stars_image.shape[:2]
                        sx = w_s / float(w_f)
                        sy = h_s / float(h_f)
                        sx1 = max(0, min(w_s, int(round(x1 * sx))))
                        sy1 = max(0, min(h_s, int(round(y1 * sy))))
                        sx2 = max(0, min(w_s, int(round(x2 * sx))))
                        sy2 = max(0, min(h_s, int(round(y2 * sy))))
                        st_sub = stars_image[sy1:sy2, sx1:sx2]
                        if st_sub.shape[:2] != (img_h, img_w):
                            st = cv2.resize(st_sub, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                        else:
                            st = st_sub
                    else:
                        st = cv2.resize(stars_image, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                else:
                    st = stars_image
                
                # Ajustes cromáticos propios de la capa de estrellas (Temp y Tinte ignorados para preservar física espectral B-V)
                has_adj = (abs(layer.exposure) > 1e-3 or abs(layer.contrast) > 1e-3 or 
                           abs(layer.saturation - 1.0) > 1e-3 or layer.has_curve())
                if has_adj:
                    st_layer = layer.shallow_snapshot()
                    st_layer.temp = 0.0
                    st_layer.tint = 0.0
                    st = apply_local_adjustments_to_image(st, np.ones((img_h, img_w), dtype=np.float32), st_layer, fast_draft=fast_draft)

                has_spatial_mask = (
                    (layer.has_brush_mask if hasattr(layer, "has_brush_mask") else (layer.brush_mask is not None))
                    or layer.inverted
                    or (getattr(layer, "refine_edges", False) and getattr(layer, "refine_strength", 0.0) > 1e-4)
                    or layer.has_blend_if()
                )
                if has_spatial_mask:
                    m_stars = compute_layer_mask(
                        layer,
                        canvas,
                        master_sky_mask=master_sky_mask,
                        crop_rect=crop_rect,
                        full_image_shape=full_image_shape,
                    )
                    eff_m = np.clip(m_stars * float(layer.opacity), 0.0, 1.0).astype(np.float32)
                    canvas = apply_blend_mode(canvas, st, BLEND_MODE_SCREEN, eff_m, blend_if=layer.blend_if_tuple())
                else:
                    # Mezcla Screen (Trama): 1 - (1 - canvas) * (1 - st * opacity)
                    # Garantiza que las estrellas no quemen núcleos y se fundan de forma natural
                    if _use_rust():
                        st_c = np.ascontiguousarray(st, dtype=np.float32)
                        canvas = astroloom_rs.screen_blend(canvas, st_c, float(layer.opacity))
                    else:
                        st_weighted = np.clip(st * float(layer.opacity), 0.0, 1.0)
                        canvas = 1.0 - (1.0 - canvas) * (1.0 - st_weighted)

        elif layer.mask_type == MASK_TYPE_IMAGE_RASTER:
            # Capa 🎨 Imagen Ráster Genérica (Filtros Eclipses, Composición Externa)
            if layer.image_data is not None and layer.opacity > 1e-4:
                flt_img = layer.image_data
                # shortcut: image_data is sanitized on ingest in MaskLayer.__post_init__, avoid 28ms NaN scan per frame
                if flt_img.dtype != np.float32 or flt_img.ndim != 3 or flt_img.shape[2] != 3:
                    flt_img = MaskLayer._sanitize_image_data(flt_img)
                    layer.image_data = flt_img
                    layer.image_data_version = next_array_version()
                    layer._generate_proxies()

                # Selección del mipmap óptimo (Fase 2: Mipmaps multi-escala por capa)
                is_zoomed = (crop_rect is not None and full_image_shape is not None)
                if not is_zoomed:
                    if fast_draft and getattr(layer, 'proxy_draft', None) is not None:
                        flt_img = layer.proxy_draft
                    elif getattr(layer, 'proxy_preview', None) is not None and (img_w <= 1600 and img_h <= 1600):
                        flt_img = layer.proxy_preview
                    else:
                        flt_img = layer.image_data
                else:
                    flt_img = layer.image_data

                h_r, w_r = flt_img.shape[:2]
                has_transform = not getattr(layer, 'is_transform_identity', lambda: True)()
                is_zoomed = (crop_rect is not None and full_image_shape is not None)

                if is_zoomed:
                    x1, y1, x2, y2 = crop_rect
                    h_f, w_f = float(full_image_shape[0]), float(full_image_shape[1])
                else:
                    x1, y1 = 0.0, 0.0
                    h_f, w_f = float(img_h), float(img_w)

                valid_alpha = None
                if has_transform or (is_zoomed and (abs(w_r - w_f) > 1 or abs(h_r - h_f) > 1)):
                    scale_x = max(0.01, float(getattr(layer, 'scale_x', getattr(layer, 'scale', 1.0))))
                    scale_y = max(0.01, float(getattr(layer, 'scale_y', getattr(layer, 'scale', 1.0))))
                    angle_val = float(getattr(layer, 'angle', 0.0))
                    theta = np.deg2rad(angle_val)
                    cos_t, sin_t = np.cos(theta), np.sin(theta)
                    a = scale_x * cos_t
                    b = -scale_y * sin_t
                    c = scale_x * sin_t
                    d = scale_y * cos_t

                    cx = w_f / 2.0
                    cy = h_f / 2.0
                    tx = float(getattr(layer, 'offset_x', 0.0)) * w_f
                    ty = float(getattr(layer, 'offset_y', 0.0)) * h_f

                    M = np.array([
                        [a * (w_f / float(w_r)), b * (h_f / float(h_r)), cx - a * cx - b * cy + tx - x1],
                        [c * (w_f / float(w_r)), d * (h_f / float(h_r)), cy - c * cx - d * cy + ty - y1]
                    ], dtype=np.float32)

                    flt_img = cv2.warpAffine(
                        flt_img, M, (img_w, img_h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0.0, 0.0, 0.0)
                    )

                    if has_transform:
                        pts = np.array([[0.0, 0.0], [float(w_r), 0.0], [float(w_r), float(h_r)], [0.0, float(h_r)]], dtype=np.float32)
                        pts_dst = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
                        valid_alpha = np.zeros((img_h, img_w), dtype=np.float32)
                        cv2.fillConvexPoly(valid_alpha, np.int32(np.round(pts_dst)), 1.0)
                elif is_zoomed:
                    # Zoom 100% sin transformación espacial: recorte directo 1:1 nativo
                    rx1 = max(0, min(w_r, int(round(x1))))
                    ry1 = max(0, min(h_r, int(round(y1))))
                    rx2 = max(0, min(w_r, int(round(x2))))
                    ry2 = max(0, min(h_r, int(round(y2))))
                    sub_crop = flt_img[ry1:ry2, rx1:rx2]
                    if sub_crop.shape[:2] != (img_h, img_w):
                        flt_img = cv2.resize(sub_crop, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                    else:
                        flt_img = sub_crop.copy()
                else:
                    # Vista previa / ajuste sin transformación
                    if flt_img.shape[:2] != (img_h, img_w):
                        img_ver = int(getattr(layer, "image_data_version", 0))
                        cache_key = (img_ver, img_h, img_w) if img_ver > 0 else None
                        cached = getattr(layer, "_cached_resized", None)
                        if cache_key is not None and cached is not None and cached[0] == cache_key:
                            flt_img = cached[1]
                        else:
                            flt_img = cv2.resize(flt_img, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                            if cache_key is not None:
                                layer._cached_resized = (cache_key, flt_img)

                # Ajustes locales tonales de la capa ráster si existen
                has_adj = (abs(layer.temp) > 1e-4 or abs(layer.tint) > 1e-4 or 
                           abs(layer.exposure) > 1e-3 or abs(layer.contrast) > 1e-3 or 
                           abs(layer.saturation - 1.0) > 1e-3 or abs(layer.shadows) > 1e-3 or 
                           abs(layer.highlights) > 1e-3 or layer.has_curve())
                if has_adj:
                    if _use_rust() and hasattr(astroloom_rs, "apply_layer_adjustments_fused"):
                        orig_c = np.ascontiguousarray(np.clip(flt_img, 0.0, 1.0), dtype=np.float32)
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

                        flt_img = np.asarray(
                            astroloom_rs.apply_layer_adjustments_fused(
                                orig_c,
                                None,
                                lut_c,
                                opacity=1.0,
                                exposure=float(layer.exposure),
                                contrast=0.0,
                                highlights=float(layer.highlights),
                                shadows=float(layer.shadows),
                                saturation=float(layer.saturation),
                                vibrance=0.0,
                                temp=float(layer.temp),
                                tint=float(layer.tint)
                            ),
                            dtype=np.float32
                        )
                    else:
                        flt_img = apply_pre_curve_adjustments(flt_img, layer, fast_draft=fast_draft)
                        if not layer.is_curve_identity():
                            if layer.curve_lut is None:
                                layer.curve_lut = compute_curve_lut_from_points(layer.curve_points)
                            flt_img = apply_curve_lut(flt_img, layer.curve_lut)

                # Claridad de textura de la capa ráster si está activa
                if abs(getattr(layer, 'texture_clarity', 0.0)) > 1e-3:
                    from core.sharpening import apply_texture_clarity
                    flt_img = apply_texture_clarity(flt_img, strength=float(layer.texture_clarity))

                # Claridad y Textura log2(Y) de la capa ráster si están activas
                if abs(getattr(layer, 'clarity_log', 0.0)) > 1e-3 or abs(getattr(layer, 'texture_log', 0.0)) > 1e-3:
                    from core.sharpening import apply_guided_log_clarity_texture
                    flt_img = apply_guided_log_clarity_texture(
                        flt_img,
                        clarity=float(getattr(layer, 'clarity_log', 0.0)),
                        texture=float(getattr(layer, 'texture_log', 0.0)),
                        scope="global",
                    )

                # Máscara de Enfoque y Nitidez de la capa ráster si está activa
                if getattr(layer, 'sharp_amount', 0.0) > 1e-3:
                    from core.sharpening import compute_edge_mask, apply_unsharp_mask
                    edge_m = compute_edge_mask(flt_img, masking=float(layer.sharp_masking), scope="global")
                    flt_img = apply_unsharp_mask(
                        flt_img,
                        amount=float(layer.sharp_amount),
                        radius=float(layer.sharp_radius),
                        detail=float(layer.sharp_detail),
                        edge_mask=edge_m
                    )

                # Ponderación por máscara si está presente, invertida o limitada a cielo/suelo
                has_mask = (
                    (layer.has_brush_mask if hasattr(layer, "has_brush_mask") else (layer.brush_mask is not None))
                    or layer.inverted
                    or layer.custom_mask is not None
                    or getattr(layer, "limit_mask", LIMIT_MASK_NONE) != LIMIT_MASK_NONE
                    or (getattr(layer, "refine_edges", False) and getattr(layer, "refine_strength", 0.0) > 1e-4)
                )
                if has_mask:
                    m_eff = compute_effective_layer_mask(
                        layer, canvas,
                        master_sky_mask=master_sky_mask,
                        starless_image=starless_image,
                        stars_image=stars_image,
                        crop_rect=crop_rect,
                        full_image_shape=full_image_shape
                    )
                    # shortcut: brush_mask is authored in canvas coordinate space, so valid_alpha clips boundaries
                    if valid_alpha is not None:
                        m_eff = m_eff * valid_alpha
                    weight = np.clip(m_eff * layer.opacity, 0.0, 1.0).astype(np.float32)
                else:
                    if valid_alpha is not None:
                        weight = np.clip(valid_alpha * layer.opacity, 0.0, 1.0).astype(np.float32)
                    else:
                        weight = float(layer.opacity)

                # Fusión con el lienzo subyacente según blend_mode (+ Blend If si activo)
                canvas = apply_blend_mode(canvas, flt_img, getattr(layer, "blend_mode", BLEND_MODE_NORMAL), weight, blend_if=layer.blend_if_tuple())

        else:
            # Capas de ajuste estándar (Pincel, Luminancia, Color, etc.)
            if layer.opacity > 1e-4:
                m_eff = compute_effective_layer_mask(
                    layer, canvas,
                    master_sky_mask=master_sky_mask,
                    starless_image=starless_image,
                    stars_image=stars_image,
                    crop_rect=crop_rect,
                    full_image_shape=full_image_shape
                )
                canvas = apply_local_adjustments_to_image(canvas, m_eff, layer, fast_draft=fast_draft)

    return np.ascontiguousarray(np.clip(canvas, 0.0, 1.0), dtype=np.float32)


def get_canvas_below_layer(
    composite_image: np.ndarray,
    mask_layers: List[MaskLayer],
    target_layer_id: str,
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    pipeline_version: int = 2,
) -> np.ndarray:
    """
    Calcula el estado del lienzo directamente por debajo de la capa indicada (target_layer_id).
    Una capa evalúa su máscara (ej. Luminancia/Color) y sus ajustes
    sobre el lienzo compuesto por todas las capas que tiene situadas por debajo en la pila.
    """
    if not mask_layers or not target_layer_id:
        return composite_image

    idx = next((i for i, l in enumerate(mask_layers) if l.id == target_layer_id), -1)
    if idx < 0:
        return composite_image

    has_image_layers = any(l.layer_kind == LAYER_KIND_IMAGE for l in mask_layers)
    legacy_top_down = (int(pipeline_version) < 2) and (not has_image_layers)
    # En v2 (UI fila 0 = TOP, fila N-1 = BOTTOM), las capas aplicadas antes tienen índice > idx.
    # En v1 sin capas de imagen (legacy top-down), las aplicadas antes tienen índice < idx.
    layers_below = mask_layers[:idx] if legacy_top_down else mask_layers[idx + 1 :]
    if not layers_below:
        return composite_image

    # Consulta O(1) en caché de subcomposición incremental (<0.05 ms)
    ck = _compute_subcomposite_key(
        composite_image, layers_below, master_sky_mask, starless_image, stars_image, crop_rect,
        base_version=base_version,
        sky_mask_version=sky_mask_version,
        starless_version=starless_version,
        stars_version=stars_version,
        full_image_shape=full_image_shape,
        pipeline_version=pipeline_version,
    )
    cached = _lru_cache_get(_SUBCOMPOSITE_CACHE, ck)
    if cached is not None:
        return cached

    res = apply_all_mask_layers(
        composite_image,
        layers_below,
        master_sky_mask=master_sky_mask,
        starless_image=starless_image,
        stars_image=stars_image,
        crop_rect=crop_rect,
        full_image_shape=full_image_shape,
        base_version=base_version,
        sky_mask_version=sky_mask_version,
        starless_version=starless_version,
        stars_version=stars_version,
        pipeline_version=pipeline_version,
    )
    _lru_cache_put(
        _SUBCOMPOSITE_CACHE,
        "sub",
        ck,
        res,
        _cache_limit('_MAX_SUBCOMPOSITE_CACHE', _MAX_SUBCOMPOSITE_CACHE),
        _cache_limit('_MAX_SUBCOMPOSITE_BYTES', _MAX_SUBCOMPOSITE_BYTES),
    )
    return res
