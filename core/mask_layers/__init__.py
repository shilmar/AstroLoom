"""
core/mask_layers - Sistema de capas y máscaras de ajuste local.
Permite apilar múltiples máscaras (Pincel, Suelo/Cielo, Luminancia, Rango de Color) con ajustes
locales paramétricos independientes y conciencia de capas StarNet (Compuesta, Suelo, Fondo Starless, Estrellas).
"""
from core.mask_layers.constants import (
    ALL_BLEND_MODES,
    BLEND_MODE_LUMINOSITY,
    BLEND_MODE_MULTIPLY,
    BLEND_MODE_NORMAL,
    BLEND_MODE_OVERLAY,
    BLEND_MODE_SCREEN,
    BLEND_MODE_SOFT_LIGHT,
    HAS_RUST,
    LAYER_KIND_ADJUSTMENT,
    LAYER_KIND_IMAGE,
    LIMIT_MASK_GROUND,
    LIMIT_MASK_NONE,
    LIMIT_MASK_SKY,
    MASK_TYPE_BRUSH,
    MASK_TYPE_COLOR,
    MASK_TYPE_CUSTOM,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_GROUND,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    MASK_TYPE_SKY,
    SCOPE_TARGET_ALL,
    SCOPE_TARGET_GROUND,
    SCOPE_TARGET_STARLESS,
    SCOPE_TARGET_STARS,
    _MASK_LAYER_EXCLUDED_FIELDS,
    astroloom_rs,
)
from core.mask_layers.model import MaskLayer, _BrushMaskDescriptor
from core.mask_layers.cache import (
    _CACHE_BYTES,
    _MASK_CACHE_LOCK,
    _MAX_REFINED_MASK_BYTES,
    _MAX_REFINED_MASK_CACHE,
    _MAX_SUBCOMPOSITE_BYTES,
    _MAX_SUBCOMPOSITE_CACHE,
    _REFINED_MASK_CACHE,
    _STATIC_MASK_CACHE,
    _STATIC_MASK_VERSIONS,
    _SUBCOMPOSITE_CACHE,
    _UNCACHEABLE,
    _array_cache_token,
    _compute_mask_roi,
    _compute_subcomposite_key,
    _key_is_cacheable,
    _lru_cache_get,
    _lru_cache_put,
    clear_subcomposite_cache,
    next_array_version,
)
from core.mask_layers.adjustments import (
    _numpy_fused_layer_adjust,
    apply_local_adjustments_to_image,
    apply_pre_curve_adjustments,
    compute_curve_lut_from_points,
    pchip_interpolate,
)
from core.mask_layers.masks import (
    compute_effective_layer_mask,
    compute_layer_mask,
    compute_linear_gradient_py,
    compute_radial_gradient_py,
)
from core.mask_layers.blending import (
    _eval_blend_if_np,
    apply_blend_mode,
    apply_luminosity_blend,
    apply_multiply_blend,
    apply_normal_blend,
    apply_overlay_blend,
    apply_screen_blend,
    apply_soft_light_blend,
)
from core.mask_layers.composer import (
    apply_all_mask_layers,
    compose_layers_cpu_fused_if_eligible,
    compose_layers_gpu_if_eligible,
    get_canvas_below_layer,
)
