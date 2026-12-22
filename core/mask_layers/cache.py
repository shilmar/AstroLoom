"""Caché LRU por bytes para subcomposiciones de capas y máscaras refinadas."""
from collections import OrderedDict
import itertools
import sys
import threading
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from core.mask_layers.constants import LIMIT_MASK_NONE, MASK_TYPE_IMAGE_RASTER, SCOPE_TARGET_ALL
from core.mask_layers.model import MaskLayer


def _cache_limit(attr: str, default: int) -> int:
    pkg = sys.modules.get("core.mask_layers")
    if pkg is not None and hasattr(pkg, attr):
        return int(getattr(pkg, attr))
    return default


# Presupuesto LRU en bytes dimensionado para cargas interactivas (Preview <=1600px ~20 MB/subcompuesto,
# Zoom 1:1 tiles ~10 MB/subcompuesto) evitando retener buffers full-res (24-60 MP: 275-684 MB c/u).
_MASK_CACHE_LOCK = threading.Lock()
_ARRAY_VERSION_COUNTER = itertools.count(1)
_UNCACHEABLE = object()
_SUBCOMPOSITE_CACHE: "OrderedDict[Tuple, np.ndarray]" = OrderedDict()
_MAX_SUBCOMPOSITE_CACHE = 128
_MAX_SUBCOMPOSITE_BYTES = 384 * 1024 * 1024
_REFINED_MASK_CACHE: "OrderedDict[Tuple, np.ndarray]" = OrderedDict()
_MAX_REFINED_MASK_CACHE = 32
_MAX_REFINED_MASK_BYTES = 96 * 1024 * 1024
_STATIC_MASK_CACHE: "OrderedDict[Tuple, np.ndarray]" = OrderedDict()
_STATIC_MASK_VERSIONS: dict = {}
_STATIC_MASK_NONEMPTY: dict = {}
_MAX_STATIC_MASK_CACHE = 128
_MAX_STATIC_MASK_BYTES = 160 * 1024 * 1024
_VRAM_KEY_MAP: "OrderedDict[Tuple, int]" = OrderedDict()
_NEXT_VRAM_KEY = 1
_MAX_VRAM_KEYS = 256
_CACHE_BYTES = {"sub": 0, "ref": 0, "msk": 0}


def next_array_version() -> int:
    """Devuelve una versión monotónica global (>0) para identificar buffers sin heurísticas."""
    with _MASK_CACHE_LOCK:
        return next(_ARRAY_VERSION_COUNTER)


def _key_is_cacheable(key: Any) -> bool:
    if key is _UNCACHEABLE or key is None:
        return False
    if isinstance(key, tuple):
        return all(_key_is_cacheable(item) if item is not None else True for item in key)
    return True


def _freeze_cached_array(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.flags.writeable:
        val.setflags(write=False)
    return val


def vram_token_id(
    arr: Optional[np.ndarray],
    version: Optional[int] = None,
    *,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[int]:
    """Asigna un id u64 monotónico estable solo para arrays con versión explícita (>0)."""
    global _NEXT_VRAM_KEY
    if arr is None or version is None or int(version) <= 0:
        return None
    tok = _array_cache_token(arr, version=version)
    if tok is None or tok is _UNCACHEABLE:
        return None
    if crop_rect is not None:
        tok = (tok, crop_rect)
    with _MASK_CACHE_LOCK:
        existing = _VRAM_KEY_MAP.get(tok)
        if existing is not None:
            _VRAM_KEY_MAP.move_to_end(tok)
            return existing
        kid = _NEXT_VRAM_KEY
        _NEXT_VRAM_KEY += 1
        _VRAM_KEY_MAP[tok] = kid
        while len(_VRAM_KEY_MAP) > _MAX_VRAM_KEYS:
            _VRAM_KEY_MAP.popitem(last=False)
        return kid


def clear_vram_token_map() -> None:
    """Limpia el mapa Python de claves VRAM al vaciar el pool GPU."""
    with _MASK_CACHE_LOCK:
        _VRAM_KEY_MAP.clear()


def _array_cache_token(arr: Optional[np.ndarray], version: Optional[int] = None) -> Any:
    """Token exacto O(1) basado únicamente en versión monotónica, forma, dtype y strides.

    Arrays no nulos sin versión explícita (>0) devuelven `_UNCACHEABLE` para impedir
    stale cache hits por mutación in-place o reutilización de direcciones tras GC.
    """
    if arr is None:
        return None
    if version is None or int(version) <= 0:
        return _UNCACHEABLE
    if not isinstance(arr, np.ndarray):
        return ("v", int(version), type(arr).__name__)
    return ("v", int(version), arr.shape, arr.dtype.str, arr.strides)


def _lru_cache_get(cache: OrderedDict, key: Tuple) -> Optional[np.ndarray]:
    if not _key_is_cacheable(key):
        return None
    with _MASK_CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _static_mask_cache_get(key: Tuple) -> Tuple[Optional[np.ndarray], Optional[int]]:
    if not _key_is_cacheable(key):
        return None, None
    with _MASK_CACHE_LOCK:
        val = _STATIC_MASK_CACHE.get(key)
        if val is not None:
            _STATIC_MASK_CACHE.move_to_end(key)
            return val, _STATIC_MASK_VERSIONS.get(key)
        return None, None


def _static_mask_is_nonempty(ver: Optional[int], arr: Optional[np.ndarray]) -> bool:
    if arr is None:
        return False
    if ver is not None:
        with _MASK_CACHE_LOCK:
            cached = _STATIC_MASK_NONEMPTY.get(ver)
        if cached is not None:
            return cached
    nonempty = bool(np.any(arr > 1e-4))
    if ver is not None:
        with _MASK_CACHE_LOCK:
            if len(_STATIC_MASK_NONEMPTY) > 512:
                _STATIC_MASK_NONEMPTY.clear()
            _STATIC_MASK_NONEMPTY[ver] = nonempty
    return nonempty


def _static_mask_cache_put(key: Tuple, val: np.ndarray, max_entries: int, max_bytes: int) -> Optional[int]:
    if val is None or max_entries <= 0 or max_bytes <= 0 or not _key_is_cacheable(key):
        return None
    nbytes = int(getattr(val, "nbytes", 0))
    if nbytes > (max_bytes // 2):
        return None
    _freeze_cached_array(val)
    with _MASK_CACHE_LOCK:
        old = _STATIC_MASK_CACHE.get(key)
        if old is not None:
            _CACHE_BYTES["msk"] = max(0, _CACHE_BYTES["msk"] - int(getattr(old, "nbytes", 0)))
            _STATIC_MASK_CACHE[key] = val
            _STATIC_MASK_CACHE.move_to_end(key)
            _CACHE_BYTES["msk"] += nbytes
            ver = _STATIC_MASK_VERSIONS.get(key)
            if ver is None:
                ver = next(_ARRAY_VERSION_COUNTER)
                _STATIC_MASK_VERSIONS[key] = ver
            return ver
        while len(_STATIC_MASK_CACHE) > 0 and (
            len(_STATIC_MASK_CACHE) >= max_entries or _CACHE_BYTES["msk"] + nbytes > max_bytes
        ):
            ev_key, evicted = _STATIC_MASK_CACHE.popitem(last=False)
            _STATIC_MASK_VERSIONS.pop(ev_key, None)
            _CACHE_BYTES["msk"] = max(0, _CACHE_BYTES["msk"] - int(getattr(evicted, "nbytes", 0)))
        ver = next(_ARRAY_VERSION_COUNTER)
        _STATIC_MASK_CACHE[key] = val
        _STATIC_MASK_VERSIONS[key] = ver
        _CACHE_BYTES["msk"] += nbytes
        return ver


def _lru_cache_put(
    cache: OrderedDict,
    byte_slot: str,
    key: Tuple,
    val: np.ndarray,
    max_entries: int,
    max_bytes: int,
) -> None:
    if val is None or max_entries <= 0 or max_bytes <= 0 or not _key_is_cacheable(key):
        return
    nbytes = int(getattr(val, "nbytes", 0))
    # Omitir tensores full-res (>50% del presupuesto) para no expulsar la caché interactiva de preview/tiles.
    if nbytes > (max_bytes // 2):
        return
    _freeze_cached_array(val)
    with _MASK_CACHE_LOCK:
        old = cache.get(key)
        if old is not None:
            _CACHE_BYTES[byte_slot] = max(0, _CACHE_BYTES[byte_slot] - int(getattr(old, "nbytes", 0)))
            cache[key] = val
            cache.move_to_end(key)
            _CACHE_BYTES[byte_slot] += nbytes
            return
        while len(cache) > 0 and (len(cache) >= max_entries or _CACHE_BYTES[byte_slot] + nbytes > max_bytes):
            ev_key, evicted = cache.popitem(last=False)
            if cache is _STATIC_MASK_CACHE:
                _STATIC_MASK_VERSIONS.pop(ev_key, None)
            _CACHE_BYTES[byte_slot] = max(0, _CACHE_BYTES[byte_slot] - int(getattr(evicted, "nbytes", 0)))
        cache[key] = val
        _CACHE_BYTES[byte_slot] += nbytes


def _compute_mask_roi(mask_2d: np.ndarray, pad: int) -> Optional[Tuple[int, int, int, int]]:
    """Devuelve el rectángulo delimitador (x1, y1, x2, y2) si la máscara cubre <75% del lienzo."""
    h, w = mask_2d.shape[:2]
    bx, by, bw, bh = cv2.boundingRect((mask_2d > 1e-4).astype(np.uint8))
    if bw <= 0 or bh <= 0:
        return None
    x1 = max(0, bx - pad)
    y1 = max(0, by - pad)
    x2 = min(w, bx + bw + pad)
    y2 = min(h, by + bh + pad)
    if (x2 - x1) * (y2 - y1) >= int(0.75 * h * w):
        return None
    return (x1, y1, x2, y2)


def clear_subcomposite_cache() -> None:
    """Vacía la caché de composiciones parciales de capas, máscaras refinadas y detalle log-luminancia."""
    with _MASK_CACHE_LOCK:
        _SUBCOMPOSITE_CACHE.clear()
        _REFINED_MASK_CACHE.clear()
        _STATIC_MASK_CACHE.clear()
        _STATIC_MASK_VERSIONS.clear()
        _STATIC_MASK_NONEMPTY.clear()
        _CACHE_BYTES["sub"] = 0
        _CACHE_BYTES["ref"] = 0
        _CACHE_BYTES["msk"] = 0
    try:
        from core.stretch import clear_log_detail_cache
        clear_log_detail_cache()
    except Exception:
        pass


def _compute_subcomposite_key(
    composite_image: np.ndarray,
    layers_below: List[MaskLayer],
    master_sky_mask: Optional[np.ndarray] = None,
    starless_image: Optional[np.ndarray] = None,
    stars_image: Optional[np.ndarray] = None,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    fast_draft: bool = False,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    full_image_shape: Optional[Tuple[int, int]] = None,
    pipeline_version: int = 2,
) -> Tuple:
    layer_signatures = tuple(
        (
            l.id,
            l.enabled,
            float(l.opacity),
            l.mask_type,
            getattr(l, "target_scope", SCOPE_TARGET_ALL),
            getattr(l, "blend_mode", "normal"),
            float(l.exposure),
            float(l.contrast),
            float(l.temp),
            float(l.tint),
            float(l.highlights),
            float(l.shadows),
            float(l.saturation),
            float(getattr(l, "texture_clarity", 0.0)),
            float(getattr(l, "clarity_log", 0.0)),
            float(getattr(l, "texture_log", 0.0)),
            l.blend_if_tuple() if hasattr(l, "blend_if_tuple") else None,
            float(getattr(l, "sharp_amount", 0.0)),
            float(getattr(l, "sharp_radius", 1.0)),
            float(getattr(l, "sharp_detail", 25.0)),
            float(getattr(l, "sharp_masking", 0.0)),
            tuple(l.curve_points) if l.curve_points else (),
            float(getattr(l, "offset_x", 0.0)),
            float(getattr(l, "offset_y", 0.0)),
            float(getattr(l, "scale_x", 1.0)),
            float(getattr(l, "scale_y", 1.0)),
            float(getattr(l, "angle", 0.0)),
            _array_cache_token(l.image_data, getattr(l, "image_data_version", None)),
            (bool(getattr(l, "has_brush_mask", False)), getattr(l, "brush_mask_shape", None)),
            getattr(l, "brush_mask_version", 0),
            _array_cache_token(l.custom_mask, getattr(l, "custom_mask_version", None)),
            l.inverted,
            getattr(l, "linear_p0", None),
            getattr(l, "linear_p1", None),
            getattr(l, "linear_span_b", None),
            getattr(l, "linear_midpoint", None),
            getattr(l, "linear_profile", None),
            getattr(l, "linear_symmetric", None),
            getattr(l, "radial_center", None),
            getattr(l, "radial_radius_x", None),
            getattr(l, "radial_radius_y", None),
            getattr(l, "radial_angle", None),
            getattr(l, "radial_feather", None),
            float(getattr(l, "luma_min", 0.0)),
            float(getattr(l, "luma_max", 1.0)),
            float(getattr(l, "feather", 0.08)),
            float(getattr(l, "color_hue", 0.0)),
            float(getattr(l, "color_tolerance", 30.0)),
            float(getattr(l, "color_min_sat", 0.08)),
            getattr(l, "limit_mask", LIMIT_MASK_NONE),
            bool(getattr(l, "refine_edges", False)),
            float(getattr(l, "refine_strength", 0.0)),
            getattr(l, "refine_radius", None),
        )
        for l in layers_below
    )
    # fast_draft solo altera la salida cuando alguna capa inferior es ráster sin zoom
    draft_matters = bool(fast_draft) and (crop_rect is None) and any(
        l.mask_type == MASK_TYPE_IMAGE_RASTER for l in layers_below
    )
    pv_norm = 1 if int(pipeline_version) < 2 else 2
    return (
        _array_cache_token(composite_image, base_version),
        composite_image.shape,
        _array_cache_token(master_sky_mask, sky_mask_version),
        _array_cache_token(starless_image, starless_version),
        _array_cache_token(stars_image, stars_version),
        crop_rect,
        full_image_shape,
        pv_norm,
        draft_matters,
        layer_signatures,
    )
