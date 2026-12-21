"""Modelo de datos MaskLayer y descriptor CoW para máscaras de pincel."""
import base64
import copy
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from core.tiled_mask import TiledMask256
from core.mask_layers.constants import (
    BLEND_MODE_NORMAL,
    LAYER_KIND_ADJUSTMENT,
    LIMIT_MASK_NONE,
    MASK_TYPE_BRUSH,
    MASK_TYPE_COLOR,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_LUMA,
    SCOPE_TARGET_ALL,
    _MASK_LAYER_EXCLUDED_FIELDS,
)

_LAYER_MASK_SUPPORTED_TYPES = (
    MASK_TYPE_IMAGE_RASTER,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_LUMA,
    MASK_TYPE_COLOR,
)


class _BrushMaskDescriptor:
    """
    Descriptor transparente para `MaskLayer.brush_mask`:
    Almacena internamente la máscara en `TiledMask256` (Rust CoW 256x256) y solo
    materializa el array denso `(H, W)` bajo demanda si un consumidor lo solicita.
    """

    def __get__(self, instance, owner=None):
        if instance is None:
            return None
        cache = instance.__dict__.get("_brush_dense_cache")
        if cache is not None:
            return cache
        tiled = instance.__dict__.get("_brush_tiled")
        if tiled is not None:
            dense = tiled.to_dense()
            instance.__dict__["_brush_dense_cache"] = dense
            return dense
        return None

    def __set__(self, instance, value):
        if isinstance(value, _BrushMaskDescriptor):
            instance.__dict__["_brush_tiled"] = None
            instance.__dict__["_brush_dense_cache"] = None
            return
        if value is None:
            instance.__dict__["_brush_tiled"] = None
            instance.__dict__["_brush_dense_cache"] = None
        elif isinstance(value, TiledMask256):
            instance.__dict__["_brush_tiled"] = value
            instance.__dict__["_brush_dense_cache"] = None
        else:
            arr = np.ascontiguousarray(value, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
            instance.__dict__["_brush_tiled"] = TiledMask256.from_dense(arr)
            instance.__dict__["_brush_dense_cache"] = None
        instance.__dict__["brush_mask_preview"] = None
        instance.__dict__["brush_mask_draft"] = None
        instance.__dict__["_cached_brush_id"] = None
        instance.__dict__["brush_mask_version"] = int(instance.__dict__.get("brush_mask_version", 0)) + 1


@dataclass
class MaskLayer:
    """Representa una capa (de ajuste o de imagen especial) con su propia máscara y parámetros."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = "Nueva Máscara"
    layer_kind: str = LAYER_KIND_ADJUSTMENT   # "adjustment" o "image"
    mask_type: str = MASK_TYPE_BRUSH
    target_scope: str = SCOPE_TARGET_ALL
    enabled: bool = True
    inverted: bool = False
    opacity: float = 1.0  # 0.0 a 1.0
    is_system_layer: bool = False  # Si es True, no se puede eliminar con el botón de borrar

    # Propiedades para capas de imagen ráster (layer_kind == "image")
    image_data: Optional[np.ndarray] = None     # Array Float32 RGB [0.0, 1.0] o 2D Mono
    image_data_version: int = 0                 # Token monotónico global para invalidación exacta de cachés
    proxy_preview: Optional[np.ndarray] = None  # Mipmap Nivel 1 (<= 1600 px) para vista previa interactiva
    proxy_draft: Optional[np.ndarray] = None    # Mipmap Nivel 2 (<= 1000 px) para arrastre a 60 fps
    blend_mode: str = BLEND_MODE_NORMAL         # Modo de fusión ("normal", "screen", "luminosity", etc.)
    active_target: str = "image"                # "image" o "mask" (foco de edición en miniatura dual)

    # Transformación espacial 2D (Mover y Redimensionar)
    offset_x: float = 0.0                       # Desplazamiento horizontal relativo [-1.0, 1.0] (fracción de ancho)
    offset_y: float = 0.0                       # Desplazamiento vertical relativo [-1.0, 1.0] (fracción de alto)
    scale_x: float = 1.0                        # Factor de escala horizontal (0.05x a 10.0x, 1.0 = 100%)
    scale_y: float = 1.0                        # Factor de escala vertical (0.05x a 10.0x, 1.0 = 100%)
    scale: float = 1.0                          # Factor de escala uniforme (compatibilidad hacia atrás)
    angle: float = 0.0                          # Ángulo de rotación en grados (-180.0° a +180.0°)

    @staticmethod
    def _sanitize_image_data(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Sanea y normaliza arrays de imagen ráster una sola vez al ingresarlos."""
        if img is None:
            return None
        flt = img
        if flt.dtype != np.float32:
            if flt.dtype == np.uint8:
                flt = flt.astype(np.float32) / 255.0
            elif flt.dtype == np.uint16:
                flt = flt.astype(np.float32) / 65535.0
            else:
                flt = flt.astype(np.float32)
        if flt.ndim == 2:
            flt = np.repeat(flt[..., np.newaxis], 3, axis=-1)
        elif flt.ndim == 3 and flt.shape[2] == 1:
            flt = np.repeat(flt, 3, axis=-1)
        if np.isnan(flt).any() or np.isinf(flt).any():
            flt = np.nan_to_num(flt, nan=0.0, posinf=1.0, neginf=0.0)
        return np.ascontiguousarray(flt, dtype=np.float32)

    def _generate_proxies(self) -> None:
        """Genera pirámides de resolución (mipmaps) para capas ráster."""
        if self.image_data is None:
            self.proxy_preview = None
            self.proxy_draft = None
            return
        h, w = self.image_data.shape[:2]
        max_dim = max(h, w)
        if max_dim > 1600:
            scale_p = 1600.0 / float(max_dim)
            pw = max(4, (int(w * scale_p) // 4) * 4)
            ph = max(4, (int(h * scale_p) // 4) * 4)
            self.proxy_preview = np.ascontiguousarray(
                cv2.resize(self.image_data, (pw, ph), interpolation=cv2.INTER_AREA),
                dtype=np.float32
            )
        else:
            self.proxy_preview = self.image_data

        p_h, p_w = self.proxy_preview.shape[:2]
        p_max = max(p_h, p_w)
        if p_max > 1000:
            scale_d = 1000.0 / float(p_max)
            dw = max(4, (int(p_w * scale_d) // 4) * 4)
            dh = max(4, (int(p_h * scale_d) // 4) * 4)
            self.proxy_draft = np.ascontiguousarray(
                cv2.resize(self.proxy_preview, (dw, dh), interpolation=cv2.INTER_AREA),
                dtype=np.float32
            )
        else:
            self.proxy_draft = self.proxy_preview

    def __post_init__(self):
        if self.scale != 1.0 and self.scale_x == 1.0 and self.scale_y == 1.0:
            self.scale_x = self.scale
            self.scale_y = self.scale
        elif (self.scale_x != 1.0 or self.scale_y != 1.0) and self.scale == 1.0:
            self.scale = self.scale_x

        if self.image_data is not None:
            self.image_data = self._sanitize_image_data(self.image_data)
            self._generate_proxies()
            if self.image_data_version <= 0:
                from core.mask_layers.cache import next_array_version
                self.image_data_version = next_array_version()
        if self.custom_mask is not None and self.custom_mask_version <= 0:
            from core.mask_layers.cache import next_array_version
            self.custom_mask_version = next_array_version()

    def set_image_data(self, img: Optional[np.ndarray]) -> None:
        """Asigna y sanea una nueva matriz de píxeles ráster, regenerando sus mipmaps."""
        self.image_data = self._sanitize_image_data(img)
        self._generate_proxies()
        if self.image_data is not None:
            from core.mask_layers.cache import next_array_version
            self.image_data_version = next_array_version()
        else:
            self.image_data_version = 0

    def set_custom_mask(self, mask: Optional[np.ndarray]) -> None:
        """Asigna una nueva máscara personalizada y actualiza su token monotónico."""
        self.custom_mask = mask
        if mask is not None:
            from core.mask_layers.cache import next_array_version
            self.custom_mask_version = next_array_version()
        else:
            self.custom_mask_version = 0

    def is_transform_identity(self) -> bool:
        """Determina si la capa no tiene transformación espacial (offset 0, escala 1, rotación 0)."""
        return (abs(self.offset_x) < 1e-4 and 
                abs(self.offset_y) < 1e-4 and 
                abs(self.scale_x - 1.0) < 1e-4 and 
                abs(self.scale_y - 1.0) < 1e-4 and 
                abs(self.angle) < 1e-3)

    # Parámetros para máscara de Pincel interactivo
    brush_radius: int = 35          # Radio en píxeles (5 a 250 px)
    brush_hardness: float = 0.5     # Dureza: 0.0 (suave/difuminado) a 1.0 (borde neto)
    brush_flow: float = 0.8         # Flujo / opacidad por pasada (0.05 a 1.00)
    brush_mode: str = "paint"       # "paint" o "erase"
    brush_mask: Optional[np.ndarray] = _BrushMaskDescriptor()  # Almacenado internamente en TiledMask256 CoW
    brush_mask_preview: Optional[np.ndarray] = None  # Mipmap Nivel 1 (<= 1600 px)
    brush_mask_draft: Optional[np.ndarray] = None    # Mipmap Nivel 2 (<= 800 px)
    brush_mask_version: int = 0                      # Contador de versión para invalidación de cachés

    @property
    def has_brush_mask(self) -> bool:
        """Comprueba si hay máscara de pincel sin materializar el array denso."""
        return self.__dict__.get("_brush_tiled") is not None

    @property
    def brush_tiled(self) -> Optional[TiledMask256]:
        """Devuelve la representación interna en tiles 256x256 CoW (o None)."""
        return self.__dict__.get("_brush_tiled")

    @property
    def brush_mask_shape(self) -> Optional[Tuple[int, int]]:
        tiled = self.__dict__.get("_brush_tiled")
        return tiled.shape if tiled is not None else None

    def invalidate_brush_proxies(self) -> None:
        """Invalida los mipmaps de la máscara de pincel e incrementa su versión."""
        self.brush_mask_version += 1
        self.brush_mask_preview = None
        self.brush_mask_draft = None
        self._cached_brush_id = None
        self.__dict__["_brush_dense_cache"] = None

    def set_brush_mask(self, mask: Optional[Union[np.ndarray, TiledMask256]]) -> None:
        """Asigna una nueva máscara de pincel (densa o TiledMask256) e invalida proxies."""
        self.brush_mask = mask

    def invert_brush_mask(self) -> None:
        """Invierte la máscara de pincel in-place sobre los tiles CoW sin materializar array denso."""
        tiled = self.__dict__.get("_brush_tiled")
        if tiled is not None:
            tiled.invert()
            self.invalidate_brush_proxies()

    def get_brush_proxy(self, level: str) -> Optional[np.ndarray]:
        """Obtiene o genera de forma perezosa el proxy de pincel para 'draft' (<=800px) o 'preview' (<=1600px)."""
        tiled = self.__dict__.get("_brush_tiled")
        if tiled is None:
            return None

        # Si el objeto tiled ha cambiado, auto-invalidar
        current_id = id(tiled)
        if getattr(self, "_cached_brush_id", None) != current_id:
            self.brush_mask_preview = None
            self.brush_mask_draft = None
            self._cached_brush_id = current_id

        h, w = tiled.shape
        max_dim = max(h, w)

        if level == "draft":
            if self.brush_mask_draft is not None:
                return self.brush_mask_draft
            if max_dim <= 800:
                self.brush_mask_draft = self.brush_mask
            else:
                scale_d = 800.0 / float(max_dim)
                dw = max(4, (int(w * scale_d) // 4) * 4)
                dh = max(4, (int(h * scale_d) // 4) * 4)
                if self.brush_mask_preview is not None:
                    self.brush_mask_draft = np.ascontiguousarray(
                        cv2.resize(self.brush_mask_preview, (dw, dh), interpolation=cv2.INTER_LINEAR),
                        dtype=np.float32
                    )
                else:
                    self.brush_mask_draft = tiled.extract_region(0, 0, h, w, dh, dw)
            return self.brush_mask_draft

        # level == "preview"
        if self.brush_mask_preview is not None:
            return self.brush_mask_preview
        if max_dim <= 1600:
            self.brush_mask_preview = self.brush_mask
        else:
            scale_p = 1600.0 / float(max_dim)
            pw = max(4, (int(w * scale_p) // 4) * 4)
            ph = max(4, (int(h * scale_p) // 4) * 4)
            self.brush_mask_preview = tiled.extract_region(0, 0, h, w, ph, pw)
        return self.brush_mask_preview

    # Parámetros para máscara de rango de luminancia
    luma_min: float = 0.0
    luma_max: float = 1.0
    feather: float = 0.08

    # Parámetros para máscara de rango cromático
    color_hue: float = 0.0          # 0.0 a 360.0 grados
    color_tolerance: float = 30.0   # Tolerancia angular en grados
    color_min_sat: float = 0.08     # Saturación mínima

    # Parámetros para máscara de Gradiente Lineal vectorial
    linear_p0: Tuple[float, float] = (0.5, 0.75)    # Punto inicio / cresta (1.0) coords normalizadas (x, y)
    linear_p1: Tuple[float, float] = (0.5, 0.35)    # Punto fin / borde A (0.0) coords normalizadas (x, y)
    linear_midpoint: float = 0.5                    # Posición media (0.01 a 0.99)
    linear_profile: str = "smoothstep"              # "smoothstep", "linear", "exponential", "reflected"
    linear_symmetric: bool = True                   # Si la banda reflejada es simétrica (Lado B = Lado A)
    linear_span_b: float = 1.0                      # Factor de escala ancho Lado B (0.1x a 3.0x, 1.0 = 100%)

    # Parámetros para máscara de Gradiente Radial vectorial
    radial_center: Tuple[float, float] = (0.5, 0.5) # Centro de la elipse (cx, cy) normalizado [0.0, 1.0]
    radial_radius_x: float = 0.25                   # Semieje horizontal normalizado (0.01 a 2.0)
    radial_radius_y: float = 0.35                   # Semieje vertical normalizado (0.01 a 2.0)
    radial_angle: float = 0.0                       # Inclinación en grados (-180.0° a +180.0°)
    radial_feather: float = 0.5                     # Desvanecimiento interior (0.05 a 1.00)

    # Restricción espacial de máscara (Edge-Snapping al horizonte / Suelo)
    limit_mask: str = LIMIT_MASK_NONE               # "none", "sky", "ground"

    # Refinamiento de bordes por Filtro Cruzado Guiado (guided_cross)
    refine_edges: bool = False      # Activa refinado automático contra la escena
    refine_strength: float = 0.0    # Intensidad del refinado [0.0, 1.0]
    refine_radius: Optional[int] = None  # Radio de filtrado (None = 0.04 * long_edge)

    # Ajustes locales de revelado
    exposure: float = 0.0           # -3.00 EV a +3.00 EV
    contrast: float = 0.0           # -1.00 a +1.00
    shadows: float = 0.0            # -1.00 a +1.00 (recuperar o profundizar)
    highlights: float = 0.0         # -1.00 a +1.00 (atenuar o iluminar luces)
    saturation: float = 1.0         # 0.00x a 2.50x
    temp: float = 0.0               # -1.0000 a +1.0000 (factor de balance cálido/frío)
    tint: float = 0.0               # -1.0000 a +1.0000 (factor de balance verde/magenta)
    texture_clarity: float = 0.0    # -2.00 a +2.00 (Claridad de textura bilateral)
    clarity_log: float = 0.0        # -1.00 a +1.00 (Claridad guiada multiescala log2Y)
    texture_log: float = 0.0        # -1.00 a +1.00 (Textura Gaussiana multiescala log2Y)

    # Blend If (Fusión Condicional por rango de luminancia/canal con difuminado dividido)
    blend_if_channel: str = "luma"  # "luma", "r", "g", "b"
    blend_if_under_sh: float = 0.0
    blend_if_under_sh_f: float = 0.0
    blend_if_under_hi: float = 1.0
    blend_if_under_hi_f: float = 0.0
    blend_if_this_sh: float = 0.0
    blend_if_this_sh_f: float = 0.0
    blend_if_this_hi: float = 1.0
    blend_if_this_hi_f: float = 0.0

    # Máscara de Enfoque y Nitidez (USM con detección de bordes)
    sharp_amount: float = 0.0       # 0.0 a 150.0 (0 = desactivado)
    sharp_radius: float = 1.0       # 0.5 a 3.0 px
    sharp_detail: float = 25.0      # 0.0 a 100.0 (amortiguación de micro-ruido)
    sharp_masking: float = 0.0      # 0.0 a 100.0 (umbral de bordes)

    # Curva tonal interactiva de capa
    curve_points: List[Tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.0), (1.0, 1.0)])
    curve_lut: Optional[np.ndarray] = None

    def has_blend_if(self) -> bool:
        """Indica si la fusión condicional Blend If se desvía de la identidad neutra [0..1]."""
        return (
            float(getattr(self, "blend_if_under_sh", 0.0)) > 1e-4
            or float(getattr(self, "blend_if_under_sh_f", 0.0)) > 1e-4
            or float(getattr(self, "blend_if_under_hi", 1.0)) < 1.0 - 1e-4
            or float(getattr(self, "blend_if_under_hi_f", 0.0)) > 1e-4
            or float(getattr(self, "blend_if_this_sh", 0.0)) > 1e-4
            or float(getattr(self, "blend_if_this_sh_f", 0.0)) > 1e-4
            or float(getattr(self, "blend_if_this_hi", 1.0)) < 1.0 - 1e-4
            or float(getattr(self, "blend_if_this_hi_f", 0.0)) > 1e-4
        )

    def blend_if_tuple(self) -> Optional[Tuple[float, ...]]:
        """Empaqueta Blend If como tupla float32 de 9 elementos para Rust o None si es neutro."""
        if not self.has_blend_if():
            return None
        ch_map = {"luma": 0.0, "r": 1.0, "g": 2.0, "b": 3.0}
        ch_idx = ch_map.get(str(getattr(self, "blend_if_channel", "luma")).lower(), 0.0)
        return (
            ch_idx,
            float(self.blend_if_under_sh),
            float(self.blend_if_under_sh_f),
            float(self.blend_if_under_hi),
            float(self.blend_if_under_hi_f),
            float(self.blend_if_this_sh),
            float(self.blend_if_this_sh_f),
            float(self.blend_if_this_hi),
            float(self.blend_if_this_hi_f),
        )

    def reset_blend_if(self) -> None:
        self.blend_if_channel = "luma"
        self.blend_if_under_sh = 0.0
        self.blend_if_under_sh_f = 0.0
        self.blend_if_under_hi = 1.0
        self.blend_if_under_hi_f = 0.0
        self.blend_if_this_sh = 0.0
        self.blend_if_this_sh_f = 0.0
        self.blend_if_this_hi = 1.0
        self.blend_if_this_hi_f = 0.0

    def is_curve_identity(self) -> bool:
        """Determina si la curva es la diagonal neutra identidad [(0,0), (1,1)]."""
        if self.curve_points and len(self.curve_points) == 2:
            p0, p1 = self.curve_points[0], self.curve_points[1]
            if (abs(p0[0] - 0.0) < 1e-3 and abs(p0[1] - 0.0) < 1e-3 and
                abs(p1[0] - 1.0) < 1e-3 and abs(p1[1] - 1.0) < 1e-3):
                return True
        elif not self.curve_points:
            return True
        return False

    def has_curve(self) -> bool:
        """Indica si la capa tiene aplicada una curva no lineal efectiva."""
        return not self.is_curve_identity()

    # Máscara rasterizada en memoria float32 [0.0, 1.0] (no serializable a JSON)
    custom_mask: Optional[np.ndarray] = None
    custom_mask_version: int = 0

    @property
    def supports_layer_mask(self) -> bool:
        """Indica si la capa admite máscara de recorte opcional (doble miniatura y pincel)."""
        return self.mask_type in _LAYER_MASK_SUPPORTED_TYPES

    @property
    def supports_brush(self) -> bool:
        """Determina si la capa admite trazos de pincel interactivo para definir su máscara espacial."""
        return self.mask_type == MASK_TYPE_BRUSH or self.supports_layer_mask

    @property
    def is_raster_image(self) -> bool:
        """Indica si la capa transporta una imagen ráster externa (p. ej. filtro coronal o composición)."""
        return self.mask_type == MASK_TYPE_IMAGE_RASTER

    @property
    def is_gradient(self) -> bool:
        """Indica si la capa es un filtro graduado analítico (lineal o radial)."""
        return self.mask_type in (MASK_TYPE_GRADIENT_LINEAR, MASK_TYPE_GRADIENT_RADIAL)

    def to_dict(self, encode_mask: bool = False) -> Dict[str, Any]:
        """Serializa la capa a un diccionario JSON preservando parámetros y curva sin deepcopy."""
        d: Dict[str, Any] = {}
        for k in self.__dataclass_fields__:
            if k not in _MASK_LAYER_EXCLUDED_FIELDS and not k.startswith("_"):
                val = getattr(self, k)
                if k == "curve_points" and val is not None:
                    d[k] = list(val)
                else:
                    d[k] = val

        if encode_mask and self.has_brush_mask:
            try:
                u8 = (np.clip(self.brush_mask, 0.0, 1.0) * 255.0).astype(np.uint8)
                ok, buf = cv2.imencode(".png", u8)
                if ok:
                    d["brush_mask_b64"] = base64.b64encode(buf).decode("ascii")
            except Exception:
                pass
        return d

    def shallow_snapshot(self) -> "MaskLayer":
        """Crea una instantánea superficial rápida aislando escalares y clonando CoW los tiles."""
        snap = copy.copy(self)
        if snap.curve_points:
            snap.curve_points = list(snap.curve_points)
        tiled = self.__dict__.get("_brush_tiled")
        if tiled is not None:
            snap.__dict__["_brush_tiled"] = tiled.clone()
        snap.__dict__["_brush_dense_cache"] = None
        return snap

    def __eq__(self, other: object) -> bool:
        """Comparación por valor de capas para detección precisa de cambios en historial sin ValueError en arrays."""
        if not isinstance(other, MaskLayer):
            return False
        if self.id != other.id:
            return False
        if self.brush_mask_version != other.brush_mask_version:
            return False
        if self.has_brush_mask != other.has_brush_mask:
            return False
        if (self.image_data is None) != (other.image_data is None):
            return False
        if self.image_data is not None and other.image_data is not None:
            if self.image_data is not other.image_data and id(self.image_data) != id(other.image_data):
                if self.image_data.shape != other.image_data.shape:
                    return False
        return self.to_dict() == other.to_dict()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MaskLayer":
        """Instancia una capa a partir de un diccionario JSON o estructura en memoria."""
        data_clean = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "curve_points" in data_clean and data_clean["curve_points"]:
            data_clean["curve_points"] = [tuple(p) for p in data_clean["curve_points"]]
        if "linear_p0" in data_clean and data_clean["linear_p0"]:
            data_clean["linear_p0"] = tuple(data_clean["linear_p0"])
        if "linear_p1" in data_clean and data_clean["linear_p1"]:
            data_clean["linear_p1"] = tuple(data_clean["linear_p1"])
        if "radial_center" in data_clean and data_clean["radial_center"]:
            data_clean["radial_center"] = tuple(data_clean["radial_center"])
        inst = cls(**data_clean)
        b64_str = data.get("brush_mask_b64")
        if b64_str:
            try:
                buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
                dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    inst.brush_mask = dec.astype(np.float32) / 255.0
                    inst.invalidate_brush_proxies()
            except Exception:
                pass
        elif "brush_mask" in data and isinstance(data["brush_mask"], np.ndarray):
            inst.brush_mask = data["brush_mask"]
            inst.invalidate_brush_proxies()

        if "image_data" in data and isinstance(data["image_data"], np.ndarray):
            inst.set_image_data(data["image_data"])

        if not inst.is_curve_identity() and inst.curve_lut is None:
            from core.mask_layers.adjustments import compute_curve_lut_from_points
            inst.curve_lut = compute_curve_lut_from_points(inst.curve_points)
        return inst
