# core/developer_presets.py
"""
core/developer_presets.py - Modelo y Gestor de Ajustes Preestablecidos (Presets) de Revelado.

Proporciona la arquitectura de datos, presets astronómicos de fábrica (Built-in),
persistencia de presets de usuario en formato JSON y aplicación selectiva (granular)
por ámbito (Todo, Solo Tono, Solo Color, Solo Estrellas/Detalles).
"""
import os
import sys
import json
import uuid
import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Set

from core.config_manager import load_config, APP_ROOT


# =============================================================================
# CONSTANTES DE ÁMBITO (SCOPES) DE APLICACIÓN GRANULAR
# =============================================================================
SCOPE_ALL = "all"
SCOPE_TONE = "tone"
SCOPE_COLOR = "color"
SCOPE_DETAILS = "details"

# Claves de estirado tonal o específicas de sesión/imagen que NO deben ser alteradas ni guardadas en presets
KEYS_EXCLUDED_FROM_PRESETS = {"bp_val", "mtf_val", "mask_layers", "dust_spots", "clarity_val"}

PARAM_KEYS_TONE = {
    "contrast_val", "gnd_ev_val", "gnd_sh_val", "gnd_bp_val", "gnd_antihalo_val", "gnd_edge_shift_val", "gnd_feather_val", "curves"
}

PARAM_KEYS_COLOR = {
    "temp_val", "tint_val", "sat_sky_val", "sat_gnd_val", "vibrance_val",
    "scnr_green_val", "unpurple_val"
}

PARAM_KEYS_DETAILS = {
    "stars_val", "contrast_starless_val", "texture_clarity_val", "dehaze_val",
    "ond_est_val", "ond_bg_val", "denoise_val", "layer_idx", "lp_val",
    "sharp_amount", "sharp_radius", "sharp_detail", "sharp_masking", "sharp_scope_idx",
    "clarity_log_val", "texture_log_val"
}

# Límites físicos de los deslizadores para interpolación y escalado de presets
PARAM_BOUNDS: Dict[str, Tuple[int, int]] = {
    "temp_val": (-1000, 1000),
    "tint_val": (-1000, 1000),
    "sat_sky_val": (0, 300),
    "sat_gnd_val": (0, 300),
    "vibrance_val": (-100, 100),
    "contrast_val": (-100, 100),
    "gnd_ev_val": (-200, 300),
    "gnd_sh_val": (0, 100),
    "gnd_bp_val": (-50, 100),
    "gnd_antihalo_val": (0, 100),
    "gnd_edge_shift_val": (-15, 15),
    "gnd_feather_val": (0, 20),
    "stars_val": (0, 200),
    "contrast_starless_val": (-100, 100),
    "texture_clarity_val": (-200, 200),
    "dehaze_val": (-200, 200),
    "ond_est_val": (-100, 100),
    "ond_bg_val": (0, 100),
    "denoise_val": (0, 100),
    "lp_val": (0, 100),
    "sharp_amount": (0, 150),
    "sharp_radius": (5, 30),
    "sharp_detail": (0, 100),
    "sharp_masking": (0, 100),
    "sharp_scope_idx": (0, 2),
    "clarity_log_val": (-100, 100),
    "texture_log_val": (-100, 100),
    "scnr_green_val": (0, 100),
    "unpurple_val": (0, 100),
}

DEFAULT_NEUTRAL_PARAMS: Dict[str, Any] = {
    "lp_val": 0,
    "layer_idx": 0,
    "stars_val": 100,
    "scnr_green_val": 0,
    "unpurple_val": 0,
    "sharp_amount": 0,
    "sharp_radius": 10,
    "sharp_detail": 25,
    "sharp_masking": 0,
    "sharp_scope_idx": 0,
    "clarity_log_val": 0,
    "texture_log_val": 0,
    "contrast_starless_val": 0,
    "texture_clarity_val": 0,
    "dehaze_val": 0,
    "ond_est_val": 0,
    "ond_bg_val": 0,
    "denoise_val": 0,
    "temp_val": 0,
    "tint_val": 0,
    "sat_sky_val": 100,
    "sat_gnd_val": 100,
    "vibrance_val": 0,
    "contrast_val": 0,
    "gnd_ev_val": 0,
    "gnd_sh_val": 0,
    "gnd_bp_val": 0,
    "gnd_antihalo_val": 0,
    "gnd_edge_shift_val": 0,
    "gnd_feather_val": 0,
    "curves": None,
}


def infer_preset_requirements(
    params: Dict[str, Any],
    prepared_layers: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, bool]:
    """
    Analiza un diccionario de parámetros y capas preparadas e infiere si necesita:
    - Máscara Cielo / Suelo (requires_sky_mask)
    - Separación StarNet++ AI (requires_starnet)
    """
    needs_sky = False
    needs_starnet = False

    if isinstance(params, dict):
        for k in ("gnd_ev_val", "gnd_sh_val", "gnd_bp_val", "gnd_antihalo_val", "gnd_edge_shift_val", "gnd_feather_val"):
            if params.get(k, 0) != 0:
                needs_sky = True
                break

        stars = params.get("stars_val", 100)
        if stars <= 85 or params.get("layer_idx", 0) != 0:
            needs_starnet = True

    if isinstance(prepared_layers, list):
        for layer_def in prepared_layers:
            if not isinstance(layer_def, dict):
                continue
            m_type = layer_def.get("mask_type", "")
            limit_m = layer_def.get("limit_mask", "none")
            scope = layer_def.get("target_scope", "all")
            if m_type in ("sky", "ground") or limit_m in ("sky", "ground"):
                needs_sky = True
            if scope in ("starless", "stars"):
                needs_starnet = True

    return needs_sky, needs_starnet


# Campos de ajuste local de MaskLayer: (valor_neutro, min, max)
LAYER_PARAM_SPECS: Dict[str, Tuple[float, float, float]] = {
    "exposure": (0.0, -3.0, 3.0),
    "contrast": (0.0, -1.0, 1.0),
    "shadows": (0.0, -1.0, 1.0),
    "highlights": (0.0, -1.0, 1.0),
    "saturation": (1.0, 0.0, 2.5),
    "temp": (0.0, -1.0, 1.0),
    "tint": (0.0, -1.0, 1.0),
    "texture_clarity": (0.0, -2.0, 2.0),
    "clarity_log": (0.0, -1.0, 1.0),
    "texture_log": (0.0, -1.0, 1.0),
    "sharp_amount": (0.0, 0.0, 150.0),
    "sharp_radius": (1.0, 0.5, 3.0),
    "sharp_detail": (25.0, 0.0, 100.0),
    "sharp_masking": (0.0, 0.0, 100.0),
}

PRESET_COMPATIBLE_MASK_TYPES = (
    "gradient_linear",
    "gradient_radial",
    "sky",
    "ground",
    "luminance",
    "color",
    "brush",
)


def serialize_mask_layer_for_preset(layer: Any) -> Optional[Dict[str, Any]]:
    """
    Convierte una MaskLayer compatible en una definición declarativa v1.2
    sin serializar arrays ráster ni coordenadas absolutas en píxeles.
    """
    if getattr(layer, "is_system_layer", False) or getattr(layer, "layer_kind", "adjustment") != "adjustment":
        return None
    m_type = getattr(layer, "mask_type", "")
    if m_type not in PRESET_COMPATIBLE_MASK_TYPES:
        return None

    # Las capas de pincel se guardan como plantilla vacía lista para pintar
    out_type = "empty_brush_ready" if m_type == "brush" else m_type
    data: Dict[str, Any] = {
        "name": str(getattr(layer, "name", "Capa Preparada")),
        "mask_type": out_type,
        "target_scope": str(getattr(layer, "target_scope", "all")),
        "enabled": bool(getattr(layer, "enabled", True)),
        "opacity": round(float(getattr(layer, "opacity", 1.0)), 4),
        "inverted": bool(getattr(layer, "inverted", False)),
        "limit_mask": str(getattr(layer, "limit_mask", "none")),
        "refine_edges": bool(getattr(layer, "refine_edges", False)),
        "refine_strength": round(float(getattr(layer, "refine_strength", 0.0)), 4),
    }

    if m_type == "gradient_linear":
        p0 = getattr(layer, "linear_p0", (0.5, 0.75))
        p1 = getattr(layer, "linear_p1", (0.5, 0.35))
        data["geometry"] = {
            "linear_p0": [float(p0[0]), float(p0[1])],
            "linear_p1": [float(p1[0]), float(p1[1])],
            "linear_midpoint": float(getattr(layer, "linear_midpoint", 0.5)),
            "linear_profile": str(getattr(layer, "linear_profile", "smoothstep")),
            "linear_symmetric": bool(getattr(layer, "linear_symmetric", True)),
            "linear_span_b": float(getattr(layer, "linear_span_b", 1.0)),
        }
    elif m_type == "gradient_radial":
        c = getattr(layer, "radial_center", (0.5, 0.5))
        data["geometry"] = {
            "radial_center": [float(c[0]), float(c[1])],
            "radial_radius_x": float(getattr(layer, "radial_radius_x", 0.25)),
            "radial_radius_y": float(getattr(layer, "radial_radius_y", 0.35)),
            "radial_angle": float(getattr(layer, "radial_angle", 0.0)),
            "radial_feather": float(getattr(layer, "radial_feather", 0.5)),
        }
    elif m_type == "luminance":
        data["geometry"] = {
            "luma_min": float(getattr(layer, "luma_min", 0.0)),
            "luma_max": float(getattr(layer, "luma_max", 1.0)),
            "feather": float(getattr(layer, "feather", 0.08)),
        }
    elif m_type == "color":
        data["geometry"] = {
            "color_hue": float(getattr(layer, "color_hue", 0.0)),
            "color_tolerance": float(getattr(layer, "color_tolerance", 30.0)),
            "color_min_sat": float(getattr(layer, "color_min_sat", 0.08)),
        }

    local_params: Dict[str, Any] = {}
    for k, (neutral, _, _) in LAYER_PARAM_SPECS.items():
        val = float(getattr(layer, k, neutral))
        if abs(val - neutral) > 1e-4:
            local_params[k] = round(val, 4)

    if hasattr(layer, "has_curve") and layer.has_curve():
        local_params["curve_points"] = [[float(x), float(y)] for x, y in layer.curve_points]

    data["params"] = local_params
    return data


def resolve_prepared_layers(
    prepared_layers: Optional[List[Dict[str, Any]]],
    intensity_pct: float = 100.0,
    has_starnet: bool = False,
) -> List[Any]:
    """
    Instancia objetos MaskLayer reales a partir de prepared_layers[] (v1.2),
    modulando opacidad y ajustes locales según intensity_pct (0%–150%).
    """
    if not prepared_layers:
        return []

    from core.mask_layers import MaskLayer, MASK_TYPE_BRUSH

    alpha = max(0.0, float(intensity_pct) / 100.0)
    resolved: List[MaskLayer] = []

    for spec in prepared_layers:
        if not isinstance(spec, dict):
            continue
        raw_type = str(spec.get("mask_type", "gradient_linear"))
        m_type = MASK_TYPE_BRUSH if raw_type == "empty_brush_ready" else raw_type

        target_scope = str(spec.get("target_scope", "all"))
        limit_mask = str(spec.get("limit_mask", "none"))
        if not has_starnet and target_scope in ("starless", "stars"):
            target_scope = "all"
            if limit_mask == "none":
                limit_mask = "sky"

        base_opacity = float(spec.get("opacity", 1.0))
        scaled_opacity = max(0.0, min(1.0, base_opacity * alpha))

        kwargs: Dict[str, Any] = {
            "id": str(uuid.uuid4())[:8],
            "name": str(spec.get("name", "Capa Preparada")),
            "mask_type": m_type,
            "target_scope": target_scope,
            "enabled": bool(spec.get("enabled", True)),
            "opacity": scaled_opacity,
            "inverted": bool(spec.get("inverted", False)),
            "limit_mask": limit_mask,
            "refine_edges": bool(spec.get("refine_edges", False)),
            "refine_strength": float(spec.get("refine_strength", 0.0)),
        }

        geom = spec.get("geometry", {}) or {}
        if m_type == "gradient_linear":
            p0 = geom.get("linear_p0", (0.5, 0.75))
            p1 = geom.get("linear_p1", (0.5, 0.35))
            kwargs["linear_p0"] = (float(p0[0]), float(p0[1]))
            kwargs["linear_p1"] = (float(p1[0]), float(p1[1]))
            kwargs["linear_midpoint"] = float(geom.get("linear_midpoint", 0.5))
            kwargs["linear_profile"] = str(geom.get("linear_profile", "smoothstep"))
            kwargs["linear_symmetric"] = bool(geom.get("linear_symmetric", True))
            kwargs["linear_span_b"] = float(geom.get("linear_span_b", 1.0))
        elif m_type == "gradient_radial":
            c = geom.get("radial_center", (0.5, 0.5))
            kwargs["radial_center"] = (float(c[0]), float(c[1]))
            kwargs["radial_radius_x"] = float(geom.get("radial_radius_x", 0.25))
            kwargs["radial_radius_y"] = float(geom.get("radial_radius_y", 0.35))
            kwargs["radial_angle"] = float(geom.get("radial_angle", 0.0))
            kwargs["radial_feather"] = float(geom.get("radial_feather", 0.5))
        elif m_type == "luminance":
            kwargs["luma_min"] = float(geom.get("luma_min", 0.0))
            kwargs["luma_max"] = float(geom.get("luma_max", 1.0))
            kwargs["feather"] = float(geom.get("feather", 0.08))
        elif m_type == "color":
            kwargs["color_hue"] = float(geom.get("color_hue", 0.0))
            kwargs["color_tolerance"] = float(geom.get("color_tolerance", 30.0))
            kwargs["color_min_sat"] = float(geom.get("color_min_sat", 0.08))

        local_params = spec.get("params", {}) or {}
        for k, (neutral, lo, hi) in LAYER_PARAM_SPECS.items():
            if k in local_params:
                target_v = float(local_params[k])
                interp_v = neutral + alpha * (target_v - neutral)
                kwargs[k] = max(lo, min(hi, interp_v))

        if "curve_points" in local_params and alpha >= 0.5:
            kwargs["curve_points"] = [(float(x), float(y)) for x, y in local_params["curve_points"]]

        resolved.append(MaskLayer(**kwargs))

    return resolved


@dataclass
class DeveloperPreset:
    """Representa un ajuste preestablecido de revelado astronómico con metadatos de dependencias."""
    id: str
    name: str
    description: str = ""
    category: str = "General"
    is_builtin: bool = False
    author: str = "AstroLoom"
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    params: Dict[str, Any] = field(default_factory=dict)
    requires_sky_mask: Optional[bool] = None
    requires_starnet: Optional[bool] = None
    prepared_layers: List[Dict[str, Any]] = field(default_factory=list)
    auto_mtf: bool = False

    def __post_init__(self):
        inferred_sky, inferred_starnet = infer_preset_requirements(self.params, self.prepared_layers)
        if self.requires_sky_mask is None:
            self.requires_sky_mask = inferred_sky
        if self.requires_starnet is None:
            self.requires_starnet = inferred_starnet

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el preset a un diccionario compatible con JSON."""
        is_v12 = bool(self.prepared_layers or self.auto_mtf)
        out = {
            "version": "1.2" if is_v12 else "1.1",
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "is_builtin": self.is_builtin,
            "author": self.author,
            "created_at": self.created_at,
            "params": self.params,
            "requires_sky_mask": self.requires_sky_mask,
            "requires_starnet": self.requires_starnet,
        }
        if is_v12:
            out["auto_mtf"] = self.auto_mtf
            out["prepared_layers"] = self.prepared_layers
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeveloperPreset":
        """Deserializa un preset desde un diccionario JSON con retrocompatibilidad v1.1/v1.2."""
        params = dict(data.get("params", {}))
        prepared = list(data.get("prepared_layers", []) or [])
        auto_mtf = bool(data.get("auto_mtf", False))
        inferred_sky, inferred_starnet = infer_preset_requirements(params, prepared)
        raw_sky = data.get("requires_sky_mask")
        raw_starnet = data.get("requires_starnet")
        return cls(
            id=str(data.get("id", str(uuid.uuid4()))),
            name=str(data.get("name", "Preset sin nombre")),
            description=str(data.get("description", "")),
            category=str(data.get("category", "Usuario")),
            is_builtin=bool(data.get("is_builtin", False)),
            author=str(data.get("author", "Usuario")),
            created_at=str(data.get("created_at", datetime.datetime.now().isoformat())),
            params=params,
            requires_sky_mask=inferred_sky if raw_sky is None else bool(raw_sky),
            requires_starnet=inferred_starnet if raw_starnet is None else bool(raw_starnet),
            prepared_layers=prepared,
            auto_mtf=auto_mtf,
        )


# =============================================================================
# PRESETS DE FÁBRICA INTEGRADOS (BUILT-IN PRESETS)
# =============================================================================
def get_builtin_presets() -> List[DeveloperPreset]:
    """Genera la colección oficial de presets afinados para astrofotografía."""
    return [
        DeveloperPreset(
            id="builtin_neutral",
            name="Neutro / Restablecer",
            category="Básicos",
            description="Restablece todos los parámetros de color, contraste y StarNet a sus valores neutros (sin alterar el estirado MTF de la imagen).",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=False,
            params={
                "lp_val": 0,
                "layer_idx": 0,
                "stars_val": 100,
                "contrast_starless_val": 0,
                "texture_clarity_val": 0,
                "dehaze_val": 0,
                "ond_est_val": 0,
                "ond_bg_val": 0,
                "denoise_val": 0,
                "temp_val": 0,
                "tint_val": 0,
                "sat_sky_val": 100,
                "sat_gnd_val": 100,
                "vibrance_val": 0,
                "contrast_val": 0,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_mw_high_contrast",
            name="Vía Láctea - Alto Contraste & Polvo Oscuro",
            category="Vía Láctea",
            description="Realce agresivo de bandas oscuras y carril de polvo en el centro galáctico con microtextura de ondículas y contraste refinado.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=False,
            params={
                "lp_val": 10,
                "layer_idx": 0,
                "stars_val": 80,
                "contrast_starless_val": 25,
                "texture_clarity_val": 25,
                "dehaze_val": 15,
                "ond_est_val": 20,
                "ond_bg_val": 10,
                "denoise_val": 5,
                "temp_val": -30,
                "tint_val": 25,
                "sat_sky_val": 130,
                "sat_gnd_val": 105,
                "vibrance_val": 20,
                "contrast_val": 22,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_mw_natural",
            name="Vía Láctea - Fiel y Natural",
            category="Vía Láctea",
            description="Estilo equilibrado, fiel a la visión telescópica con transición suave de estrellas y colores no saturados en exceso.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=False,
            params={
                "lp_val": 15,
                "layer_idx": 0,
                "stars_val": 92,
                "contrast_starless_val": 10,
                "texture_clarity_val": 12,
                "dehaze_val": 8,
                "ond_est_val": 10,
                "ond_bg_val": 5,
                "denoise_val": 5,
                "temp_val": -15,
                "tint_val": 10,
                "sat_sky_val": 115,
                "sat_gnd_val": 100,
                "vibrance_val": 10,
                "contrast_val": 10,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_nightscape_foreground",
            name="Paisaje Nocturno - Suelo Iluminado",
            category="Paisaje Nocturno",
            description="Prioriza la visibilidad y rango dinámico del primer plano terrestre levantando sombras (+1.2 EV) sin quemar el cielo estrellado.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=True,
            requires_starnet=False,
            params={
                "lp_val": 10,
                "layer_idx": 0,
                "stars_val": 95,
                "contrast_starless_val": 15,
                "texture_clarity_val": 15,
                "dehaze_val": 10,
                "ond_est_val": 12,
                "ond_bg_val": 0,
                "denoise_val": 10,
                "temp_val": 0,
                "tint_val": 0,
                "sat_sky_val": 110,
                "sat_gnd_val": 120,
                "vibrance_val": 15,
                "contrast_val": 12,
                "gnd_ev_val": 120,
                "gnd_sh_val": 35,
                "gnd_bp_val": -8,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_dso_nebula",
            name="Cielo Profundo - Nebulosas (Deep Sky Pop)",
            category="Cielo Profundo",
            description="Optimizado para nebulosas difusas y objetos de espacio profundo; reduce estrellas de fondo y destaca estructuras gaseosas débiles.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=False,
            params={
                "lp_val": 15,
                "layer_idx": 0,
                "stars_val": 55,
                "contrast_starless_val": 30,
                "texture_clarity_val": 30,
                "dehaze_val": 20,
                "ond_est_val": 35,
                "ond_bg_val": 20,
                "denoise_val": 15,
                "temp_val": -20,
                "tint_val": 35,
                "sat_sky_val": 140,
                "sat_gnd_val": 100,
                "vibrance_val": 25,
                "contrast_val": 20,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_light_pollution_fix",
            name="Reducción de Polución Lumínica Periurbana",
            category="Corrección",
            description="Atenúa cúpulas de luz amarillentas/anaranjadas de ciudades cercanas, neutraliza la dominante térmica y limpia el fondo.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=False,
            params={
                "lp_val": 38,
                "layer_idx": 0,
                "stars_val": 90,
                "contrast_starless_val": 15,
                "texture_clarity_val": 15,
                "dehaze_val": 25,
                "ond_est_val": 10,
                "ond_bg_val": 15,
                "denoise_val": 12,
                "temp_val": -120,
                "tint_val": -25,
                "sat_sky_val": 105,
                "sat_gnd_val": 95,
                "vibrance_val": 5,
                "contrast_val": 15,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_star_minimizer",
            name="Reducción Drástica de Estrellas (Star Minimizer)",
            category="Estrellas",
            description="Comprime las estrellas a pequeñas cabezas de alfiler discretas (35%), despejando la visión de nebulosas y nubes galácticas.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=True,
            params={
                "lp_val": 0,
                "layer_idx": 0,
                "stars_val": 35,
                "contrast_starless_val": 20,
                "texture_clarity_val": 15,
                "dehaze_val": 10,
                "ond_est_val": 15,
                "ond_bg_val": 0,
                "denoise_val": 5,
                "temp_val": 0,
                "tint_val": 0,
                "sat_sky_val": 115,
                "sat_gnd_val": 100,
                "vibrance_val": 10,
                "contrast_val": 10,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_starless_pure",
            name="Starless Puro (Solo Nebulosa / Sin Estrellas)",
            category="Estrellas",
            description="Elimina totalmente la capa de estrellas (0%), dejando visible únicamente el gas nebuloso y polvo con realce de texturas.",
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=False,
            requires_starnet=True,
            params={
                "lp_val": 0,
                "layer_idx": 1,
                "stars_val": 0,
                "contrast_starless_val": 35,
                "texture_clarity_val": 30,
                "dehaze_val": 25,
                "ond_est_val": 40,
                "ond_bg_val": 15,
                "denoise_val": 10,
                "temp_val": 0,
                "tint_val": 15,
                "sat_sky_val": 130,
                "sat_gnd_val": 100,
                "vibrance_val": 20,
                "contrast_val": 20,
                "gnd_ev_val": 0,
                "gnd_sh_val": 0,
                "gnd_bp_val": 0,
                "curves": None,
            }
        ),
        DeveloperPreset(
            id="builtin_milky_way_adaptive",
            name="Vía Láctea Adaptativa (Banda Reflejada)",
            category="Vía Láctea",
            description=(
                "Flujo base adaptativo: Auto-MTF inicial si la toma es lineal, máscara IA de cielo/suelo, "
                "separación StarNet++ y capas preparadas de banda reflejada y núcleo galáctico."
            ),
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=True,
            requires_starnet=True,
            auto_mtf=True,
            params={
                "stars_val": 78,
                "contrast_starless_val": 12,
                "texture_clarity_val": 15,
                "dehaze_val": 12,
                "ond_bg_val": 18,
                "denoise_val": 15,
                "sat_sky_val": 112,
                "sat_gnd_val": 98,
                "vibrance_val": 15,
                "contrast_val": 8,
                "gnd_ev_val": 20,
                "gnd_antihalo_val": 35,
                "curves": None,
            },
            prepared_layers=[
                {
                    "name": "Banda Reflejada Vía Láctea",
                    "mask_type": "gradient_linear",
                    "target_scope": "all",
                    "enabled": True,
                    "opacity": 0.85,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "linear_p0": [0.50, 0.45],
                        "linear_p1": [0.50, 0.20],
                        "linear_midpoint": 0.50,
                        "linear_profile": "reflected",
                        "linear_symmetric": True,
                        "linear_span_b": 1.0,
                    },
                    "params": {
                        "contrast": 0.22,
                        "saturation": 1.28,
                        "texture_clarity": 0.20,
                    },
                },
                {
                    "name": "Realce Núcleo Galáctico (Ajustar)",
                    "mask_type": "gradient_radial",
                    "target_scope": "all",
                    "enabled": False,
                    "opacity": 0.75,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "radial_center": [0.50, 0.42],
                        "radial_radius_x": 0.22,
                        "radial_radius_y": 0.32,
                        "radial_angle": -25.0,
                        "radial_feather": 0.75,
                    },
                    "params": {
                        "contrast": 0.18,
                        "saturation": 1.20,
                        "texture_clarity": 0.15,
                    },
                },
            ],
        ),
        DeveloperPreset(
            id="builtin_sagittarius_core_gold",
            name="Núcleo Sagitario Dorado (Adaptativo)",
            category="Vía Láctea",
            description=(
                "Realce cálido del núcleo galáctico y las nubes oscuras de Sagitario: Auto-MTF inicial, "
                "máscara IA de cielo/suelo, StarNet++ y capas preparadas de núcleo dorado y banda reflejada."
            ),
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=True,
            requires_starnet=True,
            auto_mtf=True,
            params={
                "stars_val": 72,
                "contrast_starless_val": 16,
                "texture_clarity_val": 18,
                "dehaze_val": 16,
                "ond_bg_val": 18,
                "denoise_val": 15,
                "temp_val": 45,
                "tint_val": 8,
                "sat_sky_val": 116,
                "sat_gnd_val": 96,
                "vibrance_val": 18,
                "contrast_val": 10,
                "gnd_ev_val": 15,
                "gnd_antihalo_val": 35,
                "curves": None,
            },
            prepared_layers=[
                {
                    "name": "Núcleo Sagitario Dorado (Ajustar)",
                    "mask_type": "gradient_radial",
                    "target_scope": "all",
                    "enabled": True,
                    "opacity": 0.80,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "radial_center": [0.50, 0.44],
                        "radial_radius_x": 0.24,
                        "radial_radius_y": 0.30,
                        "radial_angle": -20.0,
                        "radial_feather": 0.78,
                    },
                    "params": {
                        "temp": 0.08,
                        "contrast": 0.20,
                        "saturation": 1.24,
                        "texture_clarity": 0.18,
                    },
                },
                {
                    "name": "Contraste Nubes Oscuras (Ajustar)",
                    "mask_type": "gradient_linear",
                    "target_scope": "all",
                    "enabled": True,
                    "opacity": 0.70,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "linear_p0": [0.50, 0.48],
                        "linear_p1": [0.50, 0.22],
                        "linear_midpoint": 0.50,
                        "linear_profile": "reflected",
                        "linear_symmetric": True,
                        "linear_span_b": 1.0,
                    },
                    "params": {
                        "contrast": 0.16,
                        "clarity_log": 0.25,
                        "texture_clarity": 0.18,
                    },
                },
            ],
        ),
        DeveloperPreset(
            id="builtin_nightscape_balanced",
            name="Paisaje Nocturno Equilibrado (Adaptativo)",
            category="Paisaje Nocturno",
            description=(
                "Flujo rápido sin StarNet++: Auto-MTF inicial para tomas lineales, máscara IA cielo/suelo, "
                "levantamiento suave del primer plano y capas preparadas para cielo y horizonte."
            ),
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=True,
            requires_starnet=False,
            auto_mtf=True,
            params={
                "stars_val": 100,
                "texture_clarity_val": 12,
                "dehaze_val": 10,
                "denoise_val": 14,
                "sat_sky_val": 110,
                "sat_gnd_val": 104,
                "vibrance_val": 14,
                "contrast_val": 6,
                "gnd_ev_val": 35,
                "gnd_sh_val": 25,
                "gnd_antihalo_val": 35,
                "curves": None,
            },
            prepared_layers=[
                {
                    "name": "Cielo Limpio y Vibrante",
                    "mask_type": "sky",
                    "target_scope": "all",
                    "enabled": True,
                    "opacity": 0.80,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {},
                    "params": {
                        "contrast": 0.14,
                        "saturation": 1.16,
                        "texture_clarity": 0.12,
                    },
                },
                {
                    "name": "Atenuar Horizonte / Polución (Ajustar)",
                    "mask_type": "gradient_linear",
                    "target_scope": "all",
                    "enabled": False,
                    "opacity": 0.70,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "linear_p0": [0.50, 0.78],
                        "linear_p1": [0.50, 0.48],
                        "linear_midpoint": 0.50,
                        "linear_profile": "linear",
                        "linear_symmetric": False,
                        "linear_span_b": 1.0,
                    },
                    "params": {
                        "exposure": -0.25,
                        "temp": -0.08,
                        "saturation": 0.90,
                    },
                },
            ],
        ),
        DeveloperPreset(
            id="builtin_winter_milky_way_cool",
            name="Vía Láctea Invernal / Cygnus (Adaptativo)",
            category="Vía Láctea",
            description=(
                "Tono frío y limpio pensado para tramos débiles de Vía Láctea invernal o Cygnus: Auto-MTF inicial, "
                "máscara IA cielo/suelo, StarNet++ y capas preparadas de banda reflejada y nebulosidad."
            ),
            is_builtin=True,
            author="AstroLoom",
            requires_sky_mask=True,
            requires_starnet=True,
            auto_mtf=True,
            params={
                "stars_val": 70,
                "contrast_starless_val": 18,
                "texture_clarity_val": 16,
                "dehaze_val": 14,
                "ond_bg_val": 22,
                "denoise_val": 18,
                "temp_val": -80,
                "tint_val": 12,
                "sat_sky_val": 114,
                "sat_gnd_val": 95,
                "vibrance_val": 16,
                "contrast_val": 10,
                "gnd_ev_val": 15,
                "gnd_antihalo_val": 35,
                "curves": None,
            },
            prepared_layers=[
                {
                    "name": "Banda Invernal Reflejada (Ajustar)",
                    "mask_type": "gradient_linear",
                    "target_scope": "all",
                    "enabled": True,
                    "opacity": 0.85,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "linear_p0": [0.50, 0.42],
                        "linear_p1": [0.50, 0.16],
                        "linear_midpoint": 0.50,
                        "linear_profile": "reflected",
                        "linear_symmetric": True,
                        "linear_span_b": 1.0,
                    },
                    "params": {
                        "contrast": 0.24,
                        "saturation": 1.22,
                        "texture_clarity": 0.20,
                        "clarity_log": 0.20,
                    },
                },
                {
                    "name": "Realce Nebulosidad Cygnus (Ajustar)",
                    "mask_type": "gradient_radial",
                    "target_scope": "all",
                    "enabled": False,
                    "opacity": 0.70,
                    "inverted": False,
                    "limit_mask": "sky",
                    "refine_edges": False,
                    "refine_strength": 0.0,
                    "geometry": {
                        "radial_center": [0.50, 0.36],
                        "radial_radius_x": 0.24,
                        "radial_radius_y": 0.24,
                        "radial_angle": 0.0,
                        "radial_feather": 0.72,
                    },
                    "params": {
                        "contrast": 0.18,
                        "saturation": 1.26,
                        "texture_clarity": 0.16,
                    },
                },
            ],
        ),
    ]


# =============================================================================
# GESTIÓN Y PERSISTENCIA DE PRESETS DE USUARIO
# =============================================================================
def get_user_presets_dir() -> Path:
    """Retorna y asegura la existencia del directorio de presets de usuario."""
    cfg = load_config()
    raw_dir = cfg.get("presets_dir")
    if not raw_dir:
        raw_dir = os.path.join(APP_ROOT, "presets")
    presets_path = Path(raw_dir) / "developer"
    presets_path.mkdir(parents=True, exist_ok=True)
    # Sembrar presets iniciales incluidos en el paquete PyInstaller si aún no existen
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled_dir = Path(sys._MEIPASS) / "presets" / "developer"
        if bundled_dir.is_dir():
            for src in bundled_dir.glob("*.json"):
                dst = presets_path / src.name
                if not dst.exists():
                    try:
                        import shutil
                        shutil.copy2(src, dst)
                    except OSError:
                        pass
    return presets_path


def load_user_presets(custom_dir: Optional[str] = None) -> List[DeveloperPreset]:
    """Carga todos los presets de usuario guardados en disco."""
    target_dir = Path(custom_dir) if custom_dir else get_user_presets_dir()
    if not target_dir.exists():
        return []

    presets: List[DeveloperPreset] = []
    for f in target_dir.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
                if isinstance(data, dict):
                    preset = DeveloperPreset.from_dict(data)
                    preset.is_builtin = False
                    presets.append(preset)
        except Exception as e:
            print(f"[DeveloperPresets] Error leyendo preset '{f.name}': {e}")

    # Ordenar alfabéticamente por nombre
    presets.sort(key=lambda p: p.name.lower())
    return presets


def save_user_preset(
    name: str,
    params: Dict[str, Any],
    description: str = "",
    category: str = "Usuario",
    author: str = "Usuario",
    custom_dir: Optional[str] = None,
    preset_id: Optional[str] = None,
    prepared_layers: Optional[List[Dict[str, Any]]] = None,
    auto_mtf: bool = False,
    requires_sky_mask: Optional[bool] = None,
    requires_starnet: Optional[bool] = None,
) -> DeveloperPreset:
    """Guarda o actualiza un preset de usuario en disco en formato JSON."""
    target_dir = Path(custom_dir) if custom_dir else get_user_presets_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    clean_id = preset_id or f"user_{uuid.uuid4().hex[:8]}"
    # Nombre de archivo seguro
    safe_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).strip()
    if not safe_name:
        safe_name = clean_id
    filename = f"{safe_name}.json"
    file_path = target_dir / filename

    # Excluir parámetros de estirado tonal específicos de cada imagen (punto negro y MTF)
    # y datos específicos de capas de máscara o motas de polvo
    clean_params: Dict[str, Any] = {}
    for k, v in params.items():
        if k in KEYS_EXCLUDED_FROM_PRESETS:
            continue
        # Asegurar serializabilidad JSON estricta (descarta MaskLayer u objetos no serializables)
        try:
            json.dumps(v)
            clean_params[k] = v
        except (TypeError, OverflowError, ValueError):
            continue

    preset = DeveloperPreset(
        id=clean_id,
        name=name.strip(),
        description=description.strip(),
        category=category.strip() or "Usuario",
        is_builtin=False,
        author=author.strip() or "Usuario",
        created_at=datetime.datetime.now().isoformat(),
        params=clean_params,
        requires_sky_mask=requires_sky_mask,
        requires_starnet=requires_starnet,
        prepared_layers=list(prepared_layers or []),
        auto_mtf=bool(auto_mtf),
    )

    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(preset.to_dict(), fp, indent=4, ensure_ascii=False)

    return preset


def delete_user_preset(preset_id: str, custom_dir: Optional[str] = None) -> bool:
    """Elimina un preset de usuario buscando por su ID único."""
    target_dir = Path(custom_dir) if custom_dir else get_user_presets_dir()
    if not target_dir.exists():
        return False

    for f in target_dir.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if data.get("id") == preset_id:
                f.unlink()
                return True
        except Exception as e:
            print(f"[DeveloperPresets] Error al eliminar preset '{f.name}': {e}")
            continue
    return False


def export_preset_file(preset: DeveloperPreset, target_path: str) -> None:
    """Exporta un preset individual a cualquier ubicación elegida por el usuario."""
    path = Path(target_path)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(preset.to_dict(), fp, indent=4, ensure_ascii=False)


def import_preset_file(source_path: str, custom_dir: Optional[str] = None) -> DeveloperPreset:
    """Importa un archivo JSON de preset externo al repositorio local de usuario."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo de preset no encontrado: {source_path}")

    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    if not isinstance(data, dict):
        raise ValueError("El archivo no contiene un formato de preset válido.")

    # Asegurar nuevo ID único para evitar colisiones
    data["id"] = f"user_{uuid.uuid4().hex[:8]}"
    data["is_builtin"] = False

    preset = DeveloperPreset.from_dict(data)
    save_user_preset(
        name=preset.name,
        params=preset.params,
        description=preset.description,
        category=preset.category,
        author=preset.author,
        custom_dir=custom_dir,
        preset_id=preset.id,
        prepared_layers=preset.prepared_layers,
        auto_mtf=preset.auto_mtf,
        requires_sky_mask=preset.requires_sky_mask,
        requires_starnet=preset.requires_starnet,
    )
    return preset


# =============================================================================
# FILTRADO DE PARÁMETROS POR ÁMBITO (GRANULARIDAD)
# =============================================================================
def filter_preset_params(
    preset_params: Dict[str, Any],
    current_params: Dict[str, Any],
    scope: str = SCOPE_ALL
) -> Dict[str, Any]:
    """
    Combina los parámetros del preset con los actuales según el ámbito seleccionado:
    - SCOPE_ALL: Aplica todos los parámetros del preset (sin alterar el estirado MTF ni el punto negro de la imagen).
    - SCOPE_TONE: Solo actualiza contraste general, curvas y tono del suelo.
    - SCOPE_COLOR: Solo actualiza balance de blancos, tintes y saturación.
    - SCOPE_DETAILS: Solo actualiza reducción de estrellas, claridad, dehaze y filtros.
    """
    target = current_params.copy()

    if scope == SCOPE_ALL:
        keys = set(preset_params.keys()) - KEYS_EXCLUDED_FROM_PRESETS
    elif scope == SCOPE_TONE:
        keys = PARAM_KEYS_TONE - KEYS_EXCLUDED_FROM_PRESETS
    elif scope == SCOPE_COLOR:
        keys = PARAM_KEYS_COLOR - KEYS_EXCLUDED_FROM_PRESETS
    elif scope == SCOPE_DETAILS:
        keys = PARAM_KEYS_DETAILS - KEYS_EXCLUDED_FROM_PRESETS
    else:
        keys = set(preset_params.keys()) - KEYS_EXCLUDED_FROM_PRESETS

    for k in keys:
        if k in preset_params and k not in KEYS_EXCLUDED_FROM_PRESETS:
            target[k] = preset_params[k]

    return target


def interpolate_preset_params(
    base_params: Dict[str, Any],
    preset_params: Dict[str, Any],
    intensity_pct: float = 100.0,
    scope: str = SCOPE_ALL,
) -> Dict[str, Any]:
    """
    Modula los parámetros de un preset según una intensidad porcentual (0% a 150%).
    A 100%: aplica exactamente los valores del preset.
    A 0%: mantiene los valores base actuales (sin cambios).
    A 50%: aplica la mitad del efecto relativo del preset frente al estado base.
    A >100%: intensifica los valores respetando los límites físicos de los deslizadores.
    """
    filtered_preset = filter_preset_params(preset_params, base_params, scope)
    alpha = max(0.0, float(intensity_pct) / 100.0)

    result = base_params.copy()

    for k, target_val in filtered_preset.items():
        if k in KEYS_EXCLUDED_FROM_PRESETS:
            continue

        base_val = base_params.get(k, DEFAULT_NEUTRAL_PARAMS.get(k, 0))

        if isinstance(target_val, (int, float)) and k in PARAM_BOUNDS:
            min_bound, max_bound = PARAM_BOUNDS[k]
            # Interpolación lineal (lerp)
            interp = float(base_val) + alpha * (float(target_val) - float(base_val))
            clamped = max(min_bound, min(max_bound, int(round(interp))))
            result[k] = clamped
        else:
            # Para tipos no escalables linealmente (ej. curvas o layer_idx)
            result[k] = target_val if alpha >= 0.5 else base_val

    return result
