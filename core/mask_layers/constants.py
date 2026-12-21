"""Constantes, tipos de máscara/capa y puente opcional con astroloom_rs."""
import sys

try:
    import astroloom_rs
    HAS_RUST = True
except ImportError:
    astroloom_rs = None
    HAS_RUST = False


def _use_rust() -> bool:
    """Lee HAS_RUST dinámicamente desde el paquete para respetar monkeypatches en tests."""
    pkg = sys.modules.get("core.mask_layers")
    if pkg is not None and hasattr(pkg, "HAS_RUST"):
        return bool(pkg.HAS_RUST)
    return bool(HAS_RUST)


# Ámbitos de aplicación (Target Scope)
SCOPE_TARGET_ALL = "all"            # Toda la imagen (Compuesta)
SCOPE_TARGET_GROUND = "ground"      # Solo Suelo (aislado por la máscara de suelo)
SCOPE_TARGET_STARLESS = "starless"  # Solo Fondo Starless (estrellas desacopladas)
SCOPE_TARGET_STARS = "stars"        # Solo Capa de Estrellas

# Naturaleza de la Capa (Layer Kind)
LAYER_KIND_ADJUSTMENT = "adjustment"  # Capa de ajuste paramétrico con máscara
LAYER_KIND_IMAGE = "image"            # Capa portadora de imagen (Fondo Starless, Estrellas, Suelo, Ráster)

# Modos de Fusión para Capas Ráster (Blend Modes)
BLEND_MODE_NORMAL = "normal"          # Sustitución ponderada por opacidad
BLEND_MODE_SCREEN = "screen"          # Trama (1 - (1 - A) * (1 - B))
BLEND_MODE_LUMINOSITY = "luminosity"  # Inyección de luminancia del filtro preservando crominancia base
BLEND_MODE_SOFT_LIGHT = "soft_light"  # Realce sutil de contraste tonal
BLEND_MODE_OVERLAY = "overlay"        # Superposición de microestructuras
BLEND_MODE_MULTIPLY = "multiply"      # Atenuación de resplandores / máscaras de densidad

ALL_BLEND_MODES = [
    BLEND_MODE_NORMAL,
    BLEND_MODE_SCREEN,
    BLEND_MODE_LUMINOSITY,
    BLEND_MODE_SOFT_LIGHT,
    BLEND_MODE_OVERLAY,
    BLEND_MODE_MULTIPLY,
]

# Tipos de Máscara de Ajuste
MASK_TYPE_BRUSH = "brush"           # Pincel interactivo con dureza y opacidad de trazo
MASK_TYPE_GROUND = "ground"         # Máscara Suelo (invertida del cielo)
MASK_TYPE_SKY = "sky"               # Máscara Cielo
MASK_TYPE_LUMA = "luminance"        # Rango de Luminancia (Sombras/Medios/Luces)
MASK_TYPE_COLOR = "color"           # Rango de Color (HSV)
MASK_TYPE_GRADIENT_LINEAR = "gradient_linear"  # Filtro Graduado Lineal vectorial
MASK_TYPE_GRADIENT_RADIAL = "gradient_radial"  # Filtro Graduado Radial vectorial
MASK_TYPE_CUSTOM = "custom"         # Trazos libres / raster personalizado

# Restricción espacial de máscara (Edge-Snapping al horizonte / Suelo)
LIMIT_MASK_NONE = "none"            # Afecta a toda la escena sin recorte
LIMIT_MASK_SKY = "sky"              # Restringido exclusivamente al cielo
LIMIT_MASK_GROUND = "ground"        # Restringido exclusivamente al suelo

# Tipos Especiales de Capas de Imagen (StarNet / Pipeline / Eclipses)
MASK_TYPE_IMAGE_BASE = "image_base"          # 🖼️ Fondo (Imagen Base inicial)
MASK_TYPE_IMAGE_STARLESS = "image_starless"  # 🌌 Fondo Nebular (Starless AI)
MASK_TYPE_IMAGE_STARS = "image_stars"        # ⭐ Capa de Estrellas (StarNet AI)
MASK_TYPE_IMAGE_GROUND = "image_ground"      # 🏞️ Capa de Suelo / Terreno (Paisaje)
MASK_TYPE_IMAGE_RASTER = "image_raster"      # 🎨 Capa Ráster de Imagen (Filtros Eclipses / Composición)


# Campos pesados o derivados que nunca deben clonarse al serializar a JSON
_MASK_LAYER_EXCLUDED_FIELDS = frozenset({
    "custom_mask",
    "custom_mask_version",
    "image_data",
    "image_data_version",
    "proxy_preview",
    "proxy_draft",
    "brush_mask",
    "brush_mask_preview",
    "brush_mask_draft",
    "curve_lut",
    "_brush_tiled",
    "_brush_dense_cache",
})
