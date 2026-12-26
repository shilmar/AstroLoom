"""
gui/canvas - Lienzo interactivo acelerado para previsualización, zoom 100%
y dibujo interactivo de trazos para la segmentación de cielo y suelo.
"""
from gui.canvas.tool_plugins import (
    BgSampleTool,
    CanvasToolPlugin,
    DustSpotTool,
    InpaintBrushTool,
    MeteorOverlayPlugin,
)
from gui.canvas.widget import HAS_RUST_BRUSH, HAS_RUST_RENDERER, MaskCanvas

__all__ = [
    "MaskCanvas",
    "HAS_RUST_RENDERER",
    "HAS_RUST_BRUSH",
    "CanvasToolPlugin",
    "DustSpotTool",
    "InpaintBrushTool",
    "BgSampleTool",
    "MeteorOverlayPlugin",
]
