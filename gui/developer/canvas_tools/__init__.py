"""Paquete de mixins para herramientas de lienzo del revelador."""
from gui.developer.canvas_tools.toolbar import CanvasToolbarMixin
from gui.developer.canvas_tools.crop import CropToolMixin
from gui.developer.canvas_tools.mask_tools import MaskToolsMixin
from gui.developer.canvas_tools.layer_tools import LayerCanvasToolsMixin
from gui.developer.canvas_tools.pipettes import PipetteShortcutsMixin


class CanvasToolsMixin(
    CanvasToolbarMixin,
    CropToolMixin,
    MaskToolsMixin,
    LayerCanvasToolsMixin,
    PipetteShortcutsMixin,
):
    """Mixin compuesto para barras de herramientas del lienzo, recorte, máscaras de pincel, pipetas y navegación."""


__all__ = [
    "CanvasToolsMixin",
    "CanvasToolbarMixin",
    "CropToolMixin",
    "MaskToolsMixin",
    "LayerCanvasToolsMixin",
    "PipetteShortcutsMixin",
]
