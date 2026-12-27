"""Paquete de controladores compuestos para herramientas de lienzo del revelador."""
from gui.developer.canvas_tools.toolbar import CanvasToolbarController
from gui.developer.canvas_tools.crop import CropToolController
from gui.developer.canvas_tools.mask_tools import MaskToolsController
from gui.developer.canvas_tools.layer_tools import LayerCanvasToolsController
from gui.developer.canvas_tools.pipettes import PipetteShortcutsController


class CanvasToolsController:
    """Controlador compuesto para barras del lienzo, recorte, máscaras, capas, pipetas y atajos."""

    def __init__(self, tab):
        self.tab = tab
        self.toolbar = CanvasToolbarController(tab)
        self.crop = CropToolController(tab)
        self.mask_tools = MaskToolsController(tab)
        self.layer_tools = LayerCanvasToolsController(tab)
        self.pipettes = PipetteShortcutsController(tab)


__all__ = [
    "CanvasToolsController",
    "CanvasToolbarController",
    "CropToolController",
    "MaskToolsController",
    "LayerCanvasToolsController",
    "PipetteShortcutsController",
]
