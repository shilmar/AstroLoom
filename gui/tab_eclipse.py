"""
gui/tab_eclipse.py - Pestaña dedicada al procesado avanzado de eclipses solares y lunares.
"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from gui.eclipse.canvas import EclipseCanvas, EclipseModeToggle
from gui.eclipse.ui_panels import EclipseUiBuilderMixin
from gui.eclipse.bracketing import EclipseBracketingMixin
from gui.eclipse.processing import EclipseProcessingMixin
from gui.eclipse_worker import EclipseWorker, _dispatch_coronal_filter


class EclipseTab(
    EclipseUiBuilderMixin,
    EclipseBracketingMixin,
    EclipseProcessingMixin,
    QWidget,
):
    """Pestaña interactiva de Eclipses (Solar y Lunar)."""
    export_to_developer = Signal(str)
    export_coronal_stack_to_developer = Signal(str, list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bracketing_files = []      # Lista de dicts con metadatos y centros
        self.ref_file_idx = 0           # Índice de la toma de referencia para alineación
        self.current_preview_img = None # Imagen float32 visible
        self.raw_fused_hdr = None       # Flujo puro HDR sin estirar
        self.fused_hdr_img = None       # Imagen HDR con estirado
        self.proxy_hdr_img = None       # Imagen proxy al 50% para previsualización rápida
        self._current_is_proxy: bool = False # Flag que indica si la imagen en el visor es un proxy
        self.fused_hdr_geom = None      # Geometría local (cx, cy, r) de la imagen fusionada/recortada
        self._viewing_fused: bool = False
        self.final_filtered_img = None   # Imagen tras aplicar filtros de corona
        self.worker = None
        self.cached_aligned_data = None   # Caché intermedia de tomas alineadas en memoria
        self._current_hdr_cache_key = None

        self._setup_ui()
        self._apply_styles()

    def shutdown(self) -> None:
        from gui.base_worker import stop_qthreads_on

        stop_qthreads_on(self, ("worker", "_export_worker"))

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)

__all__ = [
    "EclipseModeToggle",
    "EclipseCanvas",
    "EclipseWorker",
    "_dispatch_coronal_filter",
    "EclipseTab",
]
