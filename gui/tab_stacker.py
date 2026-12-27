"""gui/tab_stacker.py - Pestaña principal de apilado astronómico y paisajístico."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from core.project_manager import ProjectManager
from gui.stacker.ui_panels import StackerUiBuilderMixin
from gui.stacker.files_culling import StackerFilesCullingMixin
from gui.stacker.mask_and_project import StackerMaskProjectMixin
from gui.stacker.execution import StackerExecutionMixin


class StackerTab(
    StackerUiBuilderMixin,
    StackerFilesCullingMixin,
    StackerMaskProjectMixin,
    StackerExecutionMixin,
    QWidget,
):
    stacking_finished = Signal(str, object)
    session_title_changed = Signal(str)
    new_session_requested = Signal()

    @property
    def lights_list(self) -> list:
        if hasattr(self, 'table_widget_lights'):
            return self.table_widget_lights.files_list
        return self._lights_list

    @lights_list.setter
    def lights_list(self, val: list):
        if hasattr(self, 'table_widget_lights'):
            self.table_widget_lights.files_list = val
        self._lights_list = val

    @property
    def darks_list(self) -> list:
        if hasattr(self, 'table_widget_darks'):
            return self.table_widget_darks.files_list
        return self._darks_list

    @darks_list.setter
    def darks_list(self, val: list):
        if hasattr(self, 'table_widget_darks'):
            self.table_widget_darks.files_list = val
        self._darks_list = val

    @property
    def flats_list(self) -> list:
        if hasattr(self, 'table_widget_flats'):
            return self.table_widget_flats.files_list
        return self._flats_list

    @flats_list.setter
    def flats_list(self, val: list):
        if hasattr(self, 'table_widget_flats'):
            self.table_widget_flats.files_list = val
        self._flats_list = val

    @property
    def bias_list(self) -> list:
        if hasattr(self, 'table_widget_bias'):
            return self.table_widget_bias.files_list
        return self._bias_list

    @bias_list.setter
    def bias_list(self, val: list):
        if hasattr(self, 'table_widget_bias'):
            self.table_widget_bias.files_list = val
        self._bias_list = val

    @property
    def ground_list(self) -> list:
        if hasattr(self, 'table_widget_ground'):
            return self.table_widget_ground.files_list
        return self._ground_list

    @ground_list.setter
    def ground_list(self, val: list):
        if hasattr(self, 'table_widget_ground'):
            self.table_widget_ground.files_list = val
        self._ground_list = val

    @property
    def excluded_lights(self) -> set:
        if hasattr(self, 'table_widget_lights'):
            return self.table_widget_lights.excluded_files
        return getattr(self, '_excluded_lights', set())

    @excluded_lights.setter
    def excluded_lights(self, val: set):
        new_set = set(val)
        if hasattr(self, 'table_widget_lights'):
            self.table_widget_lights.set_excluded_files(new_set)
        self._excluded_lights = new_set

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project_mgr = ProjectManager()
        self._lights_list = []
        self._darks_list = []
        self._flats_list = []
        self._bias_list = []
        self._ground_list = []
        self._excluded_lights = set()
        self.culling_results = {}          # Diccionario filepath -> FrameQualityResult
        self.culling_worker = None         # Hilo secundario para análisis en lote
        self.computed_mask = None
        self.reflection_mask = None
        self._mask_edit_target = "horizon"
        self.last_stacked_output_path = None
        self.current_ref_path = None
        self.worker = None

        self._setup_ui()
        self._apply_styles()

    def shutdown(self) -> None:
        from gui.base_worker import stop_qthreads_on

        stop_qthreads_on(self, ("worker", "culling_worker", "ai_worker", "download_worker"))
        for attr in ("table_widget_lights", "table_widget_darks", "table_widget_flats", "table_widget_bias", "table_widget_ground"):
            tbl = getattr(self, attr, None)
            if tbl is not None and hasattr(tbl, "cancel_scan"):
                tbl.cancel_scan()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
