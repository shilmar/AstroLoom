# tests/test_audit_part5_1d_and_5_4.py
"""Tests de verificación estructural para 5.1d (composición DeveloperTab) y 5.4 (subpaquetes core/)."""
import inspect
import pathlib

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QWidget

from tests.conftest import close_widget


# ---------------------------------------------------------------------------
# 5.1d: DeveloperTab sin herencia múltiple de mixins (composición pura)
# ---------------------------------------------------------------------------


def test_developer_tab_uses_pure_composition_without_mixin_inheritance(qapp):
    from gui.tab_developer import DeveloperTab
    from gui.developer.ai_workers_controller import AIWorkersController
    from gui.developer.canvas_tools import (
        CanvasToolbarController,
        CanvasToolsController,
        CropToolController,
        LayerCanvasToolsController,
        MaskToolsController,
        PipetteShortcutsController,
    )
    from gui.developer.history_presets import HistoryPresetsController
    from gui.developer.io_project_manager import ProjectIOController
    from gui.developer.layer_sync_bridge import LayerSyncController
    from gui.developer.render_engine import RenderController

    assert DeveloperTab.__bases__ == (QWidget,)

    tab = DeveloperTab()
    try:
        assert isinstance(tab.layer_sync, LayerSyncController) and tab.layer_sync.tab is tab
        assert isinstance(tab.ai_ctrl, AIWorkersController) and tab.ai_ctrl.tab is tab
        assert isinstance(tab.project_io, ProjectIOController) and tab.project_io.tab is tab
        assert isinstance(tab.canvas_tools, CanvasToolsController) and tab.canvas_tools.tab is tab
        assert isinstance(tab.canvas_tools.toolbar, CanvasToolbarController) and tab.canvas_tools.toolbar.tab is tab
        assert isinstance(tab.canvas_tools.crop, CropToolController) and tab.canvas_tools.crop.tab is tab
        assert isinstance(tab.canvas_tools.mask_tools, MaskToolsController) and tab.canvas_tools.mask_tools.tab is tab
        assert isinstance(tab.canvas_tools.layer_tools, LayerCanvasToolsController) and tab.canvas_tools.layer_tools.tab is tab
        assert isinstance(tab.canvas_tools.pipettes, PipetteShortcutsController) and tab.canvas_tools.pipettes.tab is tab
        assert isinstance(tab.history_ctrl, HistoryPresetsController) and tab.history_ctrl.tab is tab
        assert isinstance(tab.render_ctrl, RenderController) and tab.render_ctrl.tab is tab

        # Fachada pública y overrides Qt delegan correctamente
        assert callable(tab.undo) and callable(tab.redo)
        assert callable(tab.update_stretch_preview) and callable(tab.save_project)
        assert callable(tab.toggle_left_panel) and callable(tab.run_starnet)

        # keyPressEvent delega a CanvasToolbarController.handle_key_press_event sin super() en el controlador
        ev = QKeyEvent(QEvent.KeyPress, Qt.Key_F7, Qt.NoModifier)
        tab.keyPressEvent(ev)
        assert ev.isAccepted()
    finally:
        close_widget(tab, qapp)


def test_no_legacy_developer_mixin_classes_remain():
    dev_dir = pathlib.Path(__file__).resolve().parents[1] / "gui" / "developer"
    for py_file in sorted(dev_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "class RenderMixin" not in src
        assert "class HistoryPresetsMixin" not in src
        assert "class ProjectIOMixin" not in src
        assert "class LayerSyncMixin" not in src
        assert "class AIWorkersMixin" not in src
        assert "class CanvasToolsMixin" not in src


# ---------------------------------------------------------------------------
# 5.4: Subpaquetes core/ y fases aisladas de panorama/stitcher.py
# ---------------------------------------------------------------------------


def test_core_monoliths_are_subpackages_with_full_reexports():
    import core.eclipse_collage as ec
    import core.meteors as mt
    import core.panorama as pano
    import core.stacking as st

    for pkg in (ec, mt, pano, st):
        assert hasattr(pkg, "__path__"), f"{pkg.__name__} debería ser un subpaquete"

    # Submódulos esperados
    import core.eclipse_collage.analysis
    import core.eclipse_collage.io
    import core.eclipse_collage.layout
    import core.eclipse_collage.models
    import core.meteors.astrometry
    import core.meteors.compositing
    import core.meteors.detection
    import core.meteors.models
    import core.meteors.session
    import core.panorama.blending
    import core.stacking.alignment
    import core.stacking.calibration
    import core.stacking.compositing
    import core.stacking.io

    # Símbolos críticos re-exportados en raíz (retrocompatibilidad)
    for sym in ("EclipseFrameMetadata", "analyze_eclipse_frame", "compute_collage_layout", "export_layered_psd"):
        assert hasattr(ec, sym)
    for sym in ("MeteorCandidate", "detect_streaks_in_frame", "resolve_meteor_homographies", "compose_meteor_shower_image", "save_meteor_session"):
        assert hasattr(mt, sym)
    for sym in ("load_image_as_float32", "create_master_dark", "align_single_light_task", "stream_stack_auto", "focus_stack_ground_frames"):
        assert hasattr(st, sym)
    for sym in ("stitch_nightscape_panorama", "apply_auto_crop_inscribed", "compute_voronoi_partition"):
        assert hasattr(pano, sym)


def test_panorama_blending_auto_crop_and_spill_standalone(tmp_path):
    from core.panorama.blending import _spill_panel_layer, apply_auto_crop_inscribed
    from core.panorama.stitcher import stitch_nightscape_panorama

    # stitch_nightscape_panorama ya no es un monolito de 1100+ líneas
    stitch_lines = inspect.getsourcelines(stitch_nightscape_panorama)[0]
    assert len(stitch_lines) < 260

    # apply_auto_crop_inscribed funciona aislado sin ejecutar el stitcher completo
    img = np.full((120, 160, 3), 0.4, dtype=np.float32)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[10:110, 15:145] = 255
    cropped, (rx, ry, rw, rh) = apply_auto_crop_inscribed(img, mask)
    assert cropped.shape == (rh, rw, 3)
    assert rw > 80 and rh > 60
    assert rx >= 10 and ry >= 10

    # _spill_panel_layer persiste rgb uint16 + máscara uint8 en disco temporal
    entry = _spill_panel_layer(
        str(tmp_path), 0, "panel_a.tif", np.full((16, 20, 3), 0.5, dtype=np.float32), np.full((16, 20), 255, dtype=np.uint8), 5, 7
    )
    assert entry is not None
    assert entry["left"] == 5 and entry["top"] == 7
    assert pathlib.Path(entry["rgb_path"]).is_file()
    assert pathlib.Path(entry["mask_path"]).is_file()


def test_meteors_package_monkeypatch_intercepts_frame_cache(monkeypatch):
    import core.meteors as mt

    fake_img = np.full((16, 16, 3), 0.2, dtype=np.float32)
    calls = []

    def _fake_loader(path, max_dim=2400):
        calls.append(path)
        return fake_img, 1.5

    monkeypatch.setattr(mt, "load_fast_meteor_frame", _fake_loader)
    cache = mt.ThreadSafeFrameCache(max_items=4)
    img, sc = cache.get_or_load("nonexistent_frame.tif")
    assert calls == ["nonexistent_frame.tif"]
    assert img is fake_img and sc == pytest.approx(1.5)
