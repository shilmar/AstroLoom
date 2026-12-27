"""Pruebas unitarias e integración para el desbloqueo del hilo UI Qt en Revelado (Bloque 1)."""
from __future__ import annotations

import os
import sys
import threading
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication, QFileDialog
from core.mask_layers import (
    MaskLayer,
    LAYER_KIND_IMAGE,
    MASK_TYPE_LUMA,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_GROUND,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(qapp_inst: QApplication, predicate, timeout_ms: int = 5000) -> bool:
    import time
    deadline = time.perf_counter() + (timeout_ms / 1000.0)
    while time.perf_counter() < deadline:
        qapp_inst.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    qapp_inst.processEvents()
    return bool(predicate())


def test_subtask_1a_async_starless_runs_off_ui_thread_and_matches_sync(qapp):
    from gui.tab_developer import DeveloperTab
    import gui.developer.pipeline_stages as ps

    tab = DeveloperTab()
    h, w = 96, 128
    rng = np.random.default_rng(7)
    sl = rng.uniform(0.05, 0.35, (h, w, 3)).astype(np.float32)
    st = rng.uniform(0.0, 0.2, (h, w, 3)).astype(np.float32)
    tab.image_32bit = np.clip(sl + st, 0.0, 1.0).astype(np.float32)
    tab.image_starless = sl
    tab.image_stars = st
    tab.texture_clarity_starless_val = 0.25
    tab._generate_preview_proxy()

    # Referencia síncrona exacta
    tab.update_stretch_preview(immediate=True, synchronous=True)
    sync_ref = tab._last_rendered_preview.copy()

    # Invalidar caché starless para forzar recálculo y verificar hilo distinto del UI
    tab._invalidate_pipeline_caches()
    main_tid = threading.get_ident()
    worker_tids = []
    orig_fn = ps.process_starless_base_array

    def _spy_starless(*args, **kwargs):
        worker_tids.append(threading.get_ident())
        return orig_fn(*args, **kwargs)

    with patch("gui.developer.async_worker.process_starless_base_array", side_effect=_spy_starless):
        tab.update_stretch_preview(immediate=True, synchronous=False)
        assert _wait_until(qapp, lambda: tab.async_pipeline._active_worker is None, timeout_ms=5000)

    assert len(worker_tids) == 1
    assert worker_tids[0] != main_tid
    assert tab._cache_starless_linear is not None
    assert np.allclose(tab._last_rendered_preview, sync_ref, atol=1e-5)


def test_subtask_1a_view_layer_stars_skips_starless_processing(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.image_32bit = np.full((64, 64, 3), 0.3, dtype=np.float32)
    tab.image_starless = np.full((64, 64, 3), 0.2, dtype=np.float32)
    tab.image_stars = np.full((64, 64, 3), 0.1, dtype=np.float32)
    tab.texture_clarity_starless_val = 0.4
    tab._generate_preview_proxy()
    tab.view_layer_mode = 2

    with patch.object(tab.render_ctrl, "_process_starless_base", side_effect=AssertionError("No debe ejecutarse")):
        base, _ = tab._compose_active_base(for_export=False)
        assert np.allclose(base, tab.proxy_stars)


def test_subtask_1b_slider_finish_and_commit_use_non_blocking_async(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.image_32bit = np.full((64, 64, 3), 0.3, dtype=np.float32)
    tab._generate_preview_proxy()

    calls = []
    orig_update = tab.update_stretch_preview

    def _spy_update(immediate=False, synchronous=None):
        calls.append((immediate, synchronous))
        return orig_update(immediate=immediate, synchronous=synchronous)

    tab.update_stretch_preview = _spy_update
    tab._on_slider_interaction_finished()
    tab._on_control_committed()

    assert (True, False) in calls
    assert calls.count((True, False)) == 2
    assert _wait_until(qapp, lambda: tab.async_pipeline._active_worker is None, timeout_ms=5000)


def test_subtask_1c_local_histogram_debounced_and_thumbnails_downsampled(qapp):
    from gui.tab_developer import DeveloperTab
    from gui.widgets.mask_layers.layer_thumbnails import get_layer_thumbnail_pixmap

    tab = DeveloperTab()
    tab.image_32bit = np.full((320, 480, 3), 0.4, dtype=np.float32)
    tab.image_starless = np.full((320, 480, 3), 0.3, dtype=np.float32)
    tab.image_stars = np.full((320, 480, 3), 0.1, dtype=np.float32)
    tab.current_mask = np.ones((320, 480), dtype=np.float32)
    tab._generate_preview_proxy()
    tab.update_stretch_preview(immediate=True)

    l_adj = MaskLayer(name="Luma", mask_type=MASK_TYPE_LUMA, luma_min=0.2, luma_max=0.8)
    for mtype in (MASK_TYPE_IMAGE_STARS, MASK_TYPE_IMAGE_GROUND, MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_BASE):
        layer_img = MaskLayer(name=mtype, layer_kind=LAYER_KIND_IMAGE, mask_type=mtype)
        img_s, _, _ = tab._get_layer_image_for_histogram(layer_img, target_size=(128, 96))
        assert img_s is not None and img_s.shape[:2] == (96, 128)

    img_a, mask_a, _ = tab._get_layer_image_for_histogram(l_adj, target_size=(128, 96))
    assert img_a is not None and img_a.shape[:2] == (96, 128)
    assert mask_a is not None and mask_a.shape[:2] == (96, 128)

    # Miniatura de máscara algorítmica evalúa sobre imagen reducida y no sobre preview completo
    eval_shapes = []
    import gui.widgets.mask_layers.layer_thumbnails as lt
    orig_eval = lt.compute_effective_layer_mask

    def _spy_mask(layer, base_img, **kwargs):
        eval_shapes.append(base_img.shape[:2])
        return orig_eval(layer, base_img, **kwargs)

    with patch("gui.widgets.mask_layers.layer_thumbnails.compute_effective_layer_mask", side_effect=_spy_mask):
        pix = get_layer_thumbnail_pixmap(
            l_adj, "M", 56, 38,
            image_reference_getter=lambda: tab.preview_proxy,
            master_mask_getter=lambda: tab.current_mask,
        )
        assert not pix.isNull()
    assert eval_shapes and max(eval_shapes[0]) < max(tab.preview_proxy.shape[:2])

    # Slider local usa debounce y no llama síncronamente update_active_layer_histogram en el tick
    panel = tab.mask_layers_widget.grp_local_adj
    tab.mask_layers_widget.layers = [l_adj]
    tab.mask_layers_widget._selected_layer_id = l_adj.id
    with patch.object(panel, "update_active_layer_histogram") as mock_hist:
        panel._on_adj_ev_changed(50)
        panel._on_adj_contrast_changed(20)
        assert mock_hist.call_count == 0
        assert panel._hist_debounce_timer.isActive()
    panel._hist_debounce_timer.stop()


def test_subtask_1d_background_actions_and_export_and_presets(qapp, tmp_path):
    from gui.tab_developer import DeveloperTab
    from gui.dialog_presets import PresetManagerDialog

    tab = DeveloperTab()
    h, w = 96, 128
    tab.image_32bit = np.full((h, w, 3), 0.25, dtype=np.float32)
    tab.current_mask = np.ones((h, w), dtype=np.float32)
    tab._generate_preview_proxy()

    # 1. ABE en background thread
    main_tid = threading.get_ident()
    abe_tids = []

    def _fake_abe(img, **kwargs):
        abe_tids.append(threading.get_ident())
        return np.full_like(img, 0.18), np.zeros_like(img)

    with patch("gui.developer.ai_workers_controller.auto_extract_background_sky", side_effect=_fake_abe):
        tab.on_auto_abe_clicked()
        assert _wait_until(qapp, lambda: getattr(tab, "_bg_worker", None) is None, timeout_ms=5000)

    assert len(abe_tids) == 1 and abe_tids[0] != main_tid
    assert np.allclose(tab.image_32bit, 0.18)
    assert len(tab.undo_stack) >= 1

    # 2. PSF en background thread
    psf_tids = []

    def _fake_psf(img, **kwargs):
        psf_tids.append(threading.get_ident())
        return np.ones((5, 5), dtype=np.float32) / 25.0, {"fwhm": 2.4, "aspect_ratio": 1.1, "stars_sampled": 12}

    with patch("gui.developer.ai_workers_controller.estimate_psf_from_stars", side_effect=_fake_psf):
        tab.on_auto_detect_psf_clicked()
        assert _wait_until(qapp, lambda: getattr(tab, "_psf_worker", None) is None, timeout_ms=5000)

    assert len(psf_tids) == 1 and psf_tids[0] != main_tid
    assert abs(tab.deconv_fwhm - 2.4) < 1e-4

    # 3. Exportación PNG y PSD en background thread
    out_png = str(tmp_path / "async_export.png")
    with patch.object(QFileDialog, "getSaveFileName", return_value=(out_png, "PNG (*.png)")):
        tab.export_image(force_format="png")
        assert _wait_until(qapp, lambda: getattr(tab, "_export_worker", None) is None, timeout_ms=5000)

    assert os.path.isfile(out_png) and os.path.getsize(out_png) > 0

    out_psd = str(tmp_path / "async_export.psd")
    with patch.object(QFileDialog, "getSaveFileName", return_value=(out_psd, "PSD Multicapa (*.psd)")):
        tab.export_image(force_format="psd")
        assert _wait_until(qapp, lambda: getattr(tab, "_export_worker", None) is None, timeout_ms=5000)

    assert os.path.isfile(out_psd) and os.path.getsize(out_psd) > 0

    # 4. Horizonte IA y trazos en background thread
    hor_tids = []

    def _fake_horizon(img, **kwargs):
        hor_tids.append(threading.get_ident())
        return np.full(img.shape[:2], 0.8, dtype=np.float32), "MockIA"

    with patch("core.ai_horizon.auto_detect_sky_mask", side_effect=_fake_horizon):
        tab._run_horizon_developer(force_algorithmic=False)
        assert _wait_until(qapp, lambda: getattr(tab, "_horizon_worker", None) is None, timeout_ms=5000)

    assert len(hor_tids) == 1 and hor_tids[0] != main_tid
    assert np.allclose(tab.current_mask, 0.8)

    # 5. Galería de presets abre sin generar miniaturas síncronamente en __init__
    with patch.object(PresetManagerDialog, "_generate_thumbnail_for_preset") as mock_thumb:
        from PySide6.QtGui import QPixmap
        mock_thumb.return_value = QPixmap(216, 115)
        dlg = PresetManagerDialog(tab._capture_state(), tab)
        assert mock_thumb.call_count == 0
        dlg._thumb_gen_token += 1
        dlg.close()


def test_subtask_1d_save_project_and_raster_horizon_off_ui_thread(qapp, tmp_path):
    from gui.tab_developer import DeveloperTab
    from gui.widgets.mask_layers_widget import MaskLayersWidget
    import core.project_io as project_io

    # 1. _do_save_project ejecuta save_devloom_project fuera del hilo UI manteniendo contrato bool
    tab = DeveloperTab()
    h, w = 64, 80
    tab.image_32bit = np.full((h, w, 3), 0.3, dtype=np.float32)
    tab.current_mask = np.ones((h, w), dtype=np.float32)
    tab._is_dirty = True
    tab._generate_preview_proxy()

    main_tid = threading.get_ident()
    save_tids = []
    orig_save = project_io.save_devloom_project

    def _spy_save(*args, **kwargs):
        save_tids.append(threading.get_ident())
        cb = kwargs.get("progress_callback")
        if cb:
            cb(60, "Escribiendo archivo...")
        return orig_save(*args, **kwargs)

    proj_path = str(tmp_path / "async_test.devloom")
    with patch("core.project_io.save_devloom_project", side_effect=_spy_save):
        ok = tab._do_save_project(proj_path)

    assert ok is True
    assert len(save_tids) == 1 and save_tids[0] != main_tid
    assert os.path.isfile(proj_path)
    assert tab.current_project_path == os.path.abspath(proj_path)
    assert tab._is_dirty is False
    assert tab._is_saving_project is False

    # 2. _detect_horizon_from_image (capa ráster) ejecuta auto_detect_sky_mask fuera del hilo UI y mantiene fallback
    widget = MaskLayersWidget()
    raster_img = np.zeros((64, 64, 3), dtype=np.float32)
    raster_img[:32, :, 2] = 0.8
    widget.set_getters(img_getter=lambda: raster_img, mask_getter=lambda: None)
    layer = widget.add_raster_layer(name="Ráster Async", image_data=raster_img)
    widget.select_layer_by_id(layer.id)

    hor_tids = []

    def _fake_raster_horizon(img, **kwargs):
        hor_tids.append(threading.get_ident())
        m = np.zeros(img.shape[:2], dtype=np.float32)
        m[:32, :] = 1.0
        return m, "MockRasterIA"

    received = []
    widget.master_mask_updated.connect(lambda m: received.append(m))

    with patch("core.ai_horizon.auto_detect_sky_mask", side_effect=_fake_raster_horizon):
        widget._add_raster_layer_mask_ground(source_choice="raster")

    assert len(hor_tids) == 1 and hor_tids[0] != main_tid
    assert layer.brush_mask is not None and layer.brush_mask.shape == (64, 64)
    assert np.all(layer.brush_mask[:32, :] == 0.0) and np.all(layer.brush_mask[32:, :] == 1.0)
    assert len(received) == 1
    assert getattr(widget.grp_mask_def, "_horizon_busy", False) is False

    # Fallback algorítmico en worker thread si auto_detect_sky_mask lanza excepción
    fallback_tids = []

    def _fake_fallback(img):
        fallback_tids.append(threading.get_ident())
        return np.full(img.shape[:2], 0.25, dtype=np.float32)

    with patch("core.ai_horizon.auto_detect_sky_mask", side_effect=RuntimeError("AI fail")), \
         patch("core.ai_horizon.detect_sky_mask_algorithmic", side_effect=_fake_fallback):
        mask_fb, method_fb = widget.grp_mask_def._detect_horizon_from_image(raster_img)

    assert len(fallback_tids) == 1 and fallback_tids[0] != main_tid
    assert method_fb == "Algorítmico (Fallback)"
    assert mask_fb is not None and np.allclose(mask_fb, 0.25)

    widget.close()
    widget.deleteLater()
    tab.close()
    tab.deleteLater()
    qapp.processEvents()


def test_c3_masks_stay_2d_without_3ch_expansion(qapp):
    """Verifica C3: proxy_mask, draft_mask, _select_base_inputs y process_starless_base_array operan en 2D."""
    from gui.tab_developer import DeveloperTab
    from gui.developer.pipeline_stages import process_starless_base_array

    tab = DeveloperTab()
    h, w = 96, 128
    rng = np.random.default_rng(19)
    tab.image_32bit = rng.uniform(0.05, 0.4, (h, w, 3)).astype(np.float32)
    tab.image_starless = rng.uniform(0.05, 0.3, (h, w, 3)).astype(np.float32)
    tab.image_stars = rng.uniform(0.0, 0.15, (h, w, 3)).astype(np.float32)
    tab.current_mask = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    tab._generate_preview_proxy()

    assert tab.proxy_mask is not None and tab.proxy_mask.ndim == 2
    assert tab.draft_mask is not None and tab.draft_mask.ndim == 2

    _, _, _, exp_mask, _ = tab._select_base_inputs(for_export=True)
    assert exp_mask is not None and exp_mask.shape == (h, w)

    tab.is_zoomed_100 = True
    _, _, _, zoom_mask, _ = tab._select_base_inputs(for_export=False)
    assert zoom_mask is not None and zoom_mask.ndim == 2

    proc_sl, _, _ = process_starless_base_array(
        tab.image_starless,
        exp_mask,
        denoise_strength=0.2,
        texture_clarity_starless_val=0.2,
        dehaze_starless_val=0.1,
        orton_strength=0.1,
        full_shape=(h, w),
    )
    assert proc_sl is not None and proc_sl.shape == (h, w, 3)
    assert not hasattr(tab, "_cached_sky_mask")
    assert not hasattr(tab, "_cache_ms_spatial_img")
    assert not hasattr(tab, "_cache_pre_layers_stretched")

    tab.close()
    tab.deleteLater()
    qapp.processEvents()


def test_c1_load_project_and_astro_reveal_run_off_ui_thread(qapp, tmp_path):
    """Verifica C1: load_project y start_astro_reveal ejecutan cargas/cálculo pesado en CallableTaskWorker."""
    import tifffile
    import core.project_io as project_io_mod
    import gui.developer.io_project_manager as iopm
    import gui.developer.ai_workers_controller as awc
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    img_path = str(tmp_path / "c1_base.tif")
    proj_path = str(tmp_path / "c1_proj.devloom")
    img = np.full((64, 64, 3), 0.15, dtype=np.float32)
    img[:32, :, :] = 0.04
    tifffile.imwrite(img_path, (img * 65535.0).astype(np.uint16))

    tab.load_image_direct(img_path, auto_stretch=False)
    assert tab._do_save_project(proj_path) is True

    main_tid = threading.get_ident()
    load_proj_tids = []
    load_img_tids = []
    orig_load_proj = project_io_mod.load_devloom_project
    orig_load_img = iopm.load_image_as_float32

    def _spy_load_proj(*args, **kwargs):
        load_proj_tids.append(threading.get_ident())
        return orig_load_proj(*args, **kwargs)

    def _spy_load_img(*args, **kwargs):
        load_img_tids.append(threading.get_ident())
        return orig_load_img(*args, **kwargs)

    with patch("core.project_io.load_devloom_project", side_effect=_spy_load_proj), \
         patch("gui.developer.io_project_manager.load_image_as_float32", side_effect=_spy_load_img):
        ok = tab.load_project(proj_path)

    assert ok is True
    assert len(load_proj_tids) == 1 and load_proj_tids[0] != main_tid
    assert len(load_img_tids) == 1 and load_img_tids[0] != main_tid
    assert tab._is_loading_project is False
    assert tab.image_32bit is not None and tab.image_32bit.shape == (64, 64, 3)

    reveal_tids = []
    orig_detect = awc.auto_detect_sky_mask

    def _spy_detect(arr, **kwargs):
        reveal_tids.append(threading.get_ident())
        m = np.zeros(arr.shape[:2], dtype=np.float32)
        m[:32, :] = 1.0
        return m, "MockReveal"

    tab.current_mask = None
    with patch("gui.developer.ai_workers_controller.auto_detect_sky_mask", side_effect=_spy_detect):
        tab.start_astro_reveal()

    assert len(reveal_tids) == 1 and reveal_tids[0] != main_tid
    assert tab._is_running_astro_reveal is False
    assert tab.current_mask is not None
    assert -1.0 <= tab.temp_val <= 1.0

    tab.close()
    tab.deleteLater()
    qapp.processEvents()


def test_c1_apply_crop_runs_off_ui_thread_and_preserves_undo(qapp):
    """Verifica C1: _apply_crop ejecuta rotaciones/recortes Lanczos4 fuera del hilo UI."""
    import cv2
    from PySide6.QtCore import QRectF
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    tab.image_32bit = np.full((96, 96, 3), 0.35, dtype=np.float32)
    tab.current_mask = np.ones((96, 96), dtype=np.float32)
    tab._generate_preview_proxy()
    tab.canvas.crop_rect_norm = QRectF(0.0, 0.25, 1.0, 0.5)
    tab.canvas.crop_angle = 1.5

    main_tid = threading.get_ident()
    warp_tids = []
    orig_warp = cv2.warpAffine

    def _spy_warp(*args, **kwargs):
        warp_tids.append(threading.get_ident())
        return orig_warp(*args, **kwargs)

    with patch("cv2.warpAffine", side_effect=_spy_warp):
        tab._apply_crop()

    assert len(warp_tids) >= 2 and all(t != main_tid for t in warp_tids)
    assert tab._is_cropping is False
    assert tab.image_32bit.shape == (48, 96, 3)

    tab.undo()
    assert tab.image_32bit.shape == (96, 96, 3)

    tab.close()
    tab.deleteLater()
    qapp.processEvents()
