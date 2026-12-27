"""Tests de UI (PySide6 offscreen sobre DeveloperTab real) para verificar los hallazgos de la auditoría senior."""
from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox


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


def _load_synthetic_image_in_tab(tab, h: int = 256, w: int = 256, with_mask: bool = False):
    rng = np.random.default_rng(42)
    yy, _ = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = 0.08 + 0.04 * (1.0 - yy / max(1, h - 1)) + 0.01 * rng.random((h, w)).astype(np.float32)
    img = np.clip(np.stack([sky * 0.9, sky * 0.95, sky * 1.1], axis=2), 0.0, 1.0).astype(np.float32)
    # Añadir estrellas puntuales brillantes (alto contraste para Sobel > 1.0)
    for sy in range(24, h // 2, 48):
        for sx in range(24, w - 24, 48):
            img[sy - 1 : sy + 2, sx - 1 : sx + 2, :] = 0.98
    tab.image_32bit = img
    if with_mask:
        tab.current_mask = (yy < (h * 0.6)).astype(np.float32)
    else:
        tab.current_mask = None
    tab._generate_preview_proxy()


def test_ui_fit_to_zoom_async_transition_stays_consistent(qapp):
    """Verifica en UI que disparar Fit asíncrono y saltar a Zoom 1:1 mantiene el visor estable y coherente."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=384, w=384, with_mask=False)
        tab.update_stretch_preview(immediate=True, synchronous=False)
        tab.is_zoomed_100 = True
        tab._zoom_crop_rect = (64, 64, 320, 320)
        tab.update_stretch_preview(immediate=True, synchronous=False)

        ok = _wait_until(
            qapp,
            lambda: (
                tab.async_pipeline._active_worker is None
                and getattr(tab.tile_manager, "active_worker_count", 0) == 0
            ),
            timeout_ms=5000,
        )
        assert ok
        assert tab.is_zoomed_100 is True
        # El resultado tardío Fit no debe haber sobrescrito el estado Zoom 1:1 ni el preview activo
        assert tab._zoom_crop_rect == (64, 64, 320, 320)
        assert tab._last_rendered_preview is None or tab._last_rendered_preview.shape[:2] == (256, 256)
    finally:
        tab.clear_session()
        tab.close()



@pytest.mark.gpu
def test_ui_wgpu_fit_vs_cpu_basic_parity(qapp):
    """Verifica paridad visual CPU vs GPU WGPU desde DeveloperTab en imagen >= 1 MP (caso base)."""
    from core.gpu_backend import is_wgpu_available
    from gui.tab_developer import DeveloperTab

    if not is_wgpu_available():
        pytest.skip("Adaptador hardware WGPU no disponible en este entorno")

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=1024, w=1024, with_mask=True)
        tab.panel_stretch.set_state({"bp_val": 0.02, "mtf_val": 0.22, "contrast_val": 20.0})
        tab.contrast_val = 0.20
        tab.panel_color_wb.sat_sky_val = 1.25

        # Referencia síncrona CPU
        tab.update_stretch_preview(immediate=True, synchronous=True)
        cpu_ref = tab._last_rendered_preview.copy()

        # Ruta WGPU Fit residente en UI (synchronous=False, image >= 1 MP)
        tab.update_stretch_preview(immediate=True, synchronous=False)
        assert tab._wgpu_resident_id is not None, "WGPU cayó silenciosamente a CPU sin probar paridad real"
        gpu_out = tab._last_rendered_preview.copy()
        if gpu_out.dtype == np.uint8:
            gpu_out = gpu_out.astype(np.float32) * (1.0 / 255.0)

        assert cpu_ref.shape == gpu_out.shape
        assert np.isfinite(gpu_out).all()
        diff = np.abs(cpu_ref - gpu_out)
        mae = float(np.mean(diff))
        p99 = float(np.percentile(diff, 99.0))
        assert mae < 0.005 and p99 < 0.02, f"Divergencia básica CPU vs GPU Fit en UI: MAE={mae:.5f}, p99={p99:.5f}"
    finally:
        tab.clear_session()
        tab.close()



def test_ui_apply_preset_on_stretched_image_no_spurious_auto_mtf(qapp):
    from core.developer_presets import get_builtin_presets
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=128, w=128)
        tab.panel_stretch.set_state({"bp_val": 0.03, "mtf_val": 0.25})
        tab.bp_val = 0.03
        tab.mtf_val = 0.25

        auto_mtf_calls = []
        orig_auto = tab.apply_auto_mtf

        def _spy_auto_mtf():
            auto_mtf_calls.append(True)
            return orig_auto()

        tab.apply_auto_mtf = _spy_auto_mtf
        preset = get_builtin_presets()[1]
        tab.apply_preset(preset, intensity_pct=100.0, auto_horizon=False)

        assert len(auto_mtf_calls) == 0, "No debe invocarse apply_auto_mtf() cuando mtf_val=0.25 y bp_val=0.03"
    finally:
        tab.clear_session()
        tab.close()



@pytest.mark.gpu
def test_ui_clear_session_releases_wgpu_pool(qapp):
    from core.gpu_backend import get_wgpu_pool_stats, is_wgpu_available
    from gui.tab_developer import DeveloperTab

    if not is_wgpu_available():
        pytest.skip("Adaptador hardware WGPU no disponible")

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=1024, w=1024)
        tab.update_stretch_preview(immediate=True, synchronous=False)
        assert tab._wgpu_resident_id is not None

        tab.clear_session()
        stats = get_wgpu_pool_stats()
        assert tab._wgpu_resident_id is None
        assert stats.get("pooled_bytes", 0) == 0, f"Pool VRAM retenido tras clear_session(): {stats}"
    finally:
        tab.close()


@pytest.mark.gpu
def test_ui_gnd_edge_shift_gpu_vs_cpu_parity(qapp):
    from core.gpu_backend import is_wgpu_available
    from gui.tab_developer import DeveloperTab

    if not is_wgpu_available():
        pytest.skip("Adaptador hardware WGPU no disponible")

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=1024, w=1024, with_mask=True)
        tab.panel_ground_sky.set_state({"gnd_ev_val": 150, "gnd_edge_shift_val": 0})
        tab.gnd_ev_val = 1.5
        tab.gnd_edge_shift_val = 0
        tab.update_stretch_preview(immediate=True, synchronous=True)
        cpu_no_shift = tab._last_rendered_preview.copy()

        tab.panel_ground_sky.set_state({"gnd_ev_val": 150, "gnd_edge_shift_val": 15})
        tab.gnd_ev_val = 1.5
        tab.gnd_edge_shift_val = 15

        tab.update_stretch_preview(immediate=True, synchronous=True)
        cpu_ref = tab._last_rendered_preview.copy()
        assert float(np.max(np.abs(cpu_ref - cpu_no_shift))) > 0.05, "gnd_edge_shift_val=15 no tuvo efecto en CPU"

        tab.update_stretch_preview(immediate=True, synchronous=False)
        assert tab._wgpu_resident_id is not None, "WGPU cayó silenciosamente a CPU sin probar paridad real"
        gpu_out = tab._last_rendered_preview.copy()
        if gpu_out.dtype == np.uint8:
            gpu_out = gpu_out.astype(np.float32) * (1.0 / 255.0)

        diff = float(np.max(np.abs(cpu_ref - gpu_out)))
        assert diff < 0.05, f"GPU ignoró gnd_edge_shift_val: max_diff={diff:.4f}"
    finally:
        tab.clear_session()
        tab.close()



def test_ui_export_image_preserves_existing_file_on_worker_error(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "existing_export.tif")
        sentinel = b"EXISTING_VALID_TIFF_DATA"
        with open(out_path, "wb") as f:
            f.write(sentinel)

        try:
            _load_synthetic_image_in_tab(tab, h=96, w=96)
            with (
                patch.object(QFileDialog, "getSaveFileName", return_value=(out_path, "TIFF 16-bit (*.tif *.tiff)")),
                patch.object(QMessageBox, "critical", return_value=QMessageBox.Ok),
                patch("gui.developer.io_project_manager._execute_export_job", side_effect=RuntimeError("Fallo simulado de disco")),
            ):
                tab.export_image()
                assert _wait_until(qapp, lambda: getattr(tab, "_export_worker", None) is None, timeout_ms=5000)

            assert os.path.isfile(out_path), "El archivo previo en disco fue destruido pese al error de exportación"
            with open(out_path, "rb") as f:
                assert f.read() == sentinel
        finally:
            tab.clear_session()
            tab.close()


def test_ui_milestone_graded_sig_matches_developer_state(qapp):
    from gui.developer.developer_state import DeveloperState
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=128, w=128)
        tab.panel_stretch.set_state({"contrast_val": 25.0})
        tab.contrast_val = 0.25
        tab.update_stretch_preview(immediate=True, synchronous=True)

        state = DeveloperState.from_dict(tab._capture_state(include_mask_layers=False))
        # El índice 2 de _cache_ms_graded_sig / cur_graded_sig es contrast_starless_val y el 3 contrast_val (-100..100)
        assert tab._cache_ms_graded_sig is not None
        assert tab._cache_ms_graded_sig[3] == int(state.contrast_val), (
            f"Firma desalineada: {tab._cache_ms_graded_sig[3]} != {int(state.contrast_val)}"
        )
    finally:
        tab.clear_session()
        tab.close()



def test_ui_apply_preset_on_linear_image_applies_and_keeps_auto_mtf(qapp):
    """Hallazgo #8 (P1): en toma lineal (mtf=0.5, bp=0.0) Auto-MTF se aplica y no se revierte al restaurar."""
    from core.developer_presets import DeveloperPreset
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=128, w=128)
        tab.panel_stretch.set_state({"stretch_mode": "mtf", "bp_val": 0.0, "mtf_val": 0.5})
        preset = DeveloperPreset(
            id="test_linear_automtf",
            name="Test AutoMTF",
            category="test",
            description="",
            auto_mtf=True,
            params={"vibrance_val": 15},
        )
        tab.apply_preset(preset, intensity_pct=100.0, auto_horizon=False)
        st = tab.panel_stretch.get_state()
        assert st["mtf_val"] < 0.45, f"Auto-MTF fue revertido tras apply_preset: {st}"

        tab.undo()
        st_undo = tab.panel_stretch.get_state()
        assert abs(st_undo["mtf_val"] - 0.5) < 1e-4
    finally:
        tab.clear_session()
        tab.close()



def test_ui_export_web_image_thread_safe_and_async_meta_isolated(qapp):
    """Hallazgo #9 (P1): Exportación Web usa snapshot inmutable en QThread y Fit/Zoom no mezclan metadatos."""
    from PySide6.QtCore import QThread, Signal
    from gui.tab_developer import DeveloperTab

    class _RunWorker(QThread):
        done = Signal(object)

        def __init__(self, fn):
            super().__init__()
            self._fn = fn
            self.err = None

        def run(self):
            try:
                self.done.emit(self._fn())
            except Exception as exc:
                self.err = exc
                self.done.emit(None)

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=192, w=256)
        tab.is_zoomed_100 = True
        tab._zoom_crop_rect = (16, 16, 144, 144)
        sentinel_crop = tab._zoom_crop_rect

        captured = {}

        class _FakeWebDlg:
            def __init__(self, *, render_fn=None, initial_dimensions=None, **kwargs):
                captured["dims"] = initial_dimensions
                captured["render_fn"] = render_fn

            def exec(self):
                worker = _RunWorker(captured["render_fn"])
                res_box = []
                worker.done.connect(res_box.append)
                worker.start()
                assert _wait_until(qapp, lambda: len(res_box) > 0, timeout_ms=5000)
                worker.wait()
                assert worker.err is None, f"Excepción en worker de Exportación Web: {worker.err}"
                captured["output"] = res_box[0]

        with patch("gui.dialog_web_export.WebExportDialog", _FakeWebDlg):
            tab.export_web_image()

        assert captured["dims"] == (256, 192)
        out = captured["output"]
        assert out is not None and out.shape == (192, 256, 3)
        assert np.isfinite(out).all()
        assert tab._zoom_crop_rect == sentinel_crop

        # Entrega tardía de Fit cuando UI ya está en Zoom 1:1 no debe corromper el preview actual
        tab.is_zoomed_100 = True
        stale_fit = np.zeros((64, 64, 3), dtype=np.float32)
        current_zoom = np.full((128, 128, 3), 0.42, dtype=np.float32)
        tab._last_rendered_preview = current_zoom
        tab._async_meta_by_req = {
            101: (
                (None, None, None, None, None, None, False, False, None, None, False, None, None),
                stale_fit,
            ),
            102: (
                (None, None, None, None, None, None, True, False, None, None, False, sentinel_crop, None),
                current_zoom,
            ),
        }
        tab._on_async_preview_ready(101, (stale_fit, None, None, None, None, None, None))
        assert tab._last_rendered_preview is current_zoom
        assert 101 not in tab._async_meta_by_req and 102 in tab._async_meta_by_req
    finally:
        tab.clear_session()
        tab.close()


def test_ui_web_export_dialog_real_interaction_and_cancel(qapp, tmp_path):
    """Ejercita WebExportDialog real: render asíncrono, formatos, estimación, exportación y cancelación."""
    import threading
    from PySide6.QtWidgets import QDialog
    from gui.dialog_web_export import WebExportDialog

    img = np.full((128, 160, 3), 0.25, dtype=np.float32)
    dlg = WebExportDialog(
        render_fn=lambda: img,
        initial_dimensions=(160, 128),
        default_filename="astro_test",
    )
    try:
        assert dlg.btn_export.isEnabled() is False
        assert _wait_until(qapp, lambda: dlg._base_8bit is not None and dlg.btn_export.isEnabled(), timeout_ms=5000)
        assert dlg._base_8bit.shape == (128, 160, 3)

        # Cambiar preset a Original y formato a WEBP y forzar estimación de tamaño
        dlg.combo_preset.setCurrentIndex(0)
        dlg.combo_format.setCurrentIndex(1)  # WEBP
        dlg._update_size_estimate()
        assert "KB" in dlg.lbl_estimate.text() or "MB" in dlg.lbl_estimate.text()
        assert "160 × 128 px" in dlg.lbl_estimate.text()

        out_path = str(tmp_path / "web_out.webp")
        with patch("gui.dialog_web_export.QFileDialog.getSaveFileName", return_value=(out_path, "WebP (*.webp)")):
            dlg._on_export_clicked()

        assert os.path.isfile(out_path) and os.path.getsize(out_path) > 0
        assert dlg.result() == QDialog.DialogCode.Accepted
    finally:
        if dlg._worker and dlg._worker.isRunning():
            dlg._worker.wait(2000)
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()

    # Cancelar diálogo mientras el worker sigue renderizando
    gate = threading.Event()
    dlg2 = WebExportDialog(
        render_fn=lambda: (gate.wait(2.0), img)[1],
        initial_dimensions=(160, 128),
    )
    try:
        assert _wait_until(qapp, lambda: dlg2._worker is not None and dlg2._worker.isRunning(), timeout_ms=2000)
        dlg2.reject()
        assert dlg2._worker._is_cancelled is True
        gate.set()
        dlg2._worker.wait(2000)
    finally:
        gate.set()
        if dlg2._worker and dlg2._worker.isRunning():
            dlg2._worker.wait(2000)
        dlg2.close()
        dlg2.deleteLater()
        qapp.processEvents()


def test_ui_web_export_dialog_binning_presets(qapp):
    """Presets 50% y 25% usan binning exacto 2x2 y 4x4 sin interpolación cruzada."""
    from gui.dialog_web_export import WebExportDialog

    # Imagen uint8 impar (17x13) con bloques 4x4 distinguibles y borde derecho/inferior distinto
    buf = np.zeros((13, 17, 3), dtype=np.uint8)
    buf[0:4, 0:4] = [40, 80, 120]
    buf[0:2, 4:6] = [200, 100, 50]
    buf[12, :] = 255
    buf[:, 16] = 255

    dlg = WebExportDialog(image_buffer=buf, default_filename="bin_test")
    try:
        assert dlg.combo_preset.currentData() == 2048
        assert dlg.combo_preset.itemData(0) == "orig"
        dlg.combo_sharpen.setCurrentIndex(0)  # Sin enfoque para verificar píxeles exactos

        idx_50 = dlg.combo_preset.findData("bin_2")
        assert idx_50 >= 0
        dlg.combo_preset.setCurrentIndex(idx_50)
        assert (dlg.spin_width.value(), dlg.spin_height.value()) == (8, 6)
        out_50 = np.asarray(dlg._prepare_pil_image())
        assert out_50.shape == (6, 8, 3)
        assert tuple(out_50[0, 0]) == (40, 80, 120)
        assert tuple(out_50[0, 2]) == (200, 100, 50)
        assert tuple(out_50[5, 7]) == (0, 0, 0)

        idx_25 = dlg.combo_preset.findData("bin_4")
        assert idx_25 >= 0
        dlg.combo_preset.setCurrentIndex(idx_25)
        assert (dlg.spin_width.value(), dlg.spin_height.value()) == (4, 3)
        out_25 = np.asarray(dlg._prepare_pil_image())
        assert out_25.shape == (3, 4, 3)
        assert tuple(out_25[0, 0]) == (40, 80, 120)
        # El bloque [0:4, 4:8] solo tiene [200,100,50] en los 4 píxeles superiores-izquierdos (1/4 del bloque -> 12.5 redondeado a 13)
        assert tuple(out_25[0, 1]) == (50, 25, 13)
        assert tuple(out_25[2, 3]) == (0, 0, 0)
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_ui_web_export_comparative_split_and_carousel(qapp, tmp_path):
    """WebExportDialog soporta comparativa 50/50 vertical/horizontal y carrusel de 2 imágenes."""
    from PIL import Image
    from PySide6.QtWidgets import QDialog
    from gui.dialog_web_export import WebExportDialog

    before_buf = np.zeros((40, 60, 3), dtype=np.uint8)
    before_buf[:, :, 0] = 200  # Rojo = Antes
    after_buf = np.zeros((40, 60, 3), dtype=np.uint8)
    after_buf[:, :, 2] = 200   # Azul = Después

    dlg = WebExportDialog(
        image_buffer=after_buf,
        default_filename="cmp_test",
        compare_variants={
            "sky_annotations": {
                "label": "Foto limpia vs Anotaciones",
                "before": lambda: before_buf,
                "after": None,
                "suffixes": ("_1_limpia", "_2_anotada"),
            }
        },
    )
    try:
        dlg.combo_preset.setCurrentIndex(0)  # Original (60x40)
        dlg.combo_sharpen.setCurrentIndex(0)
        dlg.chk_split_divider.setChecked(False)

        # 1) Split 50/50 Vertical
        idx_sv = dlg.combo_compare_mode.findData("split_v")
        dlg.combo_compare_mode.setCurrentIndex(idx_sv)
        assert _wait_until(qapp, lambda: dlg._is_compare_ready() and dlg.btn_export.isEnabled(), timeout_ms=4000)
        split_v = np.asarray(dlg._prepare_pil_image())
        assert split_v.shape == (40, 60, 3)
        assert tuple(split_v[20, 10]) == (200, 0, 0)
        assert tuple(split_v[20, 50]) == (0, 0, 200)

        # 2) Split 50/50 Horizontal con línea divisoria
        dlg.chk_split_divider.setChecked(True)
        idx_sh = dlg.combo_compare_mode.findData("split_h")
        dlg.combo_compare_mode.setCurrentIndex(idx_sh)
        split_h = np.asarray(dlg._prepare_pil_image())
        assert tuple(split_h[5, 30]) == (200, 0, 0)
        assert tuple(split_h[35, 30]) == (0, 0, 200)
        assert int(split_h[20, 30, 1]) > 100  # Divisor claro en el centro

        # 3) Carrusel de 2 imágenes (exporta 2 archivos con sufijos)
        idx_car = dlg.combo_compare_mode.findData("carousel")
        dlg.combo_compare_mode.setCurrentIndex(idx_car)
        dlg.combo_format.setCurrentIndex(2)  # PNG sin pérdidas para validar píxeles
        dlg._update_size_estimate()
        assert "+" in dlg.lbl_estimate.text()

        out_base = str(tmp_path / "mivideo.png")
        with patch("gui.dialog_web_export.QFileDialog.getSaveFileName", return_value=(out_base, "PNG (*.png)")):
            dlg._on_export_clicked()

        assert dlg.result() == QDialog.DialogCode.Accepted
        p1 = tmp_path / "mivideo_1_limpia.png"
        p2 = tmp_path / "mivideo_2_anotada.png"
        assert p1.is_file() and p2.is_file()
        assert tuple(np.asarray(Image.open(p1))[0, 0]) == (200, 0, 0)
        assert tuple(np.asarray(Image.open(p2))[0, 0]) == (0, 0, 200)
    finally:
        if dlg._compare_worker and dlg._compare_worker.isRunning():
            dlg._compare_worker.wait(2000)
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_ui_developer_web_export_passes_compare_variants(qapp):
    """DeveloperTab.export_web_image expone Base lineal vs Revelado y Limpia vs Anotaciones."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    captured = {}

    class _FakeWebDlg:
        def __init__(self, *args, **kwargs):
            captured["kwargs"] = kwargs

        def exec(self):
            return 0

    try:
        tab.image_32bit = np.full((32, 48, 3), 0.15, dtype=np.float32)
        annot_rgb = np.zeros((32, 48, 3), dtype=np.float32)
        annot_rgb[:, :, 1] = 1.0
        annot_alpha = np.full((32, 48), 0.5, dtype=np.float32)
        layer = tab.mask_layers_widget.add_raster_layer(
            name="Constelaciones y Estrellas",
            image_data=annot_rgb,
            blend_mode="normal",
            opacity=0.9,
        )
        layer.set_brush_mask(annot_alpha)

        with patch("gui.dialog_web_export.WebExportDialog", _FakeWebDlg):
            tab.export_web_image()

        variants = captured["kwargs"]["compare_variants"]
        assert "linear_vs_dev" in variants
        assert "sky_annotations" in variants
        clean_res = variants["sky_annotations"]["before"]()
        assert clean_res is not None and clean_res.shape == (32, 48, 3)
        before_lin = variants["linear_vs_dev"]["before"]()
        assert before_lin is not None and before_lin.shape == (32, 48, 3)
    finally:
        tab.clear_session()
        tab.close()


def test_ui_load_project_cancel_dialog_leaves_state_intact(qapp, tmp_path):
    """Cancelar QProgressDialog durante load_project aborta limpio sin pisar la imagen actual."""
    import threading
    import tifffile
    import core.project_io as project_io_mod
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QProgressDialog, QPushButton
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        img_path = str(tmp_path / "cancel_base.tif")
        proj_path = str(tmp_path / "cancel_proj.devloom")
        tifffile.imwrite(img_path, np.full((48, 64, 3), 12000, dtype=np.uint16))
        tab.load_image_direct(img_path, auto_stretch=False)
        assert tab._do_save_project(proj_path) is True

        sentinel = np.full((32, 32, 3), 0.77, dtype=np.float32)
        tab.image_32bit = sentinel
        tab._generate_preview_proxy()

        orig_load = project_io_mod.load_devloom_project
        cancel_triggered = threading.Event()
        stop_polling = threading.Event()

        def _trigger_ui_cancel():
            if stop_polling.is_set():
                return
            for w in qapp.topLevelWidgets():
                if (
                    isinstance(w, QProgressDialog)
                    and w.isVisible()
                    and w.parent() is tab
                    and w.windowTitle() == "Cargar Proyecto AstroLoom"
                ):
                    btn_cancel = w.findChild(QPushButton)
                    if btn_cancel is not None:
                        btn_cancel.click()
                    else:
                        w.cancel()
                    cancel_triggered.set()
                    return
            QTimer.singleShot(10, _trigger_ui_cancel)

        def _slow_load(fp, progress_callback=None, **kwargs):
            cancel_triggered.wait(timeout=2.0)
            return orig_load(fp, progress_callback=progress_callback, **kwargs)

        QTimer.singleShot(10, _trigger_ui_cancel)
        with patch("core.project_io.load_devloom_project", side_effect=_slow_load):
            ok = tab.load_project(proj_path)
        stop_polling.set()

        assert cancel_triggered.is_set(), "El diálogo de progreso no llegó a cancelarse en el hilo UI"
        assert ok is False
        assert tab._is_loading_project is False
        assert getattr(tab, "_load_worker", None) is None
        assert tab.image_32bit is sentinel
    finally:
        tab.clear_session()
        tab.close()
        tab.deleteLater()
        qapp.processEvents()


def test_ui_main_window_close_event_unsaved_changes_cancel_vs_discard(qapp):
    """MainWindow.closeEvent respeta Cancelar y limpia temporizadores al Descartar cambios."""
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox
    from gui.main_window import MainWindow

    win = MainWindow()
    try:
        win.tab_widget.setCurrentIndex(1)
        qapp.processEvents()
        dev = win._loaded_tabs.get(1)
        assert dev is not None

        _load_synthetic_image_in_tab(dev, h=64, w=64)
        dev._is_dirty = True

        # 1. Usuario cancela el cierre -> event.ignore() y timer sigue activo
        ev_cancel = QCloseEvent()
        with patch("gui.developer.history_presets.QMessageBox.question", return_value=QMessageBox.StandardButton.Cancel):
            win.closeEvent(ev_cancel)
        assert ev_cancel.isAccepted() is False
        assert win._timer_ram.isActive() is True

        # 2. Usuario descarta cambios -> event.accept() y timer se detiene
        ev_discard = QCloseEvent()
        with patch("gui.developer.history_presets.QMessageBox.question", return_value=QMessageBox.StandardButton.Discard):
            win.closeEvent(ev_discard)
        assert ev_discard.isAccepted() is True
        assert win._timer_ram.isActive() is False
        dev._is_dirty = False
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_ui_c1_reentrancy_guards_and_text_focus_shortcuts(qapp):
    """Verifica guardas anti-reentrada en C1 y bloqueo de atajos J/Y cuando hay foco en QSpinBox."""
    from PySide6.QtCore import QRectF
    from PySide6.QtWidgets import QSpinBox
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=64, w=64)

        # 1. Anti-reentrada en start_astro_reveal y _apply_crop
        tab._is_running_astro_reveal = True
        with patch("gui.developer.ai_workers_controller.auto_detect_sky_mask", side_effect=AssertionError("Reentrada no bloqueada")):
            tab.start_astro_reveal()
        tab._is_running_astro_reveal = False

        tab._is_cropping = True
        tab.canvas.crop_rect_norm = QRectF(0.1, 0.1, 0.8, 0.8)
        with patch("cv2.warpAffine", side_effect=AssertionError("Reentrada crop no bloqueada")):
            tab._apply_crop()
        tab._is_cropping = False

        # 2. Atajos J (clipping) e Y (split view) ignorados cuando un QSpinBox tiene foco
        spin = QSpinBox(tab)
        tab.show()
        spin.show()
        spin.setFocus()
        qapp.processEvents()

        assert hasattr(tab, "btn_split_view")
        split_before = tab.btn_split_view.isChecked()
        with patch.object(tab.curve_widget, "toggle_both_clipping") as spy_clip:
            tab._on_toggle_clipping_shortcut()
            tab._on_toggle_split_shortcut()
            spy_clip.assert_not_called()
        assert tab.btn_split_view.isChecked() == split_before

        # Al devolver el foco al lienzo, los atajos sí actúan
        tab.canvas.setFocus()
        qapp.processEvents()
        with patch.object(tab.curve_widget, "toggle_both_clipping") as spy_clip:
            tab._on_toggle_clipping_shortcut()
            spy_clip.assert_called_once()
        tab._on_toggle_split_shortcut()
        assert tab.btn_split_view.isChecked() != split_before
    finally:
        tab.clear_session()
        tab.close()
        tab.deleteLater()
        qapp.processEvents()

