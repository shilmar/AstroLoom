"""Tests de regresión P2 y P3 (#14, #15, #16)."""
from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import astroloom_rs


def _make_sample_rgb(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(19)
    y = np.linspace(0.05, 0.90, h, dtype=np.float32)[:, None]
    x = np.linspace(0.05, 0.90, w, dtype=np.float32)[None, :]
    img = np.stack(
        [
            0.70 * y + 0.10 * x,
            0.40 * (1.0 - y) + 0.35 * x,
            0.25 * y + 0.55 * (1.0 - x),
        ],
        axis=-1,
    ).astype(np.float32)
    img += rng.uniform(-0.02, 0.02, size=img.shape).astype(np.float32)
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)


@pytest.mark.gpu
def test_p2_14_compose_layers_gpu_vibrance_matches_cpu_rust():
    """#14: compose_layers.wgsl::adjust_sat_vib coincide con apply_layer_adjustments_fused en +vib y -vib."""
    from core.gpu_backend import clear_wgpu_pool, get_wgpu_session, is_wgpu_available

    if not is_wgpu_available():
        pytest.skip("Adaptador hardware WGPU no disponible")

    base = _make_sample_rgb(64, 64)
    mask = np.ones((64, 64), dtype=np.float32)
    sess = get_wgpu_session()
    assert sess is not None
    try:
        for sat, vib in [(1.30, 0.45), (1.30, -0.35), (0.80, -0.40)]:
            cpu_layer = astroloom_rs.apply_layer_adjustments_fused(
                base,
                mask,
                None,
                opacity=1.0,
                exposure=0.0,
                contrast=0.0,
                highlights=0.0,
                shadows=0.0,
                saturation=sat,
                vibrance=vib,
                temp=0.0,
                tint=0.0,
            )
            layer_spec = {
                "top_rgb": None,
                "mask": mask,
                "curve_lut": None,
                "blend_mode": "normal",
                "opacity": 1.0,
                "exposure": 0.0,
                "shadows": 0.0,
                "highlights": 0.0,
                "saturation": sat,
                "vibrance": vib,
                "temp": 0.0,
                "tint": 0.0,
            }
            gpu_layer = sess.compose_layers_gpu(base, [layer_spec])
            mae = float(np.mean(np.abs(cpu_layer - gpu_layer)))
            assert mae < 0.01, f"Divergencia Vibrance WGSL vs Rust (sat={sat}, vib={vib}): MAE={mae:.5f}"
    finally:
        clear_wgpu_pool()


def test_p2_14_mask_layers_fallback_order_and_blend_if():
    """#14: Fallback NumPy respeta orden Saturación->WB->EV y aplica blend_if igual que Rust."""
    from core import mask_layers

    img = _make_sample_rgb(48, 48)
    layer_adj = mask_layers.MaskLayer(
        saturation=1.4,
        temp=0.2,
        exposure=0.3,
        contrast=0.0,
        shadows=0.15,
        highlights=-0.10,
    )
    eff_mask = np.ones((48, 48), dtype=np.float32)

    # 1. Saturación antes que balance de blancos y exposición (coincide con fallback local y Rust)
    pre_out = mask_layers.apply_pre_curve_adjustments(img, layer_adj)
    with patch.object(mask_layers, "HAS_RUST", False):
        fallback_local = mask_layers.apply_local_adjustments_to_image(img, eff_mask, layer_adj)
    assert float(np.max(np.abs(pre_out - fallback_local))) < 1e-4
    rust_local = mask_layers.apply_local_adjustments_to_image(img, eff_mask, layer_adj)
    assert float(np.mean(np.abs(pre_out - rust_local))) < 0.01

    # 2. blend_if en apply_blend_mode sin Rust debe proteger sombras (<0.40) igual que Rust
    layer_bif = mask_layers.MaskLayer(blend_if_under_sh=0.45, blend_if_under_sh_f=0.05)
    top = np.full_like(img, 0.95)
    bif = layer_bif.blend_if_tuple()
    rust_blended = mask_layers.apply_blend_mode(img, top, "normal", eff_mask, blend_if=bif)
    with patch.object(mask_layers, "HAS_RUST", False):
        py_blended = mask_layers.apply_blend_mode(img, top, "normal", eff_mask, blend_if=bif)
    diff = float(np.max(np.abs(rust_blended - py_blended)))
    assert diff < 1e-4, f"Fallback blend_if diverge de Rust: max_diff={diff:.6f}"


def test_p2_14_ghs_estimate_params_matches_linear_hp_knee():
    """#14: estimate_ghs_params incluye hp=0.15 lineal logrando el target_background real."""
    from core.ghs import compute_ghs_lut, estimate_ghs_params

    rng = np.random.default_rng(11)
    # Imagen con sp_eff alcanzable dentro de D in [0.5, 15.0] para target_background=0.18
    img = rng.normal(0.08, 0.025, size=(128, 128, 3)).astype(np.float32)
    img[:10, :10, :] = 0.85
    img = np.clip(img, 0.0, 1.0)

    params = estimate_ghs_params(img, target_background=0.18)
    lut = compute_ghs_lut(
        sp=params["sp"],
        d=params["d"],
        b=params["b"],
        hp=params["hp"],
        lp=params["lp"],
        bp=params["bp"],
    )
    med_in = float(np.median(0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]))
    idx = int(round(med_in * (len(lut) - 1)))
    stretched_med = float(lut[idx])
    assert abs(stretched_med - 0.18) < 0.015, f"Auto-GHS fuera de target_background=0.18: {stretched_med:.4f}"


def test_p2_14_ai_denoise_and_horizon_normalize_uint16(tmp_path):
    """#14: ai_denoise y ai_horizon dividen uint16 por 65535.0 en vez de saturar >1 a 1.0."""
    from core import ai_denoise, ai_horizon

    dummy_model = tmp_path / "model.onnx"
    dummy_model.write_bytes(b"FAKE")

    # Test ai_denoise con imagen uint16 oscura (valores 6553 << 65535) y strength=0 (devuelve base)
    img16 = np.full((32, 32, 3), 6553, dtype=np.uint16)  # ~0.10 en float32
    with patch.object(ai_denoise, "HAS_ONNX", True):
        out_dn = ai_denoise.run_nafnet_tiled_inference(
            img16, model_path=str(dummy_model), strength=0.0, chroma_strength=0.0
        )
    assert out_dn.dtype == np.float32
    assert abs(float(np.mean(out_dn)) - 0.10) < 0.005

    # Test ai_horizon comprobando que net_in normaliza uint16 por 65535.0 antes de ImageNet
    captured_inputs = []

    class _FakeInput:
        name = "input"

    class _FakeSess:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feed):
            captured_inputs.append(feed["input"])
            return [np.full((1, 1, 320, 320), 0.5, dtype=np.float32)]

    with patch("core.onnx_runtime.create_inference_session", return_value=_FakeSess()):
        ai_horizon.detect_sky_mask_ai(img16, model_path=str(dummy_model))
    # Valor esperado sin dividir por 65535 habría sido (1.0 - 0.485)/0.229 = +2.25; normalizado 0.10 da < 0
    assert captured_inputs and float(captured_inputs[0][0, 0, 0, 0]) < -1.0


@pytest.mark.perf
def test_p2_15_caches_bounded_gpu_lock_and_worker_cancel(tmp_path):
    """#15: _WGPU_STATE_LOCK, cotas LRU en _SOLVE_CACHE/_GRID_CACHE, EclipseWorker sin wait y StarNet parent/one-shot."""
    from PySide6.QtWidgets import QApplication
    from core import gpu_backend, lens_profiles, plate_solver
    from gui.eclipse_worker import EclipseWorker

    # 1. Cota LRU en _SOLVE_CACHE
    plate_solver._SOLVE_CACHE.clear()
    for i in range(plate_solver._MAX_SOLVE_CACHE + 25):
        plate_solver._solve_cache_put((f"f_{i}", 1.0, "cat", 0), None)
    assert len(plate_solver._SOLVE_CACHE) == plate_solver._MAX_SOLVE_CACHE

    # 2. Cota LRU en _GRID_CACHE (con mock ligero del constructor Grid)
    lens_profiles._GRID_CACHE.clear()
    with patch.object(astroloom_rs, "LensRemapGrid", side_effect=lambda *a, **kw: object()):
        for i in range(lens_profiles._MAX_GRID_CACHE + 10):
            lens_profiles.get_or_build_lens_grid(100 + i, 100, {"k1": 0.0})
    assert len(lens_profiles._GRID_CACHE) == lens_profiles._MAX_GRID_CACHE
    lens_profiles._GRID_CACHE.clear()

    # 3. _WGPU_STATE_LOCK presente bajo concurrencia ligera
    assert hasattr(gpu_backend, "_WGPU_STATE_LOCK")
    errs = []

    def _probe():
        try:
            gpu_backend.get_wgpu_pool_stats()
        except Exception as e:
            errs.append(e)

    ts = [threading.Thread(target=_probe) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=2.0)
    assert not errs

    # 4. EclipseWorker no bloquea shutdown(wait=True) al cancelar si una tarea tarda
    #    (tanto en fase 2 multi-worker como en fase 1 cuando ref_idx es oscura y busca ancla)
    for fill_val in (0.2, 0.0):
        block_ev = threading.Event()
        w = EclipseWorker(
            "batch_detect",
            {"files": ["a.tif", "b.tif", "c.tif"], "ref_idx": 0, "mode": "solar", "max_workers": 2},
        )

        def _slow_load(path, _ev=block_ev, _val=fill_val):
            if path != "a.tif":
                _ev.wait(timeout=3.0)
            return np.full((64, 64, 3), _val, dtype=np.float32)

        try:
            with (
                patch("gui.eclipse_worker.load_image_as_float32", side_effect=_slow_load),
                patch("gui.eclipse_worker.detect_eclipse_disk", return_value=(32.0, 32.0, 15.0)),
            ):
                t0 = time.perf_counter()
                w.start()
                time.sleep(0.08)
                w.requestInterruption()
                w.wait(1500)
                elapsed = time.perf_counter() - t0
                assert elapsed < 1.2, f"EclipseWorker bloqueó al cancelar (fill={fill_val}): {elapsed:.2f}s"
        finally:
            block_ev.set()
            w.wait(2000)

    # 5. StarNetWorker recibe parent=tab y on_cancel es one-shot
    app = QApplication.instance() or QApplication([])
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        tab.image_32bit = _make_sample_rgb(64, 64)
        with (
            patch("core.starnet_onnx.is_starnet_onnx_available", return_value=True),
            patch("gui.developer.ai_workers_controller.StarNetWorker") as mock_sn,
        ):
            fake_worker = mock_sn.return_value
            tab.run_starnet()
            assert mock_sn.call_args.kwargs.get("parent") is tab
            # Extraer ambos slots conectados a cancelled / progress.canceled
            cancel_slot = fake_worker.cancelled.connect.call_args[0][0]
            log_calls_before = []
            orig_log = tab.log_message
            tab.log_message = lambda m: log_calls_before.append(m)
            cancel_slot()
            cancel_slot()
            tab.log_message = orig_log
            cancel_msgs = [m for m in log_calls_before if "cancelada" in m.lower()]
            assert len(cancel_msgs) == 1, f"on_cancel ejecutado {len(cancel_msgs)} veces"
    finally:
        tab.clear_session()
        tab.close()
        app.processEvents()


def test_p3_16_milestone_cache_reuses_and_invalidates_mtf_hp(qapp):
    """#16: la caché de milestone graded se reutiliza al mover deconv y key_stretch invalida al cambiar mtf_hp_val."""
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget
    from tests.test_ui_audit_verification import _load_synthetic_image_in_tab

    tab = DeveloperTab()
    try:
        _load_synthetic_image_in_tab(tab, h=128, w=128)
        tab.panel_stretch.set_state({"contrast_val": 25.0, "mtf_val": 0.25, "mtf_hp_val": 0.50})
        tab.contrast_val = 0.25
        tab.panel_starnet.set_state({"contrast_starless_val": -15.0})
        tab.contrast_starless_val = -0.15
        tab.panel_ground_sky.set_state({"gnd_dn_val": 20})
        tab.gnd_denoise_val = 0.20

        tab.update_stretch_preview(immediate=True, synchronous=True)
        ms_img = tab._cache_ms_graded_img
        assert ms_img is not None
        graded_sig_before = tab._cache_ms_graded_sig

        # Al cambiar solo deconvolución, debe reutilizar el milestone graded sin recomputar run_tone_and_contrast_stage
        tone_calls = []
        import gui.developer.pipeline_stages as ps
        orig_tone = ps.run_tone_and_contrast_stage

        def _spy_tone(*args, **kwargs):
            tone_calls.append(True)
            return orig_tone(*args, **kwargs)

        with patch("gui.developer.pipeline_stages.run_tone_and_contrast_stage", side_effect=_spy_tone):
            tab.deconv_iterations = 2
            tab.update_stretch_preview(immediate=True, synchronous=True)

        assert len(tone_calls) == 0, "No debía recalcular etapa de tono al cambiar solo deconvolución"
        assert tab._cache_ms_graded_sig == graded_sig_before

        # Cambiar mtf_hp_val debe invalidar key_stretch y producir un preview con distinta respuesta en altas luces
        prev_out = tab._last_rendered_preview.copy()
        tab.panel_stretch.set_state({"mtf_val": 0.25, "mtf_hp_val": 0.90})
        tab.update_stretch_preview(immediate=True, synchronous=True)
        assert 0.9 in tab._cache_ms_stretch_sig
        assert not np.allclose(prev_out, tab._last_rendered_preview, atol=1e-4)
    finally:
        tab.clear_session()
        close_widget(tab, qapp)
