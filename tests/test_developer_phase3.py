"""Pruebas de paralelización (PSD compartida, Deconv RGB en Rust y micro-lotes ONNX) para el Bloque 3."""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import astroloom_rs
from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve
from gui.developer.developer_state import DeveloperState


def test_3_rgb_deconv_reuses_fft_plan_and_matches_per_channel():
    assert hasattr(astroloom_rs, "richardson_lucy_deconv_rgb_rs")
    rng = np.random.default_rng(71)
    img = rng.uniform(0.05, 0.8, (96, 96, 3)).astype(np.float32)
    psf = generate_moffat_psf(fwhm=3.0)

    prog = []
    out_rgb = richardson_lucy_deconvolve(
        img,
        psf,
        iterations=6,
        deringing=0.01,
        damping=0.0,
        luminance_only=False,
        progress_callback=lambda pct, msg: prog.append((pct, msg)),
        abort_flag=lambda: False,
    )
    assert len(prog) == 9  # 3 canales x (2, 4, 6)

    ref_channels = [
        richardson_lucy_deconvolve(
            img[:, :, ch],
            psf,
            iterations=6,
            deringing=0.01,
            damping=0.0,
            luminance_only=True,
        )
        for ch in range(3)
    ]
    ref_rgb = np.stack(ref_channels, axis=2)
    assert np.allclose(out_rgb, ref_rgb, atol=1e-6)

    # Con damping > 0 usando mismo noise_threshold_sq, RGB Rust coincide con 2D Rust canal a canal
    out_damp = astroloom_rs.richardson_lucy_deconv_rgb_rs(img, psf, iterations=4, noise_threshold_sq=1e-5)
    ref_damp = np.stack(
        [
            astroloom_rs.richardson_lucy_deconv_rs(img[:, :, ch], psf, iterations=4, noise_threshold_sq=1e-5)
            for ch in range(3)
        ],
        axis=2,
    )
    assert np.allclose(out_damp, ref_damp, atol=1e-6)

    calls = [0]

    def _abort_mid():
        calls[0] += 1
        return calls[0] >= 3

    with pytest.raises(InterruptedError):
        richardson_lucy_deconvolve(img, psf, iterations=6, luminance_only=False, abort_flag=_abort_mid)


def test_3_psd_export_shares_starless_and_spatial_milestone(tmp_path):
    import gui.developer.io_project_manager as iopm

    h, w = 64, 80
    rng = np.random.default_rng(83)
    sl = rng.uniform(0.05, 0.35, (h, w, 3)).astype(np.float32)
    st = rng.uniform(0.0, 0.15, (h, w, 3)).astype(np.float32)
    base = np.clip(sl + st, 0.0, 1.0).astype(np.float32)

    psd_path = str(tmp_path / "shared_export.psd")
    job = {
        "path": psd_path,
        "ext": ".psd",
        "selected_filter": "Photoshop por Capas (*.psd)",
        "image_32bit": base,
        "image_starless": sl,
        "image_stars": st,
        "current_mask": None,
        "view_layer_mode": 0,
        "has_image_layers": True,
        "cached_starless_ai": None,
        "starless_ai_enabled": False,
        "starless_params": {
            "denoise_strength": 0.0,
            "denoise_color_strength": 0.5,
            "denoise_masking": 0.5,
            "clarity_starless_val": 0.2,
            "texture_clarity_starless_val": 0.0,
            "dehaze_starless_val": 0.0,
            "multiescala_estructura": 0.0,
            "multiescala_fondo": 0.0,
            "orton_strength": 0.0,
            "orton_radius": 40.0,
            "orton_threshold": 0.05,
            "orton_tint_type": "warm_gold",
            "orton_custom_tint": (1.0, 0.85, 0.55),
            "orton_tint_strength": 0.5,
            "orton_mode": "screen",
        },
        "star_intensity": 1.0,
        "state": DeveloperState(bp_val=0.0, mtf_val=0.2),
        "mask_layers": None,
        "curve_luts": {},
        "psf_kernel": None,
        "cached_ground_ai": None,
        "target_cs": "srgb",
        "st_params": {"stretch_mode": "mtf", "mtf_val": 0.2},
        "star_diff_params": {
            "strength": 0.0,
            "radius": 20.0,
            "threshold": 0.45,
            "color_boost": 0.5,
            "mode": "screen",
        },
        "stars_layer": None,
    }

    orig_sl = iopm.process_starless_base_array
    orig_pipe = iopm.apply_developer_pipeline
    sl_calls = []
    precomputed_spt_flags = []

    def _spy_sl(*args, **kwargs):
        sl_calls.append(1)
        return orig_sl(*args, **kwargs)

    def _spy_pipe(*args, **kwargs):
        precomputed_spt_flags.append(kwargs.get("precomputed_spatial_base") is not None)
        return orig_pipe(*args, **kwargs)

    with patch("gui.developer.io_project_manager.process_starless_base_array", side_effect=_spy_sl), \
         patch("gui.developer.io_project_manager.apply_developer_pipeline", side_effect=_spy_pipe):
        desc, _, _ = iopm._execute_export_job(job, lambda p, m: None)

    assert "PSD" in desc
    assert os.path.isfile(psd_path) and os.path.getsize(psd_path) > 0
    # process_starless_base_array solo se calcula UNA vez (reutilizado en _render_starless)
    assert len(sl_calls) == 1
    # _render_starless reutiliza shared_spatial de la composición principal
    assert any(precomputed_spt_flags)


def test_3_onnx_micro_batch_and_fallback_in_starnet_and_nafnet(tmp_path):
    import core.starnet_onnx as sn
    import core.ai_denoise as aid

    # 1. StarNet v2 micro-batching (batch_size=4) y fallback automático a batch=1 si falla >1
    img_sn = np.full((900, 900, 3), 0.25, dtype=np.float32)  # >= 4 bloques de 512x512

    fake_inp = MagicMock()
    fake_inp.shape = [None, 512, 512, 3]
    seen_batches = []

    class _DynamicBatchSess:
        def get_inputs(self):
            return [fake_inp]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out, feed):
            arr = next(iter(feed.values()))
            seen_batches.append(arr.shape[0])
            return [arr * 0.8]

    dummy_model = tmp_path / "starnet2.onnx"
    dummy_model.write_bytes(b"mock")

    with patch("core.starnet_onnx._create_inference_session", return_value=_DynamicBatchSess()):
        sl, st = sn.run_starnet_onnx(img_sn, model_path=str(dummy_model))
    assert sl.shape == img_sn.shape and st.shape == img_sn.shape
    assert any(b > 1 for b in seen_batches) and max(seen_batches) <= 4

    # Simular modelo que rechaza batch > 1 en runtime -> debe degradar a batch=1 sin fallar
    seen_fb = []

    class _RejectBatchSess:
        def get_inputs(self):
            return [fake_inp]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out, feed):
            arr = next(iter(feed.values()))
            seen_fb.append(arr.shape[0])
            if arr.shape[0] > 1:
                raise RuntimeError("Batch size must be 1")
            return [arr * 0.9]

    with patch("core.starnet_onnx._create_inference_session", return_value=_RejectBatchSess()):
        sl2, _ = sn.run_starnet_onnx(img_sn, model_path=str(dummy_model))
    assert sl2.shape == img_sn.shape
    assert seen_fb[0] > 1 and seen_fb[-1] == 1

    # 2. NAFNet tiled inference: batch_size=4 + solapamiento Hann iguala a batch_size=1
    img_nf = np.random.default_rng(12).uniform(0.1, 0.6, (700, 700, 3)).astype(np.float32)
    nf_inp = MagicMock()
    nf_inp.name = "input"
    nf_inp.shape = [None, 3, 512, 512]
    nf_out = MagicMock()
    nf_out.name = "output"
    nf_batches = []

    class _NafSess:
        def __init__(self, reject_multi=False):
            self.reject_multi = reject_multi

        def get_inputs(self):
            return [nf_inp]

        def get_outputs(self):
            return [nf_out]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out, feed):
            arr = feed["input"]
            nf_batches.append(arr.shape[0])
            if self.reject_multi and arr.shape[0] > 1:
                raise RuntimeError("Static batch 1 only")
            return [arr * 0.5]

    out_batched = aid._run_single_scale_tiled(img_nf, _NafSess(reject_multi=False), "input", "output", tile_size=512, overlap=64)
    assert any(b > 1 for b in nf_batches)

    nf_batches.clear()
    out_single = aid._run_single_scale_tiled(img_nf, _NafSess(reject_multi=True), "input", "output", tile_size=512, overlap=64)
    assert nf_batches[0] > 1 and nf_batches[-1] == 1
    assert np.allclose(out_batched, out_single, atol=1e-5)
