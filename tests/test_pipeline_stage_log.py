"""Tests for structured per-stage render/export logging (§946)."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline, format_stage_log
from gui.developer.render_engine import RenderMixin


def test_format_stage_log_separates_cpu_gpu_queued_fallback_and_between():
    line = format_stage_log(
        (100, 200),
        "export",
        [("chain", 2.4, "queued"), ("readback", 10.6, "gpu"), ("comp", 3.0, "cpu")],
        20.0,
        gpu_fallback="given up on GPU after 1 attempt (5.0 ms): oom",
        suffix="resident, start=0, chunks=1",
    )
    assert "[Render] 200x100 export" in line
    assert "given up on GPU after 1 attempt (5.0 ms): oom" in line
    assert "chain queued on GPU in 2.4 ms" in line
    assert "readback 10.6 ms on GPU" in line
    assert "comp 3.0 ms on CPU" in line
    assert "between stages 4.0 ms" in line
    assert "total 20.0 ms" in line
    assert "(resident, start=0, chunks=1)" in line

    # Rounding / clock overshoot must never report negative overhead.
    clamped = format_stage_log((10, 10), "preview", [("linear", 12.0, "cpu")], 10.0)
    assert "between stages 0.0 ms" in clamped


def test_apply_developer_pipeline_logs_one_line_with_correct_level(caplog):
    img = np.full((64, 64, 3), 0.1, dtype=np.float32)
    state = DeveloperState()

    with caplog.at_level(logging.DEBUG, logger="AstroLoom.Pipeline"):
        apply_developer_pipeline(img, state, is_preview=False)
    export_records = [r for r in caplog.records if r.name == "AstroLoom.Pipeline"]
    assert len(export_records) == 1
    assert export_records[0].levelno == logging.INFO
    msg = export_records[0].getMessage()
    for token in ("64x64 export", "linear", "stretch", "tone", "spatial", "comp", "on CPU", "between stages", "total"):
        assert token in msg

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="AstroLoom.Pipeline"):
        apply_developer_pipeline(img, state, is_preview=True)
    prev_records = [r for r in caplog.records if r.name == "AstroLoom.Pipeline"]
    assert len(prev_records) == 1
    assert prev_records[0].levelno == logging.DEBUG
    assert "64x64 preview" in prev_records[0].getMessage()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="AstroLoom.Pipeline"):
        apply_developer_pipeline(img, state, is_preview=True)
    assert not [r for r in caplog.records if r.name == "AstroLoom.Pipeline"]


def test_export_gpu_failure_emits_single_combined_line(caplog):
    class _DummyRender(RenderMixin):
        def __init__(self):
            self.image_32bit = np.full((64, 64, 3), 0.1, dtype=np.float32)
            self.image_starless = None
            self.image_stars = None
            self.current_mask = None
            self.preview_proxy = None
            self.is_zoomed_100 = False
            self.view_layer_mode = 0
            self.mask_layers_widget = SimpleNamespace(layers=[], has_image_layers=lambda: False)
            self.curve_widget = SimpleNamespace(get_state=lambda: {}, is_identity=lambda _: True, get_lut=lambda _: None)

        def _capture_state(self, include_mask_layers=False):
            return DeveloperState().to_dict()

        def _buf_ver(self, _name):
            return None

    class _FailingSession:
        def upload_rgb(self, _img, _mask):
            return 1

        def release_image(self, _id):
            pass

        def run_developer_chain(self, _id, config=None):
            raise RuntimeError("simulated device lost")

    dummy = _DummyRender()
    with (
        patch("core.gpu_backend.get_wgpu_session", return_value=_FailingSession()),
        patch("core.gpu_backend.get_wgpu_info", return_value={"max_storage_buffer_binding_size": 128 * 1024 * 1024}),
        patch("core.gpu_backend.disable_wgpu_runtime") as mock_disable,
        caplog.at_level(logging.INFO, logger="AstroLoom.Pipeline"),
    ):
        out = dummy._apply_pipeline_on_image(dummy.image_32bit, is_preview=False, asynchronous=False)

    assert out is not None and out.shape == (64, 64, 3)
    mock_disable.assert_called_once()
    records = [r for r in caplog.records if r.name == "AstroLoom.Pipeline"]
    assert len(records) == 1
    msg = records[0].getMessage()
    assert "given up on GPU after 1 attempt" in msg
    assert "simulated device lost" in msg
    assert "on CPU" in msg
    assert "between stages" in msg


def test_gpu_success_logs_queued_readback_and_respects_is_export(caplog):
    class _DummyRender(RenderMixin):
        def __init__(self):
            self.image_32bit = np.full((64, 64, 3), 0.1, dtype=np.float32)
            self.image_starless = None
            self.view_layer_mode = 0

    class _OkSession:
        def upload_rgb(self, _img, _mask):
            return 1

        def release_image(self, _id):
            pass

        def run_developer_chain(self, img_id, config=None):
            return np.full((64, 64, 3), 0.2, dtype=np.float32)

        def last_chain_timing(self):
            return {
                "mode": "resident",
                "start_stage": 1,
                "chunks": 1,
                "queued_ms": 1.5,
                "readback_ms": 4.2,
                "total_ms": 6.0,
            }

    dummy = _DummyRender()
    state = DeveloperState()
    with (
        patch("core.gpu_backend.get_wgpu_session", return_value=_OkSession()),
        patch("core.gpu_backend.get_wgpu_info", return_value={"max_storage_buffer_binding_size": 128 * 1024 * 1024}),
        caplog.at_level(logging.INFO, logger="AstroLoom.Pipeline"),
    ):
        # Preview with preview_max_dim=None (proxy path) must stay at DEBUG, not INFO.
        out_prev = dummy._try_wgpu_resident_chain(dummy.image_32bit, None, state, None, preview_max_dim=None, is_export=False)
        assert out_prev is not None
        assert not [r for r in caplog.records if r.name == "AstroLoom.Pipeline"]

        out_exp = dummy._try_wgpu_resident_chain(dummy.image_32bit, None, state, None, preview_max_dim=None, is_export=True)
        assert out_exp is not None

    records = [r for r in caplog.records if r.name == "AstroLoom.Pipeline"]
    assert len(records) == 1
    msg = records[0].getMessage()
    assert "64x64 export" in msg
    assert "chain queued on GPU in 1.5 ms" in msg
    assert "readback 4.2 ms on GPU" in msg
    assert "between stages" in msg
    assert "(resident, start=1, chunks=1)" in msg


@pytest.mark.gpu
def test_wgpu_session_reports_last_chain_timing():
    import pytest
    import astroloom_rs

    try:
        sess = astroloom_rs.WgpuSessionRs(vram_budget_mb=256)
    except Exception as exc:
        pytest.skip(f"WGPU unavailable: {exc}")

    # WgpuSessionRs comparte el singleton WgpuEngine del proceso; otro test GPU
    # puede haber poblado last_chain_timing() antes.
    prev = sess.last_chain_timing()
    assert prev is None or isinstance(prev, dict)
    img = np.full((64, 64, 3), 0.1, dtype=np.float32)
    img_id = sess.upload_rgb(img, None)
    try:
        cfg = astroloom_rs.WgpuChainConfig()
        _ = sess.run_developer_chain(img_id, config=cfg)
        timing = sess.last_chain_timing()
    finally:
        sess.release_image(img_id)

    assert timing is not None
    if prev is not None:
        assert timing != prev
    assert timing["mode"] == "resident"
    assert timing["chunks"] == 1
    assert timing["start_stage"] == 0
    assert timing["queued_ms"] >= 0.0
    assert timing["readback_ms"] >= 0.0
    assert timing["total_ms"] >= 0.0
    assert timing["total_ms"] + 1e-3 >= timing["queued_ms"] + timing["readback_ms"]
