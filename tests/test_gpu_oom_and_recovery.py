"""Tests for typed GPU OutOfMemory backoff, retry-once, and UI recovery banner (§851, §887)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import core.gpu_backend as gpu_be
from gui.developer.developer_state import DeveloperState
from gui.developer.render_engine import RenderMixin
from gui.main_window import MainWindow


@pytest.fixture(autouse=True)
def _restore_wgpu_state():
    orig_avail = gpu_be._WGPU_AVAILABLE
    orig_use = gpu_be._USE_GPU
    orig_sess = gpu_be._WGPU_SESSION
    orig_retry = gpu_be._WGPU_RETRY_USED
    orig_backoff = dict(gpu_be._OOM_BACKOFF_ENTRIES)
    gpu_be._OOM_BACKOFF_ENTRIES.clear()
    gpu_be._WGPU_RETRY_USED = False
    try:
        yield
    finally:
        gpu_be._WGPU_AVAILABLE = orig_avail
        gpu_be._USE_GPU = orig_use
        gpu_be._WGPU_SESSION = orig_sess
        gpu_be._WGPU_RETRY_USED = orig_retry
        gpu_be._OOM_BACKOFF_ENTRIES.clear()
        gpu_be._OOM_BACKOFF_ENTRIES.update(orig_backoff)


def test_oom_backoff_doubles_caps_and_isolates_smaller_images():
    now = [100.0]
    with patch("core.gpu_backend.time.monotonic", side_effect=lambda: now[0]):
        assert gpu_be.record_wgpu_oom(10_000_000, "test") == 30.0
        assert gpu_be.is_wgpu_backed_off(10_000_000) is True
        assert gpu_be.is_wgpu_backed_off(24_000_000) is True
        # Smaller images/tiles continue using GPU.
        assert gpu_be.is_wgpu_backed_off(500_000) is False

        assert gpu_be.record_wgpu_oom(10_000_000, "test") == 60.0
        assert gpu_be.record_wgpu_oom(10_000_000, "test") == 120.0
        assert gpu_be.record_wgpu_oom(10_000_000, "test") == 240.0
        assert gpu_be.record_wgpu_oom(10_000_000, "test") == 300.0
        assert gpu_be.record_wgpu_oom(10_000_000, "test") == 300.0

        now[0] += 301.0
        assert gpu_be.is_wgpu_backed_off(10_000_000) is False


def test_handle_wgpu_error_keeps_session_on_oom_and_disables_on_device_loss():
    gpu_be._WGPU_AVAILABLE = True
    gpu_be._USE_GPU = True

    with patch("core.onnx_runtime.notify_gpu_fallback") as mock_notify:
        assert gpu_be.handle_wgpu_error(MemoryError("wgpu OutOfMemory"), pixels=4_000_000, stage="chain") == "oom"
        assert gpu_be.is_wgpu_available() is True
        assert gpu_be.is_wgpu_backed_off(4_000_000) is True
        assert gpu_be.is_wgpu_backed_off(256_000) is False
        mock_notify.assert_not_called()

        assert gpu_be.handle_wgpu_error(RuntimeError("device lost"), pixels=4_000_000, stage="chain") == "disabled"
        assert gpu_be.is_wgpu_available() is False
        mock_notify.assert_called_once()


def test_retry_wgpu_runtime_allows_only_one_retry():
    gpu_be._WGPU_AVAILABLE = False
    gpu_be._USE_GPU = False

    calls = [0]

    def _fake_init(force=False):
        calls[0] += 1
        assert force is True
        gpu_be._WGPU_AVAILABLE = False
        gpu_be._USE_GPU = False

    with patch.object(gpu_be, "_init_gpu_backends", side_effect=_fake_init):
        assert gpu_be.can_retry_wgpu() is True
        assert gpu_be.retry_wgpu_runtime() is False
        assert calls[0] == 1
        assert gpu_be.can_retry_wgpu() is False
        # Second call must not re-probe the driver.
        assert gpu_be.retry_wgpu_runtime() is False
        assert calls[0] == 1


def test_main_window_recovery_banner_single_retry():
    class _StubBtn:
        def __init__(self):
            self.visible = False
            self.tooltip = ""

        def setVisible(self, v):
            self.visible = bool(v)

        def setToolTip(self, t):
            self.tooltip = t

    win = SimpleNamespace(lbl_gpu_fallback=_StubBtn(), btn_retry_gpu=_StubBtn())

    gpu_be._WGPU_AVAILABLE = False
    MainWindow._on_gpu_fallback(win, "device lost")
    assert win.lbl_gpu_fallback.visible is True
    assert win.btn_retry_gpu.visible is True

    # Failed retry hides button and explains fallback stays active.
    with patch("core.gpu_backend.retry_wgpu_runtime", return_value=False):
        MainWindow._on_retry_gpu(win)
    assert win.btn_retry_gpu.visible is False
    assert win.lbl_gpu_fallback.visible is True
    assert "CPU" in win.lbl_gpu_fallback.tooltip

    # Successful retry hides both banner pills.
    win.btn_retry_gpu.setVisible(True)
    with patch("core.gpu_backend.retry_wgpu_runtime", return_value=True):
        MainWindow._on_retry_gpu(win)
    assert win.lbl_gpu_fallback.visible is False
    assert win.btn_retry_gpu.visible is False


def test_render_engine_oom_does_not_disable_gpu_session():
    gpu_be._WGPU_AVAILABLE = True
    gpu_be._USE_GPU = True

    class _DummyRender(RenderMixin):
        def __init__(self):
            self.image_32bit = np.full((64, 64, 3), 0.1, dtype=np.float32)
            self.image_starless = None
            self.view_layer_mode = 0

    class _OomSession:
        def upload_rgb(self, _img, _mask):
            return 1

        def release_image(self, _id):
            pass

        def run_developer_chain(self, _id, config=None):
            raise MemoryError("wgpu OutOfMemory: simulated")

    dummy = _DummyRender()
    failures = []
    with (
        patch("core.gpu_backend.get_wgpu_session", return_value=_OomSession()),
        patch("core.gpu_backend.get_wgpu_info", return_value={"max_storage_buffer_binding_size": 128 * 1024 * 1024}),
    ):
        out = dummy._try_wgpu_resident_chain(
            dummy.image_32bit, None, DeveloperState(), None,
            preview_max_dim=None, is_export=True, gpu_failure_out=failures,
        )

    assert out is None
    assert gpu_be.is_wgpu_available() is True
    assert gpu_be.is_wgpu_backed_off(64 * 64) is True
    assert failures and "OOM backoff" in failures[0]
