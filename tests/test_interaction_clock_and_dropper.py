"""Tests for global monotonic interaction clock (§801) and dedicated 'dropper' thread (§990)."""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import core.interaction_clock as ic
from core.buffer_cache import PipelineBufferCache
from gui.developer.render_engine import RenderMixin
from gui.developer.tile_engine import AsyncTileManager, TileCache
from gui.widgets.mask_layers_widget import MaskLayersWidget


@pytest.fixture(autouse=True)
def _reset_clock():
    ic.reset_interaction_clock()
    yield
    ic.reset_interaction_clock()


def test_interaction_clock_yields_and_backs_off_without_sticky_flags():
    now = [100.0]
    with patch("core.interaction_clock.time.monotonic", side_effect=lambda: now[0]):
        assert ic.should_yield_background(500.0) is False
        assert ic.ms_since_last_interaction() == float("inf")

        ic.mark_interaction()
        assert ic.should_yield_background(500.0) is True
        assert ic.background_retry_delay_ms(500.0, 0) == 500
        # Backoff grows exponentially and is capped at max_delay_ms.
        assert ic.background_retry_delay_ms(100.0, 3) == 400
        assert ic.background_retry_delay_ms(100.0, 10, max_delay_ms=1500) == 1500

        # Automatically resumes after quiet window even without any release event.
        now[0] += 0.501
        assert ic.should_yield_background(500.0) is False


def test_drop_async_runs_deallocation_on_dropper_thread():
    dropped_on = []

    class _Tracker:
        def __del__(self):
            dropped_on.append(threading.current_thread().name)

    obj = _Tracker()
    ic.drop_async(obj)
    del obj
    assert ic.flush_dropper(timeout_s=2.0) is True
    assert dropped_on == ["dropper"]


def test_caches_clear_synchronously_and_send_old_buffers_to_dropper():
    bc = PipelineBufferCache(max_bytes=16 * 1024 * 1024, spill_to_disk=False)
    bc.put("stage", "k1", (16, 16, 3), np.zeros((16, 16, 3), dtype=np.float32), allow_spill=False)
    with patch("core.interaction_clock.drop_async") as mock_drop:
        bc.clear()
    assert len(bc._cache) == 0 and bc._current_bytes == 0
    assert mock_drop.call_count == 1
    bc.close()

    tc = TileCache(max_bytes=16 * 1024 * 1024)
    tc.put(0, 0, "s1", np.zeros((32, 32, 3), dtype=np.uint8))
    with patch("gui.developer.tile_engine.drop_async") as mock_drop:
        tc.clear()
    assert tc.stats()["entries"] == 0
    assert mock_drop.call_count == 1


def test_tile_prefetch_ring_yields_during_recent_interaction():
    starts = []

    class _FakeTimer:
        def start(self, ms):
            starts.append(ms)

        def setInterval(self, _ms):
            pass

    fake = SimpleNamespace(
        _active_ctx=object(),
        _active_visible=[(0, 0)],
        _pending_visible=set(),
        _bg_yield_count=0,
        _prefetch_timer=_FakeTimer(),
    )
    now = [300.0]
    with patch("core.interaction_clock.time.monotonic", side_effect=lambda: now[0]):
        ic.mark_interaction()
        AsyncTileManager._start_prefetch_ring(fake)
        assert len(starts) == 1 and starts[0] >= 500
        assert fake._bg_yield_count == 1


def test_invalidate_pipeline_caches_releases_vram_before_drop_async():
    order = []

    class _DummyRender(RenderMixin):
        def __init__(self):
            self.image_32bit = np.zeros((8, 8, 3), dtype=np.float32)
            self._cache_ms_linear_img = np.ones((16, 16, 3), dtype=np.float32)
            self._last_rendered_preview = np.ones((16, 16, 3), dtype=np.float32)

        def _release_wgpu_resident(self):
            order.append("release_vram")

    dummy = _DummyRender()
    with patch("gui.developer.render_engine.drop_async", side_effect=lambda _obj: order.append("drop_async")):
        dummy._invalidate_pipeline_caches()

    assert order == ["release_vram", "drop_async"]
    assert dummy._cache_ms_linear_img is None
    assert dummy._last_rendered_preview is None


def test_thumb_rebuild_timeout_yields_during_recent_interaction():
    starts = []
    refreshed = []

    class _FakeTimer:
        def start(self, ms):
            starts.append(ms)

    fake = SimpleNamespace(
        _thumb_yield_count=0,
        _thumb_rebuild_timer=_FakeTimer(),
        _refresh_layer_list_visuals=lambda: refreshed.append(True),
    )

    now = [200.0]
    with patch("core.interaction_clock.time.monotonic", side_effect=lambda: now[0]):
        ic.mark_interaction()
        MaskLayersWidget._on_thumb_rebuild_timeout(fake)
        assert len(starts) == 1 and starts[0] >= 400
        assert fake._thumb_yield_count == 1
        assert refreshed == []

        now[0] += 0.45
        MaskLayersWidget._on_thumb_rebuild_timeout(fake)
        assert fake._thumb_yield_count == 0
        assert refreshed == [True]
