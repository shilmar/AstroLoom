"""Global monotonic interaction clock (§801) and dedicated 'dropper' thread (§990)."""
from __future__ import annotations

import queue
import threading
import time
from typing import Any

_DEFAULT_QUIET_MS = 500.0
_MAX_BACKOFF_MS = 2000

_last_interaction_at: float = 0.0
_drop_queue: "queue.Queue[Any]" = queue.Queue()
_dropper_lock = threading.Lock()
_dropper_thread: threading.Thread | None = None


def mark_interaction() -> None:
    """Records a user interaction using a monotonic clock (never gets stuck like boolean flags)."""
    global _last_interaction_at
    _last_interaction_at = time.monotonic()


def reset_interaction_clock() -> None:
    """Clears the interaction clock (primarily for tests)."""
    global _last_interaction_at
    _last_interaction_at = 0.0


def ms_since_last_interaction() -> float:
    """Milliseconds elapsed since the last recorded interaction (inf if none yet)."""
    ts = _last_interaction_at
    if ts <= 0.0:
        return float("inf")
    return max(0.0, (time.monotonic() - ts) * 1000.0)


def should_yield_background(quiet_ms: float = _DEFAULT_QUIET_MS) -> bool:
    """True when non-critical background work should yield due to recent interaction."""
    return ms_since_last_interaction() < quiet_ms


def background_retry_delay_ms(
    quiet_ms: float = _DEFAULT_QUIET_MS,
    backoff_step: int = 0,
    *,
    max_delay_ms: int = _MAX_BACKOFF_MS,
) -> int:
    """Computes retry delay (ms) covering remaining quiet window with exponential backoff."""
    remaining = max(0.0, quiet_ms - ms_since_last_interaction())
    step_delay = 50 * (2 ** min(max(0, int(backoff_step)), 6))
    return int(max(50, min(max_delay_ms, max(remaining, step_delay))))


def _dropper_loop() -> None:
    while True:
        item = _drop_queue.get()
        try:
            del item
        finally:
            _drop_queue.task_done()


def _ensure_dropper_started() -> None:
    global _dropper_thread
    if _dropper_thread is not None and _dropper_thread.is_alive():
        return
    with _dropper_lock:
        if _dropper_thread is None or not _dropper_thread.is_alive():
            t = threading.Thread(target=_dropper_loop, name="dropper", daemon=True)
            t.start()
            _dropper_thread = t


def drop_async(obj: Any) -> None:
    """Hands discarded CPU-only buffers to the dedicated 'dropper' thread for off-UI deallocation.

    Callers holding GPU/VRAM handles MUST release them on the owning thread first.
    """
    if obj is None:
        return
    _ensure_dropper_started()
    _drop_queue.put(obj)


def flush_dropper(timeout_s: float = 2.0) -> bool:
    """Waits until queued items are dropped by the 'dropper' thread (mainly for tests)."""
    done = threading.Event()
    _ensure_dropper_started()

    def _wait() -> None:
        _drop_queue.join()
        done.set()

    w = threading.Thread(target=_wait, daemon=True)
    w.start()
    return done.wait(timeout=timeout_s)
