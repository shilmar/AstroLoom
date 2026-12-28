# core/work_gate.py
"""
core/work_gate.py - Semáforo ponderado por bytes en vuelo (WorkGate).

Limita dinámicamente la concurrencia de decodificación, calibración y alineación en función
de la memoria RAM física disponible y del tamaño real de los fotogramas, evitando picos OOM
en sensores de alta resolución (45-100 MP) sin frenar lotes pequeños.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from typing import Iterator, Optional

from core.system_info import get_system_memory

logger = logging.getLogger("AstroLoom.WorkGate")


def default_work_gate_budget() -> int:
    """
    Presupuesto por defecto para memoria transitoria en vuelo:
    35% de la RAM física disponible, acotado entre 512 MiB y 6 GiB.
    Puede sobrescribirse con la variable de entorno ASTROLOOM_WORK_GATE_MB.
    """
    env_mb = os.environ.get("ASTROLOOM_WORK_GATE_MB")
    if env_mb:
        try:
            mb = int(env_mb.strip())
            if mb >= 64:
                return mb * 1024 * 1024
        except ValueError:
            pass

    try:
        avail = int(get_system_memory().available)
        budget = int(avail * 0.35)
        return max(512 * 1024 * 1024, min(6 * 1024 * 1024 * 1024, budget))
    except Exception:
        return 1024 * 1024 * 1024


def estimate_frame_work_bytes(
    width: int,
    height: int,
    channels: int = 3,
    working_multiplier: float = 3.5,
) -> int:
    """
    Estima los bytes transitorios necesarios para decodificar y procesar un fotograma
    (buffer float32 + temporales de calibración/warping).
    """
    pixels = max(1, int(width)) * max(1, int(height)) * max(1, int(channels))
    return max(1024 * 1024, int(pixels * 4 * max(1.0, float(working_multiplier))))


class WorkGate:
    """
    Semáforo ponderado por bytes: `acquire(weight)` bloquea mientras haya otras tareas activas
    y `held + weight > limit`. Siempre permite avanzar al menos a 1 tarea aunque su peso
    individual supere el presupuesto, garantizando ausencia de interbloqueos.
    """

    def __init__(self, limit_bytes: Optional[int] = None):
        self._limit = max(1024 * 1024, int(limit_bytes)) if limit_bytes is not None else default_work_gate_budget()
        self._held = 0
        self._active = 0
        self._max_observed_held = 0
        self._max_observed_active = 0
        self._cond = threading.Condition()

    @property
    def limit_bytes(self) -> int:
        with self._cond:
            return self._limit

    @property
    def held_bytes(self) -> int:
        with self._cond:
            return self._held

    @property
    def max_observed_held(self) -> int:
        with self._cond:
            return self._max_observed_held

    @property
    def max_observed_active(self) -> int:
        with self._cond:
            return self._max_observed_active

    def set_limit(self, limit_bytes: int) -> None:
        with self._cond:
            self._limit = max(1024 * 1024, int(limit_bytes))
            self._cond.notify_all()

    def acquire(self, weight_bytes: int, cancel_check=None) -> int:
        """
        Reserva `weight_bytes` en el gate. Devuelve el peso efectivamente reservado.
        Si `cancel_check` retorna True mientras espera, lanza InterruptedError.
        """
        w = max(1, int(weight_bytes))
        with self._cond:
            while self._held > 0 and (self._held + w) > self._limit:
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("WorkGate wait cancelled")
                self._cond.wait(timeout=0.2 if cancel_check is not None else None)
            self._held += w
            self._active += 1
            if self._held > self._max_observed_held:
                self._max_observed_held = self._held
            if self._active > self._max_observed_active:
                self._max_observed_active = self._active
        return w

    def release(self, weight_bytes: int) -> None:
        w = max(1, int(weight_bytes))
        with self._cond:
            self._held = max(0, self._held - w)
            self._active = max(0, self._active - 1)
            self._cond.notify_all()

    @contextmanager
    def hold(self, weight_bytes: int, cancel_check=None) -> Iterator[int]:
        """Context manager seguro que libera siempre el permiso al salir."""
        reserved = self.acquire(weight_bytes, cancel_check=cancel_check)
        try:
            yield reserved
        finally:
            self.release(reserved)


_GLOBAL_GATE_LOCK = threading.Lock()
_GLOBAL_GATE: Optional[WorkGate] = None


def get_global_work_gate() -> WorkGate:
    """Instancia compartida de WorkGate para coordinar RAM entre módulos."""
    global _GLOBAL_GATE
    with _GLOBAL_GATE_LOCK:
        if _GLOBAL_GATE is None:
            _GLOBAL_GATE = WorkGate()
        return _GLOBAL_GATE


_CV_THREADS_LOCK = threading.Lock()
_CV_THREADS_DEPTH = 0
_CV_THREADS_PREV: Optional[int] = None


@contextmanager
def limit_opencv_threads(num_threads: int = 1) -> Iterator[None]:
    """Acota hilos internos de OpenCV dentro de pools por frame evitando sobresuscripción CPU/L3."""
    global _CV_THREADS_DEPTH, _CV_THREADS_PREV
    try:
        import cv2
    except Exception:
        yield
        return

    with _CV_THREADS_LOCK:
        if _CV_THREADS_DEPTH == 0:
            _CV_THREADS_PREV = int(cv2.getNumThreads())
            cv2.setNumThreads(max(1, int(num_threads)))
        _CV_THREADS_DEPTH += 1
    try:
        yield
    finally:
        with _CV_THREADS_LOCK:
            _CV_THREADS_DEPTH = max(0, _CV_THREADS_DEPTH - 1)
            if _CV_THREADS_DEPTH == 0 and _CV_THREADS_PREV is not None:
                cv2.setNumThreads(_CV_THREADS_PREV)
                _CV_THREADS_PREV = None
