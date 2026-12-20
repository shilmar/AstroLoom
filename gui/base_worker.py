"""Base cooperativa y cierre seguro para hilos `QThread` en AstroLoom.

Proporciona:
- `BaseCancelableWorker(QThread)`: cancelación cooperativa uniforme sin sombrear `QThread.finished`.
- `stop_qthread_safe(...)`: cancela, espera brevemente y desvincula un `QThread` aún activo para
  evitar el abort fatal de Qt (`QThread: Destroyed while thread is still running`) al cerrar
  pestañas o la ventana principal.
- `stop_qthreads_on(owner, attrs, ...)`: detiene un conjunto de atributos `QThread` de una pestaña.
"""

from __future__ import annotations

from typing import Iterable, Optional

from PySide6.QtCore import QMetaMethod, QThread

# Mantiene referencias vivas a QThreads desvinculados hasta que emitan QThread.finished.
_DETACHED_WORKERS: set[QThread] = set()


def stop_qthread_safe(
    worker: Optional[QThread],
    timeout_ms: int = 1500,
    disconnect_signals: Iterable = (),
) -> bool:
    """Cancela un `QThread`, espera hasta `timeout_ms` y, si sigue activo, lo desvincula con seguridad.

    Devuelve `True` si el hilo ya terminó, o `False` si quedó desvinculado terminando en segundo plano.
    """
    if worker is None:
        return True
    try:
        cancel_fn = getattr(worker, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
        else:
            worker.requestInterruption()

        for sig in disconnect_signals:
            try:
                if worker.isSignalConnected(QMetaMethod.fromSignal(sig)):
                    sig.disconnect()
            except (RuntimeError, TypeError):
                pass

        if not worker.isRunning():
            return True

        if timeout_ms > 0 and worker.wait(timeout_ms):
            return True

        if not worker.isRunning():
            return True

        # Desvincular del padre para que destruir el widget/ventana nunca aborte un QThread en curso.
        worker.setParent(None)
        if worker not in _DETACHED_WORKERS:
            _DETACHED_WORKERS.add(worker)

            def _cleanup(w: QThread = worker) -> None:
                _DETACHED_WORKERS.discard(w)
                try:
                    w.deleteLater()
                except RuntimeError:
                    pass

            try:
                worker.finished.connect(_cleanup)
            except (RuntimeError, TypeError):
                pass
            if not worker.isRunning():
                _cleanup()
        return not worker.isRunning()
    except RuntimeError:
        return True


def stop_qthreads_on(
    owner: object,
    attrs: Iterable[str],
    timeout_ms: int = 1000,
) -> None:
    """Detiene con seguridad todos los `QThread` vivos referenciados en `attrs` de `owner`."""
    for attr in attrs:
        worker = getattr(owner, attr, None)
        if isinstance(worker, QThread):
            stop_qthread_safe(worker, timeout_ms=timeout_ms)


class BaseCancelableWorker(QThread):
    """Base mínima para workers `QThread` con cancelación cooperativa.

    Las subclases deben declarar `task_finished = Signal(...)` (nunca `finished`)
    para preservar la señal nativa `QThread.finished` que usa Qt para el ciclo de vida del hilo.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._is_cancelled: bool = False

    def cancel(self) -> None:
        self._is_cancelled = True
        self.requestInterruption()

    def is_cancelled(self) -> bool:
        return bool(self._is_cancelled or self.isInterruptionRequested())

    def cancel_and_wait(
        self,
        timeout_ms: int = 1500,
        disconnect_signals: Iterable = (),
    ) -> bool:
        return stop_qthread_safe(
            self,
            timeout_ms=timeout_ms,
            disconnect_signals=disconnect_signals,
        )


# ---------------------------------------------------------------------------
# Carga en segundo plano "la última gana" para evitar bloquear el hilo UI
# ---------------------------------------------------------------------------
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot  # noqa: E402

_LIVE_ASYNC_CALLS: set = set()


class _AsyncCall(QObject):
    """Vive en el hilo UI: recibe el resultado del hilo del pool mediante señales en cola."""

    ok = Signal(object)
    err = Signal(str)

    def __init__(self, on_ok, on_err, is_current) -> None:
        super().__init__()
        self._on_ok, self._on_err, self._is_current = on_ok, on_err, is_current
        self.ok.connect(self._deliver_ok)
        self.err.connect(self._deliver_err)

    def _release(self) -> None:
        _LIVE_ASYNC_CALLS.discard(self)
        self.deleteLater()

    @Slot(object)
    def _deliver_ok(self, result) -> None:
        try:
            if self._is_current():
                self._on_ok(result)
        finally:
            self._release()

    @Slot(str)
    def _deliver_err(self, msg: str) -> None:
        try:
            if self._is_current() and self._on_err is not None:
                self._on_err(msg)
        finally:
            self._release()


class _AsyncRunnable(QRunnable):
    def __init__(self, fn, call: _AsyncCall) -> None:
        super().__init__()
        self._fn, self._call = fn, call

    def run(self) -> None:
        try:
            res = self._fn()
        except Exception as exc:  # el error vuelve al hilo UI
            self._call.err.emit(str(exc))
            return
        self._call.ok.emit(res)


def run_latest_wins(owner, key: str, fn, on_ok, on_err=None) -> None:
    """Ejecuta `fn` en el pool global y entrega el resultado en el hilo UI.

    Si se lanza otra llamada con la misma `key` antes de terminar, o si `owner` ya fue
    destruido por Qt, el resultado se descarta (p. ej. clics rápidos o cierre de pestaña).
    """
    import weakref
    from shiboken6 import isValid

    try:
        owner_ref = weakref.ref(owner)
    except TypeError:
        owner_ref = lambda: owner

    tokens = owner.__dict__.setdefault("_async_tokens", {})
    tok = tokens.get(key, 0) + 1
    tokens[key] = tok

    def _is_current() -> bool:
        obj = owner_ref()
        if obj is None:
            return False
        if isinstance(obj, QObject) and not isValid(obj):
            return False
        return tokens.get(key) == tok

    call = _AsyncCall(on_ok, on_err, _is_current)
    _LIVE_ASYNC_CALLS.add(call)
    QThreadPool.globalInstance().start(_AsyncRunnable(fn, call))
