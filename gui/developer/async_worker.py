# gui/developer/async_worker.py
"""
gui/developer/async_worker.py - Gestor de renderizado asíncrono en segundo plano para DeveloperTab.
Permite ejecutar el pipeline de revelado en hilos del QThreadPool sin bloquear el hilo principal de la interfaz (UI).
Incluye cancelación de solicitudes obsoletas y entrega ordenada por request_id.
"""
from typing import Optional, Dict, Any, List, Callable, Tuple
import logging
import threading
import numpy as np
from PySide6.QtCore import QObject, Signal, QRunnable, QThreadPool, QThread

from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.developer.pipeline_stages import process_starless_base_array

logger = logging.getLogger("AstroLoom.PipelineWorker")


class PipelineSignals(QObject):
    """Señales emitidas por el worker de procesamiento en segundo plano."""
    finished = Signal(str, int, object)  # (slot, request_id, result_tuple)
    error = Signal(str, int, str)        # (slot, request_id, error_msg)


class PipelineWorker(QRunnable):
    """
    Worker ejecutable en QThreadPool para procesar apply_developer_pipeline
    de forma completamente asíncrona sin bloquear la UI de AstroLoom.
    """

    def __init__(
        self,
        request_id: int,
        target_img: np.ndarray,
        state: DeveloperState,
        precomputed_mask: Optional[np.ndarray] = None,
        image_stars: Optional[np.ndarray] = None,
        image_starless: Optional[np.ndarray] = None,
        mask_layers: Optional[List[Any]] = None,
        curve_luts: Optional[Dict[str, Optional[np.ndarray]]] = None,
        psf_kernel: Optional[np.ndarray] = None,
        is_preview: bool = True,
        is_scrubbing: bool = False,
        crop_rect: Optional[tuple] = None,
        full_shape: Optional[tuple] = None,
        precomputed_linear_base: Optional[np.ndarray] = None,
        precomputed_stretched_base: Optional[np.ndarray] = None,
        precomputed_graded_base: Optional[np.ndarray] = None,
        precomputed_spatial_base: Optional[np.ndarray] = None,
        precomputed_stretched_stars: Optional[np.ndarray] = None,
        cached_ground_ai: Optional[np.ndarray] = None,
        precomputed_pre_lp_base: Optional[np.ndarray] = None,
        is_dragging_deconv: bool = False,
        is_dragging_antihalo: bool = False,
        global_stats: Optional[Dict[str, float]] = None,
        starless_job: Optional[Dict[str, Any]] = None,
        slot: str = "main",
    ):
        super().__init__()
        self.setAutoDelete(True)
        self.slot = slot
        self.request_id = request_id
        self.target_img = target_img
        self.state = state
        self.precomputed_mask = precomputed_mask
        self.image_stars = image_stars
        self.image_starless = image_starless
        self.mask_layers = mask_layers
        self.curve_luts = curve_luts
        self.psf_kernel = psf_kernel
        self.is_preview = is_preview
        self.is_scrubbing = is_scrubbing
        self.crop_rect = crop_rect
        self.full_shape = full_shape
        self.precomputed_linear_base = precomputed_linear_base
        self.precomputed_stretched_base = precomputed_stretched_base
        self.precomputed_graded_base = precomputed_graded_base
        self.precomputed_spatial_base = precomputed_spatial_base
        self.precomputed_stretched_stars = precomputed_stretched_stars
        self.cached_ground_ai = cached_ground_ai
        self.precomputed_pre_lp_base = precomputed_pre_lp_base
        self.is_dragging_deconv = is_dragging_deconv
        self.is_dragging_antihalo = is_dragging_antihalo
        self.global_stats = global_stats
        self.starless_job = starless_job

        self.signals = PipelineSignals()
        self._is_aborted = False

    def abort(self):
        """Marca el worker como cancelado."""
        self._is_aborted = True

    def run(self):
        emitted = False
        try:
            if self._is_aborted:
                return

            target_img = self.target_img
            if self.starless_job is not None:
                job = self.starless_job
                proc_sl, new_pre, ai_invalidated = process_starless_base_array(
                    job["starless"],
                    job.get("mask_3d"),
                    is_full_res=bool(job.get("is_full_res", False)),
                    is_draft=bool(job.get("is_draft", False)),
                    crop_rect=job.get("crop_rect"),
                    full_shape=job.get("full_shape"),
                    cached_starless_ai=job.get("cached_starless_ai"),
                    starless_ai_enabled=bool(job.get("starless_ai_enabled", False)),
                    pre_starless_img=job.get("pre_starless_img"),
                    **job["params"],
                )
                if self._is_aborted or proc_sl is None:
                    return

                stars = job.get("stars")
                view_mode = int(job.get("view_layer_mode", 0))
                has_img_layers = bool(job.get("has_img_layers", False))
                if has_img_layers:
                    target_img = stars if view_mode == 2 else proc_sl
                elif view_mode == 0 and stars is not None:
                    target_img = np.clip(proc_sl + (stars * float(job.get("star_intensity", 1.0))), 0.0, 1.0)
                elif view_mode == 1:
                    target_img = proc_sl
                else:
                    target_img = stars if stars is not None else proc_sl

                job["composed"] = (target_img, proc_sl, new_pre, ai_invalidated)
                if self._is_aborted:
                    return

            res = apply_developer_pipeline(
                target_img=target_img,
                state=self.state,
                precomputed_mask=self.precomputed_mask,
                image_stars=self.image_stars,
                image_starless=self.image_starless,
                mask_layers=self.mask_layers,
                curve_luts=self.curve_luts,
                psf_kernel=self.psf_kernel,
                is_preview=self.is_preview,
                is_scrubbing=self.is_scrubbing,
                crop_rect=self.crop_rect,
                full_shape=self.full_shape,
                precomputed_pre_lp_base=self.precomputed_pre_lp_base,
                precomputed_linear_base=self.precomputed_linear_base,
                precomputed_stretched_base=self.precomputed_stretched_base,
                precomputed_graded_base=self.precomputed_graded_base,
                precomputed_spatial_base=self.precomputed_spatial_base,
                precomputed_stretched_stars=self.precomputed_stretched_stars,
                cached_ground_ai=self.cached_ground_ai,
                return_milestones=True,
                is_dragging_deconv=self.is_dragging_deconv,
                is_dragging_antihalo=self.is_dragging_antihalo,
                global_stats=self.global_stats,
                abort_flag=lambda: self._is_aborted,
            )

            if not self._is_aborted and res is not None:
                emitted = True
                self.signals.finished.emit(self.slot, self.request_id, res)
        except Exception as e:
            if not self._is_aborted:
                logger.error(f"Error en PipelineWorker #{self.request_id}: {e}", exc_info=True)
                emitted = True
                self.signals.error.emit(self.slot, self.request_id, str(e))
        finally:
            if not emitted:
                # Garantiza liberar siempre el slot y despachar el trabajo pendiente más reciente
                self.signals.finished.emit(self.slot, self.request_id, None)


class AsyncPipelineManager(QObject):
    """
    Coordinador de renderizado asíncrono tipo JobPool.

    Mantiene como máximo 1 trabajador en vuelo por *slot* (p.ej. 'main', 'fit', 'loupe'),
    reemplazando encolamientos obsoletos en lugar de lanzar renders concurrentes que
    compitan por CPU/GPU y dupliquen picos de memoria RAM durante el arrastre de sliders.
    """
    preview_ready = Signal(int, object)
    pipeline_failed = Signal(int, str)

    def __init__(self, parent: Optional[QObject] = None, max_threads: int = 2):
        super().__init__(parent)
        self.thread_pool = QThreadPool(self)
        self.thread_pool.setMaxThreadCount(max(1, int(max_threads)))
        self._lock = threading.Lock()
        self._current_request_id: int = 0
        self._running_slots: Dict[str, PipelineWorker] = {}
        self._pending_slots: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        self._latest_req_ids: Dict[str, int] = {}
        self._active_worker: Optional[PipelineWorker] = None  # Compatibilidad con introspección previa

        # Métricas de observabilidad
        self.coalesced_count: int = 0
        self.max_concurrent_per_slot: int = 0

    def cancel_pending(self, slot: Optional[str] = None):
        """Cancela trabajadores activos e invalida solicitudes en vuelo (global o por slot)."""
        with self._lock:
            self._current_request_id += 1
            if slot is None:
                self._pending_slots.clear()
                for s_name, w in list(self._running_slots.items()):
                    w.abort()
                    self._latest_req_ids[s_name] = self._current_request_id
                self._active_worker = None
            else:
                self._pending_slots.pop(slot, None)
                self._latest_req_ids[slot] = self._current_request_id
                w = self._running_slots.get(slot)
                if w is not None:
                    w.abort()
                if self._active_worker is w:
                    self._active_worker = None

    def _start_worker_locked(self, slot: str, req_id: int, kwargs: Dict[str, Any]) -> None:
        worker = PipelineWorker(request_id=req_id, slot=slot, **kwargs)
        self._running_slots[slot] = worker
        self._active_worker = worker
        self.max_concurrent_per_slot = max(self.max_concurrent_per_slot, 1)
        worker.signals.finished.connect(self._on_worker_finished)
        worker.signals.error.connect(self._on_worker_error)
        self.thread_pool.start(worker)

    def submit(
        self,
        target_img: np.ndarray,
        state: DeveloperState,
        precomputed_mask: Optional[np.ndarray] = None,
        image_stars: Optional[np.ndarray] = None,
        image_starless: Optional[np.ndarray] = None,
        mask_layers: Optional[List[Any]] = None,
        curve_luts: Optional[Dict[str, Optional[np.ndarray]]] = None,
        psf_kernel: Optional[np.ndarray] = None,
        is_preview: bool = True,
        is_scrubbing: bool = False,
        crop_rect: Optional[tuple] = None,
        full_shape: Optional[tuple] = None,
        precomputed_linear_base: Optional[np.ndarray] = None,
        precomputed_stretched_base: Optional[np.ndarray] = None,
        precomputed_graded_base: Optional[np.ndarray] = None,
        precomputed_spatial_base: Optional[np.ndarray] = None,
        precomputed_stretched_stars: Optional[np.ndarray] = None,
        cached_ground_ai: Optional[np.ndarray] = None,
        precomputed_pre_lp_base: Optional[np.ndarray] = None,
        is_dragging_deconv: bool = False,
        is_dragging_antihalo: bool = False,
        global_stats: Optional[Dict[str, float]] = None,
        starless_job: Optional[Dict[str, Any]] = None,
        slot: str = "main",
    ) -> int:
        """
        Envía una nueva tarea de renderizado para `slot`.
        Si ya hay un worker ejecutándose en ese `slot`, solicita su aborto y sustituye
        el trabajo pendiente (sin acumular cola ni ejecutar dos renders simultáneos).
        """
        job_kwargs: Dict[str, Any] = {
            "target_img": target_img,
            "state": state,
            "precomputed_mask": precomputed_mask,
            "image_stars": image_stars,
            "image_starless": image_starless,
            "mask_layers": mask_layers,
            "curve_luts": curve_luts,
            "psf_kernel": psf_kernel,
            "is_preview": is_preview,
            "is_scrubbing": is_scrubbing,
            "crop_rect": crop_rect,
            "full_shape": full_shape,
            "precomputed_linear_base": precomputed_linear_base,
            "precomputed_stretched_base": precomputed_stretched_base,
            "precomputed_graded_base": precomputed_graded_base,
            "precomputed_spatial_base": precomputed_spatial_base,
            "precomputed_stretched_stars": precomputed_stretched_stars,
            "cached_ground_ai": cached_ground_ai,
            "precomputed_pre_lp_base": precomputed_pre_lp_base,
            "is_dragging_deconv": is_dragging_deconv,
            "is_dragging_antihalo": is_dragging_antihalo,
            "global_stats": global_stats,
            "starless_job": starless_job,
        }

        with self._lock:
            self._current_request_id += 1
            req_id = self._current_request_id
            self._latest_req_ids[slot] = req_id

            running = self._running_slots.get(slot)
            if running is not None:
                running.abort()
                if slot in self._pending_slots:
                    self.coalesced_count += 1
                self._pending_slots[slot] = (req_id, job_kwargs)
            else:
                self._start_worker_locked(slot, req_id, job_kwargs)

        return req_id

    def _on_worker_finished(self, slot: str, req_id: int, result: Any):
        emit_result = False
        with self._lock:
            running = self._running_slots.get(slot)
            if running is not None and running.request_id == req_id:
                self._running_slots.pop(slot, None)
                if self._active_worker is running:
                    self._active_worker = None

            pending = self._pending_slots.pop(slot, None)
            if pending is not None:
                p_req_id, p_kwargs = pending
                self._start_worker_locked(slot, p_req_id, p_kwargs)
            elif result is not None and req_id == self._latest_req_ids.get(slot):
                emit_result = True

        if emit_result:
            self.preview_ready.emit(req_id, result)

    def _on_worker_error(self, slot: str, req_id: int, error_msg: str):
        emit_error = False
        with self._lock:
            running = self._running_slots.get(slot)
            if running is not None and running.request_id == req_id:
                self._running_slots.pop(slot, None)
                if self._active_worker is running:
                    self._active_worker = None

            pending = self._pending_slots.pop(slot, None)
            if pending is not None:
                p_req_id, p_kwargs = pending
                self._start_worker_locked(slot, p_req_id, p_kwargs)
            elif req_id == self._latest_req_ids.get(slot):
                emit_error = True

        if emit_error:
            self.pipeline_failed.emit(req_id, error_msg)


class CallableTaskWorker(QThread):
    """Worker QThread ligero para ejecutar tareas puntuales del Revelador fuera del hilo UI."""

    progress_changed = Signal(int, str)
    finished_success = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, fn: Callable[..., Any], pass_progress: bool = False, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._fn = fn
        self._pass_progress = pass_progress
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def is_cancelled(self) -> bool:
        return self._is_cancelled

    def run(self):
        try:
            if self._is_cancelled:
                raise InterruptedError("Operación cancelada.")
            if self._pass_progress:
                result = self._fn(lambda pct, msg="": self.progress_changed.emit(int(pct), str(msg)))
            else:
                result = self._fn()
            self.finished_success.emit(result)
        except Exception as e:
            if not isinstance(e, InterruptedError):
                logger.error(f"Error en CallableTaskWorker: {e}", exc_info=True)
            self.error_occurred.emit(str(e))


def run_callable_task_modal(
    parent: Optional[QObject],
    fn: Callable[..., Any],
    *,
    pass_progress: bool = False,
    pass_worker: bool = False,
    on_progress: Optional[Callable[[int, str], None]] = None,
    worker_holder: Optional[Tuple[Any, str]] = None,
) -> Any:
    """Ejecuta `fn` en un CallableTaskWorker sin congelar el loop de eventos Qt."""
    from PySide6.QtCore import QEventLoop

    loop = QEventLoop(parent)
    done_box: Dict[str, Any] = {"done": False, "res": None, "err": None}
    worker_ref: List[Optional[CallableTaskWorker]] = [None]

    if pass_worker:
        def _wrapped(*args):
            return fn(worker_ref[0], *args)
        target_fn = _wrapped
    else:
        target_fn = fn

    worker = CallableTaskWorker(target_fn, pass_progress=pass_progress, parent=parent)
    worker_ref[0] = worker
    if worker_holder is not None:
        setattr(worker_holder[0], worker_holder[1], worker)

    if on_progress is not None:
        worker.progress_changed.connect(on_progress)

    def _on_ok(res):
        done_box["res"] = res
        done_box["done"] = True
        loop.quit()

    def _on_err(err_msg: str):
        done_box["err"] = err_msg
        done_box["done"] = True
        loop.quit()

    def _on_end():
        done_box["done"] = True
        loop.quit()

    worker.finished_success.connect(_on_ok)
    worker.error_occurred.connect(_on_err)
    worker.finished.connect(_on_end)
    worker.start()

    try:
        if not done_box["done"]:
            loop.exec()
        worker.wait(2000)
    finally:
        if worker_holder is not None:
            setattr(worker_holder[0], worker_holder[1], None)

    if worker.is_cancelled():
        raise InterruptedError(done_box["err"] or "Operación cancelada.")
    if done_box["err"] is not None:
        raise RuntimeError(done_box["err"])
    return done_box["res"]
