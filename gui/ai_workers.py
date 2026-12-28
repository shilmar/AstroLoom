"""Workers QThread para tareas de IA, cribado de calidad y descarga de modelos."""
import gc
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.config_manager import load_config
from core.stacking import load_image_as_float32
from core.starnet_onnx import run_starnet_onnx


class StarNetWorker(QThread):
    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)  # (current, total, message)
    finished_success = Signal(object, object)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(self, img_rgb: np.ndarray, sky_mask: np.ndarray = None, stride: int = 384, upsample: bool = False, parent=None):
        super().__init__(parent)
        self.img_rgb = img_rgb
        self.sky_mask = sky_mask
        self.stride = stride
        self.upsample = upsample
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            if self._is_cancelled:
                self.cancelled.emit()
                return

            def on_progress(msg: str, curr: int = 0, total: int = 0):
                self.status_changed.emit(msg)
                self.progress_changed.emit(curr, total, msg)

            starless, stars = run_starnet_onnx(
                self.img_rgb,
                sky_mask=self.sky_mask,
                stride=self.stride,
                upsample=self.upsample,
                progress_callback=on_progress,
                cancel_check=lambda: self._is_cancelled
            )
            if self._is_cancelled:
                self.cancelled.emit()
                return

            self.finished_success.emit(starless, stars)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            if not self._is_cancelled:
                self.error_occurred.emit(str(exc))


class QualityCullingWorker(QThread):
    """Hilo secundario para análisis en lote de calidad óptica y cribado inteligente de tomas (Frame Culling)."""
    progress_changed = Signal(int, int, str)  # (actual, total, nombre_archivo)
    all_finished = Signal(list)              # List[FrameQualityResult]
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(self, file_paths: list, sky_mask=None, profile_mode: str = "wide_angle", parent=None):
        super().__init__(parent)
        self.file_paths = file_paths
        self.sky_mask = sky_mask
        self.profile_mode = profile_mode
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            from core.frame_culling import batch_analyze_frame_quality
            results = batch_analyze_frame_quality(
                self.file_paths,
                sky_mask=self.sky_mask,
                progress_callback=lambda cur, tot, name: self.progress_changed.emit(cur, tot, name),
                cancel_check=lambda: self._is_cancelled,
                profile_mode=self.profile_mode
            )
            if not self._is_cancelled:
                self.all_finished.emit(results)
        except Exception as e:
            if not self._is_cancelled:
                self.error_occurred.emit(str(e))
            else:
                self.cancelled.emit()


class AIHorizonWorker(QThread):
    """Hilo secundario para detección y segmentación automática de horizonte mediante IA / Algoritmo."""
    finished_success = Signal(object, str)  # (mask_array: np.ndarray float32, method_name: str)
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        image_rgb: Any,
        feather_radius: int = 7,
        threshold: float = 0.5,
        force_algorithmic: bool = False,
        lens_config: Optional[Dict[str, Any]] = None,
        parent=None
    ):
        super().__init__(parent)
        self.image_rgb = image_rgb
        self.feather_radius = feather_radius
        self.threshold = threshold
        self.force_algorithmic = force_algorithmic
        self.lens_config = dict(lens_config) if isinstance(lens_config, dict) else None
        self.rectified_image: Optional[np.ndarray] = None
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            if self._is_cancelled:
                self.cancelled.emit()
                return

            target = self.image_rgb
            if isinstance(target, str):
                from core.stacking import load_image_as_float32
                target = load_image_as_float32(target)

            if self._is_cancelled:
                self.cancelled.emit()
                return

            if target is None:
                raise ValueError("No se proporciono una imagen valida para la deteccion de horizonte.")

            if self.lens_config is not None:
                from core.lens_profiles import apply_lens_correction_to_frame
                src = target.astype(np.float32) / 255.0 if target.dtype == np.uint8 else target
                rectified = apply_lens_correction_to_frame(src, self.lens_config)
                if (rectified < 0.0).any():
                    rectified = np.where(rectified < 0.0, 0.0, rectified)
                target = rectified
                self.rectified_image = rectified

            if self._is_cancelled:
                self.cancelled.emit()
                return

            from core.ai_horizon import auto_detect_sky_mask
            mask, method = auto_detect_sky_mask(
                target,
                feather_radius=self.feather_radius,
                threshold=self.threshold,
                force_algorithmic=self.force_algorithmic,
                cancel_check=lambda: self._is_cancelled,
            )
            if self._is_cancelled:
                self.cancelled.emit()
                return
            self.finished_success.emit(mask, method)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:
            if not self._is_cancelled:
                self.error_occurred.emit(str(e))
            else:
                self.cancelled.emit()


class ModelDownloadWorker(QThread):
    """Hilo secundario para descargar modelos pesados de IA en segundo plano con reporte de progreso."""
    progress_changed = Signal(int, float, float)  # (pct, descargado_mb, total_mb)
    finished_success = Signal(str)               # target_path
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(self, target_path: Optional[str] = None, download_fn: Optional[Callable] = None, parent=None):
        super().__init__(parent)
        self.target_path = target_path
        self.download_fn = download_fn
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            if self.download_fn is not None:
                res_path = self.download_fn(
                    target_path=self.target_path,
                    progress_callback=lambda pct, d_mb, t_mb: self.progress_changed.emit(pct, d_mb, t_mb),
                    cancel_check=lambda: self._is_cancelled
                )
            else:
                from core.ai_horizon import download_ai_model
                res_path = download_ai_model(
                    target_path=self.target_path,
                    progress_callback=lambda pct, d_mb, t_mb: self.progress_changed.emit(pct, d_mb, t_mb),
                    cancel_check=lambda: self._is_cancelled
                )
            if not self._is_cancelled:
                self.finished_success.emit(res_path)
            else:
                self.cancelled.emit()
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:
            if not self._is_cancelled:
                self.error_occurred.emit(str(e))
            else:
                self.cancelled.emit()


class AIDenoiseWorker(QThread):
    """Hilo secundario para inferencia de reducción de ruido neuronal NAFNet con reporte de progreso."""
    progress_changed = Signal(int, int)  # (current_tile, total_tiles)
    finished_success = Signal(object)    # denoised_rgb: np.ndarray float32
    error_occurred = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        img_rgb: np.ndarray,
        model_path: Optional[str] = None,
        tile_size: int = 512,
        overlap: int = 64,
        clean_chroma: bool = True,
        chroma_strength: float = 0.85,
        strength: float = 1.0,
        multiscale_chroma: bool = True,
        auto_mtf: bool = True,
        detail_recovery: float = 0.0,
        sky_mask: Optional[np.ndarray] = None,
        ground_floor_strength: float = 0.45,
        parent=None
    ):
        super().__init__(parent)
        self.img_rgb = img_rgb
        self.model_path = model_path
        self.tile_size = tile_size
        self.overlap = overlap
        self.clean_chroma = clean_chroma
        self.chroma_strength = chroma_strength
        self.strength = strength
        self.multiscale_chroma = multiscale_chroma
        self.auto_mtf = auto_mtf
        self.detail_recovery = detail_recovery
        self.sky_mask = sky_mask
        self.ground_floor_strength = ground_floor_strength
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            from core.ai_denoise import run_nafnet_tiled_inference
            result = run_nafnet_tiled_inference(
                self.img_rgb,
                model_path=self.model_path,
                tile_size=self.tile_size,
                overlap=self.overlap,
                clean_chroma=self.clean_chroma,
                chroma_strength=self.chroma_strength,
                strength=self.strength,
                multiscale_chroma=self.multiscale_chroma,
                auto_mtf=self.auto_mtf,
                detail_recovery=self.detail_recovery,
                sky_mask=self.sky_mask,
                ground_floor_strength=self.ground_floor_strength,
                progress_callback=lambda curr, total: self.progress_changed.emit(curr, total),
                cancel_check=lambda: self._is_cancelled
            )
            if not self._is_cancelled:
                self.finished_success.emit(result)
            else:
                self.cancelled.emit()
        except InterruptedError:
            self.cancelled.emit()
        except Exception as e:
            if not self._is_cancelled:
                self.error_occurred.emit(str(e))
            else:
                self.cancelled.emit()


