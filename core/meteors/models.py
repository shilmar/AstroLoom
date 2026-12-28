"""Modelos de datos, configuración, timestamps EXIF y caché de carga rápida de meteoros."""
import logging
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

from core.stacking import get_image_dimensions, load_image_as_float32

HAS_RUST = True
HAS_PYTOSHOP = hasattr(astroloom_rs, "write_psd_file")
logger = logging.getLogger("AstroLoom.Meteors")


def _pkg_attr(name: str, default):
    """Permite que monkeypatch sobre core.meteors.<name> intercepte llamadas entre submódulos."""
    pkg = sys.modules.get("core.meteors")
    return getattr(pkg, name, default) if pkg is not None else default


@dataclass
class MeteorCandidate:
    id: int
    frame_index: int
    filepath: str
    filename: str
    timestamp: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)          # (x1, y1, x2, y2)
    start_pt: Tuple[float, float] = (0.0, 0.0)             # (x, y) en fotograma original
    end_pt: Tuple[float, float] = (0.0, 0.0)               # (x, y) en fotograma original
    length_px: float = 0.0
    thickness_px: float = 0.0
    angle_deg: float = 0.0                                 # Orientación en grados (0 a 180)
    peak_flux: float = 0.0                                 # Brillo máximo alcanzado
    mean_flux: float = 0.0
    is_meteor: bool = True                                 # Incluido por defecto si parece meteoro
    is_sporadic: bool = False                              # Si no converge al radiante
    is_airplane: bool = False                              # Balizas estroboscópicas detectadas
    is_satellite: bool = False                             # Traza recta sin perfil meteórico
    confidence_score: float = 0.85
    reprojected_start: Optional[Tuple[float, float]] = None # En coordenadas de la toma de referencia
    reprojected_end: Optional[Tuple[float, float]] = None
    dist_to_radiant_px: Optional[float] = None
    divergence_angle_deg: Optional[float] = None
    line_continuity: float = 1.0                           # Fracción [0.0, 1.0] de iluminación continua a lo largo del haz
    flux_boost: float = 1.0                                # Multiplicador individual de brillo (preserva el gradiente)


@dataclass
class MeteorSessionConfig:
    shower_name: str = "Perseidas"
    ref_frame_idx: int = 0
    sensitivity_sigma: float = 4.2        # Sensibilidad de detección (3.0 a 6.0)
    min_length_px: float = 24.0           # Longitud mínima de la traza para ser candidata
    max_length_px: float = 2500.0         # Longitud máxima
    filter_airplanes: bool = True         # Descarte automático de balizas rojas/verdes
    filter_satellites: bool = True        # Descarte de trazas uniformes ultra-largas
    radiant_tolerance_deg: float = 7.0    # Tolerancia de divergencia hacia el radiante
    include_sporadics: bool = False       # Si se incluyen o excluyen meteoros esporádicos en el compuesto
    boost_flux: float = 1.0               # Multiplicador de realce de brillo de meteoros
    feather_px: int = 12                  # Radio de desvanecimiento suave de bordes del parche


# =============================================================================
# 2. EXTRACCIÓN DE METADATOS Y TIMESTAMP EXIF
# =============================================================================

def extract_frame_timestamp(filepath: str) -> float:
    """Extrae la fecha y hora de captura desde EXIF/FITS/RAW (incluyendo NEF/CR3/ARW) o mtime."""
    from core.exif_utils import read_fast_exif

    exif = read_fast_exif(
        filepath,
        require=("timestamp",),
        allow_fits=True,
        allow_raw_other=True,
    )
    ts_val = exif.get("timestamp")
    if ts_val is not None and float(ts_val) > 0.0:
        return float(ts_val)
    try:
        return os.path.getmtime(filepath)
    except Exception as exc:
        logger.debug(f"No se pudo leer mtime de '{filepath}': {exc}")
        return 0.0


# =============================================================================
# 3. CARGA ULTRA-RÁPIDA DE TOMAS DE METEOROS
# =============================================================================

def load_fast_meteor_frame(filepath: str, max_dim: int = 2400) -> Tuple[np.ndarray, float]:
    """
    Carga ultra-rápida de una toma para detección y cribado de trazas.
    En archivos RAW usa decodificación directa en binning (half_size=True, 8-bit),
    proporcionando una aceleración de 5x a 10x respecto a la interpolación AHD completa.
    Devuelve la imagen RGB float32 [0.0, 1.0] y el factor de escala respecto a resolución nativa.
    """
    from core.io_utils import RAW_EXTENSIONS, load_raw_half_size
    ext = os.path.splitext(filepath)[1].lower()

    if ext in RAW_EXTENSIONS:
        try:
            # Con half_size=True, rawpy decodifica en un factor 2:1 exacto en ambos ejes
            # tras aplicar la orientación EXIF (flip), garantizando consistencia absoluta de escala.
            rgb = load_raw_half_size(filepath, output_bps=8)
            scale_factor = 2.0
            img_f32 = rgb.astype(np.float32) / 255.0
            return img_f32, scale_factor
        except Exception as exc:
            logger.debug(f"Fallback desde half_size RAW para '{filepath}': {exc}")

    # Formatos estándar (TIFF, FITS, JPEG, PNG)
    img = load_image_as_float32(filepath)
    h, w = img.shape[:2]
    scale_factor = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        w_new = max(1, int(round(w * scale)))
        h_new = max(1, int(round(h * scale)))
        img = cv2.resize(img, (w_new, h_new), interpolation=cv2.INTER_AREA)
        scale_factor = float(w) / float(w_new)
    return img, scale_factor


class ThreadSafeFrameCache:
    """Caché LRU concurrente con deduplicación in-flight para tomas de previsualización/escaneo."""
    def __init__(self, max_items: int = 12, lens_config: Optional[Dict[str, Any]] = None):
        from collections import OrderedDict
        self.lock = threading.Lock()
        self.max_items = max(1, int(max_items))
        self.lens_config = dict(lens_config) if lens_config else None
        self.cache: OrderedDict[str, Tuple[np.ndarray, float]] = OrderedDict()
        self._in_flight: Dict[str, threading.Event] = {}

    def seed(self, path: str, img: np.ndarray, scale: float) -> None:
        """Pre-siembra un fotograma ya decodificado/rectificado para evitar doble carga."""
        with self.lock:
            self.cache[path] = (img, float(scale))
            self.cache.move_to_end(path)
            while len(self.cache) > self.max_items:
                self.cache.popitem(last=False)

    def get_or_load(self, path: str) -> Tuple[np.ndarray, float]:
        while True:
            with self.lock:
                cached = self.cache.get(path)
                if cached is not None:
                    self.cache.move_to_end(path)
                    return cached
                inflight_ev = self._in_flight.get(path)
                if inflight_ev is None:
                    inflight_ev = threading.Event()
                    self._in_flight[path] = inflight_ev
                    is_loader = True
                else:
                    is_loader = False

            if not is_loader:
                inflight_ev.wait()
                continue

            try:
                # Decodificación fuera del lock para liberar concurrencia de otros hilos
                img, scale = _pkg_attr("load_fast_meteor_frame", load_fast_meteor_frame)(path)
                if self.lens_config is not None:
                    from core.lens_profiles import apply_lens_correction_to_frame
                    img = apply_lens_correction_to_frame(img, self.lens_config)
                with self.lock:
                    self.cache[path] = (img, scale)
                    self.cache.move_to_end(path)
                    while len(self.cache) > self.max_items:
                        self.cache.popitem(last=False)
                    return self.cache[path]
            finally:
                with self.lock:
                    self._in_flight.pop(path, None)
                    inflight_ev.set()
