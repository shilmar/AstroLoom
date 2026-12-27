"""Modelos de datos y constantes de layout para collages de eclipses."""
import os
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

try:
    import astroloom_rs
    HAS_PYTOSHOP = hasattr(astroloom_rs, "write_psd_file")
except Exception:
    HAS_PYTOSHOP = False

LAYOUT_HORIZONTAL = "horizontal"
LAYOUT_DIAMOND = "diamond"
LAYOUT_ARC = "arc"
LAYOUT_GRID = "grid"


@dataclass
class EclipseFrameMetadata:
    """Metadatos de análisis y calidad de una toma de eclipse."""
    filepath: str
    filename: str
    timestamp: float
    time_str: str
    exp_time: float
    iso: int
    center_x: float
    center_y: float
    radius: float
    sharpness_score: float     # 0.0 a 100.0 (mayor es más nítido)
    is_trepidated: bool        # True si se detecta trepidación por viento
    obscuration_pct: float     # 0.0% (sin eclipse) a 100.0% (totalidad)
    is_ingress: bool           # True si es fase creciente (C1-C2), False si es decreciente (C3-C4)
    phase_label: str           # "Parcial Entrada", "Totalidad", "Parcial Salida", etc.
    is_recommended: bool = False
    aperture: float = 0.0
    focal_len: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filepath": self.filepath,
            "filename": self.filename,
            "timestamp": self.timestamp,
            "time_str": self.time_str,
            "exp_time": self.exp_time,
            "iso": self.iso,
            "aperture": self.aperture,
            "focal_len": self.focal_len,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "radius": self.radius,
            "sharpness_score": self.sharpness_score,
            "is_trepidated": self.is_trepidated,
            "obscuration_pct": self.obscuration_pct,
            "is_ingress": self.is_ingress,
            "phase_label": self.phase_label,
            "is_recommended": self.is_recommended,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EclipseFrameMetadata":
        return cls(
            filepath=data.get("filepath", ""),
            filename=data.get("filename", os.path.basename(data.get("filepath", ""))),
            timestamp=float(data.get("timestamp", 0.0)),
            time_str=str(data.get("time_str", "")),
            exp_time=float(data.get("exp_time", 0.0)),
            iso=int(data.get("iso", 0)),
            aperture=float(data.get("aperture", 0.0)),
            focal_len=float(data.get("focal_len", 0.0)),
            center_x=float(data.get("center_x", 0.0)),
            center_y=float(data.get("center_y", 0.0)),
            radius=float(data.get("radius", 0.0)),
            sharpness_score=float(data.get("sharpness_score", 0.0)),
            is_trepidated=bool(data.get("is_trepidated", False)),
            obscuration_pct=float(data.get("obscuration_pct", 0.0)),
            is_ingress=bool(data.get("is_ingress", True)),
            phase_label=str(data.get("phase_label", "")),
            is_recommended=bool(data.get("is_recommended", False)),
        )


@dataclass
class LayerPlacement:
    """Información de posicionamiento para una capa en el collage."""
    frame_meta: EclipseFrameMetadata
    top: int
    left: int
    width: int
    height: int
    scale: float
    rgb_tile: np.ndarray
    alpha_tile: np.ndarray
