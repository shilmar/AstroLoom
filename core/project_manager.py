"""
core/project_manager.py - Gestor de proyectos y sesiones de apilado (.stackloom).
Guarda metadatos y máscara continua de 16 bits en un contenedor ZIP único (.stackloom),
manteniendo compatibilidad de lectura con sesiones JSON + PNG externos previos.
"""
from typing import Any, Dict, Optional, Tuple
import json
import os
import tempfile
import zipfile
import cv2
import numpy as np
from core.config_manager import load_config
from core.io_utils import read_zip_entry_limited

_MAX_ZIP_JSON_BYTES = 64 * 1024 * 1024
_MAX_ZIP_MASK_BYTES = 128 * 1024 * 1024


def _decode_mask_array(raw: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    max_v = 65535.0 if raw.dtype == np.uint16 else 255.0
    return np.clip(raw.astype(np.float32) / max_v, 0.0, 1.0)


class ProjectManager:
    """Administra la serialización y deserialización de sesiones de trabajo de AstroLoom."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        """Restablece el estado interno a los valores iniciales de sesión."""
        self.project_path: Optional[str] = None
        self.loaded_reflection_mask: Optional[np.ndarray] = None
        self.data: Dict[str, Any] = {
            "version": "1.2",
            "mode": "fixed_tripod",
            "ground_mode_idx": 0,
            "mask_path": "",
            "reflection_mask_path": "",
            "light_frames": [],
            "dark_frames": [],
            "ground_frames": [],
            "parameters": {
                "kappa": 2.2,
                "lp_method_idx": 0,
                "lp_strength": 50,
                "geometry_corrected": False,
                "lens_profile_name": ""
            }
        }

    @staticmethod
    def _encode_mask_png(mask_array: np.ndarray) -> bytes:
        m = mask_array[..., 0] if mask_array.ndim == 3 else mask_array
        u16_mask = (np.clip(m, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        ok, buf = cv2.imencode(".png", u16_mask)
        if not ok:
            raise ValueError("No se pudo codificar la máscara de 16 bits a PNG.")
        return buf.tobytes()

    def save(
        self,
        filepath: str,
        mask_array: Optional[np.ndarray] = None,
        reflection_mask_array: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Guarda la sesión en un contenedor ZIP único (.stackloom) con session.json
        y las máscaras PNG de 16 bits integradas dentro.
        """
        self.project_path = os.path.abspath(filepath)
        project_dir = os.path.dirname(self.project_path)
        os.makedirs(project_dir, exist_ok=True)

        mask_png_bytes = self._encode_mask_png(mask_array) if mask_array is not None else None
        self.data["mask_path"] = "mask.png" if mask_png_bytes is not None else ""

        refl_png_bytes = (
            self._encode_mask_png(reflection_mask_array)
            if reflection_mask_array is not None else None
        )
        self.data["reflection_mask_path"] = "reflection_mask.png" if refl_png_bytes is not None else ""

        fd, tmp_path = tempfile.mkstemp(dir=project_dir, prefix=".stackloom_", suffix=".tmp")
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp_path, "w") as zf:
                zf.writestr(
                    "session.json",
                    json.dumps(self.data, indent=4, ensure_ascii=False).encode("utf-8"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
                if mask_png_bytes is not None:
                    zf.writestr("mask.png", mask_png_bytes, compress_type=zipfile.ZIP_STORED)
                if refl_png_bytes is not None:
                    zf.writestr("reflection_mask.png", refl_png_bytes, compress_type=zipfile.ZIP_STORED)
            os.replace(tmp_path, self.project_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        return True

    def load(self, filepath: str) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        """
        Carga la sesión desde un archivo .stackloom (ZIP único o JSON legacy)
        y restaura la máscara asociada si existe.

        Retorna:
            (data, mask_data): Diccionario de sesión y array float32 de la máscara (o None).
        """
        self.project_path = os.path.abspath(filepath)
        project_dir = os.path.dirname(self.project_path)

        mask_data = None
        self.loaded_reflection_mask = None
        if zipfile.is_zipfile(self.project_path):
            with zipfile.ZipFile(self.project_path, "r") as zf:
                names = set(zf.namelist())
                if "session.json" not in names:
                    raise ValueError("El archivo .stackloom no contiene un manifiesto session.json válido.")
                self.data = json.loads(
                    read_zip_entry_limited(zf, "session.json", _MAX_ZIP_JSON_BYTES).decode("utf-8")
                )
                raw_mask_path = self.data.get("mask_path", "")
                if raw_mask_path and raw_mask_path in names:
                    arr = np.frombuffer(
                        read_zip_entry_limited(zf, raw_mask_path, _MAX_ZIP_MASK_BYTES), dtype=np.uint8
                    )
                    mask_data = _decode_mask_array(cv2.imdecode(arr, cv2.IMREAD_UNCHANGED))
                raw_refl_path = self.data.get("reflection_mask_path", "")
                if raw_refl_path and raw_refl_path in names:
                    arr_r = np.frombuffer(
                        read_zip_entry_limited(zf, raw_refl_path, _MAX_ZIP_MASK_BYTES), dtype=np.uint8
                    )
                    self.loaded_reflection_mask = _decode_mask_array(cv2.imdecode(arr_r, cv2.IMREAD_UNCHANGED))
            return self.data, mask_data

        with open(self.project_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        raw_mask_path = self.data.get("mask_path", "")
        if raw_mask_path:
            cfg = load_config()
            global_masks_dir = cfg.get("masks_dir", "")
            mask_basename = os.path.basename(raw_mask_path)

            # Búsqueda en orden de prioridad para máxima portabilidad en sesiones legacy
            potential_paths = [
                os.path.join(project_dir, raw_mask_path),
                os.path.join(project_dir, "mascaras", mask_basename),
                os.path.join(project_dir, mask_basename),
                os.path.join(global_masks_dir, mask_basename) if global_masks_dir else "",
                raw_mask_path,
            ]
            valid_path = next((p for p in potential_paths if p and os.path.exists(p)), None)
            if valid_path:
                from core.io_utils import imread_unicode
                mask_data = _decode_mask_array(imread_unicode(valid_path, cv2.IMREAD_UNCHANGED))

        return self.data, mask_data