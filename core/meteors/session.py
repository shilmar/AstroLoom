"""Serialización y carga de sesiones de lluvia de meteoros (.meteorloom)."""
import json
import os
import tempfile
import zipfile
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.meteors.models import (
    MeteorCandidate,
    MeteorSessionConfig,
    logger,
)


def _serialize_astrometry(astrometry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not astrometry:
        return None
    return {
        "solved_poses": {
            str(k): (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in (astrometry.get("solved_poses") or {}).items()
        },
        "focal_px": float(astrometry["focal_px"]) if astrometry.get("focal_px") else None,
        "timestamps": {
            str(k): float(v)
            for k, v in (astrometry.get("timestamps") or {}).items()
        },
        "ref_idx": astrometry.get("ref_idx"),
        "size_full": list(astrometry["size_full"]) if astrometry.get("size_full") else None,
    }


def _deserialize_astrometry(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    solved_poses = {
        int(k): np.asarray(v, dtype=np.float64)
        for k, v in (raw.get("solved_poses") or {}).items()
        if v is not None
    }
    timestamps = {
        int(k): float(v)
        for k, v in (raw.get("timestamps") or {}).items()
    }
    size_raw = raw.get("size_full")
    size_full = (int(size_raw[0]), int(size_raw[1])) if (size_raw and len(size_raw) == 2) else None
    return {
        "solved_poses": solved_poses,
        "focal_px": float(raw["focal_px"]) if raw.get("focal_px") else None,
        "timestamps": timestamps,
        "ref_idx": int(raw["ref_idx"]) if raw.get("ref_idx") is not None else None,
        "size_full": size_full,
    }


def _encode_bw_mask_png(mask: np.ndarray) -> bytes:
    """Codifica una máscara [0, 1] como bytes PNG sencillos en escala de grises de 8 bits."""
    m = mask[..., 0] if mask.ndim == 3 else mask
    u8 = (np.clip(m, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise ValueError("No se pudo codificar la máscara a PNG.")
    return buf.tobytes()


def _decode_bw_mask_png(raw: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    max_v = 65535.0 if raw.dtype == np.uint16 else 255.0
    return np.clip(raw.astype(np.float32) / max_v, 0.0, 1.0)


def _load_bw_mask_png(path: str) -> Optional[np.ndarray]:
    """Carga un PNG de máscara (8 o 16 bits) normalizado a float32 [0, 1]."""
    if not path or not os.path.exists(path):
        return None
    from core.io_utils import imread_unicode
    return _decode_bw_mask_png(imread_unicode(path, cv2.IMREAD_UNCHANGED))


def _load_bw_mask_png_bytes(data: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(data, dtype=np.uint8)
    return _decode_bw_mask_png(cv2.imdecode(arr, cv2.IMREAD_UNCHANGED))


def _resolve_mask_path(raw_path: str, project_dir: str) -> Optional[str]:
    if not raw_path:
        return None
    basename = os.path.basename(raw_path)
    candidates = [
        os.path.join(project_dir, raw_path),
        os.path.join(project_dir, "mascaras", basename),
        os.path.join(project_dir, basename),
        raw_path,
    ]
    return next((p for p in candidates if p and os.path.exists(p)), None)


def _read_meteor_masks_from_zip(
    zf: zipfile.ZipFile, data: Dict[str, Any]
) -> Tuple[Optional[np.ndarray], Dict[int, np.ndarray]]:
    """Extrae la máscara de referencia y las máscaras por fotograma desde un ZIP abierto."""
    from core.io_utils import read_zip_entry_limited

    max_mask_bytes = 128 * 1024 * 1024
    names = set(zf.namelist())
    ref_mask: Optional[np.ndarray] = None
    ref_entry = data.get("mask_path", "")
    if ref_entry and ref_entry in names:
        ref_mask = _load_bw_mask_png_bytes(read_zip_entry_limited(zf, ref_entry, max_mask_bytes))

    frame_masks: Dict[int, np.ndarray] = {}
    loaded_cache: Dict[str, Optional[np.ndarray]] = {}
    for k, entry in (data.get("frame_masks") or {}).items():
        if entry in names:
            if entry not in loaded_cache:
                loaded_cache[entry] = _load_bw_mask_png_bytes(
                    read_zip_entry_limited(zf, entry, max_mask_bytes)
                )
            if loaded_cache[entry] is not None:
                frame_masks[int(k)] = loaded_cache[entry]
    return ref_mask, frame_masks


def save_meteor_session(
    filepath: str,
    session_data: Dict[str, Any],
    ref_mask: Optional[np.ndarray] = None,
    frame_masks: Optional[Dict[int, np.ndarray]] = None,
) -> bool:
    """
    Guarda una sesión de lluvia de meteoros en formato .meteorloom
    (contenedor ZIP único con session.json y máscaras PNG 8-bit deduplicadas).
    """
    abs_path = os.path.abspath(filepath)
    project_dir = os.path.dirname(abs_path)
    os.makedirs(project_dir, exist_ok=True)

    payload: Dict[str, Any] = {
        "session_type": "meteors",
        "version": "1.2",
        "files": list(session_data.get("files", [])),
        "excluded_files": list(session_data.get("excluded_files", [])),
        "ref_idx": int(session_data.get("ref_idx", 0)),
        "scanned_files": list(session_data.get("scanned_files", [])),
        "scanned_ref_idx": session_data.get("scanned_ref_idx"),
        "parameters": dict(session_data.get("parameters", {})),
        "radiant_point": (
            list(session_data["radiant_point"])
            if session_data.get("radiant_point") is not None
            else None
        ),
        "candidates": [
            asdict(c) if isinstance(c, MeteorCandidate) else dict(c)
            for c in session_data.get("candidates", [])
        ],
        "homographies": {
            str(k): (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in (session_data.get("homographies") or {}).items()
        },
        "astrometry": _serialize_astrometry(session_data.get("astrometry")),
        "target_time_ts": session_data.get("target_time_ts"),
        "masks_zip": "",
        "mask_path": "",
        "frame_masks": {},
    }

    png_entries: List[Tuple[str, bytes]] = []
    if ref_mask is not None:
        png_entries.append(("mask_ref.png", _encode_bw_mask_png(ref_mask)))
        payload["mask_path"] = "mask_ref.png"

    if frame_masks:
        saved_by_id: Dict[int, str] = {}
        for idx, m in sorted(frame_masks.items()):
            if m is None:
                continue
            arr_id = id(m)
            if arr_id not in saved_by_id:
                entry = f"mask_f{int(idx):04d}.png"
                png_entries.append((entry, _encode_bw_mask_png(m)))
                saved_by_id[arr_id] = entry
            payload["frame_masks"][str(idx)] = saved_by_id[arr_id]

    fd, tmp_path = tempfile.mkstemp(dir=project_dir, prefix=".meteorloom_", suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_path, "w") as zf:
            zf.writestr(
                "session.json",
                json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            # Los PNG ya están comprimidos: ZIP_STORED evita recomprimir sin aportar ganancia
            for entry, png_bytes in png_entries:
                zf.writestr(entry, png_bytes, compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return True


def load_meteor_session(
    filepath: str,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], Dict[int, np.ndarray]]:
    """
    Carga una sesión de lluvia de meteoros (.meteorloom ZIP único o JSON legacy)
    y restaura candidatos, homografías y máscaras PNG asociadas.
    """
    abs_path = os.path.abspath(filepath)
    project_dir = os.path.dirname(abs_path)

    ref_mask: Optional[np.ndarray] = None
    frame_masks: Dict[int, np.ndarray] = {}

    if zipfile.is_zipfile(abs_path):
        from core.io_utils import read_zip_entry_limited

        with zipfile.ZipFile(abs_path, "r") as zf:
            if "session.json" not in zf.namelist():
                raise ValueError("El archivo .meteorloom no contiene un manifiesto session.json válido.")
            data = json.loads(
                read_zip_entry_limited(zf, "session.json", 64 * 1024 * 1024).decode("utf-8")
            )
            if data.get("session_type") != "meteors":
                raise ValueError("El archivo seleccionado no corresponde a una sesión de Lluvia de Meteoros.")
            ref_mask, frame_masks = _read_meteor_masks_from_zip(zf, data)
    else:
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("session_type") != "meteors":
            raise ValueError("El archivo seleccionado no corresponde a una sesión de Lluvia de Meteoros.")

        masks_zip = data.get("masks_zip", "")
        zip_path = _resolve_mask_path(masks_zip, project_dir) if masks_zip else None
        if zip_path and zipfile.is_zipfile(zip_path):
            with zipfile.ZipFile(zip_path, "r") as zf:
                ref_mask, frame_masks = _read_meteor_masks_from_zip(zf, data)
        else:
            ref_mask = _load_bw_mask_png(_resolve_mask_path(data.get("mask_path", ""), project_dir) or "")
            loaded_cache: Dict[str, Optional[np.ndarray]] = {}
            for k, rel_p in (data.get("frame_masks") or {}).items():
                resolved = _resolve_mask_path(rel_p, project_dir)
                if resolved:
                    if resolved not in loaded_cache:
                        loaded_cache[resolved] = _load_bw_mask_png(resolved)
                    if loaded_cache[resolved] is not None:
                        frame_masks[int(k)] = loaded_cache[resolved]

    candidates: List[MeteorCandidate] = []
    for raw_c in data.get("candidates", []):
        c_dict = dict(raw_c)
        if "bbox" in c_dict and c_dict["bbox"] is not None:
            c_dict["bbox"] = tuple(int(x) for x in c_dict["bbox"])
        for pt_key in ("start_pt", "end_pt", "reprojected_start", "reprojected_end"):
            if c_dict.get(pt_key) is not None:
                c_dict[pt_key] = (float(c_dict[pt_key][0]), float(c_dict[pt_key][1]))
        if "flux_boost" in c_dict and c_dict["flux_boost"] is not None:
            c_dict["flux_boost"] = float(np.clip(float(c_dict["flux_boost"]), 0.0, 10.0))
        candidates.append(MeteorCandidate(**c_dict))
    data["candidates"] = candidates

    homographies: Dict[int, Optional[np.ndarray]] = {}
    for k, v in (data.get("homographies") or {}).items():
        homographies[int(k)] = np.asarray(v, dtype=np.float32) if v is not None else None
    data["homographies"] = homographies

    if data.get("radiant_point") is not None:
        rp = data["radiant_point"]
        data["radiant_point"] = (float(rp[0]), float(rp[1]))

    data["astrometry"] = _deserialize_astrometry(data.get("astrometry"))

    return data, ref_mask, frame_masks
