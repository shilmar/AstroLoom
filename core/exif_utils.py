# core/exif_utils.py
"""
Lector EXIF rápido y unificado con caché LRU en memoria.

Prioriza lectura directa de cabeceras (`tifffile` para RAW/TIFF basados en TIFF,
`PIL.Image` para JPEG/PNG/WebP y `astroloom_rs.scan_raw_metadata_rs` para RAWs),
reservando fallbacks lentos (`rawpy`, FITS) únicamente bajo demanda cuando faltan
los campos solicitados por el módulo llamador.
"""

from __future__ import annotations

from collections import OrderedDict
import datetime
import io
import os
import threading
from typing import Any, Dict, Iterable, Optional, Tuple

from core.io_utils import RAW_EXTENSIONS as _RAW_EXTS

_TIFF_RAW_EXTS = frozenset({
    ".tif", ".tiff", ".nef", ".cr2", ".dng", ".arw", ".orf", ".rw2", ".pef", ".srw", ".raw"
})
_FITS_EXTS = frozenset({".fits", ".fit", ".fts"})
_NON_EXIF_EXTS = frozenset({".cr3", ".raf", ".fits", ".fit", ".fts", ".xisf", ".devloom", ".astrometeor"})

_EXIF_CACHE_MAX = 512
_EXIF_CACHE: OrderedDict[Tuple[str, int, int], Dict[str, Any]] = OrderedDict()
_EXIF_CACHE_LOCK = threading.Lock()


def clear_exif_cache() -> None:
    """Limpia la caché en memoria de metadatos EXIF."""
    with _EXIF_CACHE_LOCK:
        _EXIF_CACHE.clear()


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        return float(val.numerator) / float(val.denominator) if val.denominator else None
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None


def _to_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (tuple, list)):
        if not val:
            return None
        val = val[0]
    try:
        return int(round(float(val)))
    except (ValueError, TypeError):
        return None


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray)):
        return bytes(val).decode("utf-8", errors="ignore").replace("\x00", "").strip()
    return str(val).replace("\x00", "").strip()


def _parse_exif_datetime(val: Any) -> Optional[float]:
    txt = _clean_str(val)
    if not txt:
        return None
    txt = txt.replace("T", " ").split(".")[0].strip()
    if len(txt) >= 19 and txt[4] in (":", "/") and txt[7] in (":", "/"):
        txt = f"{txt[:4]}-{txt[5:7]}-{txt[8:10]}{txt[10:19]}"
    try:
        return float(datetime.datetime.fromisoformat(txt[:19]).timestamp())
    except ValueError:
        return None


def _extract_from_tag_map(tag_map: Dict[str, Any], out: Dict[str, Any]) -> None:
    if out.get("exp") is None:
        v = _to_float(tag_map.get("ExposureTime"))
        if v and v > 0.0:
            out["exp"] = v
    if out.get("iso") is None:
        v = _to_int(
            tag_map.get("ISOSpeedRatings")
            or tag_map.get("PhotographicSensitivity")
            or tag_map.get("RecommendedExposureIndex")
        )
        if v and v > 0:
            out["iso"] = v
    if out.get("aperture") is None:
        v = _to_float(tag_map.get("FNumber"))
        if v and v > 0.0:
            out["aperture"] = v
    if out.get("focal_length_mm") is None:
        v = _to_float(tag_map.get("FocalLength"))
        if v and v > 0.0:
            out["focal_length_mm"] = v
    if out.get("focal_length_35mm") is None:
        v = _to_float(tag_map.get("FocalLengthIn35mmFilm"))
        if v and v > 0.0:
            out["focal_length_35mm"] = v
    if out.get("focus_distance_m") is None:
        v = _to_float(tag_map.get("SubjectDistance"))
        if v and v > 0.0:
            out["focus_distance_m"] = v
    if out.get("timestamp") is None:
        for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
            ts = _parse_exif_datetime(tag_map.get(key))
            if ts and ts > 0.0:
                out["timestamp"] = ts
                break
    if not out.get("make"):
        s = _clean_str(tag_map.get("Make"))
        if s:
            out["make"] = s
    if not out.get("model"):
        s = _clean_str(tag_map.get("Model"))
        if s:
            out["model"] = s
    if not out.get("lens_model"):
        s = _clean_str(
            tag_map.get("LensModel") or tag_map.get("Lens") or tag_map.get("LensType")
        )
        if s:
            out["lens_model"] = s


def _read_pil_exif_into(img_or_path: Any, out: Dict[str, Any]) -> None:
    from PIL import ExifTags, Image

    def _from_img(img: Any) -> None:
        exif = img.getexif() if hasattr(img, "getexif") else None
        if exif:
            named = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            try:
                exif_ifd = exif.get_ifd(0x8769)
                if exif_ifd:
                    for k, v in exif_ifd.items():
                        named[ExifTags.TAGS.get(k, k)] = v
            except Exception:
                pass
            _extract_from_tag_map(named, out)
        # Fallback para tags heredados de _getexif() no presentes en getexif()
        if hasattr(img, "_getexif"):
            legacy = img._getexif()
            if legacy:
                named_legacy = {ExifTags.TAGS.get(k, k): v for k, v in legacy.items()}
                _extract_from_tag_map(named_legacy, out)

    if isinstance(img_or_path, str):
        with Image.open(img_or_path) as img:
            _from_img(img)
    else:
        _from_img(img_or_path)


def _needs_any(out: Dict[str, Any], require: Iterable[str]) -> bool:
    for key in require:
        val = out.get(key)
        if val is None or val == "":
            return True
    return False


def read_fast_exif(
    filepath: str,
    *,
    require: Tuple[str, ...] = (),
    allow_fits: bool = False,
    allow_raw_thumb: bool = False,
    allow_raw_other: bool = False,
) -> Dict[str, Any]:
    """
    Extrae un diccionario unificado de metadatos EXIF usando primero lectura rápida
    de cabeceras y ejecutando fallbacks lentos solo si falta algún campo en `require`.

    Claves devueltas (si están disponibles):
    `exp`, `iso`, `aperture`, `focal_length_mm`, `focal_length_35mm`,
    `focus_distance_m`, `timestamp`, `make`, `model`, `lens_model`.
    """
    if not filepath:
        return {}
    try:
        st = os.stat(filepath)
        cache_key: Optional[Tuple[str, int, int]] = (
            os.path.abspath(filepath),
            int(st.st_mtime_ns),
            int(st.st_size),
        )
    except OSError:
        return {}

    with _EXIF_CACHE_LOCK:
        cached = _EXIF_CACHE.get(cache_key)
        if cached is not None:
            _EXIF_CACHE.move_to_end(cache_key)
            data = dict(cached)
            done_stages = set(cached.get("_stages", ()))
        else:
            data = {}
            done_stages = set()

    ext = os.path.splitext(filepath)[1].lower()

    # 1. Pasada rápida (<1-2 ms): tifffile / PIL + cabecera Rust para RAWs
    if "fast" not in done_stages:
        if ext in _TIFF_RAW_EXTS:
            try:
                import tifffile
                with tifffile.TiffFile(filepath) as tif:
                    if tif.pages:
                        page = tif.pages[0]
                        tags = {t.name: t.value for t in page.tags.values()}
                        exif_ifd = tags.get("ExifTag")
                        if isinstance(exif_ifd, dict):
                            tags.update(exif_ifd)
                        _extract_from_tag_map(tags, data)
            except Exception:
                pass
            if ext in {".tif", ".tiff"} and not data:
                try:
                    _read_pil_exif_into(filepath, data)
                except Exception:
                    pass
        elif ext not in _NON_EXIF_EXTS:
            try:
                _read_pil_exif_into(filepath, data)
            except Exception:
                pass

        _rs_require = require or ("exp", "iso", "aperture", "focal_length_mm", "timestamp", "lens_model")
        if (ext in _RAW_EXTS or ext in _FITS_EXTS) and _needs_any(data, _rs_require):
            try:
                import astroloom_rs
                if hasattr(astroloom_rs, "scan_raw_metadata_rs"):
                    rmeta = astroloom_rs.scan_raw_metadata_rs(filepath)
                    if rmeta.get("is_valid"):
                        if data.get("exp") is None:
                            e = _to_float(rmeta.get("exposure_time"))
                            if e and e > 0.0:
                                data["exp"] = e
                        if data.get("iso") is None:
                            iv = _to_int(rmeta.get("iso"))
                            if iv and iv > 0:
                                data["iso"] = iv
                        if not data.get("make"):
                            mk = _clean_str(rmeta.get("make"))
                            if mk:
                                data["make"] = mk
                        if not data.get("model"):
                            md = _clean_str(rmeta.get("model"))
                            if md:
                                data["model"] = md
                        if data.get("focal_length_mm") is None:
                            fl = _to_float(rmeta.get("focal_length"))
                            if fl and fl > 0.0:
                                data["focal_length_mm"] = fl
                        if data.get("focal_length_35mm") is None:
                            f35 = _to_float(rmeta.get("focal_length_35mm"))
                            if f35 and f35 > 0.0:
                                data["focal_length_35mm"] = f35
                        if data.get("aperture") is None:
                            fn = _to_float(rmeta.get("f_number"))
                            if fn and fn > 0.0:
                                data["aperture"] = fn
                        if not data.get("lens_model"):
                            lm = _clean_str(rmeta.get("lens_model"))
                            if lm:
                                data["lens_model"] = lm
                        if data.get("timestamp") is None:
                            ts = _parse_exif_datetime(rmeta.get("datetime"))
                            if ts and ts > 0.0:
                                data["timestamp"] = ts
            except Exception:
                pass
        done_stages.add("fast")

    # 2. FITS (cabecera ya cubierta por streaming_io en paso 1; etapa marcada sin astropy)
    if allow_fits and "fits" not in done_stages and ext in _FITS_EXTS:
        done_stages.add("fits")

    # 3-4. Apertura única de rawpy para miniatura JPEG embebida y/o rawpy.other
    need_thumb = allow_raw_thumb and "thumb" not in done_stages and ext in _RAW_EXTS and _needs_any(data, require)
    need_other = allow_raw_other and "raw_other" not in done_stages and ext in _RAW_EXTS and _needs_any(data, require)
    if need_thumb or need_other:
        try:
            import rawpy
            with rawpy.imread(filepath) as raw:
                if need_thumb:
                    try:
                        from PIL import Image
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            with Image.open(io.BytesIO(thumb.data)) as img:
                                _read_pil_exif_into(img, data)
                    except Exception:
                        pass
                    done_stages.add("thumb")

                if need_other and _needs_any(data, require):
                    other = getattr(raw, "other", None)
                    if other:
                        if data.get("exp") is None:
                            s = getattr(other, "shutter_speed", None) or getattr(other, "shutter", None)
                            sv = _to_float(s)
                            if sv and sv > 0.0:
                                data["exp"] = sv
                        if data.get("iso") is None:
                            iv = _to_int(getattr(other, "iso_speed", None) or getattr(other, "iso", None))
                            if iv and iv > 0:
                                data["iso"] = iv
                        if data.get("aperture") is None:
                            av = _to_float(getattr(other, "aperture", None))
                            if av and av > 0.0:
                                data["aperture"] = av
                        if data.get("focal_length_mm") is None:
                            fl = _to_float(getattr(other, "focal_len", None))
                            if fl and fl > 0.0:
                                data["focal_length_mm"] = fl
                        if data.get("timestamp") is None:
                            t = getattr(other, "timestamp", None)
                            if isinstance(t, datetime.datetime):
                                data["timestamp"] = float(t.timestamp())
                            else:
                                tv = _to_float(t)
                                if tv and tv > 0.0:
                                    data["timestamp"] = tv
                    done_stages.add("raw_other")
        except Exception:
            if need_thumb:
                done_stages.add("thumb")
            if need_other:
                done_stages.add("raw_other")

    to_cache = dict(data)
    to_cache["_stages"] = tuple(sorted(done_stages))
    with _EXIF_CACHE_LOCK:
        _EXIF_CACHE[cache_key] = to_cache
        _EXIF_CACHE.move_to_end(cache_key)
        while len(_EXIF_CACHE) > _EXIF_CACHE_MAX:
            _EXIF_CACHE.popitem(last=False)

    data.pop("_stages", None)
    return data
