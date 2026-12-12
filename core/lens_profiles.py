"""
core/lens_profiles.py - Gestión, parseo y resolución en cascada de perfiles de lente.

Etapa 1:
- Extracción ligera de metadatos EXIF ópticos (tifffile + Pillow + rawpy thumb fallback).
- Parseo de archivos .lcp (XML RDF: PerspectiveModel, FisheyeModel, TCA, VignetteModel).
- Resolución en cascada:
    Nivel 2: ~/.astroloom/lens_profiles/
    Nivel 3: Rutas estándar del sistema de perfiles de cámara/lente (solo lectura)
  (Nivel 1 RAW embebido y Nivel 4 Lensfun XML quedan diferidos a etapas posteriores).
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

_ST_CAMERA_NS = "http://ns.adobe.com/photoshop/1.0/camera-profile"
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_MAX_XML_FILE_BYTES = 32 * 1024 * 1024
_MAX_LENSFUN_ARCHIVE_BYTES = 128 * 1024 * 1024
_XML_UNSAFE_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _parse_xml_safe(filepath: str) -> ET.Element:
    """Parsea XML local bloqueando DTD/<!ENTITY> y archivos desmesurados."""
    with open(filepath, "rb") as f:
        raw = f.read(_MAX_XML_FILE_BYTES + 1)
    if len(raw) > _MAX_XML_FILE_BYTES:
        raise ValueError(f"Archivo XML excede límite seguro ({_MAX_XML_FILE_BYTES} bytes): {filepath}")
    if _XML_UNSAFE_RE.search(raw):
        raise ValueError(f"Declaración DTD/ENTITY prohibida en XML: {filepath}")
    return ET.fromstring(raw)


@dataclass
class OpticalExifMetadata:
    """Metadatos ópticos mínimos extraídos de un RAW, TIFF o JPEG."""

    make: str = ""
    model: str = ""
    lens_model: str = ""
    focal_length_mm: float = 0.0
    aperture_f: float = 0.0
    focus_distance_m: float | None = None
    sensor_crop_factor: float = 1.0


@dataclass
class LensCorrectionProfile:
    """Estructura unificada de parámetros ópticos lista para el motor Rust."""

    source: Literal["raw_embedded", "lcp_local", "lcp_acr", "lensfun", "custom"]
    lens_name: str
    focal_length_mm: float
    aperture_f: float
    focus_distance_m: float | None = None
    sensor_crop_factor: float = 1.0
    camera_make: str = ""
    camera_model: str = ""
    lens_exif_name: str = ""
    model_type: Literal["perspective", "fisheye"] = "perspective"
    # Centro óptico normalizado (0.5, 0.5 por defecto)
    optical_center_x: float = 0.5
    optical_center_y: float = 0.5
    # Modelo Brown-Conrady / PerspectiveModel
    focal_length_norm_x: float = 1.0
    focal_length_norm_y: float = 1.0
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    # Aberración cromática transversal (opcional: (scale_factor, d1, d2, d3) respecto a G)
    tca_red: tuple[float, ...] | None = None
    tca_blue: tuple[float, ...] | None = None
    # Viñeteo radial (opcional, ignorado en backend si hay Master Flat)
    vignette_coeffs: tuple[float, float, float] | None = None
    lcp_path: str | None = None
    distortion_model: Literal["perspective", "ptlens"] = "perspective"
    tca_model: Literal["brown", "poly3"] = "brown"
    lensfun_norm_mode: Literal["lcp", "hugin", "acm"] = "lcp"
    lensfun_aspect_ratio: float = 1.5
    lensfun_calib_crop: float = 1.0


def _to_float(val) -> float | None:
    """Convierte racionales EXIF, tuplas (num, den) o strings a float."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        return float(val.numerator) / float(val.denominator) if val.denominator else None
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None


def _clean_str(val) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore").replace("\x00", "").strip()
    return str(val).replace("\x00", "").strip()


def _extract_from_exif_dict(exif_map: dict, meta: OpticalExifMetadata) -> None:
    """Rellena `meta` a partir de un diccionario de tags EXIF por nombre."""
    if not meta.make:
        meta.make = _clean_str(exif_map.get("Make"))
    if not meta.model:
        meta.model = _clean_str(exif_map.get("Model"))
    if not meta.lens_model:
        meta.lens_model = _clean_str(
            exif_map.get("LensModel") or exif_map.get("Lens") or exif_map.get("LensType")
        )
    if meta.focal_length_mm <= 0.0:
        fl = _to_float(exif_map.get("FocalLength"))
        if fl and fl > 0:
            meta.focal_length_mm = fl
    if meta.aperture_f <= 0.0:
        fn = _to_float(exif_map.get("FNumber"))
        if fn and fn > 0:
            meta.aperture_f = fn
    if meta.focus_distance_m is None:
        fd = _to_float(exif_map.get("SubjectDistance"))
        if fd and fd > 0:
            meta.focus_distance_m = fd
    fl35 = _to_float(exif_map.get("FocalLengthIn35mmFilm"))
    if fl35 and fl35 > 0 and meta.focal_length_mm > 0:
        crop = fl35 / meta.focal_length_mm
        if 0.5 <= crop <= 4.0:
            meta.sensor_crop_factor = round(crop, 2)


def extract_optical_exif(filepath: str) -> OpticalExifMetadata:
    """
    Extrae metadatos ópticos EXIF de RAW, TIFF o JPEG sin dependencias externas.
    Usa tifffile para contenedores TIFF/RAW, Pillow para JPEG/TIFF y thumb de rawpy como fallback.
    """
    meta = OpticalExifMetadata()
    ext = os.path.splitext(filepath)[1].lower()

    # 1. Contenedores TIFF y RAW basados en TIFF (NEF, ARW, CR2, DNG, TIF)
    if ext in {".tif", ".tiff", ".nef", ".arw", ".cr2", ".dng", ".orf", ".rw2", ".pef", ".srw"}:
        try:
            import tifffile

            with tifffile.TiffFile(filepath) as tif:
                page = tif.pages[0]
                tags = {t.name: t.value for t in page.tags.values()}
                exif_ifd = tags.get("ExifTag")
                if isinstance(exif_ifd, dict):
                    tags.update(exif_ifd)
                _extract_from_exif_dict(tags, meta)
        except Exception:
            pass

    # 2. Pillow (JPEG, TIFF, PNG, etc.)
    if not meta.lens_model or meta.focal_length_mm <= 0.0:
        try:
            from PIL import ExifTags, Image

            with Image.open(filepath) as img:
                exif = img.getexif()
                if exif:
                    named = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                    exif_ifd = exif.get_ifd(0x8769)
                    if exif_ifd:
                        for k, v in exif_ifd.items():
                            named[ExifTags.TAGS.get(k, k)] = v
                    _extract_from_exif_dict(named, meta)
        except Exception:
            pass

    # 3. Fallback: miniatura JPEG embebida en RAW (útil para .CR3 y formatos propietarios)
    if (not meta.lens_model or meta.focal_length_mm <= 0.0) and ext in {
        ".cr3",
        ".raf",
        ".nef",
        ".cr2",
        ".arw",
        ".dng",
        ".raw",
    }:
        try:
            import rawpy
            from PIL import ExifTags, Image

            with rawpy.imread(filepath) as raw:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(thumb.data)) as img:
                        exif = img.getexif()
                        if exif:
                            named = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                            exif_ifd = exif.get_ifd(0x8769)
                            if exif_ifd:
                                for k, v in exif_ifd.items():
                                    named[ExifTags.TAGS.get(k, k)] = v
                            _extract_from_exif_dict(named, meta)
        except Exception:
            pass

    return meta


def _lcp_get(elem: ET.Element, name: str) -> str | None:
    """Obtiene un campo `stCamera:<name>` tanto si es atributo RDF como elemento hijo."""
    qname = f"{{{_ST_CAMERA_NS}}}{name}"
    if qname in elem.attrib:
        return elem.attrib[qname]
    child = elem.find(qname)
    if child is not None and child.text is not None:
        return child.text.strip()
    # Fallback sin namespace estricto por si algún generador custom omite URI exacta
    for attr_k, attr_v in elem.attrib.items():
        if attr_k.endswith(f"}}{name}") or attr_k == name:
            return attr_v
    for child in elem:
        if child.tag.endswith(f"}}{name}") or child.tag == name:
            if child.text is not None:
                return child.text.strip()
    return None


def _lcp_find_child(elem: ET.Element, name: str) -> ET.Element | None:
    """Busca un sub-bloque XML hijo directo `stCamera:<name>` (incluyendo `rdf:Description` anidado)."""
    for child in elem:
        if child.tag.endswith(f"}}{name}") or child.tag == name:
            desc = child.find(f"{{{_RDF_NS}}}Description")
            return desc if desc is not None else child
    return None


def _lcp_float(elem: ET.Element, name: str, default: float | None = None) -> float | None:
    raw = _lcp_get(elem, name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_tca_block(block: ET.Element | None) -> tuple[float, float, float, float] | None:
    if block is None:
        return None
    sf = _lcp_float(block, "ScaleFactor")
    p1 = _lcp_float(block, "RadialDistortParam1")
    p2 = _lcp_float(block, "RadialDistortParam2", 0.0)
    p3 = _lcp_float(block, "RadialDistortParam3", 0.0)
    if sf is None and p1 is None:
        return None
    return (1.0 if sf is None else sf, p1 or 0.0, p2 or 0.0, p3 or 0.0)


def parse_lcp_file(
    filepath: str,
    source: Literal["lcp_local", "lcp_acr", "custom"] = "lcp_local",
) -> list[LensCorrectionProfile]:
    """
    Parsea un archivo .lcp (XML RDF) devolviendo todas las entradas con modelo geométrico válido.
    Soporta tanto `<rdf:Description>` como `<rdf:li rdf:parseType="Resource">`.
    """
    root = _parse_xml_safe(filepath)
    profiles: list[LensCorrectionProfile] = []

    for desc in root.iter():
        if not (desc.tag.endswith("}Description") or desc.tag.endswith("}li")):
            continue
        persp = _lcp_find_child(desc, "PerspectiveModel")
        fisheye = _lcp_find_child(desc, "FisheyeModel") if persp is None else None
        geom = persp if persp is not None else fisheye
        if geom is None:
            continue

        k1 = _lcp_float(geom, "RadialDistortParam1")
        k2 = _lcp_float(geom, "RadialDistortParam2", 0.0)
        k3 = _lcp_float(geom, "RadialDistortParam3", 0.0)
        p1 = _lcp_float(geom, "TangentialDistortParam1", 0.0)
        p2 = _lcp_float(geom, "TangentialDistortParam2", 0.0)
        if k1 is None:
            continue

        lens_name = (
            _lcp_get(desc, "LensPrettyName")
            or _lcp_get(desc, "Lens")
            or _lcp_get(desc, "ProfileName")
            or Path(filepath).stem
        )
        focal = _lcp_float(desc, "FocalLength", 0.0) or 0.0
        aperture = _lcp_float(desc, "ApertureValue", 0.0) or 0.0
        focus_dist = _lcp_float(desc, "FocusDistance", None)
        crop = _lcp_float(desc, "SensorFormatFactor", 1.0) or 1.0

        fx = _lcp_float(geom, "FocalLengthX", 1.0) or 1.0
        fy = _lcp_float(geom, "FocalLengthY", fx) or fx
        cx = _lcp_float(geom, "ImageXCenter", 0.5)
        cy = _lcp_float(geom, "ImageYCenter", 0.5)

        tca_red = _parse_tca_block(_lcp_find_child(geom, "ChromaticRedGreenModel"))
        tca_blue = _parse_tca_block(_lcp_find_child(geom, "ChromaticBlueGreenModel"))

        vig_block = _lcp_find_child(geom, "VignetteModel")
        if vig_block is None:
            vig_block = _lcp_find_child(desc, "VignetteModel")
        vignette_coeffs: tuple[float, float, float] | None = None
        if vig_block is not None:
            v1 = _lcp_float(vig_block, "VignetteModelParam1")
            v2 = _lcp_float(vig_block, "VignetteModelParam2", 0.0)
            v3 = _lcp_float(vig_block, "VignetteModelParam3", 0.0)
            if v1 is not None:
                vignette_coeffs = (v1, v2 or 0.0, v3 or 0.0)

        profiles.append(
            LensCorrectionProfile(
                source=source,
                lens_name=lens_name,
                focal_length_mm=focal,
                aperture_f=aperture,
                focus_distance_m=focus_dist,
                sensor_crop_factor=crop,
                camera_make=_lcp_get(desc, "Make") or "",
                camera_model=_lcp_get(desc, "CameraPrettyName") or _lcp_get(desc, "Model") or "",
                lens_exif_name=_lcp_get(desc, "Lens") or "",
                model_type="fisheye" if fisheye is not None else "perspective",
                optical_center_x=0.5 if cx is None else cx,
                optical_center_y=0.5 if cy is None else cy,
                focal_length_norm_x=fx,
                focal_length_norm_y=fy,
                k1=k1,
                k2=k2 or 0.0,
                k3=k3 or 0.0,
                p1=p1 or 0.0,
                p2=p2 or 0.0,
                tca_red=tca_red,
                tca_blue=tca_blue,
                vignette_coeffs=vignette_coeffs,
                lcp_path=str(filepath),
            )
        )

    return profiles


def _parse_aspect_ratio(raw: str | None, default: float = 1.5) -> float:
    if not raw:
        return default
    s = raw.strip()
    if ":" in s:
        parts = s.split(":", 1)
        try:
            num, den = float(parts[0]), float(parts[1])
            return num / den if den > 0 else default
        except ValueError:
            return default
    try:
        val = float(s)
        return val if val > 0 else default
    except ValueError:
        return default


def _attr_float(elem: ET.Element, name: str, default: float | None = None) -> float | None:
    raw = elem.attrib.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _extract_lensfun_tca(
    tca_elems: list[ET.Element], focal: float
) -> tuple[Literal["brown", "poly3"], tuple[float, ...] | None, tuple[float, ...] | None]:
    if not tca_elems:
        return "brown", None, None
    best = min(tca_elems, key=lambda e: abs((_attr_float(e, "focal", focal) or focal) - focal))
    model = (best.attrib.get("model") or "poly3").strip().lower()
    if model == "linear":
        kr = _attr_float(best, "kr")
        kb = _attr_float(best, "kb")
        if kr is None and kb is None:
            return "brown", None, None
        return (
            "brown",
            (1.0 / kr if kr else 1.0, 0.0, 0.0, 0.0) if kr is not None else None,
            (1.0 / kb if kb else 1.0, 0.0, 0.0, 0.0) if kb is not None else None,
        )
    if model == "poly3":
        vr = _attr_float(best, "vr", 1.0) or 1.0
        vb = _attr_float(best, "vb", 1.0) or 1.0
        cr = _attr_float(best, "cr", 0.0) or 0.0
        cb = _attr_float(best, "cb", 0.0) or 0.0
        br = _attr_float(best, "br", 0.0) or 0.0
        bb = _attr_float(best, "bb", 0.0) or 0.0
        return "poly3", (vr, cr, br, 0.0), (vb, cb, bb, 0.0)
    return "brown", None, None


def parse_lensfun_file(
    filepath: str,
    lens_name_filter: str | None = None,
) -> list[LensCorrectionProfile]:
    """
    Parsea un archivo XML de Lensfun (<lensdatabase>) devolviendo entradas `LensCorrectionProfile`.
    Soporta modelos de distorsión `ptlens`, `poly3`, `poly5`, `acm`, TCA `linear`/`poly3` y viñeteo `pa`.
    """
    root = _parse_xml_safe(filepath)
    profiles: list[LensCorrectionProfile] = []

    for lens_el in root.findall("lens"):
        maker = (lens_el.findtext("maker") or "").strip()
        model = (lens_el.findtext("model") or "").strip()
        if not model:
            continue
        lens_name = model if (not maker or maker.lower() in model.lower()) else f"{maker} {model}"
        if lens_name_filter is not None and lens_name != lens_name_filter:
            continue

        calib = lens_el.find("calibration")
        if calib is None:
            continue

        mounts = [m.text.strip() for m in lens_el.findall("mount") if m.text and m.text.strip()]
        camera_make = " ".join(mounts) if mounts else maker
        try:
            calib_crop = float((lens_el.findtext("cropfactor") or "1.0").strip())
        except ValueError:
            calib_crop = 1.0
        aspect = _parse_aspect_ratio(lens_el.findtext("aspect-ratio"), 1.5)

        tca_elems = calib.findall("tca")
        vig_elems = [v for v in calib.findall("vignetting") if (v.attrib.get("model") or "pa").lower() == "pa"]

        for dist in calib.findall("distortion"):
            d_model = (dist.attrib.get("model") or "").strip().lower()
            focal = _attr_float(dist, "focal", 0.0) or 0.0
            real_focal = _attr_float(dist, "real-focal")
            eff_focal = real_focal if (real_focal and real_focal > 0) else focal

            dist_type: Literal["perspective", "ptlens"] = "perspective"
            norm_mode: Literal["lcp", "hugin", "acm"] = "hugin"
            k1 = k2 = k3 = p1 = p2 = 0.0

            if d_model == "ptlens":
                a = _attr_float(dist, "a", 0.0) or 0.0
                b = _attr_float(dist, "b", 0.0) or 0.0
                c = _attr_float(dist, "c", 0.0) or 0.0
                d = 1.0 - a - b - c
                if abs(d) < 1e-6:
                    continue
                k1 = a / (d ** 4)
                k2 = b / (d ** 3)
                k3 = c / (d ** 2)
                dist_type = "ptlens"
            elif d_model == "poly3":
                k1_raw = _attr_float(dist, "k1")
                if k1_raw is None:
                    continue
                d = 1.0 - k1_raw
                if abs(d) < 1e-6:
                    continue
                k1 = k1_raw / (d ** 3)
            elif d_model == "poly5":
                k1_raw = _attr_float(dist, "k1")
                if k1_raw is None:
                    continue
                k1 = k1_raw
                k2 = _attr_float(dist, "k2", 0.0) or 0.0
            elif d_model == "acm":
                k1_raw = _attr_float(dist, "k1")
                if k1_raw is None:
                    continue
                k1 = k1_raw
                k2 = _attr_float(dist, "k2", 0.0) or 0.0
                k3 = _attr_float(dist, "k3", 0.0) or 0.0
                p1 = _attr_float(dist, "k4", 0.0) or 0.0
                p2 = _attr_float(dist, "k5", 0.0) or 0.0
                norm_mode = "acm"
            else:
                continue

            tca_mode, tca_red, tca_blue = _extract_lensfun_tca(tca_elems, focal)

            # Emparejar viñeteo más cercano en focal si existe
            matching_vigs = (
                sorted(
                    vig_elems,
                    key=lambda v: abs((_attr_float(v, "focal", focal) or focal) - focal),
                )
                if vig_elems
                else [None]
            )
            best_vig_focal = (
                _attr_float(matching_vigs[0], "focal", focal) if matching_vigs[0] is not None else focal
            )
            if matching_vigs[0] is not None:
                matching_vigs = [
                    v
                    for v in matching_vigs
                    if abs((_attr_float(v, "focal", focal) or focal) - (best_vig_focal or focal)) < 1e-3
                ]

            for vig in matching_vigs:
                vig_coeffs: tuple[float, float, float] | None = None
                aperture = 0.0
                focus_dist: float | None = None
                if vig is not None:
                    v1 = _attr_float(vig, "k1")
                    v2 = _attr_float(vig, "k2", 0.0) or 0.0
                    v3 = _attr_float(vig, "k3", 0.0) or 0.0
                    if v1 is not None:
                        vig_coeffs = (v1, v2, v3)
                    aperture = _attr_float(vig, "aperture", 0.0) or 0.0
                    focus_dist = _attr_float(vig, "distance")

                profiles.append(
                    LensCorrectionProfile(
                        source="lensfun",
                        lens_name=lens_name,
                        focal_length_mm=eff_focal,
                        aperture_f=aperture,
                        focus_distance_m=focus_dist,
                        sensor_crop_factor=calib_crop,
                        camera_make=camera_make,
                        camera_model="",
                        lens_exif_name=model,
                        model_type="perspective",
                        k1=k1,
                        k2=k2,
                        k3=k3,
                        p1=p1,
                        p2=p2,
                        tca_red=tca_red,
                        tca_blue=tca_blue,
                        vignette_coeffs=vig_coeffs,
                        lcp_path=str(filepath),
                        distortion_model=dist_type,
                        tca_model=tca_mode,
                        lensfun_norm_mode=norm_mode,
                        lensfun_aspect_ratio=aspect,
                        lensfun_calib_crop=calib_crop,
                    )
                )

    return profiles


def select_best_profile_entry(
    entries: Iterable[LensCorrectionProfile],
    exif: OpticalExifMetadata,
) -> LensCorrectionProfile | None:
    """
    Elige la mejor entrada dentro de un .lcp para astrofotografía:
    1) Focal más cercana a la del EXIF.
    2) FocusDistance más cercana a infinito (mayor valor numérico en metros).
    3) Apertura más cercana a la del EXIF.
    """
    candidates = list(entries)
    if not candidates:
        return None

    def _score(p: LensCorrectionProfile) -> tuple[float, float, float]:
        if exif.focal_length_mm > 0 and p.focal_length_mm > 0:
            focal_err = abs(p.focal_length_mm - exif.focal_length_mm) / max(1.0, exif.focal_length_mm)
        else:
            focal_err = 0.0

        # Mayor distancia de enfoque = más cerca de infinito (negativo para minimizar)
        focus_score = -(p.focus_distance_m if p.focus_distance_m is not None else 0.0)

        if exif.aperture_f > 0 and p.aperture_f > 0:
            ap_err = abs(p.aperture_f - exif.aperture_f)
        else:
            ap_err = 0.0

        return (round(focal_err, 4), focus_score, round(ap_err, 3))

    return min(candidates, key=_score)


def default_local_profiles_dir() -> Path:
    from core.config_manager import get_app_root, is_portable_mode
    if is_portable_mode():
        return Path(get_app_root()) / "lens_profiles" / "local"
    return Path.home() / ".astroloom" / "lens_profiles"


def default_workspace_profiles_dir() -> Path:
    """Carpeta `lens_profiles/` junto al código/ejecutable de AstroLoom."""
    from core.config_manager import get_app_root
    return Path(get_app_root()) / "lens_profiles"


def default_lensfun_dir() -> Path:
    """Carpeta local donde se aloja la base de datos XML de Lensfun."""
    return default_workspace_profiles_dir() / "lensfun"


def default_acr_profile_dirs() -> list[Path]:
    """Rutas estándar del sistema de perfiles de lente según SO (solo lectura)."""
    dirs: list[Path] = []
    if sys.platform == "win32":
        dirs.append(Path(r"C:\ProgramData\Adobe\CameraRaw\LensProfiles\1.0"))
        appdata = os.environ.get("APPDATA")
        if appdata:
            dirs.append(Path(appdata) / "Adobe" / "CameraRaw" / "LensProfiles" / "1.0")
    elif sys.platform == "darwin":
        dirs.append(Path("/Library/Application Support/Adobe/CameraRaw/LensProfiles/1.0"))
        dirs.append(Path.home() / "Library/Application Support/Adobe/CameraRaw/LensProfiles/1.0")
    else:
        dirs.append(Path.home() / ".local/share/Adobe/CameraRaw/LensProfiles/1.0")
    return dirs


def _norm_tokens(text: str) -> set[str]:
    """Normaliza nombres de lentes/cámaras unificando focales (`21.0 mm` -> `21mm`) y aperturas (`1.4G` -> `1.4`)."""
    s = text.lower()
    # Unificar "21.0 mm" / "21 mm" -> "21mm"
    s = re.sub(r"(\d+(?:\.\d+)?)\s*mm\b", lambda m: f"{float(m.group(1)):g}mm", s)
    # Quitar prefijo f/ y sufijos de montura en apertura (ej. f/1.4G -> 1.4)
    s = re.sub(r"\bf/?(\d+(?:\.\d+)?)[a-z]*\b", r"\1", s)
    s = re.sub(r"\b(\d+\.\d+)[a-z]+\b", r"\1", s)
    return {t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s) if len(t) >= 2}


LENSFUN_DB_URL = "https://codeload.github.com/lensfun/lensfun/tar.gz/refs/heads/master"


def has_lensfun_db(lensfun_dir: Path | None = None) -> bool:
    """Indica si hay archivos XML de Lensfun en `lens_profiles/lensfun/`."""
    root = Path(lensfun_dir) if lensfun_dir is not None else default_lensfun_dir()
    return root.exists() and root.is_dir() and any(root.glob("*.xml"))


def download_lensfun_db(
    target_dir: Path | None = None,
    progress_cb=None,
    timeout: int = 30,
) -> int:
    """
    Descarga la base de datos XML oficial de Lensfun (data/db/*.xml) y la aloja en `lens_profiles/lensfun/`.
    Devuelve el número de archivos XML instalados.
    """
    import tarfile
    import urllib.request

    dest = Path(target_dir) if target_dir is not None else default_lensfun_dir()
    dest.mkdir(parents=True, exist_ok=True)

    from core.config_manager import open_url

    req = urllib.request.Request(LENSFUN_DB_URL, headers={"User-Agent": "AstroLoom/1.0"})
    buf = io.BytesIO()
    with open_url(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        if total > _MAX_LENSFUN_ARCHIVE_BYTES:
            raise ValueError("El paquete remoto de Lensfun excede el tamaño máximo permitido.")
        downloaded = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            downloaded += len(chunk)
            if downloaded > _MAX_LENSFUN_ARCHIVE_BYTES:
                raise ValueError("El paquete de Lensfun excede el límite seguro durante la descarga.")
            buf.write(chunk)
            if progress_cb is not None:
                progress_cb(downloaded, total)

    buf.seek(0)
    count = 0
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            norm_name = member.name.replace("\\", "/")
            if "/data/db/" not in norm_name or not norm_name.lower().endswith(".xml"):
                continue
            fname = Path(norm_name).name
            if not fname or fname in (".", "..") or "/" in fname or "\\" in fname:
                continue
            if member.size > _MAX_XML_FILE_BYTES:
                raise ValueError(f"Entrada XML de Lensfun excede límite seguro: {fname}")
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            xml_bytes = fobj.read(_MAX_XML_FILE_BYTES + 1)
            if len(xml_bytes) > _MAX_XML_FILE_BYTES:
                raise ValueError(f"Entrada XML de Lensfun excede límite seguro: {fname}")
            final_path = dest / fname
            tmp_fd, tmp_name = tempfile.mkstemp(dir=dest, prefix=f".{fname}.", suffix=".tmp")
            try:
                with os.fdopen(tmp_fd, "wb") as tfp:
                    tfp.write(xml_bytes)
                os.replace(tmp_name, final_path)
            except Exception:
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
                raise
            count += 1

    if count == 0:
        raise RuntimeError("El paquete de Lensfun no contenía archivos XML en data/db/")
    return count


class LensProfileManager:
    """Indexa perfiles .lcp (Nivel 2 local, Nivel 3 ACR) y XML de Lensfun (Nivel 4) con caché en disco."""

    def __init__(
        self,
        local_dir: Path | None = None,
        acr_dirs: list[Path] | None = None,
        extra_local_dirs: list[Path] | None = None,
        lensfun_dir: Path | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.local_dir = Path(local_dir) if local_dir is not None else default_local_profiles_dir()
        if extra_local_dirs is not None:
            self.extra_local_dirs = [Path(d) for d in extra_local_dirs]
        elif local_dir is None:
            self.extra_local_dirs = [default_workspace_profiles_dir()]
        else:
            self.extra_local_dirs = []
        if lensfun_dir is not None:
            self.lensfun_dir: Path | None = Path(lensfun_dir)
        elif local_dir is None:
            self.lensfun_dir = default_lensfun_dir()
        else:
            self.lensfun_dir = None
        self.acr_dirs = [Path(d) for d in acr_dirs] if acr_dirs is not None else default_acr_profile_dirs()
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else (self.local_dir.parent / "lens_profiles_index.json")
        )
        # Cada entrada del índice es un dict ligero; las entradas completas se parsean bajo demanda (lazy)
        self._index: list[dict[str, Any]] = []
        self._parsed_cache: dict[tuple[str, str], list[LensCorrectionProfile]] = {}

    def _get_entries_for_item(self, item: dict[str, Any]) -> list[LensCorrectionProfile]:
        path = item["path"]
        src = item["source"]
        cache_key = (path, item.get("lens_name", "") if src == "lensfun" else "")
        cached = self._parsed_cache.get(cache_key)
        if cached is None:
            if src == "lensfun":
                cached = parse_lensfun_file(path, lens_name_filter=item.get("lens_name"))
            else:
                cached = parse_lcp_file(path, source=src)
            self._parsed_cache[cache_key] = cached
        return cached

    @staticmethod
    def _scan_dir_lcp_meta(
        root: Path, source: Literal["lcp_local", "lcp_acr"]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not root.exists() or not root.is_dir():
            return out
        for lcp_path in sorted(root.rglob("*.lcp")):
            try:
                entries = parse_lcp_file(str(lcp_path), source=source)
                if not entries:
                    continue
                rep = entries[0]
                out.append(
                    {
                        "source": source,
                        "path": str(lcp_path),
                        "lens_name": rep.lens_name,
                        "lens_exif_name": rep.lens_exif_name,
                        "camera_make": rep.camera_make,
                        "camera_model": rep.camera_model,
                        "sensor_crop_factor": rep.sensor_crop_factor,
                        "model_type": rep.model_type,
                        "entries_count": len(entries),
                    }
                )
            except Exception:
                continue
        return out

    @staticmethod
    def _scan_dir_lensfun_meta(root: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not root.exists() or not root.is_dir():
            return out
        for xml_path in sorted(root.glob("*.xml")):
            try:
                entries = parse_lensfun_file(str(xml_path))
                by_lens: dict[str, list[LensCorrectionProfile]] = {}
                for e in entries:
                    by_lens.setdefault(e.lens_name, []).append(e)
                for lens_name, group in by_lens.items():
                    rep = group[0]
                    out.append(
                        {
                            "source": "lensfun",
                            "path": str(xml_path),
                            "lens_name": lens_name,
                            "lens_exif_name": rep.lens_exif_name,
                            "camera_make": rep.camera_make,
                            "camera_model": "",
                            "sensor_crop_factor": rep.sensor_crop_factor,
                            "model_type": rep.model_type,
                            "entries_count": len(group),
                        }
                    )
            except Exception:
                continue
        return out

    @staticmethod
    def _dir_signature(dirs: list[Path], pattern: str) -> str:
        count = 0
        max_mtime = 0
        for root in dirs:
            if not root.exists() or not root.is_dir():
                continue
            for p in root.rglob(pattern):
                count += 1
                try:
                    mt = p.stat().st_mtime_ns
                    if mt > max_mtime:
                        max_mtime = mt
                except OSError:
                    pass
        return f"{count}:{max_mtime}"

    def _load_cached_group(
        self, sig_key: str, items_key: str, dirs: list[Path], pattern: str, scanner
    ) -> list[dict[str, Any]]:
        sig = self._dir_signature(dirs, pattern)
        if sig.startswith("0:"):
            return []
        data: dict[str, Any] = {}
        try:
            if self.cache_path.exists():
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if data.get(sig_key) == sig and isinstance(data.get(items_key), list):
                    return data[items_key]
        except Exception:
            data = {}

        items = scanner()
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            data[sig_key] = sig
            data[items_key] = items
            self.cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        return items

    def refresh_index(self) -> int:
        """Escanea Nivel 2 (local) y carga Nivel 3 (ACR) + Nivel 4 (Lensfun) desde caché JSON."""
        self._index.clear()
        self._parsed_cache.clear()

        local_roots: list[Path] = [self.local_dir]
        for d in self.extra_local_dirs:
            if d != self.local_dir:
                local_roots.append(d)

        for d in local_roots:
            self._index.extend(self._scan_dir_lcp_meta(d, "lcp_local"))

        self._index.extend(
            self._load_cached_group(
                "acr_signature",
                "items",
                self.acr_dirs,
                "*.lcp",
                lambda: [it for d in self.acr_dirs for it in self._scan_dir_lcp_meta(d, "lcp_acr")],
            )
        )
        if self.lensfun_dir is not None:
            lf_dir = self.lensfun_dir
            self._index.extend(
                self._load_cached_group(
                    "lensfun_signature",
                    "lensfun_items",
                    [lf_dir],
                    "*.xml",
                    lambda: self._scan_dir_lensfun_meta(lf_dir),
                )
            )
        return len(self._index)

    def import_lcp(self, src_filepath: str) -> Path:
        """Valida e importa un archivo .lcp al directorio local de AstroLoom."""
        src = Path(src_filepath)
        if not src.exists() or src.suffix.lower() != ".lcp":
            raise ValueError(f"Archivo .lcp inválido: {src_filepath}")
        entries = parse_lcp_file(str(src), source="lcp_local")
        if not entries:
            raise ValueError(f"El archivo .lcp no contiene modelos geométricos válidos: {src.name}")

        self.local_dir.mkdir(parents=True, exist_ok=True)
        dst = self.local_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        self.refresh_index()
        return dst

    def list_available_profiles(self) -> list[dict]:
        """Devuelve resumen de perfiles indexados para poblar el selector de la UI."""
        if not self._index:
            self.refresh_index()
        return list(self._index)

    def resolve_for_exif(self, exif: OpticalExifMetadata) -> LensCorrectionProfile | None:
        """
        Resuelve el mejor perfil para `exif` respetando cascada:
        Nivel 2 (lcp_local) antes que Nivel 3 (lcp_acr).
        """
        if not self._index:
            self.refresh_index()

        lens_tokens = _norm_tokens(exif.lens_model)
        if not lens_tokens:
            return None
        exif_make_tokens = _norm_tokens(exif.make)

        best_rank: tuple[int, float, float] | None = None
        best_item: dict[str, Any] | None = None

        for item in self._index:
            cam_make = item.get("camera_make", "")
            # Evitar falsos positivos cruzando fabricantes de cámara (p.ej. Leica vs Nikon)
            if exif_make_tokens and cam_make:
                prof_make_tokens = _norm_tokens(cam_make)
                if prof_make_tokens and not (exif_make_tokens & prof_make_tokens):
                    continue

            candidate_token_sets = [_norm_tokens(item.get("lens_name", ""))]
            if item.get("lens_exif_name"):
                candidate_token_sets.append(_norm_tokens(item["lens_exif_name"]))

            best_jaccard = 0.0
            for prof_tokens in candidate_token_sets:
                if not prof_tokens:
                    continue
                overlap = len(lens_tokens & prof_tokens)
                if overlap > 0:
                    j = overlap / len(lens_tokens | prof_tokens)
                    if j > best_jaccard:
                        best_jaccard = j

            if best_jaccard < 0.5:
                continue

            # Prioridad estricta de nivel: 0 = lcp_local, 1 = lcp_acr, 2 = lensfun
            src = item["source"]
            level_prio = 0 if src == "lcp_local" else (1 if src == "lcp_acr" else 2)
            cam_bonus = 0.0 if (exif_make_tokens and exif_make_tokens & _norm_tokens(cam_make)) else 0.1
            crop = float(item.get("sensor_crop_factor", 1.0) or 1.0)
            rank = (level_prio, -best_jaccard + cam_bonus, abs(crop - exif.sensor_crop_factor))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_item = item

        if best_item is None:
            return None
        entries = self._get_entries_for_item(best_item)
        best = select_best_profile_entry(entries, exif)
        if best is not None and best.source == "lensfun" and exif.sensor_crop_factor > 0:
            best.sensor_crop_factor = exif.sensor_crop_factor
        return best

    def resolve_for_image(self, filepath: str) -> tuple[LensCorrectionProfile | None, OpticalExifMetadata]:
        """Extrae EXIF de `filepath` y resuelve el perfil óptimo."""
        exif = extract_optical_exif(filepath)
        return self.resolve_for_exif(exif), exif


_SHARED_MANAGER_LOCK = threading.Lock()
_SHARED_MANAGER: LensProfileManager | None = None


def get_shared_lens_manager() -> LensProfileManager:
    """Singleton compartido entre Stacker, Panorámicas y Revelador para evitar re-escaneos."""
    global _SHARED_MANAGER
    with _SHARED_MANAGER_LOCK:
        if _SHARED_MANAGER is None:
            _SHARED_MANAGER = LensProfileManager()
        return _SHARED_MANAGER


# ============================================================================
# Etapa 3: Puente serializable + caché por resolución para Rust LensRemapGrid
# ============================================================================

_GRID_CACHE_LOCK = threading.Lock()
_GRID_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_MAX_GRID_CACHE = 32


def profile_to_grid_config(
    profile: LensCorrectionProfile,
    *,
    has_master_flat: bool,
    apply_tca: bool = True,
    apply_vignette: bool = False,
    auto_crop: bool = True,
) -> dict[str, Any]:
    """
    Convierte un `LensCorrectionProfile` en un dict serializable para workers/hilos.
    Bloqueo duro: si existe Master Flat activo, fuerza `apply_vignette = False`.
    """
    eff_vignette = bool(apply_vignette and not has_master_flat and profile.vignette_coeffs is not None)
    return {
        "lens_name": profile.lens_name,
        "source": profile.source,
        "optical_center_x": float(profile.optical_center_x),
        "optical_center_y": float(profile.optical_center_y),
        "focal_length_norm_x": float(profile.focal_length_norm_x),
        "focal_length_norm_y": float(profile.focal_length_norm_y),
        "k1": float(profile.k1),
        "k2": float(profile.k2),
        "k3": float(profile.k3),
        "p1": float(profile.p1),
        "p2": float(profile.p2),
        "tca_red": tuple(float(v) for v in profile.tca_red) if (apply_tca and profile.tca_red) else None,
        "tca_blue": tuple(float(v) for v in profile.tca_blue) if (apply_tca and profile.tca_blue) else None,
        "vignette_coeffs": (
            tuple(float(v) for v in profile.vignette_coeffs) if profile.vignette_coeffs else None
        ),
        "auto_crop": bool(auto_crop),
        "apply_vignette": eff_vignette,
        "distortion_model": profile.distortion_model,
        "tca_model": profile.tca_model,
        "lensfun_norm_mode": profile.lensfun_norm_mode,
        "lensfun_aspect_ratio": float(profile.lensfun_aspect_ratio),
        "lensfun_calib_crop": float(profile.lensfun_calib_crop),
        "sensor_crop_factor": float(profile.sensor_crop_factor),
        "focal_length_mm": float(profile.focal_length_mm),
    }


def get_or_build_lens_grid(width: int, height: int, lens_config: dict[str, Any]):
    """Devuelve un `astroloom_rs.LensRemapGrid` cacheado para `(width, height, lens_config)`."""
    import astroloom_rs

    tca_r = tuple(lens_config["tca_red"]) if lens_config.get("tca_red") else None
    tca_b = tuple(lens_config["tca_blue"]) if lens_config.get("tca_blue") else None
    vig = tuple(lens_config["vignette_coeffs"]) if lens_config.get("vignette_coeffs") else None
    apply_vig = bool(lens_config.get("apply_vignette", False))
    auto_crop = bool(lens_config.get("auto_crop", True))
    dist_model = str(lens_config.get("distortion_model", "perspective"))
    tca_model = str(lens_config.get("tca_model", "brown"))
    norm_mode = str(lens_config.get("lensfun_norm_mode", "lcp"))

    fx_norm = float(lens_config.get("focal_length_norm_x", 1.0))
    fy_norm = float(lens_config.get("focal_length_norm_y", 1.0))
    vig_norm_scale = 1.0

    if norm_mode in {"hugin", "acm"}:
        max_dim = float(max(width, height))
        diag = math.hypot(width, height)
        calib_crop = float(lens_config.get("lensfun_calib_crop", 1.0) or 1.0)
        sensor_crop = float(lens_config.get("sensor_crop_factor", 1.0) or 1.0)
        crop_ratio = sensor_crop / calib_crop
        if norm_mode == "hugin":
            aspect = float(lens_config.get("lensfun_aspect_ratio", 0.0) or 0.0)
            if aspect <= 0:
                aspect = max_dim / max(1.0, float(min(width, height)))
            norm_px = diag / (2.0 * math.hypot(aspect, 1.0)) * crop_ratio
        else:
            focal_mm = float(lens_config.get("focal_length_mm", 50.0) or 50.0)
            norm_px = focal_mm * sensor_crop * diag / math.hypot(36.0, 24.0)
        fx_norm = norm_px / max_dim
        fy_norm = fx_norm
        vig_norm_px = 0.5 * diag * crop_ratio
        if vig_norm_px > 0:
            vig_norm_scale = norm_px / vig_norm_px

    key = (
        int(width),
        int(height),
        float(lens_config.get("optical_center_x", 0.5)),
        float(lens_config.get("optical_center_y", 0.5)),
        fx_norm,
        fy_norm,
        float(lens_config.get("k1", 0.0)),
        float(lens_config.get("k2", 0.0)),
        float(lens_config.get("k3", 0.0)),
        float(lens_config.get("p1", 0.0)),
        float(lens_config.get("p2", 0.0)),
        tca_r,
        tca_b,
        vig if apply_vig else None,
        auto_crop,
        apply_vig,
        dist_model,
        tca_model,
        round(vig_norm_scale, 8),
    )

    with _GRID_CACHE_LOCK:
        grid = _GRID_CACHE.get(key)
        if grid is None:
            grid = astroloom_rs.LensRemapGrid(
                int(width),
                int(height),
                key[2],
                key[3],
                key[4],
                key[5],
                key[6],
                key[7],
                key[8],
                key[9],
                key[10],
                tca_r,
                tca_b,
                vig,
                auto_crop,
                apply_vig,
                dist_model,
                tca_model,
                vig_norm_scale,
            )
            _GRID_CACHE[key] = grid
            while len(_GRID_CACHE) > _MAX_GRID_CACHE:
                _GRID_CACHE.popitem(last=False)
        else:
            _GRID_CACHE.move_to_end(key)
        return grid


def apply_lens_correction_to_frame(frame, lens_config: dict[str, Any] | None):
    """Aplica rectificado óptico en float32 mediante `LensRemapGrid` si `lens_config` está activo."""
    if not lens_config:
        return frame
    import numpy as np

    h, w = frame.shape[:2]
    grid = get_or_build_lens_grid(w, h, lens_config)
    arr = np.ascontiguousarray(frame, dtype=np.float32)
    return grid.remap_image_f32(arr)


def apply_lens_correction_to_mask(mask, lens_config: dict[str, Any] | None):
    """Transforma `sky_mask` (2D float32) con el mismo `LensRemapGrid` (interpolación bilineal)."""
    if mask is None or not lens_config:
        return mask
    import numpy as np

    h, w = mask.shape[:2]
    grid = get_or_build_lens_grid(w, h, lens_config)
    arr = np.ascontiguousarray(np.squeeze(mask), dtype=np.float32)
    return grid.remap_mask_f32(arr)


def lens_config_signature(lens_config: dict[str, Any] | None) -> tuple | None:
    """Firma geométrica determinista para verificar si una máscara ya coincide con `lens_config`."""
    if not lens_config:
        return None
    return (
        str(lens_config.get("distortion_model", "perspective")),
        str(lens_config.get("lensfun_norm_mode", "lcp")),
        round(float(lens_config.get("optical_center_x", 0.5)), 6),
        round(float(lens_config.get("optical_center_y", 0.5)), 6),
        round(float(lens_config.get("focal_length_norm_x", 1.0)), 6),
        round(float(lens_config.get("focal_length_norm_y", 1.0)), 6),
        round(float(lens_config.get("k1", 0.0)), 7),
        round(float(lens_config.get("k2", 0.0)), 7),
        round(float(lens_config.get("k3", 0.0)), 7),
        round(float(lens_config.get("p1", 0.0)), 7),
        round(float(lens_config.get("p2", 0.0)), 7),
        bool(lens_config.get("auto_crop", True)),
    )
