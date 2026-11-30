"""
core/lens_profiles.py - Gestión, parseo y resolución en cascada de perfiles de lente.

Etapa 1:
- Extracción ligera de metadatos EXIF ópticos (tifffile + Pillow + rawpy thumb fallback).
- Parseo de archivos Adobe .lcp (XML RDF: PerspectiveModel, FisheyeModel, TCA, VignetteModel).
- Resolución en cascada:
    Nivel 2: ~/.astroloom/lens_profiles/
    Nivel 3: Rutas estándar Adobe Camera Raw / DNG Converter (solo lectura)
  (Nivel 1 RAW embebido y Nivel 4 Lensfun XML quedan diferidos a etapas posteriores).
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

_ST_CAMERA_NS = "http://ns.adobe.com/photoshop/1.0/camera-profile"
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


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
    # Modelo Brown-Conrady / Adobe PerspectiveModel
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
    Parsea un archivo Adobe .lcp (XML RDF) devolviendo todas las entradas con modelo geométrico válido.
    Soporta tanto `<rdf:Description>` como `<rdf:li rdf:parseType="Resource">`.
    """
    tree = ET.parse(filepath)
    root = tree.getroot()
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
    return Path.home() / ".astroloom" / "lens_profiles"


def default_workspace_profiles_dir() -> Path:
    """Carpeta `lens_profiles/` junto al código/ejecutable de AstroLoom."""
    return Path(__file__).resolve().parent.parent / "lens_profiles"


def default_acr_profile_dirs() -> list[Path]:
    """Rutas estándar de Adobe Camera Raw / DNG Converter según SO (solo lectura)."""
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


class LensProfileManager:
    """Indexa perfiles .lcp en Nivel 2 (local) y Nivel 3 (ACR) con caché en disco y parseo lazy."""

    def __init__(
        self,
        local_dir: Path | None = None,
        acr_dirs: list[Path] | None = None,
        extra_local_dirs: list[Path] | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.local_dir = Path(local_dir) if local_dir is not None else default_local_profiles_dir()
        if extra_local_dirs is not None:
            self.extra_local_dirs = [Path(d) for d in extra_local_dirs]
        elif local_dir is None:
            self.extra_local_dirs = [default_workspace_profiles_dir()]
        else:
            self.extra_local_dirs = []
        self.acr_dirs = [Path(d) for d in acr_dirs] if acr_dirs is not None else default_acr_profile_dirs()
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else (self.local_dir.parent / "lens_profiles_index.json")
        )
        # Cada entrada del índice es un dict ligero; las entradas completas se parsean bajo demanda (lazy)
        self._index: list[dict[str, Any]] = []
        self._parsed_cache: dict[str, list[LensCorrectionProfile]] = {}

    def _get_entries_for_item(self, item: dict[str, Any]) -> list[LensCorrectionProfile]:
        path = item["path"]
        cached = self._parsed_cache.get(path)
        if cached is None:
            cached = parse_lcp_file(path, source=item["source"])
            self._parsed_cache[path] = cached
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
    def _acr_signature(acr_dirs: list[Path]) -> str:
        count = 0
        max_mtime = 0
        for root in acr_dirs:
            if not root.exists() or not root.is_dir():
                continue
            for p in root.rglob("*.lcp"):
                count += 1
                try:
                    mt = p.stat().st_mtime_ns
                    if mt > max_mtime:
                        max_mtime = mt
                except OSError:
                    pass
        return f"{count}:{max_mtime}"

    def _load_acr_cached(self) -> list[dict[str, Any]]:
        sig = self._acr_signature(self.acr_dirs)
        if sig.startswith("0:"):
            return []
        try:
            if self.cache_path.exists():
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if data.get("acr_signature") == sig and isinstance(data.get("items"), list):
                    return data["items"]
        except Exception:
            pass

        items: list[dict[str, Any]] = []
        for d in self.acr_dirs:
            items.extend(self._scan_dir_lcp_meta(d, "lcp_acr"))

        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps({"acr_signature": sig, "items": items}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
        return items

    def refresh_index(self) -> int:
        """Escanea Nivel 2 (rápido) y carga Nivel 3 (ACR) desde caché JSON en disco si no cambió."""
        self._index.clear()
        self._parsed_cache.clear()

        local_roots: list[Path] = [self.local_dir]
        for d in self.extra_local_dirs:
            if d != self.local_dir:
                local_roots.append(d)

        for d in local_roots:
            self._index.extend(self._scan_dir_lcp_meta(d, "lcp_local"))

        self._index.extend(self._load_acr_cached())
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

            # Prioridad estricta de nivel: 0 = lcp_local, 1 = lcp_acr
            level_prio = 0 if item["source"] == "lcp_local" else 1
            cam_bonus = 0.0 if (exif_make_tokens and exif_make_tokens & _norm_tokens(cam_make)) else 0.1
            crop = float(item.get("sensor_crop_factor", 1.0) or 1.0)
            rank = (level_prio, -best_jaccard + cam_bonus, abs(crop - exif.sensor_crop_factor))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_item = item

        if best_item is None:
            return None
        entries = self._get_entries_for_item(best_item)
        return select_best_profile_entry(entries, exif)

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
_GRID_CACHE: dict[tuple[Any, ...], Any] = {}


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
    }


def get_or_build_lens_grid(width: int, height: int, lens_config: dict[str, Any]):
    """Devuelve un `astroloom_rs.LensRemapGrid` cacheado para `(width, height, lens_config)`."""
    import astroloom_rs

    tca_r = tuple(lens_config["tca_red"]) if lens_config.get("tca_red") else None
    tca_b = tuple(lens_config["tca_blue"]) if lens_config.get("tca_blue") else None
    vig = tuple(lens_config["vignette_coeffs"]) if lens_config.get("vignette_coeffs") else None
    apply_vig = bool(lens_config.get("apply_vignette", False))
    auto_crop = bool(lens_config.get("auto_crop", True))

    key = (
        int(width),
        int(height),
        float(lens_config.get("optical_center_x", 0.5)),
        float(lens_config.get("optical_center_y", 0.5)),
        float(lens_config.get("focal_length_norm_x", 1.0)),
        float(lens_config.get("focal_length_norm_y", 1.0)),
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
            )
            _GRID_CACHE[key] = grid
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
