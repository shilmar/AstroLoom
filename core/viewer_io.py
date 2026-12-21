# core/viewer_io.py
"""
core/viewer_io.py - Carga rápida de imágenes/proyectos .devloom y extracción unificada de metadatos
(EXIF, FITS headers, TIFF tags, XISF, RAW y manifiestos .devloom) para el módulo Visor.
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.io_utils import RAW_EXTENSIONS, imread_unicode

VIEWER_IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp",
    ".tif", ".tiff",
    ".fits", ".fit", ".fts",
    ".xisf",
    *sorted(RAW_EXTENSIONS),
    ".devloom",
)

FITS_EXTENSIONS = {".fits", ".fit", ".fts"}
TIFF_EXTENSIONS = {".tif", ".tiff"}
PILLOW_RASTER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _safe_cv2_imdecode(filepath: str) -> Optional[np.ndarray]:
    """Lee una imagen con OpenCV soportando rutas Unicode en Windows."""
    return imread_unicode(filepath, cv2.IMREAD_UNCHANGED)


def _format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024.0:.1f} KB"
    return f"{size_bytes / (1024.0 * 1024.0):.2f} MB"


def _parse_fits_value(rest: str) -> Tuple[str, bool]:
    """Parsea el valor de una tarjeta FITS y devuelve (valor, es_cadena_entre_comillas)."""
    stripped = rest.lstrip()
    if stripped.startswith("'"):
        idx = 1
        chars: List[str] = []
        while idx < len(stripped):
            ch = stripped[idx]
            if ch == "'":
                if idx + 1 < len(stripped) and stripped[idx + 1] == "'":
                    chars.append("'")
                    idx += 2
                    continue
                return "".join(chars).rstrip(), True
            chars.append(ch)
            idx += 1
        return "".join(chars).rstrip(), True
    return rest.split("/", 1)[0].strip(), False


def _read_fits_header_cards(filepath: str) -> List[Tuple[str, str, str]]:
    """Lee todas las tarjetas de cabecera FITS (bloques de 2880 bytes, 80 chars/tarjeta)."""
    rows: List[Tuple[str, str, str]] = []
    with open(filepath, "rb") as f:
        hdu_idx = 0
        while hdu_idx < 4:
            cards: List[Tuple[str, str, str]] = []
            naxis = None
            found_end = False
            pending_continue_idx: Optional[int] = None
            while not found_end:
                block = f.read(2880)
                if len(block) < 2880:
                    break
                for i in range(36):
                    card = block[i * 80:(i + 1) * 80].decode("ascii", errors="replace")
                    key = card[:8].strip()
                    if key == "END":
                        found_end = True
                        break
                    if not key:
                        continue
                    if card.startswith("CONTINUE  ") and pending_continue_idx is not None:
                        cont_val, is_quoted = _parse_fits_value(card[10:])
                        if is_quoted:
                            prev_cat, prev_key, prev_val = cards[pending_continue_idx]
                            merged = prev_val[:-1] + cont_val
                            cards[pending_continue_idx] = (prev_cat, prev_key, merged)
                            if not cont_val.endswith("&"):
                                pending_continue_idx = None
                            continue
                        pending_continue_idx = None
                    elif card.startswith("HIERARCH ") and "=" in card[9:]:
                        h_body = card[9:]
                        eq_pos = h_body.find("=")
                        h_key = h_body[:eq_pos].strip()
                        val, is_quoted = _parse_fits_value(h_body[eq_pos + 1:])
                        cards.append((f"FITS (HDU {hdu_idx})", h_key, val))
                        pending_continue_idx = len(cards) - 1 if (is_quoted and val.endswith("&")) else None
                        continue
                    if card[8:10] == "= ":
                        val, is_quoted = _parse_fits_value(card[10:])
                        if key == "NAXIS":
                            try:
                                naxis = int(val)
                            except ValueError:
                                pass
                        cards.append((f"FITS (HDU {hdu_idx})", key, val))
                        pending_continue_idx = len(cards) - 1 if (is_quoted and val.endswith("&")) else None
                    elif key in ("COMMENT", "HISTORY"):
                        val = card[8:].strip()
                        if val:
                            cards.append((f"FITS (HDU {hdu_idx})", key, val))
                        pending_continue_idx = None
                    else:
                        pending_continue_idx = None
            rows.extend(cards)
            if not found_end or (naxis is not None and naxis > 0):
                break
            hdu_idx += 1
    return rows


def _extract_pillow_exif(filepath: str) -> List[Tuple[str, str, str]]:
    """Extrae metadatos EXIF/info mediante Pillow."""
    rows: List[Tuple[str, str, str]] = []
    from PIL import ExifTags, Image

    with Image.open(filepath) as img:
        rows.append(("Imagen", "Formato", str(img.format or "")))
        rows.append(("Imagen", "Modo", str(img.mode or "")))
        rows.append(("Imagen", "Dimensiones", f"{img.width} x {img.height}"))
        for k, v in (img.info or {}).items():
            if k in ("icc_profile", "exif", "xmp") or isinstance(v, (bytes, bytearray)):
                if k == "icc_profile":
                    rows.append(("Color", "Perfil ICC", f"{len(v)} bytes"))
                continue
            rows.append(("Info", str(k), str(v)[:300]))

        exif = img.getexif()
        if exif:
            for tag_id, val in exif.items():
                tag_name = str(ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}"))
                if isinstance(val, (bytes, bytearray)):
                    continue
                rows.append(("EXIF", tag_name, str(val)[:300]))
            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
                for tag_id, val in exif_ifd.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, f"Exif_{tag_id}"))
                    if isinstance(val, (bytes, bytearray)):
                        continue
                    rows.append(("EXIF", tag_name, str(val)[:300]))
            except Exception:
                pass
    return rows


def extract_file_metadata(filepath: str) -> List[Tuple[str, str, str]]:
    """
    Extrae todos los metadatos disponibles de un fichero compatible con AstroLoom.
    Devuelve una lista de tuplas (Categoría, Clave, Valor).
    """
    rows: List[Tuple[str, str, str]] = []
    if not filepath or not os.path.exists(filepath):
        return rows

    st = os.stat(filepath)
    ext = os.path.splitext(filepath)[1].lower()
    rows.append(("Archivo", "Nombre", os.path.basename(filepath)))
    rows.append(("Archivo", "Carpeta", os.path.dirname(filepath)))
    rows.append(("Archivo", "Tamaño", _format_file_size(st.st_size)))
    rows.append(("Archivo", "Extensión", ext or "—"))
    rows.append(("Archivo", "Modificado", datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")))

    try:
        if ext in FITS_EXTENSIONS:
            rows.extend(_read_fits_header_cards(filepath))

        elif ext == ".devloom":
            import zipfile
            from core.io_utils import read_zip_entry_limited

            with zipfile.ZipFile(filepath, "r") as zf:
                manifest = json.loads(
                    read_zip_entry_limited(zf, "project.json", 64 * 1024 * 1024).decode("utf-8")
                )
            src = manifest.get("source_image") or {}
            rows.append(("Proyecto .devloom", "Imagen origen", str(src.get("filename") or "—")))
            rows.append(("Proyecto .devloom", "Ruta origen", str(src.get("absolute_path") or src.get("relative_path") or "—")))
            rows.append(("Proyecto .devloom", "Versión pipeline", f"v{int(manifest.get('pipeline_version', 1))}"))
            rows.append(("Proyecto .devloom", "StarNet++", "Sí" if manifest.get("has_starnet") else "No"))
            rows.append(("Proyecto .devloom", "Corrección geométrica", "Sí" if manifest.get("geometry_corrected") else "No"))
            if manifest.get("lens_profile_name"):
                rows.append(("Proyecto .devloom", "Perfil de lente", str(manifest.get("lens_profile_name"))))
            layers = manifest.get("mask_layers") or []
            rows.append(("Proyecto .devloom", "Capas locales", str(len(layers))))
            dev_state = manifest.get("developer_state") or {}
            for k, v in dev_state.items():
                if v not in (None, False, 0, 0.0, "", []):
                    rows.append(("Revelado", str(k), str(v)[:200]))

        elif ext == ".xisf":
            from xisf import XISF
            x_obj = XISF(filepath)
            for idx, imeta in enumerate(x_obj.get_images_metadata()):
                geom = imeta.get("geometry")
                if geom:
                    rows.append(("XISF", f"Imagen {idx} Geometría", str(geom)))
                for k, v in (imeta.get("FITSKeywords") or {}).items():
                    val_str = ", ".join(str(item.get("value", "")) for item in v) if isinstance(v, list) else str(v)
                    rows.append(("XISF/FITS", str(k), val_str[:300]))

        elif ext in TIFF_EXTENSIONS:
            import tifffile
            with tifffile.TiffFile(filepath) as tif:
                if tif.pages:
                    p0 = tif.pages[0]
                    rows.append(("TIFF", "Dimensiones", f"{p0.imagewidth} x {p0.imagelength}"))
                    rows.append(("TIFF", "Bits/canal", str(p0.bitspersample)))
                    for tag in p0.tags.values():
                        if isinstance(tag.value, (bytes, bytearray)) or tag.name in ("StripOffsets", "StripByteCounts", "TileOffsets", "TileByteCounts"):
                            continue
                        rows.append(("TIFF", str(tag.name), str(tag.value)[:300]))

        elif ext in RAW_EXTENSIONS:
            got_dims = False
            try:
                import astroloom_rs
                if hasattr(astroloom_rs, "scan_raw_metadata_rs"):
                    rmeta = astroloom_rs.scan_raw_metadata_rs(filepath)
                    if rmeta.get("is_valid"):
                        w = int(rmeta.get("width") or rmeta.get("raw_width") or 0)
                        h = int(rmeta.get("height") or rmeta.get("raw_height") or 0)
                        if w > 0 and h > 0:
                            rows.append(("RAW", "Dimensiones sensor", f"{w} x {h}"))
                            got_dims = True
                        if rmeta.get("make"):
                            rows.append(("EXIF (RAW)", "Marca", str(rmeta["make"])))
                        if rmeta.get("model"):
                            rows.append(("EXIF (RAW)", "Cámara", str(rmeta["model"])))
                        if rmeta.get("lens_model"):
                            rows.append(("EXIF (RAW)", "Lente", str(rmeta["lens_model"])))
                        shutter = float(rmeta.get("exposure_time") or 0.0)
                        if shutter > 0.0:
                            rows.append(("EXIF (RAW)", "Exposición", f"1/{round(1.0 / shutter)}s" if shutter < 0.5 else f"{shutter:.2f}s"))
                        iso = int(rmeta.get("iso") or 0)
                        if iso > 0:
                            rows.append(("EXIF (RAW)", "ISO", str(iso)))
                        fnum = float(rmeta.get("f_number") or 0.0)
                        if fnum > 0.0:
                            rows.append(("EXIF (RAW)", "Apertura", f"f/{fnum:.1f}"))
                        focal = float(rmeta.get("focal_length") or 0.0)
                        if focal > 0.0:
                            rows.append(("EXIF (RAW)", "Focal", f"{focal:.0f} mm"))
                        if rmeta.get("datetime"):
                            rows.append(("EXIF (RAW)", "Fecha", str(rmeta["datetime"])))
            except Exception:
                pass

            if not got_dims:
                # Fallback para formatos RAW no-TIFF (.CR3/.RAF) o si falta cabecera
                import rawpy
                with rawpy.imread(filepath) as raw:
                    rows.append(("RAW", "Dimensiones sensor", f"{raw.sizes.width} x {raw.sizes.height}"))
                    rows.append(("RAW", "Patrón Bayer", raw.color_desc.decode("ascii", errors="ignore")))
                    other = getattr(raw, "other", None)
                    if other:
                        shutter = getattr(other, "shutter", None) or getattr(other, "shutter_speed", None)
                        if shutter:
                            rows.append(("EXIF (RAW)", "Exposición", f"1/{round(1.0 / shutter)}s" if 0 < shutter < 0.5 else f"{shutter:.2f}s"))
                        if getattr(other, "iso_speed", None):
                            rows.append(("EXIF (RAW)", "ISO", str(int(other.iso_speed))))
                        if getattr(other, "aperture", None):
                            rows.append(("EXIF (RAW)", "Apertura", f"f/{other.aperture:.1f}"))
                        if getattr(other, "focal_len", None):
                            rows.append(("EXIF (RAW)", "Focal", f"{other.focal_len:.0f} mm"))
                        if getattr(other, "timestamp", None):
                            rows.append(("EXIF (RAW)", "Fecha", datetime.datetime.fromtimestamp(other.timestamp).strftime("%Y-%m-%d %H:%M:%S")))

        elif ext in PILLOW_RASTER_EXTENSIONS:
            rows.extend(_extract_pillow_exif(filepath))
    except Exception as exc:
        rows.append(("Metadatos", "Aviso", f"Lectura parcial ({exc})"))

    return rows


_SUMMARY_KEY_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Exp.", ("EXPTIME", "EXPOSURE", "Exposición", "ExposureTime")),
    ("Gain", ("GAIN",)),
    ("ISO", ("ISO", "ISOSpeedRatings", "PhotographicSensitivity")),
    ("Temp.", ("CCD-TEMP", "SET-TEMP")),
    ("Filtro", ("FILTER",)),
    ("Apertura", ("Apertura", "FNumber")),
    ("Focal", ("Focal", "FocalLength")),
    ("UTC", ("DATE-OBS",)),
    ("Fecha", ("Fecha", "DateTimeOriginal")),
    ("RA", ("RA",)),
    ("DEC", ("DEC",)),
    ("Telescopio", ("TELESCOP",)),
    ("Cámara", ("INSTRUME", "Cámara", "Model")),
    ("Lente", ("Lente", "LensModel")),
    ("Origen", ("Imagen origen",)),
    ("Pipeline", ("Versión pipeline",)),
    ("StarNet++", ("StarNet++",)),
    ("Capas", ("Capas locales",)),
)


def extract_metadata_summary(rows: List[Tuple[str, str, str]]) -> List[Tuple[str, str]]:
    """Devuelve pares (etiqueta, valor) con las claves astronómicas/EXIF más útiles para la tira resumen."""
    by_key: Dict[str, str] = {}
    for _, key, val in rows:
        k = key.strip().upper()
        v = str(val).strip()
        if v and k not in by_key:
            by_key[k] = v

    summary: List[Tuple[str, str]] = []
    has_fits_utc = "DATE-OBS" in by_key
    for label, candidates in _SUMMARY_KEY_SPECS:
        if label == "Fecha" and has_fits_utc:
            continue
        for cand in candidates:
            val = by_key.get(cand.upper())
            if val:
                summary.append((label, val))
                break
    return summary


def _downsample_for_proxy(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Reduce una imagen (2D, HWC o CHW) si supera max_dim antes de convertir a float32."""
    if max_dim <= 0:
        return arr
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
        arr = np.transpose(arr[:3], (1, 2, 0))
    h, w = arr.shape[:2]
    max_side = max(h, w)
    if max_side <= max_dim:
        return arr
    if arr.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        arr = arr.astype(np.float32)
    scale = max_dim / float(max_side)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)


def _to_float01_rgb(arr: np.ndarray, max_dim: int = 0) -> np.ndarray:
    """Normaliza una matriz 2D o 3D a float32 RGB [0.0, 1.0]."""
    src_dtype = arr.dtype
    if max_dim > 0:
        arr = _downsample_for_proxy(arr, max_dim)
    data = arr.astype(np.float32, copy=True)
    if src_dtype in (np.float32, np.float64):
        np.nan_to_num(data, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    if data.ndim == 2:
        data = np.repeat(data[..., np.newaxis], 3, axis=2)
    elif data.ndim == 3 and data.shape[0] in (3, 4) and data.shape[2] not in (3, 4):
        data = np.transpose(data[:3], (1, 2, 0))
    elif data.ndim == 3 and data.shape[2] == 4:
        data = data[..., :3]

    if src_dtype == np.uint8:
        data /= 255.0
    elif src_dtype == np.uint16:
        data /= 65535.0
    else:
        d_min = float(np.min(data))
        d_max = float(np.max(data))
        if d_max > 1.05 or d_min < 0.0:
            if d_max > d_min:
                data = (data - d_min) / (d_max - d_min)
            else:
                data = np.zeros_like(data, dtype=np.float32)
    np.clip(data, 0.0, 1.0, out=data)
    return np.ascontiguousarray(data, dtype=np.float32)


def load_raster_float01(filepath: str, fast_proxy: bool = True, max_dim: int = 0) -> Tuple[np.ndarray, Tuple[int, int], bool]:
    """Carga cualquier imagen compatible en float32 RGB [0, 1], devolviendo (img, full_shape, is_linear)."""
    ext = os.path.splitext(filepath)[1].lower()
    is_linear = ext in FITS_EXTENSIONS or ext == ".xisf"

    if ext in FITS_EXTENSIONS:
        from core.fits_io import read_fits
        raw = read_fits(filepath)
        full_shape = raw.shape[:2] if raw.ndim == 2 or raw.shape[2] in (3, 4) else raw.shape[1:3]
        img = _to_float01_rgb(raw, max_dim=max_dim)
        return img, full_shape, True

    if ext == ".xisf":
        from xisf import XISF
        raw = XISF.read(filepath)
        full_shape = raw.shape[:2] if raw.ndim == 2 or raw.shape[2] in (3, 4) else raw.shape[1:3]
        img = _to_float01_rgb(raw, max_dim=max_dim)
        return img, full_shape, True

    if ext in RAW_EXTENSIONS:
        import rawpy
        with rawpy.imread(filepath) as raw:
            full_shape = (int(raw.sizes.height), int(raw.sizes.width))
            bps = 8 if (fast_proxy and max_dim > 0) else 16
            rgb = raw.postprocess(half_size=fast_proxy, use_camera_wb=True, output_bps=bps)
            if max_dim > 0:
                rgb = _downsample_for_proxy(rgb, max_dim)
            scale = 255.0 if bps == 8 else 65535.0
            img = np.ascontiguousarray(rgb.astype(np.float32) / scale, dtype=np.float32)
            return img, full_shape, False

    if ext in TIFF_EXTENSIONS:
        import tifffile
        raw = tifffile.imread(filepath)
        full_shape = raw.shape[:2] if raw.ndim == 2 or raw.shape[2] in (3, 4) else raw.shape[1:3]
        img = _to_float01_rgb(raw, max_dim=max_dim)
        return img, full_shape, False

    bgr = _safe_cv2_imdecode(filepath)
    if bgr is None:
        raise ValueError(f"No se pudo decodificar la imagen: {filepath}")
    full_shape = bgr.shape[:2]
    if max_dim > 0:
        bgr = _downsample_for_proxy(bgr, max_dim)
    if bgr.ndim == 2:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    elif bgr.shape[2] == 4:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = _to_float01_rgb(rgb, max_dim=0)
    return img, full_shape, False


_load_raster_float01 = load_raster_float01


def _build_curve_luts(curves_dict: Optional[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Reconstruye las LUTs de curvas (rgb, hue_sat, luma_sat) sin depender de Qt."""
    if not curves_dict or not isinstance(curves_dict, dict):
        return {}
    from core.mask_layers import pchip_interpolate

    luts: Dict[str, np.ndarray] = {}
    for mode, pts in curves_dict.items():
        if mode not in ("rgb", "hue_sat", "luma_sat") or not pts:
            continue
        norm_pts = sorted([(float(p[0]), float(p[1])) for p in pts], key=lambda p: p[0])
        if mode == "rgb" and len(norm_pts) == 2 and norm_pts[0] == (0.0, 0.0) and norm_pts[1] == (1.0, 1.0):
            continue
        if mode != "rgb" and all(abs(p[1] - 0.5) < 1e-4 for p in norm_pts):
            continue
        clean: List[Tuple[float, float]] = []
        for p in norm_pts:
            if not clean or abs(p[0] - clean[-1][0]) > 1e-4:
                clean.append(p)
        xs = [p[0] for p in clean]
        ys = [p[1] for p in clean]
        if xs[0] > 0.001:
            xs.insert(0, 0.0)
            ys.insert(0, ys[0])
        else:
            xs[0] = 0.0
        if xs[-1] < 0.999:
            xs.append(1.0)
            ys.append(ys[-1])
        else:
            xs[-1] = 1.0
        res = 4096 if mode == "rgb" else 256
        grid_x = np.linspace(0.0, 1.0, res, dtype=np.float32)
        lut_arr = np.clip(pchip_interpolate(xs, ys, grid_x), 0.0, 1.0).astype(np.float32)
        if mode == "rgb":
            lut_arr = np.maximum.accumulate(lut_arr)
        luts[mode] = np.clip(lut_arr, 0.0, 1.0)
    return luts


def _render_devloom_final(
    filepath: str,
    max_dim: int = 2000,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Carga un .devloom y renderiza su acabado final sin instanciar la UI de capas."""
    from core.mask_layers import LAYER_KIND_IMAGE, MaskLayer
    from core.project_io import load_devloom_project, resolve_source_image_path
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import ResolutionPyramid, apply_developer_pipeline, get_psf_for_state
    from gui.developer.pipeline_stages import process_starless_base_array

    def _prog(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    _prog(15, "Leyendo proyecto .devloom...")
    proj = load_devloom_project(filepath)
    dev_dict = proj.get("developer_state") or {}
    state = DeveloperState.from_dict(dev_dict)

    starnet = proj.get("starnet") or {}
    img_starless = starnet.get("image_starless")
    img_stars = starnet.get("image_stars")
    raw_lin_starless = starnet.get("raw_linear_starless")
    if img_starless is not None:
        img_starless = np.ascontiguousarray(img_starless, dtype=np.float32)
    if img_stars is not None:
        img_stars = np.ascontiguousarray(img_stars, dtype=np.float32)
    if raw_lin_starless is not None:
        raw_lin_starless = np.ascontiguousarray(raw_lin_starless, dtype=np.float32)

    _prog(35, "Cargando imagen base...")
    base_img = proj.get("cropped_base_image")
    target_full: Optional[np.ndarray] = None
    if base_img is not None:
        target_full = np.ascontiguousarray(base_img, dtype=np.float32)
    else:
        src_path = resolve_source_image_path(proj.get("source_image") or {}, filepath)
        if src_path and os.path.exists(src_path):
            target_full, _, _ = _load_raster_float01(src_path, fast_proxy=False)

    # Si las capas StarNet están recortadas respecto al original (o falta el original),
    # reconstruir la base exacta igual que io_project_manager.py
    if img_starless is not None and img_stars is not None:
        if target_full is None or target_full.shape[:2] != img_starless.shape[:2]:
            raw_base = raw_lin_starless if raw_lin_starless is not None else img_starless
            target_full = np.clip(raw_base + img_stars, 0.0, 1.0).astype(np.float32)

    if target_full is None:
        src_name = (proj.get("source_image") or {}).get("filename", "desconocida")
        raise FileNotFoundError(f"No se encontró la imagen base '{src_name}' del proyecto .devloom")

    full_shape = (int(target_full.shape[0]), int(target_full.shape[1]))
    is_preview = max_dim > 0 and max(full_shape) > max_dim
    if is_preview:
        target_img = ResolutionPyramid(target_full, max_preview_dim=max_dim).preview
    else:
        target_img = target_full

    master_sky = proj.get("master_sky_mask")
    if master_sky is not None:
        master_sky = np.ascontiguousarray(master_sky, dtype=np.float32)
        if float(master_sky.max()) > 1.05:
            master_sky = master_sky / (65535.0 if float(master_sky.max()) > 255.0 else 255.0)
        if master_sky.shape[:2] != full_shape:
            master_sky = cv2.resize(master_sky, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_LINEAR)

    ai_denoise = proj.get("ai_denoise") or {}
    cached_ground_ai = ai_denoise.get("ground_ai") if ai_denoise.get("ground_ai_enabled") else None
    if cached_ground_ai is not None:
        cached_ground_ai = np.ascontiguousarray(cached_ground_ai, dtype=np.float32)

    raw_layers = proj.get("mask_layers") or []
    mask_layers = [MaskLayer.from_dict(l) if isinstance(l, dict) else l for l in raw_layers]
    curve_luts = _build_curve_luts(dev_dict.get("curves"))
    psf_kernel = get_psf_for_state(state) if getattr(state, "deconv_iters", 0) > 0 else None

    if img_starless is not None and img_stars is not None:
        th, tw = target_img.shape[:2]
        sl_in = cv2.resize(img_starless, (tw, th), interpolation=cv2.INTER_AREA) if img_starless.shape[:2] != (th, tw) else img_starless
        st_in = cv2.resize(img_stars, (tw, th), interpolation=cv2.INTER_AREA) if img_stars.shape[:2] != (th, tw) else img_stars
        m_in = None
        if master_sky is not None:
            m2 = cv2.resize(master_sky, (tw, th), interpolation=cv2.INTER_LINEAR) if master_sky.shape[:2] != (th, tw) else master_sky
            m_in = m2[..., np.newaxis]
        orton_tints = ["warm_gold", "cool_blue", "magenta_nebula", "custom"]
        orton_modes = ["screen", "soft_light", "lighten"]
        sl_ai = ai_denoise.get("starless_ai") if ai_denoise.get("starless_ai_enabled") else None
        if sl_ai is not None:
            sl_ai = np.ascontiguousarray(sl_ai, dtype=np.float32)
        processed_starless, _, _ = process_starless_base_array(
            sl_in,
            m_in,
            is_full_res=(not is_preview),
            is_draft=False,
            full_shape=full_shape,
            cached_starless_ai=sl_ai,
            starless_ai_enabled=bool(ai_denoise.get("starless_ai_enabled", False) and sl_ai is not None),
            denoise_strength=float(dev_dict.get("denoise_strength", 0.0)),
            denoise_color_strength=float(dev_dict.get("denoise_color_strength", 0.5)),
            denoise_masking=float(dev_dict.get("denoise_masking", 0.5)),
            texture_clarity_starless_val=float(dev_dict.get("texture_clarity_starless_val", 0.0)),
            dehaze_starless_val=float(dev_dict.get("dehaze_starless_val", 0.0)),
            multiescala_estructura=float(dev_dict.get("multiescala_estructura", 0.0)),
            multiescala_fondo=float(dev_dict.get("multiescala_fondo", 0.0)),
            orton_strength=float(state.orton_strength) / 100.0,
            orton_radius=float(state.orton_radius),
            orton_threshold=float(state.orton_threshold) / 100.0,
            orton_tint_type=orton_tints[state.orton_tint_idx] if 0 <= state.orton_tint_idx < len(orton_tints) else "warm_gold",
            orton_custom_tint=tuple(getattr(state, "orton_custom_tint", (1.0, 0.85, 0.55))),
            orton_tint_strength=float(getattr(state, "orton_tint_strength", 50)) / 100.0,
            orton_mode=orton_modes[state.orton_mode_idx] if 0 <= state.orton_mode_idx < len(orton_modes) else "screen",
        )
        has_img_layers = any(getattr(l, "enabled", True) and getattr(l, "layer_kind", "") == LAYER_KIND_IMAGE for l in mask_layers)
        if has_img_layers:
            target_img = processed_starless
        else:
            target_img = np.clip(processed_starless + (st_in * (float(state.stars_val) / 100.0)), 0.0, 1.0)
        img_starless = processed_starless
        img_stars = st_in

    _prog(65, "Renderizando acabado final...")
    rendered = apply_developer_pipeline(
        target_img=target_img,
        state=state,
        precomputed_mask=master_sky,
        image_stars=img_stars,
        image_starless=img_starless,
        mask_layers=mask_layers,
        curve_luts=curve_luts,
        psf_kernel=psf_kernel,
        is_preview=is_preview,
        full_shape=full_shape,
        cached_ground_ai=cached_ground_ai,
        is_full_res=(not is_preview),
    )
    if rendered is None:
        rendered = target_img
    return np.clip(rendered, 0.0, 1.0).astype(np.float32), full_shape


def load_viewer_image(
    filepath: str,
    max_dim: int = 2400,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Carga rápida para el módulo Visor.
    Devuelve image_u16 (para LUT/STF en GPU o visualización directa), full_shape y is_linear.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")

    def _prog(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".devloom":
        img_f32, full_shape = _render_devloom_final(filepath, max_dim=max_dim, progress_callback=progress_callback)
        is_linear = False
    else:
        _prog(20, f"Decodificando {os.path.basename(filepath)}...")
        img_f32, full_shape, is_linear = _load_raster_float01(filepath, fast_proxy=(max_dim > 0))
        if max_dim > 0:
            h, w = img_f32.shape[:2]
            if max(h, w) > max_dim:
                _prog(65, "Generando vista previa...")
                scale = max_dim / float(max(h, w))
                img_f32 = cv2.resize(
                    img_f32,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )

    _prog(90, "Preparando buffer de pantalla...")
    img_u16 = np.ascontiguousarray(np.clip(img_f32 * 65535.0, 0.0, 65535.0).astype(np.uint16))
    return {
        "image_u16": img_u16,
        "full_shape": (int(full_shape[0]), int(full_shape[1])),
        "display_shape": (int(img_u16.shape[0]), int(img_u16.shape[1])),
        "is_linear": is_linear,
        "ext": ext,
    }
