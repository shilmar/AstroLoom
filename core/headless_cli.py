# core/headless_cli.py
"""
CLI headless de AstroLoom para exportación por lotes y modo 'Overwrite if changed'.

No importa PySide6 ni requiere QApplication, por lo que puede ejecutarse en scripts,
pipelines automatizados o equipos sin entorno gráfico:

    python run_app.py export foto1.devloom carpeta/*.devloom -o salida/ --format tiff16 --overwrite-if-changed
    python run_app.py export raw/*.tif --preset presets/mi_preset.json -o salida/ --format jpg --quality 92
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.icc_manager import get_icc_profile_bytes, normalize_colorspace_name, save_tiff_with_icc

_CACHE_FILENAME = ".astroloom_export_cache.json"
_PIPELINE_TAG = "astroloom_headless_v1"

_SUPPORTED_INPUT_EXTS = {
    ".devloom",
    ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".webp", ".bmp",
    ".fits", ".fit", ".fts", ".xisf",
    ".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf", ".pef", ".srw",
}

_FORMAT_TO_EXT = {
    "tiff16": ".tif",
    "tiff32": ".tif",
    "png": ".png",
    "jpg": ".jpg",
    "jpeg": ".jpg",
}


def file_blake2b(path: str, chunk_size: int = 1 << 20) -> str:
    """Calcula el digest blake2b hexadecimal de un archivo en streaming."""
    h = hashlib.blake2b(digest_size=20)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_if_changed(
    tmp_path: str,
    dst_path: str,
    *,
    overwrite_if_changed: bool = False,
) -> bool:
    """Reemplaza `dst_path` con `tmp_path` de forma atómica.

    Si `overwrite_if_changed=True` y `dst_path` ya existe con idéntico tamaño y hash blake2b,
    borra `tmp_path`, preserva `dst_path` (sin alterar su mtime) y devuelve False.
    En caso contrario mueve `tmp_path` -> `dst_path` y devuelve True.
    """
    if overwrite_if_changed and os.path.exists(dst_path):
        try:
            if os.path.getsize(tmp_path) == os.path.getsize(dst_path):
                if file_blake2b(tmp_path) == file_blake2b(dst_path):
                    os.remove(tmp_path)
                    return False
        except OSError:
            pass
    os.replace(tmp_path, dst_path)
    return True


def save_rendered_image(
    img_f32: np.ndarray,
    out_path: str,
    *,
    fmt: str = "tiff16",
    colorspace: str = "srgb",
    quality: int = 92,
    overwrite_if_changed: bool = False,
) -> bool:
    """Guarda un array RGB float32 [0..1] en disco con ICC y reemplazo atómico opcional por cambios."""
    fmt_norm = fmt.lower().strip()
    if fmt_norm not in _FORMAT_TO_EXT:
        raise ValueError(f"Formato no soportado: {fmt!r}. Usa: tiff16, tiff32, png, jpg.")

    cs = normalize_colorspace_name(colorspace)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    tmp_p = os.path.join(parent, f".~tmp_{os.getpid()}_{os.path.basename(out_path)}")
    arr = np.ascontiguousarray(np.clip(img_f32, 0.0, 1.0), dtype=np.float32)

    try:
        if fmt_norm == "tiff32":
            save_tiff_with_icc(tmp_p, arr, compression="zlib", photometric="rgb", source_color_space=cs)
        elif fmt_norm == "tiff16":
            u16 = np.empty(arr.shape, dtype=np.uint16)
            np.clip(arr * 65535.0 + 0.5, 0, 65535, out=u16, casting="unsafe")
            save_tiff_with_icc(tmp_p, u16, compression="zlib", photometric="rgb", source_color_space=cs)
        else:
            from PIL import Image
            u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(u8, mode="RGB")
            icc_bytes = get_icc_profile_bytes(cs)
            if fmt_norm == "png":
                save_kw: Dict[str, Any] = {"compress_level": 6}
                if icc_bytes:
                    save_kw["icc_profile"] = icc_bytes
                pil_img.save(tmp_p, format="PNG", **save_kw)
            else:
                save_kw = {"quality": max(1, min(100, int(quality))), "subsampling": 0}
                if icc_bytes:
                    save_kw["icc_profile"] = icc_bytes
                pil_img.save(tmp_p, format="JPEG", **save_kw)

        return atomic_write_if_changed(tmp_p, out_path, overwrite_if_changed=overwrite_if_changed)
    except Exception:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass
        raise


def render_input_headless(
    input_path: str,
    *,
    preset_path: Optional[str] = None,
    colorspace: str = "srgb",
) -> np.ndarray:
    """Renderiza a resolución nativa un `.devloom` o una imagen RAW/FITS/TIFF (+ preset opcional) sin Qt."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".devloom":
        from core.viewer_io import _render_devloom_final
        rendered, _full_shape = _render_devloom_final(input_path, max_dim=0)
        return rendered

    from core.io_utils import is_raw_file
    from core.stacking import load_image_as_float32

    if is_raw_file(input_path) or ext in (".fits", ".fit", ".fts", ".xisf", ".tif", ".tiff"):
        img = load_image_as_float32(input_path, color_space=normalize_colorspace_name(colorspace))
    else:
        from core.viewer_io import load_raster_float01
        img, _, _ = load_raster_float01(input_path, fast_proxy=False, max_dim=0)

    if img is None:
        raise RuntimeError(f"No se pudo cargar la imagen: {input_path}")
    img = np.ascontiguousarray(img, dtype=np.float32)

    if not preset_path:
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    from core.developer_presets import DeveloperPreset, resolve_prepared_layers
    from core.viewer_io import _build_curve_luts
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import apply_developer_pipeline, get_psf_for_state

    with open(preset_path, "r", encoding="utf-8") as f:
        pdata = json.load(f)
    preset = DeveloperPreset.from_dict(pdata)
    params = dict(preset.params or {})
    state = DeveloperState.from_dict(params)

    if preset.auto_mtf and state.stretch_mode == "mtf":
        from core.stretch import calculate_mtf_params
        bp, mtf = calculate_mtf_params(img, target_background=0.20)
        state.bp_val = float(bp)
        state.mtf_val = float(np.clip(mtf, 0.005, 0.9999))

    mask_layers = resolve_prepared_layers(preset.prepared_layers, intensity_pct=100.0, has_starnet=False) if preset.prepared_layers else None
    curve_luts = _build_curve_luts(params.get("curves"))
    psf_kernel = get_psf_for_state(state) if getattr(state, "deconv_iterations", 0) > 0 else None

    rendered = apply_developer_pipeline(
        target_img=img,
        state=state,
        precomputed_mask=None,
        image_stars=None,
        image_starless=None,
        mask_layers=mask_layers,
        curve_luts=curve_luts,
        psf_kernel=psf_kernel,
        is_preview=False,
        is_scrubbing=False,
        full_shape=(int(img.shape[0]), int(img.shape[1])),
        is_full_res=True,
    )
    return np.ascontiguousarray(np.clip(rendered if rendered is not None else img, 0.0, 1.0), dtype=np.float32)


def _compute_input_signature(
    input_path: str,
    *,
    preset_path: Optional[str],
    fmt: str,
    quality: int,
    colorspace: str,
) -> str:
    h = hashlib.blake2b(digest_size=20)
    st = os.stat(input_path)
    h.update(_PIPELINE_TAG.encode("utf-8"))
    h.update(f"|{os.path.abspath(input_path)}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
    h.update(f"|{fmt}|{quality}|{normalize_colorspace_name(colorspace)}".encode("utf-8"))
    if input_path.lower().endswith(".devloom"):
        h.update(file_blake2b(input_path).encode("ascii"))
    if preset_path and os.path.exists(preset_path):
        h.update(file_blake2b(preset_path).encode("ascii"))
    return h.hexdigest()


def _load_export_cache(cache_path: str) -> Dict[str, Any]:
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_export_cache(cache_path: str, cache: Dict[str, Any]) -> None:
    tmp_p = cache_path + f".~tmp_{os.getpid()}"
    try:
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, sort_keys=True)
        os.replace(tmp_p, cache_path)
    except OSError:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass


def _expand_inputs(raw_inputs: Sequence[str]) -> List[str]:
    files: List[str] = []
    seen = set()
    for item in raw_inputs:
        matches = glob.glob(item, recursive=True) if any(ch in item for ch in "*?[") else [item]
        for m in matches:
            abs_m = os.path.abspath(m)
            if os.path.isdir(abs_m):
                for entry in sorted(os.listdir(abs_m)):
                    full = os.path.join(abs_m, entry)
                    if os.path.isfile(full) and os.path.splitext(full)[1].lower() in _SUPPORTED_INPUT_EXTS:
                        if full not in seen:
                            seen.add(full)
                            files.append(full)
            elif os.path.isfile(abs_m):
                if abs_m not in seen:
                    seen.add(abs_m)
                    files.append(abs_m)
    return files


def _resolve_output_path(input_path: str, output_arg: str, fmt: str, single_input: bool) -> str:
    ext = _FORMAT_TO_EXT[fmt]
    out_abs = os.path.abspath(output_arg)
    out_ext = os.path.splitext(out_abs)[1].lower()
    if single_input and out_ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg") and not os.path.isdir(out_abs):
        return out_abs
    stem = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(out_abs, f"{stem}{ext}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astroloom",
        description="AstroLoom CLI headless — exportación reproducible y por lotes sin interfaz gráfica.",
    )
    sub = parser.add_subparsers(dest="command")

    p_exp = sub.add_parser("export", help="Renderiza y exporta .devloom o imágenes (+ preset opcional) en modo headless.")
    p_exp.add_argument("inputs", nargs="+", help="Archivos, patrones glob o carpetas con .devloom/imágenes.")
    p_exp.add_argument("-o", "--output", required=True, help="Archivo destino (1 entrada) o carpeta de salida (lote).")
    p_exp.add_argument("--format", dest="fmt", default="tiff16", choices=("tiff16", "tiff32", "png", "jpg"), help="Formato de salida (defecto: tiff16).")
    p_exp.add_argument("--quality", type=int, default=92, help="Calidad JPEG 1-100 (defecto: 92).")
    p_exp.add_argument("--colorspace", default="srgb", choices=("srgb", "adobe", "prophoto"), help="Perfil ICC de salida (defecto: srgb).")
    p_exp.add_argument("--preset", default=None, help="Ruta a un preset JSON del Revelador (para entradas que no son .devloom).")
    p_exp.add_argument(
        "--overwrite-if-changed",
        action="store_true",
        help="Omite el render/escritura si las entradas, parámetros y archivo de salida no han cambiado.",
    )
    p_exp.add_argument("--dry-run", action="store_true", help="Muestra las acciones previstas sin renderizar ni escribir archivos.")
    return parser


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada CLI headless. Devuelve 0 si todo fue bien o 1 si hubo errores."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "--cli":
        args_list = args_list[1:]

    parser = build_arg_parser()
    args = parser.parse_args(args_list)
    if args.command != "export":
        parser.print_help()
        return 0

    if args.preset and not os.path.isfile(args.preset):
        print(f"[ERROR] Preset no encontrado: {args.preset}", file=sys.stderr)
        return 1

    inputs = _expand_inputs(args.inputs)
    if not inputs:
        print("[ERROR] No se encontraron archivos de entrada válidos.", file=sys.stderr)
        return 1

    single = len(inputs) == 1
    cache_dirs: Dict[str, Dict[str, Any]] = {}
    exported = 0
    skipped = 0
    errors = 0

    for src in inputs:
        dst = _resolve_output_path(src, args.output, args.fmt, single_input=single)
        dst_dir = os.path.dirname(os.path.abspath(dst))
        cache_path = os.path.join(dst_dir, _CACHE_FILENAME)

        sig = _compute_input_signature(
            src,
            preset_path=args.preset,
            fmt=args.fmt,
            quality=args.quality,
            colorspace=args.colorspace,
        )

        if args.overwrite_if_changed and os.path.exists(dst):
            cache = cache_dirs.setdefault(cache_path, _load_export_cache(cache_path))
            entry = cache.get(os.path.basename(dst))
            if isinstance(entry, dict) and entry.get("sig") == sig:
                try:
                    dst_st = os.stat(dst)
                    if entry.get("dst_size") == dst_st.st_size and entry.get("dst_mtime_ns") == dst_st.st_mtime_ns:
                        print(f"[SKIP] {os.path.basename(dst)} (sin cambios)")
                        skipped += 1
                        continue
                except OSError:
                    pass

        if args.dry_run:
            print(f"[DRY-RUN] {src} -> {dst} ({args.fmt}, {args.colorspace})")
            exported += 1
            continue

        try:
            rendered = render_input_headless(src, preset_path=args.preset, colorspace=args.colorspace)
            written = save_rendered_image(
                rendered,
                dst,
                fmt=args.fmt,
                colorspace=args.colorspace,
                quality=args.quality,
                overwrite_if_changed=bool(args.overwrite_if_changed),
            )
            if written:
                print(f"[OK] {dst}")
                exported += 1
            else:
                print(f"[SKIP] {os.path.basename(dst)} (salida idéntica)")
                skipped += 1

            if args.overwrite_if_changed and os.path.exists(dst):
                cache = cache_dirs.setdefault(cache_path, _load_export_cache(cache_path))
                dst_st = os.stat(dst)
                cache[os.path.basename(dst)] = {
                    "sig": sig,
                    "dst_size": dst_st.st_size,
                    "dst_mtime_ns": dst_st.st_mtime_ns,
                }
        except Exception as exc:
            print(f"[ERROR] {src}: {exc}", file=sys.stderr)
            errors += 1

    if args.overwrite_if_changed and not args.dry_run:
        for cache_path, cache in cache_dirs.items():
            _save_export_cache(cache_path, cache)

    print(f"Resumen: {exported} exportados | {skipped} omitidos (sin cambios) | {errors} errores")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(run_cli())
