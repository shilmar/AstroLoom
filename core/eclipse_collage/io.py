"""Exportación PSD multicapa y persistencia de sesiones de collage (.clgloom)."""
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.eclipse_collage.layout import render_flat_collage
from core.eclipse_collage.models import (
    EclipseFrameMetadata,
    HAS_PYTOSHOP,
    LayerPlacement,
)


def export_layered_psd(
    filepath: str,
    canvas_w: int,
    canvas_h: int,
    placements: List[LayerPlacement],
    bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    depth: int = 16,
    include_captions: bool = True,
    return_path: bool = False,
) -> Any:
    """
    Exporta el collage como archivo PSD nativo con cada fase en su propia capa.
    Cada capa incluye su nombre descriptivo, posición exacta (top, left) y transparencia.
    Opcionalmente incluye una capa dedicada con las marcas horarias EXIF maquetadas.
    """
    if not HAS_PYTOSHOP:
        return None if return_path else False

    layers = []

    # Canal sólido de fondo (admite valores float [0.0, 1.0] o int [0, 255])
    def _to_norm(c: float) -> float:
        return (c / 255.0) if c > 1.0 else max(0.0, min(1.0, float(c)))
    norm_r = _to_norm(bg_color[0])
    norm_g = _to_norm(bg_color[1])
    norm_b = _to_norm(bg_color[2])

    bg_rgb = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    bg_rgb[..., 0] = norm_r
    bg_rgb[..., 1] = norm_g
    bg_rgb[..., 2] = norm_b

    # 1. Capa de Fondo
    layers.append({
        "name": "Fondo Lienzo",
        "top": 0, "left": 0, "bottom": canvas_h, "right": canvas_w,
        "blend_mode": "norm",
        "opacity": 255,
        "visible": True,
        "rgb": bg_rgb
    })

    # 2. Capas de cada fase del eclipse
    for idx, p in enumerate(placements):
        layer_name = f"Fase {idx+1:02d} - {p.frame_meta.phase_label} ({p.frame_meta.time_str})"
        
        # Coordenadas acotadas al lienzo
        top = int(max(0, p.top))
        bottom = int(min(canvas_h, p.top + p.height))
        left = int(max(0, p.left))
        right = int(min(canvas_w, p.left + p.width))

        crop_h = bottom - top
        crop_w = right - left
        if crop_h <= 0 or crop_w <= 0:
            continue

        src_t = top - p.top
        src_b = src_t + crop_h
        src_l = left - p.left
        src_r = src_l + crop_w

        tile_rgb = np.clip(p.rgb_tile[src_t:src_b, src_l:src_r], 0.0, 1.0)
        tile_alpha = np.clip(p.alpha_tile[src_t:src_b, src_l:src_r], 0.0, 1.0)

        # Multiplicar canales RGB por la máscara alfa suave para garantizar que el fondo exterior
        # sea matemáticamente 0 (negro puro), eliminando el ruido del sensor
        tile_rgb_masked = tile_rgb * tile_alpha[..., np.newaxis]

        if p.frame_meta.obscuration_pct < 95.0:
            # En fases parciales, suprimir ruido térmico residual del cielo negro
            tile_rgb_masked[tile_rgb_masked < 0.008] = 0.0

        blend = "scrn" if p.frame_meta.obscuration_pct >= 95.0 else "norm"

        layers.append({
            "name": layer_name,
            "top": top, "left": left, "bottom": bottom, "right": right,
            "blend_mode": blend,
            "opacity": 255,
            "visible": True,
            "rgb": np.ascontiguousarray(tile_rgb_masked, dtype=np.float32),
            "alpha": np.ascontiguousarray(tile_alpha, dtype=np.float32)
        })

    # 3. Capa de marcas horarias EXIF (opcional)
    if include_captions and placements:
        cap_rgb = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
        text_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.40, min(1.20, (canvas_w / 3840.0) * 0.70))
        thickness = max(1, int(round(font_scale * 1.8)))

        avg_h = float(np.mean([p.height for p in placements]))
        centers_y = [p.top + p.height / 2.0 for p in placements]
        is_single_row = (max(centers_y) - min(centers_y)) < (avg_h * 0.35)
        offset_y = int(28 * (canvas_w / 3840.0))

        if is_single_row:
            baseline_y = min(canvas_h - 15, max(p.top + p.height for p in placements) + offset_y)
            for p in placements:
                text = f"{p.frame_meta.time_str}"
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                tx = int(p.left + (p.width - tw) // 2)
                ty = int(baseline_y)
                if 0 <= tx < canvas_w and 0 <= ty < canvas_h:
                    cv2.putText(text_mask, text, (tx, ty), font, font_scale, 255, thickness, cv2.LINE_AA)
        else:
            for p in placements:
                text = f"{p.frame_meta.time_str}"
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                tx = int(p.left + (p.width - tw) // 2)
                ty = int(min(canvas_h - 15, p.top + p.height + offset_y))
                if 0 <= tx < canvas_w and 0 <= ty < canvas_h:
                    cv2.putText(text_mask, text, (tx, ty), font, font_scale, 255, thickness, cv2.LINE_AA)

        rendered = text_mask > 0
        cap_rgb[rendered] = 0.85
        cap_alpha = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        cap_alpha[rendered] = text_mask[rendered].astype(np.float32) / 255.0

        layers.append({
            "name": "Marcas Horarias EXIF",
            "top": 0, "left": 0, "bottom": canvas_h, "right": canvas_w,
            "blend_mode": "norm",
            "opacity": 255,
            "visible": True,
            "rgb": cap_rgb,
            "alpha": cap_alpha
        })

    merged_rgb = bg_rgb.copy()
    for lyr in layers[1:]:
        t, b, l, r = lyr["top"], lyr["bottom"], lyr["left"], lyr["right"]
        src_rgb = lyr["rgb"]
        src_a = lyr.get("alpha")
        if src_a is None:
            merged_rgb[t:b, l:r] = src_rgb
        elif lyr.get("blend_mode") == "scrn":
            dst = merged_rgb[t:b, l:r]
            a3 = src_a[..., np.newaxis]
            scrn = 1.0 - (1.0 - dst) * (1.0 - src_rgb)
            merged_rgb[t:b, l:r] = np.clip(dst * (1.0 - a3) + scrn * a3, 0.0, 1.0)
        else:
            dst = merged_rgb[t:b, l:r]
            a3 = src_a[..., np.newaxis]
            merged_rgb[t:b, l:r] = np.clip(dst * (1.0 - a3) + src_rgb, 0.0, 1.0)

    from core.psd_export import write_psd_layers
    saved_path = write_psd_layers(
        filepath,
        canvas_w,
        canvas_h,
        depth,
        merged_rgb,
        layers,
    )

    return saved_path if return_path else True


def save_eclipse_collage_session(
    filepath: str,
    frames: List[EclipseFrameMetadata],
    settings: Dict[str, Any],
    mode: str = "solar"
) -> bool:
    """
    Guarda la sesión completa del collage de eclipses en formato JSON (.clgloom).
    Almacena todos los cálculos de análisis, métricas subpíxel, trepidación,
    porcentajes de ocultación, tomas seleccionadas y parámetros de maquetación.
    """
    try:
        import json
        from datetime import datetime
        session_dir = os.path.dirname(os.path.abspath(filepath))
        os.makedirs(session_dir, exist_ok=True)

        frames_data = []
        for f in frames:
            d = f.to_dict()
            try:
                d["rel_filepath"] = os.path.relpath(f.filepath, session_dir).replace("\\", "/")
            except ValueError:
                d["rel_filepath"] = ""
            frames_data.append(d)

        data = {
            "version": "1.0",
            "type": "eclipse_collage_session",
            "mode": mode,
            "created_at": datetime.now().isoformat(),
            "settings": settings,
            "frames": frames_data
        }

        with open(filepath, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=4, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"Error guardando sesión de collage: {e}")
        return False


def load_eclipse_collage_session(filepath: str) -> Tuple[List[EclipseFrameMetadata], Dict[str, Any], str]:
    """
    Carga una sesión de collage guardada (.clgloom).
    Restaura todos los metadatos analizados y las configuraciones sin tener
    que reanalizar los archivos en disco.
    
    Retorna:
      - (frames, settings, mode)
    """
    import json
    with open(filepath, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    session_dir = os.path.dirname(os.path.abspath(filepath))
    mode = data.get("mode", "solar")
    settings = data.get("settings", {})
    raw_frames = data.get("frames", [])

    frames: List[EclipseFrameMetadata] = []
    for fd in raw_frames:
        # Resolver ruta:
        # 1) ruta absoluta original
        # 2) ruta relativa al archivo de sesión
        # 3) nombre del archivo en la misma carpeta que el archivo de sesión
        # 4) candidatos en carpetas habituales del proyecto (fotos_prueba, fotos_prueba_Astroloom)
        actual_path = fd.get("filepath", "")
        if not os.path.exists(actual_path):
            session_real = os.path.realpath(session_dir)
            rel_p = fd.get("rel_filepath", "")
            fn = fd.get("filename", "")
            safe_fn = (
                fn
                if (
                    fn
                    and not os.path.isabs(fn)
                    and not os.path.splitdrive(fn)[0]
                    and "/" not in fn
                    and "\\" not in fn
                    and fn == os.path.basename(fn)
                    and fn not in (".", "..")
                )
                else ""
            )
            rel_cand = ""
            if rel_p and not os.path.isabs(rel_p) and not os.path.splitdrive(rel_p)[0]:
                cand_abs = os.path.realpath(os.path.join(session_real, rel_p))
                try:
                    if os.path.commonpath([session_real, cand_abs]) == session_real:
                        rel_cand = cand_abs
                except ValueError:
                    rel_cand = ""
            if rel_cand and os.path.exists(rel_cand):
                actual_path = rel_cand
            elif safe_fn and os.path.exists(os.path.join(session_real, safe_fn)):
                actual_path = os.path.join(session_real, safe_fn)
            elif safe_fn:
                parent_dir = os.path.dirname(session_real)
                candidates = [
                    os.path.join(parent_dir, "fotos_prueba", "collage", safe_fn),
                    os.path.join(parent_dir, "fotos_prueba_Astroloom", "collage", safe_fn),
                    os.path.join(os.path.dirname(parent_dir), "fotos_prueba_Astroloom", "collage", safe_fn),
                    os.path.join(parent_dir, "fotos_prueba", safe_fn),
                ]
                for cand in candidates:
                    if os.path.exists(cand):
                        actual_path = os.path.normpath(cand)
                        break

        fd["filepath"] = actual_path
        meta = EclipseFrameMetadata.from_dict(fd)
        frames.append(meta)

    return frames, settings, mode
