"""Extracción normalizada de discos, maquetación espacial y renderizado plano de collages."""
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.eclipse_collage.models import (
    EclipseFrameMetadata,
    LAYOUT_ARC,
    LAYOUT_DIAMOND,
    LAYOUT_GRID,
    LAYOUT_HORIZONTAL,
    LayerPlacement,
)


def extract_normalized_disk(
    image_rgb: np.ndarray, 
    cx: float, 
    cy: float, 
    radius: float, 
    target_radius: int = 150, 
    margin_factor: float = 1.60
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Recorta y centra con precisión subpíxel el disco solar/lunar en un lienzo cuadrado
    normalizado a un radio objetivo uniforme.
    
    El parámetro margin_factor controla la holgura del tile alrededor del disco solar:
      - 1.35x: recorte ceñido para fases parciales intermedias.
      - 1.60x - 1.80x: recorte amplio que preserva rayos y destellos de difracción.
      - 2.00x - 2.50x: gran margen para la corona solar en totalidad y anillo de diamante.
    """
    h, w = image_rgb.shape[:2]
    tile_size = int(target_radius * 2 * margin_factor)
    if tile_size % 2 != 0:
        tile_size += 1

    tile_center = tile_size / 2.0
    scale = target_radius / max(1.0, radius)

    # Matriz afín de transformación:
    # 1. Trasladar centro de la foto (cx, cy) al origen (0, 0)
    # 2. Escalar al radio objetivo
    # 3. Trasladar al centro del tile (tile_center, tile_center)
    M = np.array([
        [scale, 0.0, tile_center - cx * scale],
        [0.0, scale, tile_center - cy * scale]
    ], dtype=np.float32)

    cropped_rgb = cv2.warpAffine(
        image_rgb, 
        M, 
        (tile_size, tile_size), 
        flags=cv2.INTER_LANCZOS4, 
        borderMode=cv2.BORDER_CONSTANT, 
        borderValue=(0, 0, 0)
    )

    # Generar máscara alfa circular suave
    y_g, x_g = np.mgrid[:tile_size, :tile_size]
    dist = np.hypot(x_g - tile_center, y_g - tile_center)

    # Radio de corte adaptativo: el fundido suave llega hasta el borde exterior del tile
    # Entre 0 y (r_outer - feather), la opacidad es 1.0 (100% visible, no corta rayos ni destellos)
    # Entre (r_outer - feather) y r_outer, hay un fundido gradual y suave hacia negro
    r_outer = target_radius * margin_factor
    feather = max(10.0, target_radius * 0.28)
    alpha_mask = np.clip((r_outer - dist) / max(1.0, feather), 0.0, 1.0).astype(np.float32)

    return cropped_rgb, alpha_mask


def _extract_single_tile_item(item):
    """Función auxiliar para extracción concurrente de tiles de eclipse."""
    idx, f, scale_mod, target_disk_radius, crop_margin_factor, fast_preview, cache_key = item
    eff_radius = int(target_disk_radius * scale_mod)
    m_factor = crop_margin_factor

    if not os.path.exists(f.filepath):
        dim = int(eff_radius * m_factor * 2)
        blank = np.zeros((dim, dim, 3), dtype=np.float32)
        alpha = np.zeros((dim, dim), dtype=np.float32)
        return idx, (f, blank, alpha, scale_mod), cache_key

    from core.io_utils import RAW_EXTENSIONS, load_raw_half_size
    ext = os.path.splitext(f.filepath)[1].lower()
    if fast_preview and ext in RAW_EXTENSIONS:
        try:
            rgb_u8 = load_raw_half_size(
                f.filepath,
                output_bps=8,
                gamma=(2.222, 4.5),
            )
            img_rgb = rgb_u8.astype(np.float32) / 255.0
            cx = f.center_x / 2.0
            cy = f.center_y / 2.0
            rad = f.radius / 2.0
        except Exception:
            from core.stacking import load_image_as_float32
            img_rgb = load_image_as_float32(f.filepath)
            cx, cy, rad = f.center_x, f.center_y, f.radius
    else:
        from core.stacking import load_image_as_float32
        img_rgb = load_image_as_float32(f.filepath)
        cx, cy, rad = f.center_x, f.center_y, f.radius

    rgb_tile, alpha_tile = extract_normalized_disk(
        img_rgb, cx, cy, rad, target_radius=eff_radius, margin_factor=m_factor
    )
    return idx, (f, rgb_tile, alpha_tile, scale_mod), cache_key


def compute_collage_layout(
    selected_frames: List[EclipseFrameMetadata],
    layout_type: str = LAYOUT_HORIZONTAL,
    canvas_width: int = 3840,
    target_disk_radius: int = 140,
    gap_spacing: int = 40,
    totality_scale: float = 1.30,
    margin_padding: int = 60,
    crop_margin_factor: float = 1.60,
    fast_preview: bool = False,
    max_workers: Optional[int] = None,
    cached_tiles: Optional[Dict[Any, Tuple[np.ndarray, np.ndarray]]] = None
) -> Tuple[int, int, List[LayerPlacement]]:
    """
    Calcula las dimensiones del lienzo global y las coordenadas (top, left)
    de cada fase según la modalidad seleccionada.
    
    Acelerado mediante multihilo con ThreadPoolExecutor, decodificación half-size
    para previsualización instantánea (fast_preview) y sistema de caché de tiles en memoria.
    
    Retorna:
      - (total_canvas_w, total_canvas_h, placements)
    """
    placements: List[LayerPlacement] = []
    n = len(selected_frames)
    if n == 0:
        return canvas_width, 1080, []

    # 1. Calcular factor de escala individual según la modalidad
    scales: List[float] = []
    if layout_type == LAYOUT_DIAMOND and n > 1:
        # Encontrar punto focal (fase máxima/totalidad o punto medio)
        best_center_idx = 0
        max_obs = -1.0
        for idx, f in enumerate(selected_frames):
            if f.obscuration_pct > max_obs:
                max_obs = f.obscuration_pct
                best_center_idx = idx

        mid_float = (n - 1) / 2.0
        center_ref = best_center_idx if abs(best_center_idx - mid_float) <= 1.5 else mid_float
        max_dist = max(center_ref, (n - 1) - center_ref, 1.0)

        # Escala mínima armónica en los extremos (típicamente 0.60x a 0.80x)
        min_scale = max(0.60, min(1.0, totality_scale * 0.60))

        for idx in range(n):
            dist_norm = abs(idx - center_ref) / max_dist
            dist_norm = min(1.0, max(0.0, dist_norm))
            # Taper cosenoidal suave: máximo en el centro, decreciendo hacia los extremos
            cos_w = math.cos(dist_norm * (math.pi / 2.0))
            sc = min_scale + (totality_scale - min_scale) * cos_w
            scales.append(sc)
    else:
        for f in selected_frames:
            is_tot = (f.obscuration_pct >= 95.0) or ("Diamante" in f.phase_label) or ("Baily" in f.phase_label) or ("TOTALIDAD" in f.phase_label)
            sc = totality_scale if is_tot else 1.0
            scales.append(sc)

    # 2. Extraer y preparar los tiles recortados (con soporte de caché y multihilo)
    prepared_tiles: List[Optional[Tuple[EclipseFrameMetadata, np.ndarray, np.ndarray, float]]] = [None] * n
    items_to_process = []

    for idx, f in enumerate(selected_frames):
        scale_mod = scales[idx]
        eff_radius = int(target_disk_radius * scale_mod)
        m_factor = crop_margin_factor
        cache_key = (f.filepath, eff_radius, round(m_factor, 2), round(f.center_x, 1), round(f.center_y, 1), fast_preview)


        if cached_tiles is not None and cache_key in cached_tiles:
            cached_rgb, cached_alpha = cached_tiles[cache_key]
            prepared_tiles[idx] = (f, cached_rgb, cached_alpha, scale_mod)
        else:
            items_to_process.append((idx, f, scale_mod, target_disk_radius, crop_margin_factor, fast_preview, cache_key))

    if items_to_process:
        if max_workers is None:
            try:
                from core.config_manager import get_config_val
                max_workers = int(get_config_val("cpu_workers", max(2, (os.cpu_count() or 4) - 2)))
            except Exception:
                max_workers = max(2, (os.cpu_count() or 4) - 2)
        eff_workers = max(1, min(max_workers, os.cpu_count() or 16, len(items_to_process)))

        if eff_workers == 1 or len(items_to_process) == 1:
            for item in items_to_process:
                idx, res_tile, ckey = _extract_single_tile_item(item)
                prepared_tiles[idx] = res_tile
                if cached_tiles is not None:
                    cached_tiles[ckey] = (res_tile[1], res_tile[2])
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=eff_workers) as executor:
                for idx, res_tile, ckey in executor.map(_extract_single_tile_item, items_to_process):
                    prepared_tiles[idx] = res_tile
                    if cached_tiles is not None:
                        cached_tiles[ckey] = (res_tile[1], res_tile[2])

    if layout_type in (LAYOUT_HORIZONTAL, LAYOUT_DIAMOND):
        # Cinta horizontal secuencial (estándar o romboidal/progresiva <>)
        total_w = margin_padding * 2
        max_h = 0
        
        for _, tile, _, _ in prepared_tiles:
            th, tw = tile.shape[:2]
            total_w += tw + gap_spacing
            if th > max_h:
                max_h = th
                
        total_w -= gap_spacing  # Restar último gap sobrante
        canvas_w = max(canvas_width, total_w)
        canvas_h = max_h + margin_padding * 2

        # Centrar el bloque completo en X
        start_x = (canvas_w - (total_w - margin_padding * 2)) // 2
        curr_x = start_x

        for f, tile, alpha, sc in prepared_tiles:
            th, tw = tile.shape[:2]
            y_pos = (canvas_h - th) // 2
            placements.append(LayerPlacement(
                frame_meta=f,
                top=int(y_pos),
                left=int(curr_x),
                width=int(tw),
                height=int(th),
                scale=float(sc),
                rgb_tile=tile,
                alpha_tile=alpha
            ))
            curr_x += tw + gap_spacing

        return canvas_w, canvas_h, placements

    elif layout_type == LAYOUT_ARC:
        # Arco parabólico (cenit en el centro)
        canvas_w = max(canvas_width, 3840)
        canvas_h = int(canvas_w * 0.45)
        
        usable_w = canvas_w - margin_padding * 2
        center_x = canvas_w / 2.0
        zenith_y = margin_padding + target_disk_radius * 1.5
        base_y = canvas_h - margin_padding - target_disk_radius * 1.8

        for idx, (f, tile, alpha, sc) in enumerate(prepared_tiles):
            t = (idx / float(max(1, n - 1))) * 2.0 - 1.0  # -1.0 a +1.0
            # Ecuación parabólica: y = zenith + (base - zenith) * t^2
            x_center = center_x + t * (usable_w / 2.0)
            y_center = zenith_y + (base_y - zenith_y) * (t ** 2)

            th, tw = tile.shape[:2]
            top = int(y_center - th / 2.0)
            left = int(x_center - tw / 2.0)

            placements.append(LayerPlacement(
                frame_meta=f,
                top=top,
                left=left,
                width=int(tw),
                height=int(th),
                scale=float(sc),
                rgb_tile=tile,
                alpha_tile=alpha
            ))

        return canvas_w, canvas_h, placements

    else:
        # Cuadrícula / Grid (e.g. columnas calculadas)
        cols = int(math.ceil(math.sqrt(n * (16.0 / 9.0))))
        cols = max(3, min(cols, 6))
        rows = int(math.ceil(n / float(cols)))

        max_tile_w = max(t[1].shape[1] for t in prepared_tiles)
        max_tile_h = max(t[1].shape[0] for t in prepared_tiles)

        cell_w = max_tile_w + gap_spacing
        cell_h = max_tile_h + gap_spacing

        canvas_w = margin_padding * 2 + cols * cell_w
        canvas_h = margin_padding * 2 + rows * cell_h

        for idx, (f, tile, alpha, sc) in enumerate(prepared_tiles):
            r_idx = idx // cols
            c_idx = idx % cols
            
            th, tw = tile.shape[:2]
            cell_center_x = margin_padding + c_idx * cell_w + cell_w // 2
            cell_center_y = margin_padding + r_idx * cell_h + cell_h // 2

            top = int(cell_center_y - th // 2)
            left = int(cell_center_x - tw // 2)

            placements.append(LayerPlacement(
                frame_meta=f,
                top=top,
                left=left,
                width=int(tw),
                height=int(th),
                scale=float(sc),
                rgb_tile=tile,
                alpha_tile=alpha
            ))

        return canvas_w, canvas_h, placements


def render_flat_collage(
    canvas_w: int, 
    canvas_h: int, 
    placements: List[LayerPlacement],
    bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    draw_captions: bool = True
) -> np.ndarray:
    """
    Genera el lienzo final plano combinando todas las fases con mezcla alfa.
    Opcionalmente imprime marcas horarias debajo de cada disco en tipografía limpia.
    """
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    canvas[..., 0] = bg_color[0]
    canvas[..., 1] = bg_color[1]
    canvas[..., 2] = bg_color[2]

    for p in placements:
        t = max(0, p.top)
        b = min(canvas_h, p.top + p.height)
        l = max(0, p.left)
        r = min(canvas_w, p.left + p.width)

        src_t = t - p.top
        src_b = src_t + (b - t)
        src_l = l - p.left
        src_r = src_l + (r - l)

        tile_crop = p.rgb_tile[src_t:src_b, src_l:src_r]
        alpha_crop = p.alpha_tile[src_t:src_b, src_l:src_r, np.newaxis]

        canvas[t:b, l:r] = canvas[t:b, l:r] * (1.0 - alpha_crop) + tile_crop * alpha_crop

    if draw_captions and placements:
        avg_h = float(np.mean([p.height for p in placements]))
        centers_y = [p.top + p.height / 2.0 for p in placements]
        is_single_row = (max(centers_y) - min(centers_y)) < (avg_h * 0.35)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1

        # Contraste adaptativo automático según luminancia del fondo
        lum = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
        cap_color = (0.15, 0.15, 0.15) if lum > 0.55 else (0.85, 0.85, 0.85)

        text_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

        if is_single_row:
            # En composiciones horizontales (panorámica y romboidal), todas las marcas alinean a la misma base
            baseline_y = min(canvas_h - 15, max(p.top + p.height for p in placements) + 22)
            for p in placements:
                text = f"{p.frame_meta.time_str}"
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                tx = int(p.left + (p.width - tw) // 2)
                ty = int(baseline_y)
                if 0 <= tx < canvas_w and 0 <= ty < canvas_h:
                    cv2.putText(text_mask, text, (tx, ty), font, font_scale, 255, thickness, cv2.LINE_AA)
        else:
            # En arco o cuadrícula, alinear en relación a cada fase
            for p in placements:
                text = f"{p.frame_meta.time_str}"
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                tx = int(p.left + (p.width - tw) // 2)
                ty = int(min(canvas_h - 15, p.top + p.height + 20))
                if 0 <= tx < canvas_w and 0 <= ty < canvas_h:
                    cv2.putText(text_mask, text, (tx, ty), font, font_scale, 255, thickness, cv2.LINE_AA)

        if np.any(text_mask):
            alpha = (text_mask.astype(np.float32) / 255.0)[..., np.newaxis]
            canvas = canvas * (1.0 - alpha) + np.array(cap_color, dtype=np.float32) * alpha

    return np.clip(canvas, 0.0, 1.0).astype(np.float32)
