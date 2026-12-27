"""Detección automática de trazas meteóricas y segmentación de cielo."""
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

from core.meteors.models import HAS_RUST, MeteorCandidate, extract_frame_timestamp, logger


def merge_collinear_segments(
    segments: List[Tuple[Tuple[float, float], Tuple[float, float], float, float]],
    max_gap: float = 24.0,
    angle_tol: float = 10.0,
    min_seed_len: float = 12.0
) -> List[Tuple[Tuple[float, float], Tuple[float, float], float, float, List[Tuple[float, float]]]]:
    """
    Fusiona segmentos colineales fragmentados por ruido térmico o balizas estroboscópicas
    que pertenezcan a la misma trayectoria cinemática recta.
    """
    if not segments:
        return []
    if HAS_RUST and hasattr(astroloom_rs, "merge_collinear_segments_rs"):
        segs_norm = [
            ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])), float(l), float(w))
            for p1, p2, l, w in segments
        ]
        return astroloom_rs.merge_collinear_segments_rs(
            segs_norm,
            float(max_gap),
            float(angle_tol),
            float(min_seed_len),
        )

    items = []
    for p1, p2, l, w in segments:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = float(np.hypot(dx, dy))
        ang = float(np.degrees(np.arctan2(dy, dx))) % 180.0
        items.append({
            'p1': p1, 'p2': p2, 'ang': ang, 'len': length, 'w': w,
            'pts': [p1, p2]
        })

    merged = []
    used = set()
    for i in range(len(items)):
        if i in used:
            continue
        cur = items[i]
        used.add(i)
        track_pts = list(cur['pts'])
        ang_base = cur['ang']
        max_w = cur['w']

        changed = True
        while changed:
            changed = False
            p_arr = np.array(track_pts, dtype=np.float32)
            dists = np.linalg.norm(p_arr[:, None, :] - p_arr[None, :, :], axis=-1)
            im, jm = np.unravel_index(np.argmax(dists), dists.shape)
            p_start = p_arr[im]
            p_end = p_arr[jm]
            curr_len = float(np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]))

            for j in range(len(items)):
                if j in used:
                    continue
                cand = items[j]
                ang_diff = abs(cand['ang'] - ang_base)
                if ang_diff > 90:
                    ang_diff = 180 - ang_diff
                if ang_diff > angle_tol:
                    continue

                d_end1 = float(np.hypot(cand['p1'][0] - p_end[0], cand['p1'][1] - p_end[1]))
                d_end2 = float(np.hypot(cand['p2'][0] - p_end[0], cand['p2'][1] - p_end[1]))
                d_start1 = float(np.hypot(cand['p1'][0] - p_start[0], cand['p1'][1] - p_start[1]))
                d_start2 = float(np.hypot(cand['p2'][0] - p_start[0], cand['p2'][1] - p_start[1]))
                min_d = min(d_end1, d_end2, d_start1, d_start2)

                # Evitar unir dos pequeñas estrellas/ruidos dispersos a través de cielo oscuro
                if min_d > 4.0 and curr_len < min_seed_len and cand['len'] < min_seed_len:
                    continue

                if min_d <= max_gap:
                    track_pts.extend(cand['pts'])
                    used.add(j)
                    max_w = max(max_w, cand['w'])
                    changed = True
                    break

        p_arr = np.array(track_pts, dtype=np.float32)
        dists = np.linalg.norm(p_arr[:, None, :] - p_arr[None, :, :], axis=-1)
        im, jm = np.unravel_index(np.argmax(dists), dists.shape)
        pt_start = (float(p_arr[im][0]), float(p_arr[im][1]))
        pt_end = (float(p_arr[jm][0]), float(p_arr[jm][1]))
        tot_len = float(np.hypot(pt_end[0] - pt_start[0], pt_end[1] - pt_start[1]))
        merged.append((pt_start, pt_end, tot_len, max_w, track_pts))

    return merged


def extract_sky_mask(
    ground_mask: Optional[np.ndarray],
    target_hw: Tuple[int, int],
    erode_px: int = 15,
) -> Optional[np.ndarray]:
    """Convierte una máscara de horizonte/suelo en máscara binaria de cielo (1=cielo, 0=suelo) al tamaño dado."""
    if ground_mask is None or ground_mask.size == 0:
        return None
    h, w = target_hw
    g_raw = ground_mask.astype(np.float32)
    if g_raw.ndim == 3:
        g_raw = cv2.cvtColor(g_raw, cv2.COLOR_RGB2GRAY)
    if np.max(g_raw) > 1.05:
        max_val = 65535.0 if np.max(g_raw) > 255.0 else 255.0
        g_raw /= max_val
    h_m = g_raw.shape[0]
    top_mean = float(np.mean(g_raw[:max(1, int(h_m * 0.15)), :]))
    bot_mean = float(np.mean(g_raw[-max(1, int(h_m * 0.15)):, :]))
    sky_f = (g_raw > 0.5) if (top_mean >= bot_mean) else (g_raw < 0.5)
    sky_mask_u8 = cv2.resize(sky_f.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if erode_px > 1:
        k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
        sky_mask_u8 = cv2.erode(sky_mask_u8, k_safe, borderType=cv2.BORDER_REPLICATE)
    return sky_mask_u8


def detect_streaks_in_frame(
    img_curr: np.ndarray,
    img_bg: np.ndarray,
    filepath: str,
    frame_idx: int,
    start_id: int = 1,
    sensitivity_sigma: float = 4.2,
    min_length_px: float = 24.0,
    max_length_px: float = 2500.0,
    filter_airplanes: bool = True,
    filter_satellites: bool = True,
    scale_factor: float = 1.0,
    ground_mask: Optional[np.ndarray] = None
) -> List[MeteorCandidate]:
    """
    Detecta trazas transitorias calculando la diferencia fotométrica positiva respecto
    a la imagen de fondo estelar. Analiza la geometría, perfil de brillo y firma espectral.
    Escala automáticamente las coordenadas candidatas al espacio de resolución nativo.
    Inmune al desplazamiento estelar por rotación terrestre gracias a estimación de ruido robusta (MAD).
    """
    h, w = img_curr.shape[:2]
    # 1. Luminancia en escala de grises
    if img_curr.ndim == 3:
        gray_curr = cv2.cvtColor(img_curr, cv2.COLOR_RGB2GRAY)
        gray_bg = cv2.cvtColor(img_bg, cv2.COLOR_RGB2GRAY) if img_bg.ndim == 3 else img_bg
    else:
        gray_curr = img_curr
        gray_bg = img_bg

    if gray_curr.shape != gray_bg.shape:
        gray_bg = cv2.resize(gray_bg, (gray_curr.shape[1], gray_curr.shape[0]), interpolation=cv2.INTER_LINEAR)

    # 2. Estimación robusta del ruido del cielo (inmune a estrellas desplazadas por rotación terrestre)
    c_contig = np.ascontiguousarray(gray_curr, dtype=np.float32)
    b_contig = np.ascontiguousarray(gray_bg, dtype=np.float32)
    diff, _, _, med, mad = astroloom_rs.meteor_positive_diff_and_stats_rs(c_contig, b_contig)
    sigma_robust = float(1.4826 * mad)
    thresh_val = med + (sensitivity_sigma * 0.72) * max(sigma_robust, 0.0025)

    # 3. Procesar máscara de exclusión de suelo / horizonte
    sky_mask_u8 = extract_sky_mask(ground_mask, (h, w), erode_px=15)

    if sky_mask_u8 is not None:
        diff *= sky_mask_u8

    diff_smooth = cv2.GaussianBlur(diff, (3, 3), 0.8)
    _, bin_mask = cv2.threshold(diff_smooth, thresh_val, 255.0, cv2.THRESH_BINARY)
    bin_u8 = bin_mask.astype(np.uint8)

    # Conectar trazas rotas con elemento morfológico elíptico
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bin_closed = cv2.morphologyEx(bin_u8, cv2.MORPH_CLOSE, kernel)
    if sky_mask_u8 is not None:
        bin_closed &= (sky_mask_u8 * 255)

    contours, _ = cv2.findContours(bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fname = os.path.basename(filepath)
    ts = extract_frame_timestamp(filepath)

    raw_segments = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3:
            continue

        rect = cv2.minAreaRect(cnt)
        (cx, cy), (dim1, dim2), angle = rect
        length = max(dim1, dim2)
        width = min(dim1, dim2)
        aspect_ratio = length / max(width, 1.0)

        # Filtrar estrellas y ruido circular (estrellas tienen aspect < 2.0)
        if length >= 6.0 and aspect_ratio >= 2.0:
            if sky_mask_u8 is not None:
                c_ix = int(round(max(0, min(w - 1, cx))))
                c_iy = int(round(max(0, min(h - 1, cy))))
                if sky_mask_u8[c_iy, c_ix] == 0:
                    continue

            box_pts = cv2.boxPoints(rect)
            dists = np.linalg.norm(box_pts[:, None, :] - box_pts[None, :, :], axis=-1)
            im, jm = np.unravel_index(np.argmax(dists), dists.shape)
            pt_a = (float(box_pts[im][0]), float(box_pts[im][1]))
            pt_b = (float(box_pts[jm][0]), float(box_pts[jm][1]))
            raw_segments.append((pt_a, pt_b, length, width))

    # 3. Fusión de segmentos colineales (reunir trazas micro-fragmentadas y balizas de aviones)
    merged_tracks = merge_collinear_segments(raw_segments, max_gap=24.0, angle_tol=10.0, min_seed_len=12.0)

    min_len_eff = min_length_px / scale_factor
    max_len_eff = max_length_px / scale_factor

    candidates = []
    cand_id = start_id

    for pt_a, pt_b, length, width, all_track_pts in merged_tracks:
        if length < min_len_eff or length > max_len_eff:
            continue

        aspect_ratio = length / max(width, 1.0)
        if aspect_ratio < 3.2:
            continue

        if sky_mask_u8 is not None:
            mid_ix = int(round(max(0, min(w - 1, (pt_a[0] + pt_b[0]) / 2.0))))
            mid_iy = int(round(max(0, min(h - 1, (pt_a[1] + pt_b[1]) / 2.0))))
            if sky_mask_u8[mid_iy, mid_ix] == 0:
                continue

            a_ix = int(round(max(0, min(w - 1, pt_a[0]))))
            a_iy = int(round(max(0, min(h - 1, pt_a[1]))))
            b_ix = int(round(max(0, min(w - 1, pt_b[0]))))
            b_iy = int(round(max(0, min(h - 1, pt_b[1]))))
            if sky_mask_u8[a_iy, a_ix] == 0 or sky_mask_u8[b_iy, b_ix] == 0:
                continue

        # 4. Segunda pasada física: Verificación de perfil de línea continua y huecos oscuros
        # Rechaza alineaciones accidentales de estrellas separadas por cielo negro.
        num_samples = max(8, int(round(length)))
        sample_xs = np.linspace(pt_a[0], pt_b[0], num_samples)
        sample_ys = np.linspace(pt_a[1], pt_b[1], num_samples)

        dx_l = pt_b[0] - pt_a[0]
        dy_l = pt_b[1] - pt_a[1]
        l_norm = np.hypot(dx_l, dy_l)
        if l_norm > 1e-4:
            nx = -dy_l / l_norm
            ny = dx_l / l_norm
        else:
            nx, ny = 0.0, 0.0

        v_profile = np.zeros(num_samples, dtype=np.float32)
        max_trans_off = max(1.5, min(float(width) / 2.0, 4.0))
        for offset in np.linspace(-max_trans_off, max_trans_off, 5):
            sx = np.clip(np.round(sample_xs + nx * offset).astype(int), 0, w - 1)
            sy = np.clip(np.round(sample_ys + ny * offset).astype(int), 0, h - 1)
            v_profile = np.maximum(v_profile, diff[sy, sx])

        is_lit = (v_profile > (thresh_val * 0.70))
        lit_indices = np.where(is_lit)[0]
        if len(lit_indices) < 4:
            continue

        internal_lit = is_lit[lit_indices[0]:lit_indices[-1] + 1]
        fill_ratio = float(np.mean(internal_lit))

        max_dark_gap = 0
        curr_gap = 0
        for lit in internal_lit:
            if not lit:
                curr_gap += 1
                if curr_gap > max_dark_gap:
                    max_dark_gap = curr_gap
            else:
                curr_gap = 0

        # Un meteoro o satélite real forma un trazo continuo (> 45% iluminado) sin huecos oscuros internos > 16 px
        if fill_ratio < 0.45 or max_dark_gap > 16:
            continue

        # Extraer bounding box expandido para inspección
        xs = [p[0] for p in all_track_pts]
        ys = [p[1] for p in all_track_pts]
        pad = 12
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w, int(max(xs)) + pad)
        y2 = min(h, int(max(ys)) + pad)

        patch_curr = img_curr[y1:y2, x1:x2]
        patch_diff = diff[y1:y2, x1:x2]

        peak_flux = float(np.max(patch_diff)) if patch_diff.size > 0 else 0.0
        mean_flux = float(np.mean(patch_diff[patch_diff > thresh_val])) if np.any(patch_diff > thresh_val) else peak_flux

        # Determinar ángulo respecto al eje X
        dx = pt_b[0] - pt_a[0]
        dy = pt_b[1] - pt_a[1]
        deg = float(np.degrees(np.arctan2(dy, dx))) % 180.0

        # Discriminador de avión / satélite
        is_plane = False
        is_sat = False
        conf = 0.88

        track_mask = (patch_diff > thresh_val)
        track_px_count = int(np.sum(track_mask))

        if patch_curr.ndim == 3 and track_px_count >= 6:
            # 1. Extraer fondo local en el parche fuera de la traza para contraste cromático diferencial
            non_track = ~track_mask
            if np.sum(non_track) > 20:
                bg_local = np.median(patch_curr[non_track], axis=0)
            else:
                bg_local = np.median(patch_curr, axis=(0, 1))

            r_tr = patch_curr[track_mask, 0]
            g_tr = patch_curr[track_mask, 1]
            b_tr = patch_curr[track_mask, 2]

            # Exceso cromático diferencial sobre el cielo nocturno local (inmune a baja exposición / fotos oscuras)
            d_r = r_tr - bg_local[0]
            d_g = g_tr - bg_local[1]
            d_b = b_tr - bg_local[2]

            chroma_thresh = max(1.8 * sigma_robust, 0.012)

            # Balizas rojas (luz de navegación babor / destello estroboscópico de panza o deriva)
            red_pixels = (d_r > chroma_thresh) & (d_r > 1.35 * np.maximum(d_g, 0.0)) & (d_r > 1.35 * np.maximum(d_b, 0.0))
            n_red = int(np.sum(red_pixels))

            # Balizas verdes (luz de navegación estribor, verde esmeralda ~520nm)
            green_pixels = (d_g > chroma_thresh) & (d_g > 1.25 * np.maximum(d_r, 0.0))
            n_green = int(np.sum(green_pixels))

            # A. Criterio bicolor simultáneo (Firma definitiva de avión: luces de ambas alas/balizas)
            if n_red >= 4 and n_green >= 4:
                is_plane = True
                conf = 0.10

            # B. Criterio de baliza estroboscópica roja pulsante (destellos periódicos de panza/deriva)
            elif n_red >= 6:
                num_s = max(16, int(round(length)))
                xs = np.clip(np.round(np.linspace(pt_a[0], pt_b[0], num_s) - x1).astype(int), 0, patch_curr.shape[1] - 1)
                ys = np.clip(np.round(np.linspace(pt_a[1], pt_b[1], num_s) - y1).astype(int), 0, patch_curr.shape[0] - 1)
                line_r_diff = patch_curr[ys, xs, 0] - bg_local[0]

                # Contar destellos con prominencia real (al menos 35% de caída entre destellos sucesivos)
                peaks = 0
                max_r = float(np.max(line_r_diff))
                if max_r > chroma_thresh:
                    prom_thresh = max_r * 0.35
                    for p_idx in range(2, num_s - 2):
                        val = line_r_diff[p_idx]
                        if val > chroma_thresh:
                            left_min = np.min(line_r_diff[max(0, p_idx - 6):p_idx])
                            right_min = np.min(line_r_diff[p_idx + 1:min(num_s, p_idx + 7)])
                            if (val - left_min >= prom_thresh) and (val - right_min >= prom_thresh):
                                peaks += 1
                if peaks >= 3:
                    is_plane = True
                    conf = 0.15

        # Discriminador de satélites: trazas ultralargas (> 900px) con brillo plano/constante (sin llamarada)
        flare_ratio = peak_flux / max(mean_flux, 1e-4)
        if (length * scale_factor) > 900 and aspect_ratio > 25 and not is_plane:
            # Los satélites tienen brillo uniforme constante (flare_ratio bajo < 2.2)
            # Los meteoros presentan una llamarada terminal de ablación muy pronunciada (flare_ratio >= 2.5)
            if flare_ratio < 2.2:
                is_sat = True
                conf = 0.30

        # Si el usuario DESMARCÓ el filtro (ej. filter_satellites=False o filter_airplanes=False),
        # se respeta su decisión y se mantiene la traza como incluida (is_meteor = True)
        cand_is_meteor = True
        if is_plane and filter_airplanes:
            cand_is_meteor = False
        if is_sat and filter_satellites:
            cand_is_meteor = False

        cand = MeteorCandidate(
            id=cand_id,
            frame_index=frame_idx,
            filepath=filepath,
            filename=fname,
            timestamp=ts,
            bbox=(
                int(round(x1 * scale_factor)),
                int(round(y1 * scale_factor)),
                int(round(x2 * scale_factor)),
                int(round(y2 * scale_factor))
            ),
            start_pt=(float(pt_a[0] * scale_factor), float(pt_a[1] * scale_factor)),
            end_pt=(float(pt_b[0] * scale_factor), float(pt_b[1] * scale_factor)),
            length_px=float(length * scale_factor),
            thickness_px=float(width * scale_factor),
            angle_deg=deg,
            peak_flux=peak_flux,
            mean_flux=mean_flux,
            is_meteor=cand_is_meteor,
            is_airplane=is_plane,
            is_satellite=is_sat,
            confidence_score=conf,
            line_continuity=round(fill_ratio, 2)
        )
        candidates.append(cand)
        cand_id += 1

    return candidates
