"""Detección de disco/limbo, metadatos EXIF y alineación de series de bracketing."""
import os
import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import astroloom_rs
import cv2
import numpy as np
from PIL import ExifTags, Image

HAS_RUST = True
from core.stacking import load_image_as_float32


def extract_exposure_info(filepath: str) -> Dict[str, Any]:
    """
    Extrae la información de exposición (tiempo de obturación, ISO, apertura, timestamp)
    desde los metadatos EXIF de la imagen (RAW, TIFF, JPEG).
    """
    info = {
        "filepath": filepath,
        "filename": os.path.basename(filepath),
        "exposure_s": 1.0,
        "exp_time": 1.0,
        "shutter_str": "1.0s",
        "iso": 100,
        "aperture": 0.0,
        "timestamp": 0.0,
        "time_str": "--:--:--",
    }

    ext = os.path.splitext(filepath)[1].lower()
    if ext in ('.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw', '.orf', '.raf', '.rw2', '.pef'):
        try:
            meta = astroloom_rs.scan_raw_metadata_rs(filepath)
            if meta.get("is_valid"):
                exp_t = float(meta.get("exposure_time", 0.0) or 0.0)
                if exp_t > 0.0:
                    info["exposure_s"] = exp_t
                iso_val = int(meta.get("iso", 0) or 0)
                if iso_val > 0:
                    info["iso"] = iso_val
        except Exception:
            pass
    else:
        try:
            with Image.open(filepath) as img:
                exif_raw = img._getexif()
                if exif_raw:
                    exif = {
                        ExifTags.TAGS.get(k, k): v
                        for k, v in exif_raw.items()
                    }

                    exp = exif.get("ExposureTime")
                    if exp is not None:
                        try:
                            exp_val = float(exp)
                            if exp_val > 0:
                                info["exposure_s"] = exp_val
                        except (ValueError, TypeError, ZeroDivisionError):
                            pass

                    iso = exif.get("ISOSpeedRatings") or exif.get("PhotographicSensitivity")
                    if iso is not None:
                        try:
                            if isinstance(iso, (list, tuple)):
                                info["iso"] = int(iso[0])
                            else:
                                info["iso"] = int(iso)
                        except (ValueError, TypeError):
                            pass

                    fnum = exif.get("FNumber")
                    if fnum is not None:
                        try:
                            info["aperture"] = float(fnum)
                        except (ValueError, TypeError):
                            pass

                    date_str = exif.get("DateTimeOriginal") or exif.get("DateTimeDigitized") or exif.get("DateTime")
                    if date_str and isinstance(date_str, str):
                        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
                            try:
                                dt = datetime.datetime.strptime(date_str.strip(), fmt)
                                info["timestamp"] = float(dt.timestamp())
                                info["time_str"] = dt.strftime("%H:%M:%S")
                                break
                            except ValueError:
                                pass
        except Exception:
            pass

    # Fallback si no hubo timestamp EXIF
    if info.get("timestamp", 0.0) <= 0.0:
        try:
            mtime = os.path.getmtime(filepath)
            info["timestamp"] = float(mtime)
            info["time_str"] = datetime.datetime.fromtimestamp(mtime).strftime("%H:%M:%S")
        except Exception:
            pass

    exp_val = info["exposure_s"]
    info["exp_time"] = exp_val
    if exp_val < 0.99:
        denom = int(round(1.0 / exp_val))
        info["shutter_str"] = f"1/{denom}s"
    else:
        if abs(exp_val - round(exp_val)) < 0.05:
            info["shutter_str"] = f"{int(round(exp_val))}s"
        else:
            info["shutter_str"] = f"{exp_val:.2f}s"

    return info


def _fit_circle_algebraic(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Ajuste algebraico de círculo por mínimos cuadrados (Pratt / Kasa)."""
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x**2 + y**2
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx = c[0] / 2.0
    cy = c[1] / 2.0
    r = np.sqrt(max(c[2] + cx**2 + cy**2, 1e-4))
    return float(cx), float(cy), float(r)


def _radial_limb_scan(
    img_gray: np.ndarray,
    init_cx: float,
    init_cy: float,
    r_min: float,
    r_max: float,
    num_rays: int = 360,
    mode: str = "solar"
) -> Optional[Tuple[float, float, float]]:
    """
    Escanea rayos radiales desde un centro aproximado para detectar la posición
    exacta del limbo con precisión subpíxel y rechazo robusto de protuberancias / Baily's beads.
    Calcula residuales respecto al círculo ajustado y filtra por MAD para eliminar protuberancias.
    """
    if r_max <= r_min + 3:
        return None

    angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    r_steps = np.arange(r_min, r_max, 0.5, dtype=np.float32)

    xs = init_cx + np.outer(np.cos(angles), r_steps)
    ys = init_cy + np.outer(np.sin(angles), r_steps)

    samples = cv2.remap(img_gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    grad = np.diff(samples, axis=1)

    if mode == "solar":
        max_idx = np.argmax(grad, axis=1)
        peak_vals = np.take_along_axis(grad, max_idx[:, None], axis=1).ravel()
    else:
        max_idx = np.argmin(grad, axis=1)
        peak_vals = -np.take_along_axis(grad, max_idx[:, None], axis=1).ravel()

    detected_r = r_steps[max_idx]

    valid_grad = peak_vals > np.percentile(peak_vals, 15)
    if np.sum(valid_grad) < 20:
        return None

    r_valid = detected_r[valid_grad]
    a_valid = angles[valid_grad]

    xin = init_cx + r_valid * np.cos(a_valid)
    yin = init_cy + r_valid * np.sin(a_valid)

    # 1. Ajuste preliminar del círculo
    cxt, cyt, rt = _fit_circle_algebraic(xin, yin)

    # 2. Rechazo robusto de protuberancias basado en residual radial al círculo
    dist = np.sqrt((xin - cxt)**2 + (yin - cyt)**2)
    residual = np.abs(dist - rt)
    med_res = float(np.median(residual))
    mad_res = float(1.4826 * np.median(np.abs(residual - med_res)))
    inliers = residual < max(2.5 * mad_res, 3.0)

    if np.sum(inliers) < 15:
        return float(cxt), float(cyt), float(rt)

    cx_final, cy_final, r_final = _fit_circle_algebraic(xin[inliers], yin[inliers])
    return float(cx_final), float(cy_final), float(r_final)


def optimize_center_circular_flux(
    gray: np.ndarray,
    init_cx: float,
    init_cy: float,
    radius: float,
    mode: str = "solar",
    max_search_dist: Optional[float] = None
) -> Tuple[float, float]:
    """
    Optimiza las coordenadas del centro (cx, cy) a precisión subpíxel milimétrica (< 0.1 px)
    con un radio fijado r = radius, maximizando el flujo del gradiente radial perpendicular al limbo.
    
    Para modo solar:
      - Maximiza el gradiente radial exterior hacia la corona/fotosfera (percentil 75).
      - Penaliza fuertemente cualquier contaminación luminosa dentro del disco lunar (r < R).
      - Inmune a destellos potentes (anillo de diamante y perlas de Baily) que distorsionan medianas globales.
      - Acotado rígidamente dentro de los límites de la imagen y ventana de búsqueda máxima.
    """
    gray_f32 = np.ascontiguousarray(gray, dtype=np.float32)
    return astroloom_rs.optimize_center_circular_flux_rs(
        gray_f32,
        float(init_cx),
        float(init_cy),
        float(radius),
        mode,
        float(max_search_dist) if max_search_dist is not None else None
    )


def fit_circular_arc_convex_hull(
    hull: np.ndarray, 
    expected_radius: Optional[float] = None
) -> Tuple[float, float, float]:
    """
    Ajusta un arco circular sobre el contorno exterior (convex hull) de un creciente solar,
    anillo de diamante o perlas de Baily mediante el teorema analítico de cuerda-sagita.
    
    Evita la trampa de minEnclosingCircle que sitúa el centro en el punto medio de la cuerda de la hoz.
    Calcula el centro astronómico real del disco solar/lunar que genera la curvatura con precisión subpíxel.
    """
    if len(hull) < 3:
        (cx, cy), r = cv2.minEnclosingCircle(hull)
        return float(cx), float(cy), float(expected_radius or r)

    # 1. Encontrar los dos puntos más alejados del contorno (extremos de la cuerda)
    diff = hull[:, np.newaxis, :] - hull[np.newaxis, :, :]
    dists_sq = np.sum(diff ** 2, axis=-1)
    max_idx = np.unravel_index(np.argmax(dists_sq), dists_sq.shape)
    p0 = hull[max_idx[0]]
    p1 = hull[max_idx[1]]

    chord_dx = float(p1[0] - p0[0])
    chord_dy = float(p1[1] - p0[1])
    chord_len = float(np.hypot(chord_dx, chord_dy))
    if chord_len < 2.0:
        return float(p0[0]), float(p0[1]), float(expected_radius or 10.0)

    mid = (p0 + p1) / 2.0
    normal = np.array([-chord_dy, chord_dx], dtype=np.float32) / chord_len

    # Sagita: distancia perpendicular máxima de los puntos del contorno a la cuerda
    # Producto cruz 2D: |dx * (p0_y - y) - dy * (p0_x - x)| / chord_len
    line_dists = np.abs(chord_dx * (p0[1] - hull[:, 1]) - chord_dy * (p0[0] - hull[:, 0])) / chord_len
    h_sagitta = float(np.max(line_dists))

    if expected_radius and expected_radius > (chord_len * 0.45):
        R = float(expected_radius)
    else:
        # Teorema de la cuerda y la sagita: R = h/2 + c^2 / (8h)
        if h_sagitta > 1.0:
            R = (h_sagitta / 2.0) + (chord_len ** 2) / (8.0 * h_sagitta)
        else:
            R = max(chord_len * 0.70, 20.0)

    # Distancia del punto medio de la cuerda al centro del círculo
    if R >= chord_len * 0.5:
        d_center = float(np.sqrt(max(0.0, R**2 - (chord_len / 2.0)**2)))
    else:
        d_center = 0.0

    # Las dos soluciones geométricas perpendiculares a la cuerda
    cand1 = mid + normal * d_center
    cand2 = mid - normal * d_center

    # Seleccionar la solución que minimiza la desviación con el contorno
    loss1 = float(np.sum((np.hypot(hull[:, 0] - cand1[0], hull[:, 1] - cand1[1]) - R) ** 2))
    loss2 = float(np.sum((np.hypot(hull[:, 0] - cand2[0], hull[:, 1] - cand2[1]) - R) ** 2))
    best_c = cand1 if loss1 < loss2 else cand2

    # Refinamiento Gauss-Newton rápido (5 iteraciones)
    cx, cy = float(best_c[0]), float(best_c[1])
    for _ in range(5):
        dists = np.hypot(hull[:, 0] - cx, hull[:, 1] - cy)
        err = dists - R
        d_safe = np.maximum(dists, 1e-4)
        dx = (hull[:, 0] - cx) / d_safe
        dy = (hull[:, 1] - cy) / d_safe
        cx += float(np.mean(err * dx)) * 0.5
        cy += float(np.mean(err * dy)) * 0.5

    return float(cx), float(cy), float(R)


def _prestretch_limb_luminance(gray: np.ndarray, force: bool = False) -> np.ndarray:
    """
    Pre-estira temporalmente la luminancia lineal de tomas ultrarrápidas muy oscuras
    (donde incluso el 0.1% más brillante de la corona está por debajo de 0.06)
    para revelar el borde lunar sin alterar los datos originales de fusión HDR.
    Usa p75 como suelo de cielo para no levantar el ruido de lectura por encima de hole_thresholds.
    """
    p_75, p_999 = np.percentile(gray, [75.0, 99.9])
    if not force and p_999 >= 0.06:
        return gray
    span = max(float(p_999 - p_75), 1e-6)
    g_norm = np.clip((gray - float(p_75)) / span, 0.0, 1.0)
    k = 40.0 if p_999 < 0.015 else 20.0
    stretched = (np.arcsinh(k * g_norm) / np.arcsinh(k)).astype(np.float32)
    return cv2.GaussianBlur(stretched, (0, 0), 1.5)


def detect_eclipse_disk(
    image: np.ndarray,
    mode: str = "solar",
    expected_radius: Optional[float] = None,
    expected_center: Optional[Tuple[float, float]] = None
) -> Tuple[float, float, float]:
    """
    Detecta automáticamente las coordenadas del centro (cx, cy) y el radio (r)
    del disco del eclipse (Sol o Luna) con precisión subpíxel.
    
    1. Localización inicial topológica:
       - Solar: detección del disco lunar como hueco interior dentro del anillo de corona brillante.
       - Lunar: detección del contorno exterior de la Luna brillante.
    2. Si expected_radius / expected_center están disponibles:
       - Ancla exactamente el radio físico de la Luna (invariable durante la totalidad).
       - Ancla la búsqueda en torno al centro temporal esperado, evitando saltos en destellos de diamante.
       - Optimiza (cx, cy) con flujo de gradiente radial mediano, ignorando al 100% protuberancias.
    3. Si expected_radius es None:
       - Realiza escaneo radial subpíxel en dos pasadas con filtrado MAD de residuales.
       - Refina el centro subpíxel resultante mediante flujo circular.
    """
    h, w = image.shape[:2]
    if image.ndim == 3:
        gray = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    else:
        gray = image.copy()
    gray = gray.astype(np.float32)
    if mode == "solar":
        gray = _prestretch_limb_luminance(gray)

    # Coarse detection via downsampled image (1000 px max, sin sobreescalar)
    scale = min(1.0, 1000.0 / float(max(h, w)))
    small_w, small_h = max(1, int(w * scale)), max(1, int(h * scale))
    small_gray = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    exp_c_s = (expected_center[0] * scale, expected_center[1] * scale) if expected_center is not None else None

    init_cx, init_cy, init_r = None, None, None

    if mode == "solar":
        best_hole = None
        max_val = float(small_gray.max())

        # 1. Detección multiumbral del disco lunar (hueco oscuro cerrado dentro de la corona)
        # Inmune a destellos potentes (anillo de diamante) donde max_val=1.0 pero la corona está a 0.015-0.080
        hole_thresholds = [0.012, 0.018, 0.025, 0.038, 0.060, 0.090, 0.140]
        kernel_hole = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        best_hole_cand = None
        best_hole_score = -1e9

        for th_h in hole_thresholds:
            bright = (small_gray > th_h).astype(np.uint8) * 255
            bright_closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel_hole)
            cnts_h, hierarchy = cv2.findContours(bright_closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if hierarchy is None:
                continue

            for i, h_info in enumerate(hierarchy[0]):
                if h_info[3] != -1:  # Hueco interior
                    c_h = cnts_h[i]
                    area_h = cv2.contourArea(c_h)
                    if area_h < 100:
                        continue
                    (hcx_t, hcy_t), hr_t = cv2.minEnclosingCircle(c_h)
                    perim_h = cv2.arcLength(c_h, True)
                    circ_h = 4 * np.pi * area_h / (perim_h ** 2 + 1e-6)
                    if circ_h < 0.45 or hr_t < 15:
                        continue

                    score_h = circ_h * 2.0
                    if expected_radius:
                        exp_r_s = expected_radius * scale
                        r_err = abs(hr_t - exp_r_s) / max(1.0, exp_r_s)
                        if r_err > 0.45:
                            continue
                        score_h += (1.0 - r_err) * 3.0

                    if exp_c_s is not None:
                        c_dist = np.hypot(hcx_t - exp_c_s[0], hcy_t - exp_c_s[1])
                        if c_dist > max(25.0, (expected_radius * scale * 0.40) if expected_radius else 25.0):
                            continue
                        score_h += max(0.0, 1.0 - c_dist / 50.0) * 4.0

                    if score_h > best_hole_score:
                        best_hole_score = score_h
                        best_hole_cand = (hcx_t, hcy_t, hr_t, c_h)

        if best_hole_cand is not None:
            hcx, hcy, hr, best_hole = best_hole_cand
            init_cx = float(hcx / scale)
            init_cy = float(hcy / scale)
            init_r = float(hr / scale)
        else:
            # 2. En fases parciales o anillo de diamante sin corona cerrada:
            if max_val > 0.02:
                thresh_val = max(0.015, max_val * 0.35)
                bright_crescent = (small_gray > thresh_val).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(bright_crescent, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    c_best = max(cnts, key=cv2.contourArea)
                    if cv2.contourArea(c_best) > 15:
                        hull = cv2.convexHull(c_best, returnPoints=True)[:, 0, :].astype(np.float32)
                        diff_pts = hull[:, np.newaxis, :] - hull[np.newaxis, :, :]
                        chord_len_s = float(np.sqrt(np.max(np.sum(diff_pts ** 2, axis=-1))))
                        exp_r_scaled = (expected_radius * scale) if (expected_radius and expected_radius > 10) else None
                        ref_r_s = exp_r_scaled or chord_len_s

                        # Si la cuerda es amplia (>= 0.60 * R), es un creciente real con arco exterior:
                        if chord_len_s >= ref_r_s * 0.60:
                            hcx, hcy, hr = fit_circular_arc_convex_hull(hull, expected_radius=exp_r_scaled)
                            init_cx = float(hcx / scale)
                            init_cy = float(hcy / scale)
                            init_r = float(hr / scale)
                        else:
                            # Destello concentrado (anillo de diamante o perla puntual):
                            if expected_center is not None and expected_radius:
                                init_cx = float(expected_center[0])
                                init_cy = float(expected_center[1])
                                init_r = float(expected_radius)
                            elif expected_radius and expected_radius > 10:
                                flare_center = np.mean(hull, axis=0)
                                best_cand_c = flare_center
                                best_cand_val = 1e9
                                for a_c in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                                    c_cand = flare_center + np.array([np.cos(a_c), np.sin(a_c)]) * (expected_radius * scale)
                                    cx_i = int(c_cand[0])
                                    cy_i = int(c_cand[1])
                                    if 0 <= cx_i < small_w and 0 <= cy_i < small_h:
                                        val_int = float(small_gray[cy_i, cx_i])
                                        if val_int < best_cand_val:
                                            best_cand_val = val_int
                                            best_cand_c = c_cand
                                init_cx = float(best_cand_c[0] / scale)
                                init_cy = float(best_cand_c[1] / scale)
                                init_r = float(expected_radius)
                            else:
                                hcx, hcy, hr = fit_circular_arc_convex_hull(hull, expected_radius=exp_r_scaled)
                                init_cx = float(hcx / scale)
                                init_cy = float(hcy / scale)
                                init_r = float(hr / scale)
    else:
        # En eclipse lunar, la Luna es el objeto brillante circular.
        # Evitamos percentiles globales fijos (p80) que seleccionan nubes o resplandor difuso.
        small_u8 = np.clip(small_gray, 0, 255).astype(np.uint8) if small_gray.max() > 1.5 else np.clip(small_gray * 255.0, 0, 255).astype(np.uint8)

        # 1. Localizar el punto de brillo lunar máximo (filtrando ruido puntual con Gaussiano)
        peak_blur = cv2.GaussianBlur(small_u8, (31, 31), 0)
        _, _, _, (peak_x, peak_y) = cv2.minMaxLoc(peak_blur)

        # 2. Detección de círculos mediante transformada de Hough multiescala/gradiente
        blur = cv2.GaussianBlur(small_u8, (9, 9), 2)
        min_r = max(5, int(15 * scale))
        max_r = max(min_r + 20, int(min(small_w, small_h) * 0.45))

        for p2 in [35, 28, 22, 16, 12]:
            circles = cv2.HoughCircles(
                blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(10, int(20 * scale)),
                param1=80, param2=p2, minRadius=min_r, maxRadius=max_r
            )
            if circles is not None and len(circles[0]) > 0:
                cands = circles[0]
                # Priorizar el círculo que contenga o esté más próximo a la zona de brillo lunar
                valid_cands = []
                for c in cands:
                    cx_c, cy_c, r_c = c[0], c[1], c[2]
                    dist = np.hypot(cx_c - peak_x, cy_c - peak_y)
                    if dist <= max(r_c * 1.6, 40.0):
                        valid_cands.append((dist, cx_c, cy_c, r_c))
                if valid_cands:
                    valid_cands.sort(key=lambda item: item[0])
                    best = valid_cands[0]
                    init_cx = float(best[1] / scale)
                    init_cy = float(best[2] / scale)
                    init_r = float(best[3] / scale)
                    break
                best = min(cands, key=lambda c: np.hypot(c[0] - small_w / 2, c[1] - small_h / 2))
                init_cx = float(best[0] / scale)
                init_cy = float(best[1] / scale)
                init_r = float(best[2] / scale)
                break

        # 3. Fallback: umbralización de Otsu en una ventana local centrada en el brillo lunar
        if init_cx is None:
            roi_size = int(max(min(small_w, small_h) * 0.3, 100))
            x0 = max(0, peak_x - roi_size)
            y0 = max(0, peak_y - roi_size)
            x1 = min(small_w, peak_x + roi_size)
            y1 = min(small_h, peak_y + roi_size)
            roi = small_u8[y0:y1, x0:x1]
            _, roi_thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(roi_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c_best = max(cnts, key=cv2.contourArea)
                (hcx, hcy), hr = cv2.minEnclosingCircle(c_best)
                init_cx = float((hcx + x0) / scale)
                init_cy = float((hcy + y0) / scale)
                init_r = float(hr / scale)

    if init_cx is None or init_r is None or init_r < 10:
        if expected_center is not None:
            init_cx = float(expected_center[0])
            init_cy = float(expected_center[1])
        else:
            init_cx = w / 2.0
            init_cy = h / 2.0
        init_r = expected_radius if (expected_radius and expected_radius > 10) else min(w, h) * 0.18

    # Si expected_radius está disponible y es válido, optimizar centro anclando R
    scan_gray = _prestretch_limb_luminance(gray, force=True) if mode == "solar" else gray
    if expected_radius is not None and expected_radius > 10:
        if mode == "solar" and best_hole is not None:
            p1 = _radial_limb_scan(
                scan_gray, init_cx, init_cy,
                max(5.0, expected_radius - 25.0), expected_radius + 25.0,
                num_rays=360, mode=mode
            )
            if p1 is not None:
                p2 = _radial_limb_scan(
                    scan_gray, p1[0], p1[1],
                    max(5.0, p1[2] - 15.0), p1[2] + 15.0,
                    num_rays=360, mode=mode
                )
                scx, scy, sr = p2 if p2 is not None else p1
                if 0.85 * expected_radius <= sr <= 1.15 * expected_radius and np.hypot(scx - init_cx, scy - init_cy) <= 35.0:
                    return float(scx), float(scy), float(expected_radius)
        max_search = min(35.0, max(12.0, expected_radius * 0.10))
        opt_cx, opt_cy = optimize_center_circular_flux(scan_gray, init_cx, init_cy, expected_radius, mode=mode, max_search_dist=max_search)
        return float(opt_cx), float(opt_cy), float(expected_radius)

    if mode == "solar" and best_hole is None:
        # En fase parcial o contacto solar sin radio fijado previo, optimizamos con el radio estimado del arco
        if init_r and init_r > 15:
            opt_cx, opt_cy = optimize_center_circular_flux(scan_gray, init_cx, init_cy, init_r, mode=mode)
            return float(opt_cx), float(opt_cy), float(init_r)
        return float(init_cx), float(init_cy), float(init_r)

    # Detección completa de centro y radio (Totalidad solar o eclipse lunar)
    r_min = max(5.0, init_r - 35.0)
    r_max = init_r + 35.0

    p1 = _radial_limb_scan(scan_gray, init_cx, init_cy, r_min, r_max, num_rays=360, mode=mode)
    if p1 is not None:
        p1_cx, p1_cy, p1_r = p1
        p2 = _radial_limb_scan(scan_gray, p1_cx, p1_cy, p1_r - 15.0, p1_r + 15.0, num_rays=360, mode=mode)
        p_use = p2 if p2 is not None else p1
        if mode == "solar":
            final_cx, final_cy, final_r = p_use[0], p_use[1], p_use[2]
        else:
            final_cx, final_cy = optimize_center_circular_flux(scan_gray, p_use[0], p_use[1], p_use[2], mode=mode)
            final_r = p_use[2]
    else:
        final_cx, final_cy, final_r = init_cx, init_cy, init_r

    return float(final_cx), float(final_cy), float(final_r)


def refine_disk_subpixel(
    image: np.ndarray,
    approx_cx: float,
    approx_cy: float,
    approx_radius: float,
    mode: str = "solar"
) -> Tuple[float, float, float]:
    """
    Refina las coordenadas de centro y radio a precisión subpíxel milimétrica (< 0.1 px)
    a partir de una estimación previa del usuario, directamente sobre la imagen a resolución completa.
    """
    if image.ndim == 3:
        gray = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    else:
        gray = image.copy()
    gray = gray.astype(np.float32)
    if mode == "solar":
        gray = _prestretch_limb_luminance(gray)

    fcx, fcy = optimize_center_circular_flux(gray, approx_cx, approx_cy, approx_radius, mode=mode)
    return float(fcx), float(fcy), float(approx_radius)



def limb_signal_status(
    image: np.ndarray,
    min_p999: float = 0.012,
    max_p995: float = 0.92,
) -> Tuple[bool, bool]:
    """
    Evalúa si una toma tiene señal suficiente y no saturada para medir el radio del limbo solar.
    Devuelve (is_too_dark, is_saturated).
    """
    if image.ndim == 3:
        lum = 0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    else:
        lum = image
    p995, p999 = np.percentile(lum, [99.5, 99.9])
    return bool(float(p999) < float(min_p999)), bool(float(p995) >= float(max_p995))


def select_shared_lunar_radius(
    detections: List[Tuple[float, Optional[float], bool]],
    tolerance_px: float = 1.0,
) -> Tuple[Optional[float], bool]:
    """
    Selecciona un único radio lunar compartido (`one_moon_radius`, AEL 1.6.0)
    a partir de la exposición más corta con limbo no saturado, filtrando outliers (>20% de la mediana).
    Cada elemento de `detections` es (exposure_s, radius, is_limb_saturated).
    Devuelve (shared_radius, radii_disagree).
    """
    valid = [
        (float(exp), float(r), bool(sat))
        for exp, r, sat in detections
        if r is not None and r > 10.0
    ]
    if not valid:
        return None, False

    med_r = float(np.median([item[1] for item in valid]))
    consistent = [item for item in valid if 0.80 * med_r <= item[1] <= 1.20 * med_r]
    pool = consistent if consistent else valid

    pool.sort(key=lambda item: item[0])
    unsaturated = [item for item in pool if not item[2]]
    chosen_r = unsaturated[0][1] if unsaturated else pool[0][1]

    radii = [item[1] for item in pool]
    disagree = (max(radii) - min(radii)) > float(tolerance_px)
    return float(chosen_r), bool(disagree)


def compute_common_valid_mask(
    shape: Tuple[int, int],
    shifts: List[Tuple[float, float]],
    interp_margin: int = 4,
) -> np.ndarray:
    """
    Calcula la máscara booleana del campo común observado por todas las tomas tras alinearlas
    (AEL 1.6.0/1.6.1 `edges='common'`), excluyendo bordes extrapolados y margen de interpolación.
    """
    h, w = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = 0, 0, w, h
    margin = max(0, int(interp_margin))

    for dx, dy in shifts:
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            continue
        fx0 = max(0, int(np.ceil(dx)) + margin)
        fy0 = max(0, int(np.ceil(dy)) + margin)
        fx1 = min(w, int(np.floor(w + dx)) - margin)
        fy1 = min(h, int(np.floor(h + dy)) - margin)
        x0 = max(x0, fx0)
        y0 = max(y0, fy0)
        x1 = min(x1, fx1)
        y1 = min(y1, fy1)

    mask = np.zeros((h, w), dtype=bool)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def register_frame_to_center(
    image: np.ndarray,
    current_center: Tuple[float, float],
    target_center: Tuple[float, float],
    interpolation: int = cv2.INTER_LANCZOS4,
    border_mode: int = cv2.BORDER_CONSTANT,
) -> np.ndarray:
    """
    Desplaza una toma mediante transformación afín subpíxel para que su centro
    del limbo (current_center) coincida exactamente con target_center.
    Por defecto rellena los bordes desplazados con 0 (BORDER_CONSTANT) en lugar de replicar.
    """
    dx = float(target_center[0] - current_center[0])
    dy = float(target_center[1] - current_center[1])

    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return image.copy()

    h, w = image.shape[:2]
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)

    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=interpolation,
        borderMode=border_mode,
        borderValue=0.0,
    )


def crop_frame_roi(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    crop_size: int = 3000
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Recorta un recuadro cuadrado (ROI) centrado en el limbo del eclipse de tamaño crop_size,
    garantizando dimensiones idénticas en todas las tomas y actualizando el centro local.
    """
    h, w = image.shape[:2]
    c_w = min(int(crop_size), w)
    c_h = min(int(crop_size), h)
    half_w = c_w // 2
    half_h = c_h // 2

    x0 = int(round(center_x - half_w))
    y0 = int(round(center_y - half_h))

    if x0 < 0:
        x0 = 0
    elif x0 + c_w > w:
        x0 = max(0, w - c_w)

    if y0 < 0:
        y0 = 0
    elif y0 + c_h > h:
        y0 = max(0, h - c_h)

    x1 = x0 + c_w
    y1 = y0 + c_h

    cropped = image[y0:y1, x0:x1].copy()
    new_c = (float(center_x - x0), float(center_y - y0), float(radius))
    return cropped, new_c


def align_eclipse_bracketing(
    images: List[np.ndarray],
    centers: List[Tuple[float, float]],
    ref_idx: int = 0,
    consume_input: bool = False,
    border_mode: int = cv2.BORDER_CONSTANT,
    return_common_mask: bool = False,
    interp_margin: int = 4,
) -> Union[Tuple[List[np.ndarray], List[Tuple[float, float]]], Tuple[List[np.ndarray], List[Tuple[float, float]], np.ndarray]]:
    """
    Alinea una lista de imágenes de bracketing al centro del limbo de la toma de referencia.
    Si consume_input=True, libera cada toma original de `images` tras alinearla para evitar duplicar RAM.
    Si return_common_mask=True, devuelve también la máscara booleana del campo común observado.
    """
    if not images or len(images) != len(centers):
        raise ValueError("El número de imágenes y centros debe coincidir.")

    ref_shape = images[0].shape[:2]
    ref_center = centers[ref_idx]
    aligned_images = []
    shifts = []

    for i in range(len(images)):
        img = images[i]
        c = centers[i]
        if consume_input:
            images[i] = None
        dx = float(ref_center[0] - c[0])
        dy = float(ref_center[1] - c[1])
        shifts.append((dx, dy))

        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            aligned_images.append(img if consume_input else img.copy())
        else:
            aligned = register_frame_to_center(img, c, ref_center, border_mode=border_mode)
            aligned_images.append(aligned)

    if return_common_mask:
        common_mask = compute_common_valid_mask(ref_shape, shifts, interp_margin=interp_margin)
        return aligned_images, shifts, common_mask
    return aligned_images, shifts
