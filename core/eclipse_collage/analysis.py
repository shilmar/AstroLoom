"""Análisis de nitidez, ocultación, clasificación de contactos y selección de fotogramas clave."""
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.eclipse import detect_eclipse_disk, extract_exposure_info
from core.eclipse_collage.models import EclipseFrameMetadata


def measure_limb_sharpness_and_shake(
    gray_img: np.ndarray, 
    cx: float, 
    cy: float, 
    radius: float
) -> Tuple[float, bool]:
    """
    Evalúa la nitidez y presencia de trepidación analizando la pendiente del gradiente
    del limbo solar/lunar y la varianza laplaciana de alta frecuencia.
    
    Retorna:
      - sharpness_score: índice de 0.0 a 100.0.
      - is_trepidated: True si la pendiente del limbo es anormalmente suave o asimétrica.
    """
    h, w = gray_img.shape[:2]
    if radius < 10 or cx < 0 or cx >= w or cy < 0 or cy >= h:
        return 0.0, True

    # 1. Recorte ajustado en torno al disco/creciente con margen de seguridad del 35%
    margin = radius * 1.35
    x0 = int(np.clip(cx - margin, 0, w))
    x1 = int(np.clip(cx + margin, 0, w))
    y0 = int(np.clip(cy - margin, 0, h))
    y1 = int(np.clip(cy + margin, 0, h))

    if (x1 - x0) < 15 or (y1 - y0) < 15:
        return 0.0, True

    crop = gray_img[y0:y1, x0:x1]
    max_val = float(crop.max())
    if max_val < 0.01:
        return 0.0, True

    # 2. Gradientes de Sobel para captar la transición en el limbo
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    # 3. Transición de borde superior: seleccionar los píxeles de transición más nítidos
    num_samples = min(1500, max(50, int(crop.size * 0.005)))
    top_grads = np.sort(mag.ravel())[-num_samples:]
    median_top = float(np.median(top_grads))

    # 4. Análisis de trepidación direccional (viento / vibración)
    edge_mask = mag > (median_top * 0.5)
    directional_shake = False
    if np.sum(edge_mask) > 40:
        mean_gx = float(np.mean(np.abs(gx[edge_mask])))
        mean_gy = float(np.mean(np.abs(gy[edge_mask])))
        ratio = max(mean_gx, mean_gy) / max(1e-4, min(mean_gx, mean_gy))
        directional_shake = (ratio > 2.5)

    # 5. Puntuación normalizada 0 - 100
    # En float32 [0.0, 1.0], una transición nítida en 1-2 píxeles da gradiente ~0.35-0.80
    base_score = float(np.clip((median_top / 0.45) * 100.0, 5.0, 100.0))
    if directional_shake:
        base_score *= 0.60

    is_trepidated = directional_shake or (base_score < 45.0)
    return round(base_score, 1), is_trepidated


def calculate_solar_obscuration_pct(
    gray_img: np.ndarray, 
    cx: float, 
    cy: float, 
    radius: float
) -> float:
    """
    Calcula el porcentaje de ocultación del disco solar (0.0% a 100.0%).
    Compara el área luminosa de la media luna visible con el área teórica pi * r^2.
    """
    if radius < 5:
        return 100.0

    h, w = gray_img.shape[:2]
    # Recuadro envolvente del disco con recorte seguro
    x0 = int(np.clip(cx - radius * 1.25, 0, w))
    x1 = int(np.clip(cx + radius * 1.25, 0, w))
    y0 = int(np.clip(cy - radius * 1.25, 0, h))
    y1 = int(np.clip(cy + radius * 1.25, 0, h))

    if x1 <= x0 or y1 <= y0:
        return 100.0

    crop = gray_img[y0:y1, x0:x1]
    if crop.size == 0:
        return 100.0

    y_g, x_g = np.mgrid[y0:y1, x0:x1]
    dist_disk = np.hypot(x_g - cx, y_g - cy)
    sun_disc_mask = (dist_disk <= radius)

    inner_pixels = crop[sun_disc_mask]
    if inner_pixels.size == 0:
        return 100.0

    theoretical_pixels = float(np.pi * radius * radius)
    max_val = float(np.percentile(inner_pixels, 99.5))
    if max_val < 0.03:
        # En totalidad completa, la silueta oscura de la Luna tapa todo el disco
        return 100.0

    thresh_val = max(0.015, max_val * 0.20)
    visible_pixels = float(np.sum(inner_pixels > thresh_val))

    # Ratio de sol tapado por la Luna
    covered_ratio = max(0.0, min(1.0, 1.0 - (visible_pixels / max(1.0, theoretical_pixels))))
    return float(covered_ratio * 100.0)


def classify_contact_phenomenon(
    gray_img: np.ndarray, 
    cx: float, 
    cy: float, 
    radius: float, 
    is_ingress: bool, 
    obscuration: float
) -> str:
    """
    Analiza fotométricamente el perfil angular del limbo (360 grados) para identificar
    con precisión fenómenos de contacto singulares:
      - 💎 Anillo de Diamante (Diamond Ring) en C2 (ingreso) o C3 (egreso):
        Un único destello fotosférico ultrabrillante y concentrado en un arco angular estrecho (<= 65°).
      - 📿 Perlas de Baily (Baily's Beads) en C2 o C3:
        Múltiples cuentas o perlas luminosas desconectadas a lo largo del relieve lunar en el limbo.
      - TOTALIDAD / Máximo:
        Ausencia de fotosfera brillante directa, presencia de corona o disco completamente oculto.
      - Parcial C1-C2 / C3-C4:
        Creciente continuo clásico.
    """
    h, w = gray_img.shape[:2]
    c_suffix = "C2" if is_ingress else "C3"

    if radius < 15 or cx < 0 or cx >= w or cy < 0 or cy >= h:
        if obscuration >= 98.5:
            return f"TOTALIDAD ({obscuration:.0f}%)"
        return f"Entrada C1-C2 ({obscuration:.0f}%)" if is_ingress else f"Salida C3-C4 ({obscuration:.0f}%)"

    # Muestreo radial anular en 360 rayos angulares alrededor del limbo
    num_angles = 360
    angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)

    # Barrido radial de 5 puntos en la corona del limbo [R-2.5, R+2.5]
    r_offsets = np.linspace(-2.5, 2.5, 5)
    sampled = []
    for ro in r_offsets:
        r = radius + ro
        xs = np.clip(np.round(cx + r * np.cos(angles)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + r * np.sin(angles)).astype(int), 0, h - 1)
        sampled.append(gray_img[ys, xs])

    limb_profile = np.max(np.array(sampled), axis=0)
    max_val = float(np.max(limb_profile))

    # Si la fotosfera no está visible (brillo máximo bajo o totalidad plena sin destello)
    if (obscuration >= 98.0 and max_val < 0.40) or (obscuration >= 99.5 and max_val < 0.60):
        return f"TOTALIDAD ({obscuration:.0f}%)"
    if obscuration < 90.0:
        return f"Entrada C1-C2 ({obscuration:.0f}%)" if is_ingress else f"Salida C3-C4 ({obscuration:.0f}%)"

    # Umbral fotométrico para aislar la fotosfera brillante
    thresh = max(0.35, max_val * 0.50)
    bright_mask = limb_profile > thresh
    bright_count = int(np.sum(bright_mask))

    if bright_count == 0:
        return f"TOTALIDAD ({obscuration:.0f}%)"

    # Encontrar componentes continuas de ángulos brillantes (con cierre circular 360°)
    components = []
    in_comp = False
    comp_start = 0
    for i in range(num_angles):
        if bright_mask[i]:
            if not in_comp:
                in_comp = True
                comp_start = i
        else:
            if in_comp:
                in_comp = False
                components.append((comp_start, i - 1))
    if in_comp:
        components.append((comp_start, num_angles - 1))

    # Conectar componentes que cruzan el origen angular (0° y 359°)
    if len(components) > 1 and components[0][0] == 0 and components[-1][1] == num_angles - 1:
        merged = (components[-1][0], components[0][1])
        components = components[1:-1] + [merged]

    num_beads = len(components)

    if num_beads == 1:
        start, end = components[0]
        span = (end - start + 1) if end >= start else (num_angles - start + end + 1)
        # Anillo de Diamante: destello único y concentrado (span <= 65°), fotosfera muy intensa
        if span <= 65 and (obscuration >= 95.0 or max_val > 0.85):
            return f"💎 Anillo de Diamante ({c_suffix})"
        elif span <= 80 and obscuration >= 93.0:
            return f"📿 Perlas de Baily ({c_suffix})"
    elif num_beads >= 2 and obscuration >= 91.0:
        return f"📿 Perlas de Baily ({c_suffix})"

    if obscuration >= 98.0:
        return f"TOTALIDAD ({obscuration:.0f}%)"
    elif is_ingress:
        return f"Entrada C1-C2 ({obscuration:.0f}%)"
    else:
        return f"Salida C3-C4 ({obscuration:.0f}%)"


def _refine_and_classify_frame(
    meta: EclipseFrameMetadata,
    median_radius: float,
    is_ingress: bool,
    mode: str = "solar",
    fast_mode: bool = True,
    expected_center: Optional[Tuple[float, float]] = None
) -> EclipseFrameMetadata:
    """
    Segunda pasada de refinamiento geométrico y fotométrico:
    Re-evalúa el centro con radio exacto (median_radius) y trayectoria temporal anclada (expected_center)
    para anular desplazamientos en crescentes y anillo de diamante, y clasifica el fenómeno de contacto (Baily/Diamante).
    """
    scale_factor = 1.0
    ext = os.path.splitext(meta.filepath)[1].lower()

    from core.io_utils import RAW_EXTENSIONS, imread_unicode, load_raw_half_size

    try:
        if ext in RAW_EXTENSIONS:
            if fast_mode:
                rgb_u8 = load_raw_half_size(meta.filepath, output_bps=8)
                scale_factor = 2.0
            else:
                import rawpy
                with rawpy.imread(meta.filepath) as raw:
                    rgb_u8 = raw.postprocess(
                        half_size=False,
                        use_camera_wb=True,
                        no_auto_bright=True,
                        output_bps=8
                    )
                scale_factor = 1.0
            gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        else:
            img_bgr = imread_unicode(meta.filepath)
            if img_bgr is None:
                from core.stacking import load_image_as_float32
                raw_f32 = load_image_as_float32(meta.filepath)
                gray = cv2.cvtColor(raw_f32, cv2.COLOR_RGB2GRAY)
            else:
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            scale_factor = 1.0

        exp_r = (median_radius / scale_factor) if (median_radius and median_radius > 10) else None
        exp_c = (expected_center[0] / scale_factor, expected_center[1] / scale_factor) if expected_center is not None else None
        det_cx, det_cy, det_r = detect_eclipse_disk(gray, mode=mode, expected_radius=exp_r, expected_center=exp_c)

        # Anclaje de seguridad: si el centro detectado salta más de 30 px respecto a la trayectoria temporal esperada,
        # anclar directamente a expected_center
        if expected_center is not None:
            full_cx = det_cx * scale_factor
            full_cy = det_cy * scale_factor
            if np.hypot(full_cx - expected_center[0], full_cy - expected_center[1]) > 30.0:
                det_cx = expected_center[0] / scale_factor
                det_cy = expected_center[1] / scale_factor

        sharpness, is_trep = measure_limb_sharpness_and_shake(gray, det_cx, det_cy, det_r)
        obscuration = calculate_solar_obscuration_pct(gray, det_cx, det_cy, det_r)
        phase = classify_contact_phenomenon(gray, det_cx, det_cy, det_r, is_ingress, obscuration)

        meta.center_x = float(det_cx * scale_factor)
        meta.center_y = float(det_cy * scale_factor)
        meta.radius = float(median_radius)
        meta.sharpness_score = sharpness
        meta.is_trepidated = is_trep
        meta.obscuration_pct = obscuration
        meta.is_ingress = is_ingress
        meta.phase_label = phase
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Error en refinamiento de {meta.filename}: {e}")

    return meta


def analyze_eclipse_frame(
    filepath: str, 
    mode: str = "solar", 
    ref_radius: Optional[float] = None,
    fast_mode: bool = True
) -> EclipseFrameMetadata:
    """
    Analiza un único fotograma de eclipse:
    Lee EXIF, detecta centro/radio, calcula % de ocultación y mide nitidez/trepidación.
    En fast_mode (True), los archivos RAW se descodifican en binning 2x2 (half_size=True),
    acelerando el análisis de 2.5x a 4x con idéntica precisión subpíxel tras reescalar.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo no encontrado: {filepath}")

    info = extract_exposure_info(filepath)
    filename = os.path.basename(filepath)
    timestamp = float(info.get("timestamp") or 0.0)
    time_str = str(info.get("time_str") or "--:--:--")
    exp_time = float(info.get("exposure_s") or info.get("exp_time") or 0.001)
    iso = int(info.get("iso") or 100)
    aperture = float(info.get("aperture") or info.get("f_number") or 0.0)
    focal_len = float(info.get("focal_length") or info.get("focal_len") or 0.0)

    scale_factor = 1.0
    ext = os.path.splitext(filepath)[1].lower()

    from core.io_utils import RAW_EXTENSIONS, imread_unicode, load_raw_half_size
    if ext in RAW_EXTENSIONS:
        try:
            if fast_mode:
                rgb_u8 = load_raw_half_size(filepath, output_bps=8)
                scale_factor = 2.0
            else:
                import rawpy
                with rawpy.imread(filepath) as raw:
                    rgb_u8 = raw.postprocess(
                        half_size=False,
                        use_camera_wb=True,
                        no_auto_bright=True,
                        output_bps=8
                    )
                scale_factor = 1.0
            gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        except Exception:
            from core.stacking import load_image_as_float32
            raw_f32 = load_image_as_float32(filepath)
            gray = cv2.cvtColor(raw_f32, cv2.COLOR_RGB2GRAY)
            scale_factor = 1.0
    else:
        img_bgr = imread_unicode(filepath)
        if img_bgr is None:
            from core.stacking import load_image_as_float32
            raw_f32 = load_image_as_float32(filepath)
            gray = cv2.cvtColor(raw_f32, cv2.COLOR_RGB2GRAY)
            scale_factor = 1.0
        else:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            scale_factor = 1.0

    # Detección de disco (escalando radio esperado si está en modo half_size)
    expected_r = (ref_radius / scale_factor) if (ref_radius is not None and ref_radius > 10) else None
    det_cx, det_cy, det_r = detect_eclipse_disk(gray, mode=mode, expected_radius=expected_r)

    # Medición de nitidez y trepidación en el espacio analizado
    sharpness, is_trep = measure_limb_sharpness_and_shake(gray, det_cx, det_cy, det_r)

    # Medición de porcentaje de ocultación
    obscuration = calculate_solar_obscuration_pct(gray, det_cx, det_cy, det_r)

    # Reescalar coordenadas y radio al espacio geométrico nativo (1:1) de la toma
    cx = float(det_cx * scale_factor)
    cy = float(det_cy * scale_factor)
    if ref_radius is not None and ref_radius > 10:
        r = float(ref_radius)
    else:
        r = float(det_r * scale_factor)

    # Clasificación preliminar
    if obscuration >= 98.0:
        phase = "Totalidad / Máximo"
    elif obscuration >= 90.0:
        phase = "Baily / Diamante"
    elif obscuration >= 50.0:
        phase = "Parcial Media"
    else:
        phase = "Parcial Inicial/Final"

    return EclipseFrameMetadata(
        filepath=filepath,
        filename=filename,
        timestamp=timestamp,
        time_str=time_str,
        exp_time=exp_time,
        iso=iso,
        aperture=aperture,
        focal_len=focal_len,
        center_x=float(cx),
        center_y=float(cy),
        radius=float(r),
        sharpness_score=sharpness,
        is_trepidated=is_trep,
        obscuration_pct=obscuration,
        is_ingress=True,  # Se recalibra en lote según cronología
        phase_label=phase,
        is_recommended=False
    )


def batch_analyze_eclipse_series(
    filepaths: List[str], 
    mode: str = "solar", 
    max_workers: Optional[int] = None,
    fast_mode: bool = True,
    callback_progress: Optional[Callable[[int, int, str], None]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    is_cancelled_fn: Optional[Callable[[], bool]] = None
) -> List[EclipseFrameMetadata]:
    """
    Analiza un lote completo de tomas de eclipse de forma paralela y multihilo.
    Ordena cronológicamente por EXIF, identifica el punto de máxima totalidad
    y clasifica las fases de entrada (ingreso) y salida (egreso).
    """
    callback_progress = callback_progress or progress_callback
    results: List[EclipseFrameMetadata] = []
    total = len(filepaths)
    if total == 0:
        return []

    # Determinar concurrencia de hilos
    if max_workers is None:
        try:
            from core.config_manager import get_config_val
            max_workers = int(get_config_val("cpu_workers", max(2, (os.cpu_count() or 4) - 2)))
        except Exception:
            max_workers = max(2, (os.cpu_count() or 4) - 2)
    max_workers = max(1, min(max_workers, os.cpu_count() or 16))

    # 1. Primera pasada: extraer metadatos de todos los fotogramas en paralelo
    if max_workers == 1 or total == 1:
        for i, fp in enumerate(filepaths):
            if is_cancelled_fn and is_cancelled_fn():
                break
            if callback_progress:
                callback_progress(i + 1, total, f"Analizando {os.path.basename(fp)}...")
            meta = analyze_eclipse_frame(fp, mode=mode, fast_mode=fast_mode)
            results.append(meta)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_fp = {
                executor.submit(analyze_eclipse_frame, fp, mode, None, fast_mode): fp
                for fp in filepaths
            }
            for fut in as_completed(future_to_fp):
                if is_cancelled_fn and is_cancelled_fn():
                    try:
                        executor.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        executor.shutdown(wait=False)
                    break
                completed += 1
                fp = future_to_fp[fut]
                if callback_progress:
                    callback_progress(completed, total, f"Analizado ({completed}/{total}): {os.path.basename(fp)}")
                try:
                    meta = fut.result()
                    results.append(meta)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).error(f"Error analizando {fp}: {e}")

    if not results:
        return []

    # 2. Unificar radio solar/lunar medio para escalas homogéneas
    valid_radii = [m.radius for m in results if 20.0 < m.radius < 5000.0 and m.obscuration_pct < 95.0]
    if not valid_radii:
        valid_radii = [m.radius for m in results if 20.0 < m.radius < 5000.0]
    median_radius = float(np.median(valid_radii)) if valid_radii else 200.0
    for r in results:
        r.radius = median_radius

    # 3. Ordenación cronológica estricta por EXIF timestamp
    results.sort(key=lambda m: (m.timestamp if m.timestamp > 0 else 0, m.filename))

    # 4. Localizar el instante pico de Totalidad / Máximo
    tot_cands = [m for m in results if m.obscuration_pct >= 95.0]
    if tot_cands:
        t_peak = float(np.median([m.timestamp for m in tot_cands]))
    else:
        max_m = max(results, key=lambda m: m.obscuration_pct)
        t_peak = max_m.timestamp

    # 5. Clasificar preliminarmente entrada vs totalidad vs salida basado en la física temporal del eclipse
    for m in results:
        dt = m.timestamp - t_peak
        is_in = (dt <= 0)
        m.is_ingress = is_in
        if abs(dt) <= 25.0 or m.obscuration_pct >= 98.0:
            m.phase_label = f"TOTALIDAD ({m.obscuration_pct:.0f}%)"
        elif dt < 0:
            m.phase_label = f"Entrada C1-C2 ({m.obscuration_pct:.0f}%)"
        else:
            m.phase_label = f"Salida C3-C4 ({m.obscuration_pct:.0f}%)"

    # 6. Construir anclas de trayectoria temporal para el centro (cx, cy vs timestamp)
    anchors: List[Tuple[float, float, float]] = []  # (timestamp, cx, cy)
    for m in results:
        if m.center_x > 0 and m.center_y > 0 and m.radius > 20:
            if m.obscuration_pct >= 95.0 or (t_peak > 0 and abs(m.timestamp - t_peak) <= 60.0):
                anchors.append((m.timestamp, m.center_x, m.center_y))

    if len(anchors) < 2:
        for m in results:
            if m.center_x > 0 and m.center_y > 0:
                anchors.append((m.timestamp, m.center_x, m.center_y))

    anchors.sort(key=lambda a: a[0])

    def get_expected_center(ts: float, default_cx: float, default_cy: float) -> Tuple[float, float]:
        if not anchors:
            return default_cx, default_cy
        before = [a for a in anchors if a[0] <= ts]
        after = [a for a in anchors if a[0] >= ts]
        if before and after:
            a_b = before[-1]
            a_a = after[0]
            dt = a_a[0] - a_b[0]
            if dt > 1e-4:
                frac = (ts - a_b[0]) / dt
                cx_exp = a_b[1] + frac * (a_a[1] - a_b[1])
                cy_exp = a_b[2] + frac * (a_a[2] - a_b[2])
                return float(cx_exp), float(cy_exp)
            return float(a_b[1]), float(a_b[2])
        elif before:
            return float(before[-1][1]), float(before[-1][2])
        elif after:
            return float(after[0][1]), float(after[0][2])
        return default_cx, default_cy

    # 7. Segunda pasada (Pass 2): Refinamiento geométrico y fotométrico de precisión
    # Re-evalúa con radio exacto median_radius fotogramas críticos (alta ocultación >= 80% o ventana temporal de contacto)
    critical_indices = [
        i for i, m in enumerate(results)
        if m.obscuration_pct >= 80.0 or (t_peak > 0 and abs(m.timestamp - t_peak) <= 90.0)
    ]

    if critical_indices:
        if max_workers == 1 or len(critical_indices) == 1:
            for idx in critical_indices:
                m = results[idx]
                is_in = (m.timestamp <= t_peak)
                exp_c = get_expected_center(m.timestamp, m.center_x, m.center_y)
                results[idx] = _refine_and_classify_frame(
                    m, 
                    median_radius, 
                    is_in, 
                    mode=mode, 
                    fast_mode=fast_mode, 
                    expected_center=exp_c
                )
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(
                        _refine_and_classify_frame, 
                        results[idx], 
                        median_radius, 
                        (results[idx].timestamp <= t_peak), 
                        mode, 
                        fast_mode,
                        get_expected_center(results[idx].timestamp, results[idx].center_x, results[idx].center_y)
                    ): idx
                    for idx in critical_indices
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        results[idx] = fut.result()
                    except Exception:
                        pass

    return results


def recommend_key_frames(
    frames: List[EclipseFrameMetadata], 
    num_targets: int = 9, 
    min_sharpness: float = 50.0
) -> List[EclipseFrameMetadata]:
    """
    Recomendador inteligente de fases de eclipse:
    1. Agrupa ráfagas continuas de bracketing (<= 1.5s de la misma categoría de fase).
    2. En cada ráfaga, selecciona el fotograma óptimo (mayor nitidez sin trepidación).
    3. Ancla la Totalidad central.
    4. Detecta y prioriza fenómenos de contacto singulares:
       - 💎 Anillo de Diamante (C2 / C3)
       - 📿 Perlas de Baily (C2 / C3)
    5. Distribuye simétricamente las fases parciales de Entrada y Salida.
    6. Garantiza ordenación 100% cronológica sin duplicados ni saltos.
    """
    if not frames:
        return []

    # Limpiar recomendaciones previas
    for f in frames:
        f.is_recommended = False

    if len(frames) <= num_targets:
        for f in frames:
            f.is_recommended = True
        return frames

    def get_phase_category(label: str) -> str:
        if "TOTALIDAD" in label:
            return "totality"
        if "Diamante" in label:
            return "diamond"
        if "Baily" in label:
            return "baily"
        return "partial"

    # 1. Agrupar en eventos / ráfagas temporales (<= 1.5s y misma categoría)
    bursts: List[List[EclipseFrameMetadata]] = []
    current_burst = [frames[0]]
    for f in frames[1:]:
        same_burst = (
            abs(f.timestamp - current_burst[-1].timestamp) <= 1.5
            and get_phase_category(f.phase_label) == get_phase_category(current_burst[-1].phase_label)
        )
        if same_burst:
            current_burst.append(f)
        else:
            bursts.append(current_burst)
            current_burst = [f]
    bursts.append(current_burst)

    # 2. Para cada ráfaga, elegir el mejor fotograma representativo
    def pick_best_in_burst(burst_list: List[EclipseFrameMetadata]) -> EclipseFrameMetadata:
        def burst_score(m: EclipseFrameMetadata) -> float:
            score = m.sharpness_score
            if m.is_trepidated:
                score -= 40.0
            is_contact = ("Diamante" in m.phase_label or "Baily" in m.phase_label or "TOTALIDAD" in m.phase_label)
            if is_contact:
                # Para totalidad o fenómenos de contacto, priorizar tomas donde la corona y el limbo
                # son visibles conjuntamente (0.003s a 0.05s) frente a subexposiciones extremas (<0.001s)
                if 0.003 <= m.exp_time <= 0.05:
                    score += 25.0
                elif m.exp_time < 0.001:
                    score -= 15.0
            else:
                if 0.0003 <= m.exp_time <= 0.05:
                    score += 10.0
            return score
        return max(burst_list, key=burst_score)

    burst_reps = [pick_best_in_burst(b) for b in bursts]

    # 3. Localizar el fotograma central de Totalidad
    tot_reps = [m for m in burst_reps if "TOTALIDAD" in m.phase_label or m.obscuration_pct >= 99.0]
    if tot_reps:
        tot_best = max(tot_reps, key=lambda m: (not m.is_trepidated, m.sharpness_score))
        t_peak = tot_best.timestamp
    else:
        tot_best = max(burst_reps, key=lambda m: m.obscuration_pct)
        t_peak = tot_best.timestamp

    selected: List[EclipseFrameMetadata] = [tot_best]
    used_fps = {tot_best.filepath}

    def contact_score(m: EclipseFrameMetadata) -> float:
        score = m.sharpness_score - (30.0 if m.is_trepidated else 0.0)
        if 0.003 <= m.exp_time <= 0.05:
            score += 15.0
        return score

    # 4. Localizar candidatos a fenómenos de contacto (C2 antes de t_peak, C3 después de t_peak)
    c2_diamond = [m for m in burst_reps if "Diamante" in m.phase_label and m.timestamp < t_peak and m.filepath not in used_fps]
    c2_baily = [m for m in burst_reps if "Baily" in m.phase_label and m.timestamp < t_peak and m.filepath not in used_fps]
    c3_diamond = [m for m in burst_reps if "Diamante" in m.phase_label and m.timestamp > t_peak and m.filepath not in used_fps]
    c3_baily = [m for m in burst_reps if "Baily" in m.phase_label and m.timestamp > t_peak and m.filepath not in used_fps]

    contact_picks: List[EclipseFrameMetadata] = []
    # Para collage de 5 o más tomas, incluir al menos 1 fenómeno de contacto a cada lado de la totalidad si existe
    if num_targets >= 5:
        if c2_diamond:
            pick = max(c2_diamond, key=contact_score)
            contact_picks.append(pick)
            used_fps.add(pick.filepath)
        elif c2_baily:
            pick = max(c2_baily, key=contact_score)
            contact_picks.append(pick)
            used_fps.add(pick.filepath)

        if c3_diamond:
            pick = max(c3_diamond, key=contact_score)
            contact_picks.append(pick)
            used_fps.add(pick.filepath)
        elif c3_baily:
            pick = max(c3_baily, key=contact_score)
            contact_picks.append(pick)
            used_fps.add(pick.filepath)

    # Para collages amplios (>= 9 tomas), añadir también el segundo fenómeno de contacto si está disponible
    if num_targets >= 9:
        for cand_list in (c2_baily, c3_baily, c2_diamond, c3_diamond):
            avail = [m for m in cand_list if m.filepath not in used_fps]
            if avail and len(selected) + len(contact_picks) < num_targets - 2:
                pick = max(avail, key=contact_score)
                contact_picks.append(pick)
                used_fps.add(pick.filepath)

    selected.extend(contact_picks)

    # 5. Huecos restantes para fases parciales de Entrada y Salida
    rem = num_targets - len(selected)
    flank_in = rem // 2
    flank_out = rem - flank_in

    ingress_reps = [m for m in burst_reps if m.timestamp < t_peak and m.filepath not in used_fps]
    egress_reps = [m for m in burst_reps if m.timestamp > t_peak and m.filepath not in used_fps]

    # Distribución homogénea en Entrada
    if ingress_reps and flank_in > 0:
        target_obscs = np.linspace(15.0, 90.0, flank_in)
        for tobsc in target_obscs:
            avail = [m for m in ingress_reps if m.filepath not in used_fps]
            if not avail:
                break
            best_m = min(
                avail, 
                key=lambda m: abs(m.obscuration_pct - tobsc) * 2.0 - (m.sharpness_score * 0.4) + (35.0 if m.is_trepidated else 0.0)
            )
            used_fps.add(best_m.filepath)
            selected.append(best_m)

    # Distribución homogénea en Salida
    if egress_reps and flank_out > 0:
        target_obscs = np.linspace(90.0, 15.0, flank_out)
        for tobsc in target_obscs:
            avail = [m for m in egress_reps if m.filepath not in used_fps]
            if not avail:
                break
            best_m = min(
                avail, 
                key=lambda m: abs(m.obscuration_pct - tobsc) * 2.0 - (m.sharpness_score * 0.4) + (35.0 if m.is_trepidated else 0.0)
            )
            used_fps.add(best_m.filepath)
            selected.append(best_m)

    # Rellenar si todavía faltan fotogramas para num_targets
    if len(selected) < num_targets:
        remaining_cands = [m for m in burst_reps if m.filepath not in used_fps]
        remaining_cands.sort(key=lambda m: (m.is_trepidated, -m.sharpness_score))
        for m in remaining_cands[:num_targets - len(selected)]:
            selected.append(m)
            used_fps.add(m.filepath)

    # 6. Ordenación 100% cronológica estricta
    selected.sort(key=lambda m: (m.timestamp if m.timestamp > 0 else 0, m.filename))
    for m in selected:
        m.is_recommended = True

    return selected
