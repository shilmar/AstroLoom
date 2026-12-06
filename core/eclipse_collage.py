"""
core/eclipse_collage.py - Motor científico y de composición para secuencias y collages de eclipses.

Funcionalidades clave:
  1. Análisis y cribado masivo:
     - Detección de trepidación por viento y nitidez mediante gradiente radial del limbo y varianza laplaciana.
     - Medición matemática exacta del porcentaje de ocultación del disco solar/lunar.
     - Extracción de marcas temporales EXIF y ordenación cronológica.
  2. Recomendador inteligente de fotogramas clave (Keyframe Selector):
     - Selección simétrica automática de tomas en porcentajes diana (ej. 7, 9, 11 o 15 fases).
     - Descarte automático de tomas trepidadas o emborronadas en favor de la toma nítida más cercana.
  3. Normalización y centrado de discos:
     - Centrado geométrico subpíxel a diámetro idéntico en todas las fases.
     - Limpieza de pedestal de fondo y máscara circular suave con canal alfa.
  4. Maquetación espacial:
     - Cinta horizontal simétrica (panorámica / timeline).
     - Arco parabólico de trayectoria celeste.
     - Cuadrícula / matriz (grid poster).
  5. Exportación:
     - Renderizado de imagen plana de 16/32 bits y JPEG.
     - Exportación a archivo PSD nativo de 16 bits por capas.
"""
import os
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any, Callable
import cv2
import numpy as np

try:
    import astroloom_rs
    HAS_PYTOSHOP = hasattr(astroloom_rs, "write_psd_file")
except Exception:
    HAS_PYTOSHOP = False

from core.eclipse import extract_exposure_info, detect_eclipse_disk


@dataclass
class EclipseFrameMetadata:
    """Metadatos de análisis y calidad de una toma de eclipse."""
    filepath: str
    filename: str
    timestamp: float
    time_str: str
    exp_time: float
    iso: int
    center_x: float
    center_y: float
    radius: float
    sharpness_score: float     # 0.0 a 100.0 (mayor es más nítido)
    is_trepidated: bool        # True si se detecta trepidación por viento
    obscuration_pct: float     # 0.0% (sin eclipse) a 100.0% (totalidad)
    is_ingress: bool           # True si es fase creciente (C1-C2), False si es decreciente (C3-C4)
    phase_label: str           # "Parcial Entrada", "Totalidad", "Parcial Salida", etc.
    is_recommended: bool = False
    aperture: float = 0.0
    focal_len: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filepath": self.filepath,
            "filename": self.filename,
            "timestamp": self.timestamp,
            "time_str": self.time_str,
            "exp_time": self.exp_time,
            "iso": self.iso,
            "aperture": self.aperture,
            "focal_len": self.focal_len,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "radius": self.radius,
            "sharpness_score": self.sharpness_score,
            "is_trepidated": self.is_trepidated,
            "obscuration_pct": self.obscuration_pct,
            "is_ingress": self.is_ingress,
            "phase_label": self.phase_label,
            "is_recommended": self.is_recommended,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EclipseFrameMetadata":
        return cls(
            filepath=data.get("filepath", ""),
            filename=data.get("filename", os.path.basename(data.get("filepath", ""))),
            timestamp=float(data.get("timestamp", 0.0)),
            time_str=str(data.get("time_str", "")),
            exp_time=float(data.get("exp_time", 0.0)),
            iso=int(data.get("iso", 0)),
            aperture=float(data.get("aperture", 0.0)),
            focal_len=float(data.get("focal_len", 0.0)),
            center_x=float(data.get("center_x", 0.0)),
            center_y=float(data.get("center_y", 0.0)),
            radius=float(data.get("radius", 0.0)),
            sharpness_score=float(data.get("sharpness_score", 0.0)),
            is_trepidated=bool(data.get("is_trepidated", False)),
            obscuration_pct=float(data.get("obscuration_pct", 0.0)),
            is_ingress=bool(data.get("is_ingress", True)),
            phase_label=str(data.get("phase_label", "")),
            is_recommended=bool(data.get("is_recommended", False)),
        )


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

    try:
        if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
            import rawpy
            with rawpy.imread(meta.filepath) as raw:
                if fast_mode:
                    rgb_u8 = raw.postprocess(
                        half_size=True,
                        use_camera_wb=True,
                        no_auto_bright=True,
                        output_bps=8
                    )
                    scale_factor = 2.0
                else:
                    rgb_u8 = raw.postprocess(
                        half_size=False,
                        use_camera_wb=True,
                        no_auto_bright=True,
                        output_bps=8
                    )
                    scale_factor = 1.0
                gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        else:
            img_bgr = cv2.imread(meta.filepath)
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

    if ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
        try:
            import rawpy
            with rawpy.imread(filepath) as raw:
                if fast_mode:
                    rgb_u8 = raw.postprocess(
                        half_size=True,
                        use_camera_wb=True,
                        no_auto_bright=True,
                        output_bps=8
                    )
                    scale_factor = 2.0
                else:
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
        img_bgr = cv2.imread(filepath)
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


# -------------------------------------------------------------------------
# Centrado y Extracción Normalizada de Discos
# -------------------------------------------------------------------------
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


# -------------------------------------------------------------------------
# Maquetación Espacial (Layout Engine)
# -------------------------------------------------------------------------
LAYOUT_HORIZONTAL = "horizontal"
LAYOUT_DIAMOND = "diamond"
LAYOUT_ARC = "arc"
LAYOUT_GRID = "grid"

@dataclass
class LayerPlacement:
    """Información de posicionamiento para una capa en el collage."""
    frame_meta: EclipseFrameMetadata
    top: int
    left: int
    width: int
    height: int
    scale: float
    rgb_tile: np.ndarray
    alpha_tile: np.ndarray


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

    ext = os.path.splitext(f.filepath)[1].lower()
    if fast_preview and ext in ['.nef', '.cr2', '.cr3', '.arw', '.dng', '.raw']:
        try:
            import rawpy
            with rawpy.imread(f.filepath) as raw:
                rgb_u8 = raw.postprocess(
                    half_size=True,
                    gamma=(2.222, 4.5),
                    no_auto_bright=True,
                    use_camera_wb=True,
                    output_bps=8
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


# -------------------------------------------------------------------------
# Renderizado de Imagen Plana y Exportación PSD por Capas
# -------------------------------------------------------------------------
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


def export_layered_psd(
    filepath: str,
    canvas_w: int,
    canvas_h: int,
    placements: List[LayerPlacement],
    bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    depth: int = 16,
    include_captions: bool = True
) -> bool:
    """
    Exporta el collage como archivo PSD nativo con cada fase en su propia capa.
    Cada capa incluye su nombre descriptivo, posición exacta (top, left) y transparencia.
    Opcionalmente incluye una capa dedicada con las marcas horarias EXIF maquetadas.
    """
    if not HAS_PYTOSHOP:
        return False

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

    astroloom_rs.write_psd_file(
        filepath,
        canvas_w,
        canvas_h,
        depth,
        np.ascontiguousarray(merged_rgb, dtype=np.float32),
        layers
    )

    return True


# -------------------------------------------------------------------------
# Serialización y Gestión de Sesiones de Collage (.clgloom)
# -------------------------------------------------------------------------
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
