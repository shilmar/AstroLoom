# core/ai_denoise.py
"""
core/ai_denoise.py - Reducción de Ruido Profunda con IA (NAFNet ONNX) en AstroLoom.

Implementa inferencia acelerada mediante red neuronal NAFNet (Nonlinear Activation Free Network)
optimizada para restauración de imagen y desacoplada en bloques (tiling) con ventana 2D de Hann
para garantizar continuidad fotométrica sin costuras.
"""

from typing import Optional, Callable, List, Tuple
import os
import sys
import logging
import cv2
import numpy as np

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import astroloom_rs
    HAS_RUST_AI = hasattr(astroloom_rs, 'accumulate_tile_hann_inplace_rs')
except ImportError:
    HAS_RUST_AI = False

from core.config_manager import download_file_atomic, get_app_root, get_config_val, get_models_dir

logger = logging.getLogger("AstroLoom.AIDenoise")

DEFAULT_NAFNET_URL = "https://huggingface.co/tomfl/obscura-models/resolve/main/nafnet-sidd-w32.onnx"
DEFAULT_NAFNET_FILENAME = "nafnet_denoise.onnx"


def get_nafnet_model_path() -> Optional[str]:
    """
    Localiza el archivo del modelo ONNX de NAFNet por orden de prioridad:
    1. Configuración global (`ai_denoise_model_path`).
    2. Directorio `models/nafnet_denoise.onnx` en la raíz del proyecto.
    3. Variantes en `models/` (ej. `nafnet-sidd-w32.onnx`).
    4. Directorio `assets/models/`.
    """
    custom = get_config_val("ai_denoise_model_path", "")
    if custom and os.path.isfile(custom):
        return os.path.abspath(custom)

    root = get_app_root()
    candidates = [
        os.path.join(root, "models", DEFAULT_NAFNET_FILENAME),
        os.path.join(root, "models", "nafnet-sidd-w32.onnx"),
        os.path.join(root, "models", "NAFNet-SIDD-width32.onnx"),
        os.path.join(root, "models", "NAFNet-SIDD-width64.onnx"),
        os.path.join(root, "models", "nafnet-sidd-w64.onnx"),
        os.path.join(root, "assets", "models", DEFAULT_NAFNET_FILENAME),
        os.path.join(root, "assets", "models", "nafnet-sidd-w32.onnx"),
        os.path.join(root, "assets", "models", "NAFNet-SIDD-width64.onnx"),
        os.path.join(root, "assets", "models", "nafnet-sidd-w64.onnx"),
        os.path.join(root, DEFAULT_NAFNET_FILENAME)
    ]
    if getattr(sys, "frozen", False):
        dev_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidates.append(os.path.join(dev_root, "models", DEFAULT_NAFNET_FILENAME))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def is_nafnet_available() -> bool:
    """Indica si onnxruntime y el archivo de pesos de NAFNet están disponibles."""
    if not HAS_ONNX:
        return False
    path = get_nafnet_model_path()
    return path is not None and os.path.isfile(path)


def download_nafnet_model(
    target_path: Optional[str] = None,
    progress_callback: Optional[Callable[[int, float, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None
) -> str:
    """
    Descarga el modelo NAFNet ONNX desde Hugging Face con reporte de progreso en bloques.
    Escribe en archivo temporal (.tmp) y renombra atómicamente al terminar.
    """
    if not target_path:
        models_dir = get_models_dir()
        os.makedirs(models_dir, exist_ok=True)
        target_path = os.path.join(models_dir, DEFAULT_NAFNET_FILENAME)

    download_file_atomic(
        DEFAULT_NAFNET_URL,
        target_path,
        max_bytes=512 * 1024 * 1024,
        headers={"User-Agent": "AstroLoom/1.0 NAFNetDownloader"},
        default_total_mb=111.6,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
    logger.info(f"Modelo NAFNet descargado e instalado en: {target_path}")
    return target_path


def preprocess_chroma_clean(img_rgb: np.ndarray, color_strength: float = 0.5) -> np.ndarray:
    """
    Limpia el moteado cromático en sombras convirtiendo a YCrCb y filtrando suavemente Croma.
    """
    if color_strength <= 1e-4:
        return img_rgb

    safe = np.clip(img_rgb, 0.0, 1.0).astype(np.float32)
    ycrcb = cv2.cvtColor(safe, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]

    ksize = int(max(3, round(3.0 + 6.0 * color_strength)))
    if ksize % 2 == 0:
        ksize += 1
    sigma_c = float(1.0 + 3.0 * color_strength)

    cr_clean = cv2.GaussianBlur(cr, (ksize, ksize), sigma_c)
    cb_clean = cv2.GaussianBlur(cb, (ksize, ksize), sigma_c)

    blend_c = float(np.clip(color_strength, 0.0, 1.0))
    ycrcb[..., 1] = cr * (1.0 - blend_c) + cr_clean * blend_c
    ycrcb[..., 2] = cb * (1.0 - blend_c) + cb_clean * blend_c

    out_rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return np.clip(out_rgb, 0.0, 1.0).astype(np.float32)


def compute_hann_2d_window(height: int, width: int) -> np.ndarray:
    """
    Calcula una ventana de ponderación 2D de Hann separable:
    w(y, x) = sin²(pi * (y+0.5) / H) * sin²(pi * (x+0.5) / W)
    Garantiza continuidad analítica en el solapamiento sin divisiones por cero.
    """
    return astroloom_rs.compute_hann_2d_window_rs(height, width)


def _get_tile_coords(length: int, tile_size: int, overlap: int) -> List[int]:
    """Genera las coordenadas de inicio de los bloques cubriendo la longitud completa."""
    stride = tile_size - overlap
    return astroloom_rs.get_tile_coords_rs(length, tile_size, stride)


from core.onnx_runtime import (
    HAS_ONNX,
    add_gpu_fallback_listener,
    clear_session_cache,
    create_inference_session as _create_inference_session,
    evict_session,
    get_cached_session,
    notify_gpu_fallback,
    set_cached_session,
)


def _compute_image_stats(img: np.ndarray) -> Tuple[float, float, float]:
    """
    Calcula estadísticas globales (mediana, MAD, sigma_hat) usando una muestra regular
    de máximo ~200k píxeles para velocidad instantánea sin pérdida de representatividad.
    """
    if img.ndim == 2 and img.shape[1] == 3:
        # Muestra filtrada por máscara: (N_pix, 3) -> submuestrear solo eje 0 preservando RGB
        n_pix = img.shape[0]
        if n_pix > 200_000:
            step = max(1, int(np.ceil(n_pix / 200_000)))
            sample = img[::step, :]
        else:
            sample = img
    else:
        total_pix = img.shape[0] * img.shape[1]
        if total_pix > 200_000:
            step = int(np.ceil(np.sqrt(total_pix / 200_000)))
            sample = img[::step, ::step]
        else:
            sample = img

    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    sigma_hat = float(1.4826 * mad)
    return med, mad, sigma_hat


def _apply_mtf(x: np.ndarray, m: float) -> np.ndarray:
    """
    Transformación directa analítica MTF:
    MTF(m, x) = (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
    """
    if abs(m - 0.5) < 1e-4:
        return x
    denom = (2.0 * m - 1.0) * x - m
    denom = np.where(np.abs(denom) < 1e-7, np.sign(denom) * 1e-7 + (denom == 0) * 1e-7, denom)
    out = (m - 1.0) * x / denom
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_inv_mtf(y: np.ndarray, m: float) -> np.ndarray:
    """
    Transformación inversa analítica MTF:
    MTF^-1(m, y) = m * y / ((2.0 * m - 1.0) * y - (m - 1.0))
    """
    if abs(m - 0.5) < 1e-4:
        return y
    denom = (2.0 * m - 1.0) * y - (m - 1.0)
    denom = np.where(np.abs(denom) < 1e-7, np.sign(denom) * 1e-7 + (denom == 0) * 1e-7, denom)
    out = (m * y) / denom
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _fill_ground_for_inference(img: np.ndarray, sky_mask: np.ndarray, match_noise: bool = False) -> np.ndarray:
    """Extrapola el color local del cielo hacia el suelo solo como entrada a la red."""
    h, w = img.shape[:2]
    ds = max(1, int(np.ceil(max(h, w) / 1024.0)))
    sh, sw = max(1, h // ds), max(1, w // ds)
    small_img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA) if ds > 1 else img
    small_m = cv2.resize(sky_mask, (sw, sh), interpolation=cv2.INTER_AREA) if ds > 1 else sky_mask
    wt = (small_m > 0.85).astype(np.float32)
    if float(wt.max()) <= 1e-4:
        return img
    fill = small_img * wt[..., np.newaxis]
    for sigma in (4.0, 12.0, 32.0):
        if float(wt.min()) > 0.5:
            break
        num = cv2.GaussianBlur(fill, (0, 0), sigmaX=sigma)
        den = cv2.GaussianBlur(wt, (0, 0), sigmaX=sigma)
        valid = (wt < 0.5) & (den > 1e-4)
        if not np.any(valid):
            continue
        cand = num / np.maximum(den, 1e-4)[..., np.newaxis]
        fill = np.where(valid[..., np.newaxis], cand, fill)
        wt = np.where(valid, 1.0, wt)
    if float(wt.min()) < 0.5:
        sky_vals = small_img[small_m > 0.5]
        med = np.median(sky_vals, axis=0) if len(sky_vals) > 0 else np.zeros(3, dtype=np.float32)
        fill = np.where((wt < 0.5)[..., np.newaxis], med, fill)
    bg = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR) if ds > 1 else fill
    if match_noise:
        # Iguala la varianza del suelo relleno a la del cielo real para que NAFNet no cambie de respuesta en el borde
        sky_pure = sky_mask > 0.99
        if np.any(sky_pure):
            hp = img - cv2.blur(img, (3, 3))
            vals = hp[sky_pure]
            if len(vals) > 100_000:
                vals = vals[:: max(1, len(vals) // 100_000)]
            sigma_rgb = (1.4826 * np.median(np.abs(vals - np.median(vals, axis=0)), axis=0)).astype(np.float32)
            # Solo en suelo profundo (<= 0.05) para no transferir ruido sintético a la franja de ramas
            deep_gnd = sky_mask <= 0.05
            if np.any(deep_gnd) and float(sigma_rgb.max()) > 1e-5:
                rng = np.random.default_rng(0)
                noise = rng.normal(0.0, 1.0, size=(int(deep_gnd.sum()), 3)).astype(np.float32) * sigma_rgb
                bg[deep_gnd] = np.clip(bg[deep_gnd] + noise, 0.0, 1.0)
    m3 = sky_mask[..., np.newaxis]
    return np.ascontiguousarray(img * m3 + bg * (1.0 - m3), dtype=np.float32)


def _run_single_scale_tiled(
    img_rgb: np.ndarray,
    session: "ort.InferenceSession",
    input_name: str,
    output_name: str,
    tile_size: int = 512,
    overlap: int = 64,
    progress_offset: int = 0,
    total_tiles_all: int = 0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    model_path: Optional[str] = None,
    active_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Ejecuta una pasada completa de inferencia NAFNet tesela por tesela con ventana Hann 2D.
    Tolerante a fallos: degrada automáticamente a CPU si la GPU satura su memoria.
    """
    orig_h, orig_w = img_rgb.shape[:2]

    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    if pad_h > 0 or pad_w > 0:
        padded_img = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    else:
        padded_img = img_rgb

    padded_mask = None
    if active_mask is not None:
        m2 = active_mask[..., 0] if active_mask.ndim == 3 else active_mask
        if m2.shape[:2] != (orig_h, orig_w):
            m2 = cv2.resize(m2.astype(np.float32, copy=False), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        padded_mask = cv2.copyMakeBorder(m2, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h > 0 or pad_w > 0) else m2

    h_pad, w_pad = padded_img.shape[:2]
    y_coords = _get_tile_coords(h_pad, tile_size, overlap)
    x_coords = _get_tile_coords(w_pad, tile_size, overlap)

    hann_win = compute_hann_2d_window(tile_size, tile_size)

    try:
        accumulator_img = np.zeros((h_pad, w_pad, 3), dtype=np.float32)
        accumulator_weights = np.zeros((h_pad, w_pad, 1), dtype=np.float32)
    except MemoryError:
        import gc
        gc.collect()
        raise MemoryError("Memoria RAM insuficiente para asignar el acumulador de reducción de ruido NAFNet.")

    from concurrent.futures import ThreadPoolExecutor

    all_coords = [(y, x) for y in y_coords for x in x_coords]
    coords_list: List[Tuple[int, int]] = []
    skipped_tiles = 0
    for by, bx in all_coords:
        if padded_mask is not None and float(np.max(padded_mask[by:by + tile_size, bx:bx + tile_size])) <= 1e-4:
            passthru_tile = np.ascontiguousarray(padded_img[by:by + tile_size, bx:bx + tile_size], dtype=np.float32)
            astroloom_rs.accumulate_tile_hann_inplace_rs(
                accumulator_img, accumulator_weights, passthru_tile, hann_win, by, bx
            )
            skipped_tiles += 1
        else:
            coords_list.append((by, bx))
    try:
        in_shape = session.get_inputs()[0].shape
        supports_batch = bool(in_shape) and (in_shape[0] is None or isinstance(in_shape[0], str) or in_shape[0] == -1)
    except Exception:
        supports_batch = False
    batch_size = 4 if supports_batch else 1

    def _accumulate_batch(batch_out: np.ndarray, batch_coords: List[Tuple[int, int]]) -> None:
        for b_idx, (by, bx) in enumerate(batch_coords):
            out_tile = np.transpose(batch_out[b_idx], (1, 2, 0))
            astroloom_rs.accumulate_tile_hann_inplace_rs(
                accumulator_img,
                accumulator_weights,
                np.ascontiguousarray(out_tile, dtype=np.float32),
                hann_win,
                by,
                bx,
            )

    current_tile = skipped_tiles
    if progress_callback and total_tiles_all > 0 and skipped_tiles > 0:
        progress_callback(progress_offset + current_tile, total_tiles_all)
    idx = 0
    pending_acc = None
    with ThreadPoolExecutor(max_workers=1) as acc_exec:
        while idx < len(coords_list):
            if cancel_check and cancel_check():
                if pending_acc is not None:
                    pending_acc.result()
                raise InterruptedError("Inferencia NAFNet cancelada por el usuario.")

            batch_coords = coords_list[idx : idx + batch_size]
            if len(batch_coords) == 1:
                by, bx = batch_coords[0]
                tile_in = padded_img[by:by + tile_size, bx:bx + tile_size]
                tensor_in = np.transpose(tile_in, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            else:
                tensor_in = np.stack(
                    [np.transpose(padded_img[by:by + tile_size, bx:bx + tile_size], (2, 0, 1)) for by, bx in batch_coords],
                    axis=0,
                ).astype(np.float32)

            try:
                outputs = session.run([output_name], {input_name: tensor_in})
                if not np.isfinite(outputs[0]).all():
                    raise ValueError("Salida no finita (NaN/Inf) en inferencia NAFNet.")
            except Exception as run_err:
                if len(batch_coords) > 1:
                    batch_size = 1
                    continue
                if pending_acc is not None:
                    pending_acc.result()
                    pending_acc = None
                active_providers = session.get_providers()
                if active_providers and active_providers[0] != "CPUExecutionProvider" and model_path:
                    logger.warning(f"Error GPU en NAFNet ({run_err}). Degradando a CPU...")
                    notify_gpu_fallback(f"NAFNet AI Denoise: {run_err}")
                    import gc
                    evict_session(model_path, force_cpu=False)
                    gc.collect()
                    try:
                        session = _create_inference_session(model_path, use_cache=True, force_cpu=True)
                        set_cached_session(model_path, session, force_cpu=False)
                        input_name = session.get_inputs()[0].name
                        output_name = session.get_outputs()[0].name
                        outputs = session.run([output_name], {input_name: tensor_in})
                        if not np.isfinite(outputs[0]).all():
                            raise ValueError("Salida no finita (NaN/Inf) en inferencia NAFNet (CPU).")
                    except Exception as cpu_err:
                        gc.collect()
                        raise cpu_err
                else:
                    import gc
                    gc.collect()
                    raise run_err

            if pending_acc is not None:
                pending_acc.result()
            pending_acc = acc_exec.submit(_accumulate_batch, outputs[0], batch_coords)

            current_tile += len(batch_coords)
            idx += len(batch_coords)
            if progress_callback and total_tiles_all > 0:
                progress_callback(progress_offset + current_tile, total_tiles_all)

        if pending_acc is not None:
            pending_acc.result()

    clean_out = astroloom_rs.reconstruct_hann_tiling_rs(
        accumulator_img, accumulator_weights, orig_h, orig_w
    )
    if not np.isfinite(clean_out).all():
        raise ValueError("Reconstrucción NAFNet contiene valores no finitos (NaN/Inf).")
    return np.clip(clean_out, 0.0, 1.0).astype(np.float32)


def run_nafnet_tiled_inference(
    img_rgb: np.ndarray,
    model_path: Optional[str] = None,
    tile_size: int = 512,
    overlap: int = 64,
    clean_chroma: bool = True,
    chroma_strength: float = 0.85,
    strength: float = 1.0,
    multiscale_chroma: bool = True,
    auto_mtf: bool = True,
    detail_recovery: float = 0.0,
    sky_mask: Optional[np.ndarray] = None,
    ground_floor_strength: float = 0.45,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None
) -> np.ndarray:
    """
    Ejecuta reducción de ruido profunda con NAFNet sobre la imagen mediante Tiling y Ventana 2D de Hann.

    Parámetros:
        img_rgb: Imagen RGB float32 [0.0, 1.0] o uint8 [0, 255].
        model_path: Ruta opcional al archivo .onnx.
        tile_size: Dimensión cuadrada de cada bloque (múltiplo de 16, default 512).
        overlap: Píxeles de solapamiento entre bloques contiguos (default 64).
        clean_chroma: Si es True, mantiene retrocompatibilidad para limpieza de croma.
        chroma_strength: Intensidad de eliminación de ruido cromático [0.0, 1.0].
        strength: Intensidad de reducción residual [0.0, 1.35].
        multiscale_chroma: Si es True, ejecuta inferencia a dos escalas (1.0x luminancia + 0.5x croma).
        auto_mtf: Si es True, estira automáticamente datos lineales para la red y revierte al final.
        detail_recovery: Factor de reinyección de microestructuras [0.0, 1.0].
        sky_mask: Máscara espacial opcional [0.0, 1.0] para modular intensidad (cielo vs suelo).
        progress_callback: fn(bloque_actual, total_bloques).
        cancel_check: fn() -> bool, True para abortar.

    Retorna:
        np.ndarray: Imagen RGB float32 [0.0, 1.0] reducida de ruido con preservación fotométrica exacta.
    """
    if not HAS_ONNX:
        raise RuntimeError("onnxruntime no está instalado en el entorno.")

    path = model_path or get_nafnet_model_path()
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("No se encontró el modelo ONNX de NAFNet.")

    # Asegurar formato estándar [0.0, 1.0] float32 RGB
    if img_rgb.dtype == np.uint8:
        base = img_rgb.astype(np.float32) / 255.0
    elif img_rgb.dtype == np.uint16:
        base = img_rgb.astype(np.float32) / 65535.0
    else:
        base = np.clip(img_rgb, 0.0, 1.0).astype(np.float32)

    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)

    # Invarianza fotométrica rápida: si la fuerza es nula, devolver entrada intacta
    if strength <= 1e-5 and chroma_strength <= 1e-5:
        return base

    orig_h, orig_w = base.shape[:2]

    sm_norm: Optional[np.ndarray] = None
    if sky_mask is not None:
        sm = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
        if sm.shape[:2] != (orig_h, orig_w):
            sm = cv2.resize(sm.astype(np.float32, copy=False), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        sm_norm = np.clip(sm, 0.0, 1.0).astype(np.float32)

    gf = float(np.clip(ground_floor_strength, 0.0, 1.0))
    active_tile_mask = sm_norm if (sm_norm is not None and gf <= 1e-4) else None

    # Pre-estirado MTF global reversible si los datos son lineales o sub-estirados
    s_bp = 0.0
    m_param = 0.5
    is_mtf_applied = False

    if auto_mtf:
        stats_src = base[sm_norm > 0.5] if (sm_norm is not None and np.sum(sm_norm > 0.5) > 256) else base
        med, mad, sigma_hat = _compute_image_stats(stats_src)
        if med < 0.15:
            s_bp = max(0.0, float(med - 2.8 * sigma_hat))
            s_bp = min(s_bp, max(0.0, med - 1e-4))
            denom = max(1e-6, 1.0 - s_bp)
            med_norm = float(np.clip((med - s_bp) / denom, 1e-4, 0.9999))
            t_target = 0.22
            denom_m = med_norm * (2.0 * t_target - 1.0) - t_target
            if abs(denom_m) > 1e-7:
                m_cand = (med_norm * (t_target - 1.0)) / denom_m
                m_param = float(np.clip(m_cand, 0.001, 0.999))
                is_mtf_applied = True
            else:
                m_param = 0.5
            base_stretched = astroloom_rs.nafnet_pre_mtf_rs(
                np.ascontiguousarray(base, dtype=np.float32), float(s_bp), float(m_param)
            )
        else:
            base_stretched = base
    else:
        base_stretched = base

    # Inicializar sesión ONNX (reutiliza caché global si ya está cargada)
    session = _create_inference_session(path, use_cache=True)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Cálculo de bloques totales para reporte de progreso continuo
    pad_h_1x = max(0, tile_size - orig_h)
    pad_w_1x = max(0, tile_size - orig_w)
    tiles_1x = len(_get_tile_coords(orig_h + pad_h_1x, tile_size, overlap)) * len(_get_tile_coords(orig_w + pad_w_1x, tile_size, overlap))

    use_multiscale = multiscale_chroma and (chroma_strength > 1e-4) and (orig_h >= 32 and orig_w >= 32)
    if use_multiscale:
        h_half = max(16, orig_h // 2)
        w_half = max(16, orig_w // 2)
        pad_h_05x = max(0, tile_size - h_half)
        pad_w_05x = max(0, tile_size - w_half)
        tiles_05x = len(_get_tile_coords(h_half + pad_h_05x, tile_size, overlap)) * len(_get_tile_coords(w_half + pad_w_05x, tile_size, overlap))
    else:
        tiles_05x = 0

    total_tiles_all = tiles_1x + tiles_05x

    # Evita escalones negros/halos en bloques que cruzan el horizonte; base_stretched queda intacta para el post-proceso
    ground_filled = active_tile_mask is not None and float(np.min(active_tile_mask)) < 0.99
    infer_input = _fill_ground_for_inference(base_stretched, active_tile_mask, match_noise=True) if ground_filled else base_stretched

    # Pasada 1: Resolución nativa (1.0x) para luminancia y detalle fino
    out_1x = _run_single_scale_tiled(
        infer_input, session, input_name, output_name,
        tile_size=tile_size, overlap=overlap,
        progress_offset=0, total_tiles_all=total_tiles_all,
        progress_callback=progress_callback, cancel_check=cancel_check,
        model_path=path,
        active_mask=active_tile_mask,
    )

    # Pasada 2: Escala media (0.5x) para croma desacoplado
    if use_multiscale:
        # Recuperar sesión actualizada por si Pasada 1 degradó de GPU a CPU
        session = get_cached_session(path, force_cpu=False) or session
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        small_in = cv2.resize(infer_input, (w_half, h_half), interpolation=cv2.INTER_AREA)
        small_mask = (
            cv2.resize(active_tile_mask, (w_half, h_half), interpolation=cv2.INTER_AREA)
            if active_tile_mask is not None
            else None
        )
        out_05x_small = _run_single_scale_tiled(
            small_in, session, input_name, output_name,
            tile_size=tile_size, overlap=overlap,
            progress_offset=tiles_1x, total_tiles_all=total_tiles_all,
            progress_callback=progress_callback, cancel_check=cancel_check,
            model_path=path,
            active_mask=small_mask,
        )
        del small_in, small_mask
        # Fusión in-place en espacio YCrCb (Y de 1.0x + Cr/Cb bilineales de 0.5x, cero buffers full-res extra)
        if not out_1x.flags["C_CONTIGUOUS"]:
            out_1x = np.ascontiguousarray(out_1x, dtype=np.float32)
        astroloom_rs.nafnet_fuse_ycrcb_inplace_rs(
            out_1x,
            np.ascontiguousarray(out_05x_small, dtype=np.float32),
            float(chroma_strength),
        )
        del out_05x_small
        clean_stretched = out_1x
    else:
        if clean_chroma and chroma_strength > 1e-4:
            clean_stretched = preprocess_chroma_clean(out_1x, color_strength=chroma_strength)
        else:
            clean_stretched = out_1x

    if ground_filled:
        # Transfiere solo el residuo de ruido en la franja del horizonte (evita halos de relleno sobre ramas/siluetas)
        fringe = (active_tile_mask < 0.99)[..., np.newaxis]
        clean_stretched = np.where(
            fringe,
            np.clip(base_stretched + (clean_stretched - infer_input), 0.0, 1.0),
            clean_stretched,
        ).astype(np.float32)
        del infer_input

    # Recuperación opcional de microdetalle (mapa 2D ligero)
    d_hf_protected: Optional[np.ndarray] = None
    if detail_recovery > 1e-4:
        y_orig = cv2.cvtColor(base_stretched, cv2.COLOR_RGB2GRAY)
        g1 = cv2.GaussianBlur(y_orig, (0, 0), sigmaX=0.8)
        g2 = cv2.GaussianBlur(y_orig, (0, 0), sigmaX=2.0)
        d_hf = g1 - g2
        _, _, sigma_y = _compute_image_stats(y_orig)
        hf_mask = (np.abs(d_hf) > (2.5 * sigma_y)).astype(np.float32)
        d_hf_protected = d_hf * hf_mask * float(detail_recovery)
        if sm_norm is not None and gf <= 1e-4:
            d_hf_protected = d_hf_protected * sm_norm
        d_hf_protected = np.ascontiguousarray(d_hf_protected, dtype=np.float32)
        del y_orig, g1, g2, d_hf, hf_mask

    # Post-procesado fusionado in-place: mezcla residual + sky_mask + detail_recovery + inv-MTF + suelo
    if not clean_stretched.flags["C_CONTIGUOUS"]:
        clean_stretched = np.ascontiguousarray(clean_stretched, dtype=np.float32)
    astroloom_rs.nafnet_postprocess_inplace_rs(
        clean_stretched,
        np.ascontiguousarray(base_stretched, dtype=np.float32),
        np.ascontiguousarray(base, dtype=np.float32) if (sm_norm is not None and gf <= 1e-4) else None,
        np.ascontiguousarray(sm_norm, dtype=np.float32) if sm_norm is not None else None,
        float(strength),
        float(gf),
        bool(is_mtf_applied),
        float(s_bp),
        float(m_param),
        d_hf_protected,
    )

    if not np.isfinite(clean_stretched).all():
        raise ValueError("Resultado final NAFNet contiene valores no finitos (NaN/Inf).")

    return clean_stretched
