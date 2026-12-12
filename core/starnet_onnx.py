# core/starnet_onnx.py
"""
core/starnet_onnx.py - Inferencia nativa DirectML con StarNet v2 ONNX en AstroLoom.

Ejecuta el modelo oficial de StarNet v2 mediante ONNX Runtime con aceleración DirectML (GPU)
o CPU fallback, eliminando dependencias de binarios externos, OpenCV en C++ o archivos TIFF temporales.
Implementa tiling con ventana 2D de Hann y ciclo MTF per-canal para imágenes lineales.
"""

from typing import Optional, Callable, Tuple, List
import os
import sys
import shutil
import logging
import tempfile
import zipfile
import urllib.request
import cv2
import numpy as np

import astroloom_rs

from core.config_manager import get_config_val, open_url
from core.onnx_runtime import (
    HAS_ONNX,
    add_gpu_fallback_listener,
    create_inference_session,
    notify_gpu_fallback,
)

HAS_RUST_AI = True

logger = logging.getLogger("AstroLoom.StarNetONNX")

DEFAULT_STARNET_URL = "https://download.starnetastro.com/starnet2_win_2.6.2-0242_ORT_x64_cli.zip"
DEFAULT_STARNET_FILENAME = "starnet2.onnx"
DEFAULT_TILE_SIZE = 512
DEFAULT_STRIDE = 384


def get_starnet_model_path() -> Optional[str]:
    """
    Localiza el archivo de pesos ONNX de StarNet v2 por orden de prioridad:
    1. Configuración global ('starnet_onnx_path').
    2. Directorio 'models/starnet2.onnx' en la raíz de AstroLoom.
    3. Directorio 'models/StarNet2_weights.onnx'.
    4. Instalación estándar de StarNet 2 en Windows ('C:\\Program Files\\StarNet2\\lib\\starnet2\\...').
    5. Rutas locales o portables en el directorio de AstroLoom o de software.
    """
    custom = get_config_val("starnet_onnx_path", "")
    if custom and os.path.isfile(custom):
        return os.path.abspath(custom)

    root = (
        os.path.dirname(sys.executable)
        if getattr(sys, "frozen", False)
        else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )
    candidates = [
        os.path.join(root, "models", DEFAULT_STARNET_FILENAME),
        os.path.join(root, "models", "StarNet2_weights.onnx"),
        r"C:\Program Files\StarNet2\lib\starnet2\StarNet2_weights.onnx",
        os.path.join(root, "StarNet2_weights.onnx"),
    ]
    if getattr(sys, "frozen", False):
        dev_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidates.append(os.path.join(dev_root, "models", DEFAULT_STARNET_FILENAME))

    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)

    return None


def is_starnet_onnx_available() -> bool:
    """Indica si onnxruntime y el archivo de pesos ONNX de StarNet están disponibles."""
    if not HAS_ONNX:
        return False
    path = get_starnet_model_path()
    return path is not None and os.path.isfile(path)


def download_starnet_model(
    target_path: Optional[str] = None,
    progress_callback: Optional[Callable[[int, float, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None
) -> str:
    """
    Obtiene el archivo ONNX de StarNet v2 (~131 MB).
    Si existe una instalación local de StarNet2 en el sistema, lo copia de forma instantánea.
    De lo contrario, descarga el paquete oficial de StarNet, extrae los pesos a 'models/starnet2.onnx'
    y limpia los archivos temporales.
    """
    if not target_path:
        root = (
            os.path.dirname(sys.executable)
            if getattr(sys, "frozen", False)
            else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        )
        models_dir = os.path.join(root, "models")
        os.makedirs(models_dir, exist_ok=True)
        target_path = os.path.join(models_dir, DEFAULT_STARNET_FILENAME)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)

    # 1. Comprobación de instalación local previa
    local_source = r"C:\Program Files\StarNet2\lib\starnet2\StarNet2_weights.onnx"
    if os.path.isfile(local_source):
        logger.info(f"Copiando pesos desde instalación local existente: {local_source}")
        shutil.copy2(local_source, target_path)
        if progress_callback:
            size_mb = os.path.getsize(target_path) / (1024 * 1024)
            progress_callback(100, size_mb, size_mb)
        return target_path

    # 2. Descarga oficial del ZIP y extracción exclusiva del archivo .onnx
    max_starnet_bytes = 1024 * 1024 * 1024  # 1 GiB
    target_dir = os.path.dirname(os.path.abspath(target_path))
    zip_fd, zip_temp = tempfile.mkstemp(dir=target_dir, prefix=".starnet_", suffix=".zip.tmp")
    os.close(zip_fd)
    onnx_fd, onnx_temp = tempfile.mkstemp(dir=target_dir, prefix=".starnet_", suffix=".onnx.tmp")
    os.close(onnx_fd)
    req = urllib.request.Request(
        DEFAULT_STARNET_URL,
        headers={"User-Agent": "AstroLoom/1.0 StarNetDownloader"}
    )

    try:
        with open_url(req, timeout=30) as resp, open(zip_temp, "wb") as f_out:
            total_size = int(resp.headers.get("Content-Length", 0))
            if total_size > max_starnet_bytes:
                raise ValueError("El archivo ZIP remoto de StarNet excede el límite seguro.")
            total_mb = total_size / (1024 * 1024) if total_size > 0 else 184.0
            downloaded = 0
            block_size = 1024 * 1024  # 1 MB

            while True:
                if cancel_check and cancel_check():
                    raise InterruptedError("Descarga cancelada por el usuario.")

                chunk = resp.read(block_size)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > max_starnet_bytes:
                    raise ValueError("La descarga de StarNet excedió el tamaño máximo permitido.")
                f_out.write(chunk)
                downloaded_mb = downloaded / (1024 * 1024)
                pct = int((downloaded / total_size) * 100) if total_size > 0 else 0
                if progress_callback:
                    progress_callback(pct, downloaded_mb, total_mb)

        # 3. Extraer únicamente StarNet2_weights.onnx con reemplazo atómico
        with zipfile.ZipFile(zip_temp, 'r') as zf:
            matching = [
                name for name in zf.namelist()
                if name.lower().endswith("starnet2_weights.onnx") or name.lower().endswith("/starnet2.onnx") or name.lower() == "starnet2.onnx"
            ]
            if not matching:
                matching = [name for name in zf.namelist() if name.lower().endswith(".onnx")]
            if not matching:
                raise FileNotFoundError("El archivo ZIP oficial no contiene el modelo ONNX de StarNet v2.")
            info = zf.getinfo(matching[0])
            if info.file_size > max_starnet_bytes:
                raise ValueError("El modelo ONNX descomprimido excede el límite seguro.")
            extracted = 0
            with zf.open(matching[0]) as source_file, open(onnx_temp, "wb") as dest_file:
                while True:
                    blk = source_file.read(1024 * 1024)
                    if not blk:
                        break
                    extracted += len(blk)
                    if extracted > max_starnet_bytes:
                        raise ValueError("El modelo ONNX excedió el límite al descomprimir.")
                    dest_file.write(blk)
        os.replace(onnx_temp, target_path)

        logger.info(f"Modelo StarNet v2 ONNX instalado con éxito en: {target_path}")
        return target_path

    finally:
        for tmp_p in (zip_temp, onnx_temp):
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass


def _create_inference_session(model_path: str, force_cpu: bool = False):
    """Crea una sesión ONNX para StarNet v2 delegando en core.onnx_runtime."""
    return create_inference_session(model_path, use_cache=False, force_cpu=force_cpu)


def run_starnet_onnx(
    img_rgb: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
    stride: int = DEFAULT_STRIDE,
    upsample: bool = False,
    model_path: Optional[str] = None,
    is_linear: bool = True,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ejecuta StarNet v2 de forma nativa mediante ONNX Runtime DirectML.

    Parámetros:
        img_rgb: Imagen de entrada en float32 [0.0, 1.0] (RGB).
        sky_mask: Máscara opcional (float32 [0.0, 1.0]) donde 1=cielo y 0=suelo.
        stride: Salto de desplazamiento entre bloques (default 384 px).
        upsample: Si es True, interpola a 200% (bicúbico) para detectar estrellas de 1-2 px en gran angular.
        model_path: Ruta opcional a los pesos .onnx.
        is_linear: Si es True, ejecuta el ciclo analítico MTF per-canal oficial de StarNet.
        progress_callback: fn(mensaje) para reportar estado y porcentaje a la UI.
        cancel_check: fn() -> bool, devuelve True si el usuario solicita cancelar.

    Retorna:
        starless_final: Imagen sin estrellas (suelo restaurado si se pasó sky_mask).
        stars_only: Capa aislada de estrellas en espacio lineal (RGB).
    """
    if not HAS_ONNX:
        raise RuntimeError("onnxruntime no está instalado en el entorno.")

    path = model_path or get_starnet_model_path()
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            "No se encontró el archivo de modelo ONNX de StarNet v2 ('starnet2.onnx').\n"
            "Puedes descargarlo automáticamente desde la interfaz."
        )

    def log(msg: str, curr: int = 0, total: int = 0):
        if progress_callback:
            try:
                progress_callback(msg, curr, total)
            except TypeError:
                progress_callback(msg)

    # 1. Asegurar formato de entrada RGB float32 [0.0, 1.0]
    if img_rgb.dtype == np.uint8:
        base = img_rgb.astype(np.float32) / 255.0
    elif img_rgb.dtype == np.uint16:
        base = img_rgb.astype(np.float32) / 65535.0
    else:
        base = np.clip(img_rgb, 0.0, 1.0).astype(np.float32)

    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)

    orig_h, orig_w = base.shape[:2]

    # Preparar datos con posible Upsampling 2x para estrellas diminutas en gran angular
    if upsample:
        log(f"Aplicando Upsampling 2x (bicúbico) para detección de estrellas diminutas ({orig_w}x{orig_h} -> {orig_w*2}x{orig_h*2})...")
        base_work = cv2.resize(base, (orig_w * 2, orig_h * 2), interpolation=cv2.INTER_CUBIC)
        if sky_mask is not None:
            sky_mask_work = cv2.resize(sky_mask, (orig_w * 2, orig_h * 2), interpolation=cv2.INTER_LINEAR)
        else:
            sky_mask_work = None
    else:
        base_work = base
        sky_mask_work = sky_mask

    h, w = base_work.shape[:2]
    log(f"Iniciando inferencia nativa StarNet v2 ONNX ({w}x{h} px)...")

    # 2. Protección del suelo: neutralizar el paisaje con el fondo del cielo si hay máscara
    mask_broadcast = None
    if sky_mask_work is not None:
        if sky_mask_work.shape[:2] != (h, w):
            mask_aligned = cv2.resize(sky_mask_work, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            mask_aligned = sky_mask_work

        mask_2d = mask_aligned[..., 0] if mask_aligned.ndim == 3 else mask_aligned
        sky_pixels = base_work[mask_2d > 0.5]
        bg_color = np.median(sky_pixels, axis=0) if len(sky_pixels) > 0 else np.array([0.005, 0.005, 0.005], dtype=np.float32)
        mask_broadcast = np.ascontiguousarray(mask_2d[..., np.newaxis], dtype=np.float32)
        input_data = np.ascontiguousarray((base_work * mask_broadcast) + (bg_color * (1.0 - mask_broadcast)), dtype=np.float32)
    else:
        input_data = np.ascontiguousarray(base_work, dtype=np.float32)

    tile_size = DEFAULT_TILE_SIZE
    stride = max(32, min(tile_size - 16, stride))

    # Ruta streaming en Rust (Bloque 4.4): calcula MTF global sin materializar el tensor 4D completo
    log("Preparando rejilla y estirado analítico MTF (streaming por micro-lotes)...")
    coords, bps, ms = astroloom_rs.prepare_starnet_stream_rs(
        input_data, tile_size=tile_size, stride=stride, is_linear=is_linear
    )
    total_tiles = len(coords)
    border = (tile_size - stride) // 2
    log(f"Dividiendo imagen en {total_tiles} bloques ({tile_size}x{tile_size}, paso={stride}, margen={border}px)...")

    sess = _create_inference_session(path)
    try:
        in_shape = sess.get_inputs()[0].shape
        supports_batch = bool(in_shape) and (in_shape[0] is None or isinstance(in_shape[0], str) or in_shape[0] == -1)
    except Exception:
        supports_batch = False
    batch_size = 4 if supports_batch else 1

    final_starless = np.empty((h, w, 3), dtype=np.float32)
    start = 0
    while start < total_tiles:
        if cancel_check and cancel_check():
            log("Separación cancelada por el usuario.")
            raise InterruptedError("Operación cancelada por el usuario.")

        end = min(total_tiles, start + batch_size)
        batch_coords = coords[start:end]
        in_batch = astroloom_rs.extract_starnet_tile_batch_rs(
            input_data,
            batch_coords,
            tile_size=tile_size,
            stride=stride,
            is_linear=is_linear,
            bps=bps,
            ms=ms,
        )
        try:
            out_batch = sess.run(None, {'x:0': in_batch})[0]
        except Exception as run_err:
            if len(batch_coords) > 1:
                batch_size = 1
                continue
            active_providers = sess.get_providers()
            if active_providers and active_providers[0] != "CPUExecutionProvider":
                logger.warning(f"Error GPU en StarNet ({run_err}). Degradando a CPU...")
                log("⚠️ VRAM insuficiente. Continuando separación en CPU...", start + 1, total_tiles)
                notify_gpu_fallback(f"StarNet v2 AI: {run_err}")
                try:
                    del sess
                except Exception:
                    pass
                sess = _create_inference_session(path, force_cpu=True)
                out_batch = sess.run(None, {'x:0': in_batch})[0]
            else:
                raise run_err
        out_batch = np.ascontiguousarray(np.clip(out_batch, 0.0, 1.0), dtype=np.float32)
        astroloom_rs.write_starnet_tile_batch_inplace_rs(
            final_starless,
            out_batch,
            batch_coords,
            tile_size=tile_size,
            stride=stride,
            is_linear=is_linear,
            bps=bps,
            ms=ms,
            orig_img=input_data,
        )
        start = end

        pct = int((start / total_tiles) * 100)
        log(f"Separando estrellas con StarNet v2 AI...\nBloque {start} de {total_tiles} ({pct}%)", start, total_tiles)

    log("Recomponiendo imagen Starless final...")
    del input_data

    # 7. Restaurar suelo real intacto si se suministró sky_mask
    if mask_broadcast is not None:
        starless_final = (final_starless * mask_broadcast) + (base_work * (1.0 - mask_broadcast))
    else:
        starless_final = final_starless

    # Si se aplicó upsampling 2x, redimensionar starless a la resolución original con INTER_AREA
    if upsample:
        log(f"Redimensionando fondo Starless a resolución original ({orig_w}x{orig_h})...")
        starless_final = cv2.resize(starless_final, (orig_w, orig_h), interpolation=cv2.INTER_AREA)

    starless_final = np.clip(starless_final, 0.0, 1.0).astype(np.float32)

    # 8. Capa de Estrellas puras = max(0, original - starless)
    # Calculada sobre base original pura para máxima nitidez estelar
    stars_only = np.clip(base - starless_final, 0.0, 1.0).astype(np.float32)

    log("Desacoplo de estrellas completado exitosamente con DirectML.")
    return starless_final, stars_only
