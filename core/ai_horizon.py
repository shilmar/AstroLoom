# core/ai_horizon.py
"""
core/ai_horizon.py - Detección y segmentación automática de horizonte y suelo mediante IA ligera.
Utiliza inferencia en ONNX Runtime (U²-Net especializada en cielo/suelo) con refinado
subpíxel mediante Filtro Guiado (Guided Filter) de luminancia y fallback algorítmico continuo.
"""
from typing import Optional, Tuple
import os
import sys
import time
import cv2
import numpy as np

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import astroloom_rs
    HAS_RUST_AI = hasattr(astroloom_rs, "fast_guided_filter_rs")
except ImportError:
    HAS_RUST_AI = False

from core.config_manager import get_config_val, open_url


def get_model_path() -> Optional[str]:
    """
    Localiza el archivo del modelo ONNX de segmentación de cielo por orden de prioridad:
    1. Ruta personalizada en configuración (`ai_sky_model_path`).
    2. Directorio `models/skyseg.onnx` en la raíz del proyecto.
    3. Rutas alternativas en `assets/models/`.
    """
    custom = get_config_val("ai_sky_model_path", "")
    if custom and os.path.isfile(custom):
        return os.path.abspath(custom)

    root = (
        os.path.dirname(sys.executable)
        if getattr(sys, "frozen", False)
        else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    )
    candidates = [
        os.path.join(root, "models", "skyseg.onnx"),
        os.path.join(root, "models", "u2netp.onnx"),
        os.path.join(root, "assets", "models", "skyseg.onnx"),
        os.path.join(root, "assets", "models", "u2netp.onnx"),
        os.path.join(root, "skyseg.onnx")
    ]
    if getattr(sys, "frozen", False):
        dev_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidates.append(os.path.join(dev_root, "models", "skyseg.onnx"))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def is_ai_model_available() -> bool:
    """Verifica si onnxruntime y el archivo del modelo están disponibles."""
    if not HAS_ONNX:
        return False
    path = get_model_path()
    return path is not None and os.path.isfile(path)


DEFAULT_MODEL_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"
DEFAULT_MODEL_FILENAME = "skyseg.onnx"


def download_ai_model(
    target_path: Optional[str] = None,
    progress_callback=None,
    cancel_check=None
) -> str:
    """
    Descarga el modelo ONNX desde Hugging Face con reporte de progreso en bloques.
    Escribe en un archivo temporal (.tmp) y renombra atómicamente al terminar.
    
    Parámetros:
        target_path: Ruta destino opcional (por defecto models/skyseg.onnx).
        progress_callback: fn(porcentaje: int, descargado_mb: float, total_mb: float).
        cancel_check: fn() -> bool, True para abortar.
        
    Retorna:
        str: Ruta absoluta del modelo descargado.
    """
    import urllib.request

    if not target_path:
        root = (
            os.path.dirname(sys.executable)
            if getattr(sys, "frozen", False)
            else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        )
        models_dir = os.path.join(root, "models")
        os.makedirs(models_dir, exist_ok=True)
        target_path = os.path.join(models_dir, DEFAULT_MODEL_FILENAME)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)

    import tempfile

    target_dir = os.path.dirname(os.path.abspath(target_path))
    tmp_fd, temp_path = tempfile.mkstemp(dir=target_dir, prefix=".horizon_", suffix=".onnx.tmp")
    os.close(tmp_fd)
    url = DEFAULT_MODEL_URL

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AstroLoom/1.0 SkySegmentationDownloader"}
    )

    try:
        with open_url(req, timeout=30) as response:
            total_size = int(response.headers.get("Content-Length", 0))
            total_mb = total_size / (1024 * 1024) if total_size > 0 else 167.8
            chunk_size = 256 * 1024  # 256 KB
            downloaded = 0

            with open(temp_path, "wb") as f:
                while True:
                    if cancel_check and cancel_check():
                        raise InterruptedError("Descarga cancelada por el usuario.")

                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    downloaded_mb = downloaded / (1024 * 1024)
                    pct = int((downloaded / total_size) * 100) if total_size > 0 else 0

                    if progress_callback:
                        progress_callback(pct, downloaded_mb, total_mb)

        os.replace(temp_path, target_path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
    return target_path



def fast_guided_filter(
    guide_gray: np.ndarray, 
    src_mask: np.ndarray, 
    radius: int = 15, 
    eps: float = 1e-3
) -> np.ndarray:
    """
    Filtro Guiado ultrarrápido (He et al., ECCV 2010).
    Alinea los bordes de la probabilidad de máscara con las aristas reales
    de árboles, rocas y montañas de la imagen guía con precisión subpíxel.
    Acelerado en tiempo constante O(1) con Imágenes Integrales y Rayon vía astroloom_rs.
    
    Parámetros:
        guide_gray: Imagen 2D float32 [0.0, 1.0] (luminancia de alta resolución).
        src_mask: Máscara 2D float32 [0.0, 1.0] (probabilidad coarse).
        radius: Radio del filtro en píxeles.
        eps: Regularización para evitar división por cero en regiones uniformes.
        
    Retorna:
        Máscara 2D float32 [0.0, 1.0] refinada respetando los bordes.
    """
    r = max(1, int(radius))
    eps_f = float(eps)
    g = np.ascontiguousarray(guide_gray, dtype=np.float32)
    m = np.ascontiguousarray(src_mask, dtype=np.float32)
    return astroloom_rs.fast_guided_filter_rs(g, m, radius=r, eps=eps_f)


def detect_sky_mask_ai(
    image_rgb: np.ndarray,
    feather_radius: int = 7,
    threshold: float = 0.5,
    model_path: Optional[str] = None
) -> np.ndarray:
    """
    Segmentación semántica profunda del cielo y suelo usando el modelo ONNX U²-Net.
    
    Parámetros:
        image_rgb: Imagen RGB float32 [0.0, 1.0] o uint8 [0, 255].
        feather_radius: Radio del filtro guiado para bordes finos de vegetación.
        threshold: Umbral de decisión cielo/suelo [0.0, 1.0] (default 0.5).
        model_path: Ruta explícita al modelo ONNX (opcional).
        
    Retorna:
        np.ndarray: Máscara continua float32 [0.0, 1.0] (1.0 = cielo, 0.0 = suelo).
    """
    if not HAS_ONNX:
        raise RuntimeError("onnxruntime no está instalado en el entorno.")

    path = model_path or get_model_path()
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"No se encontró el modelo ONNX de segmentación de cielo.")

    # Asegurar formato float32 [0.0, 1.0]
    if image_rgb.dtype == np.uint8:
        rgb_f = image_rgb.astype(np.float32) / 255.0
    elif image_rgb.dtype == np.uint16:
        rgb_f = image_rgb.astype(np.float32) / 65535.0
    else:
        rgb_f = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    if rgb_f.ndim == 2:
        rgb_f = np.stack([rgb_f] * 3, axis=-1)

    h_orig, w_orig = rgb_f.shape[:2]

    # Preprocesado: Redimensionar a 320x320 con normalización ImageNet
    net_in = cv2.resize(rgb_f, (320, 320), interpolation=cv2.INTER_AREA)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    net_in = (net_in - mean) / std
    net_in = net_in.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

    # Inferencia ONNX (sesión cacheada en CPU para U²-Net 320x320)
    from core.onnx_runtime import create_inference_session
    sess = create_inference_session(path, use_cache=True, force_cpu=True)
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: net_in})

    # d0 es la predicción combinada de U²-Net
    pred = outputs[0].squeeze()  # (320, 320)

    # Normalización del mapa de probabilidad
    p_min, p_max = float(pred.min()), float(pred.max())
    if p_max - p_min > 1e-6:
        pred_norm = (pred - p_min) / (p_max - p_min)
    else:
        pred_norm = np.zeros_like(pred)

    # Reescalar a resolución nativa
    mask_coarse = cv2.resize(pred_norm, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

    # Luminancia de guía para el Guided Filter
    gray_guide = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2GRAY) if rgb_f.shape[2] == 3 else rgb_f[..., 0]

    # Refinado guiado de microestructuras (ramas y follaje)
    r_guide = max(5, int(feather_radius * 2))
    refined = fast_guided_filter(gray_guide, mask_coarse, radius=r_guide, eps=1e-3)

    # Recuperación adaptativa de ramas finas en resolución nativa
    refined = _recover_fine_foliage(refined, gray_guide)

    # Aplicar umbralización suave o binaria adaptativa centrada en threshold
    if threshold != 0.5:
        offset = 0.5 - float(threshold)
        refined = np.clip(refined + offset, 0.0, 1.0)

    return refined.astype(np.float32)


def _recover_fine_foliage(
    mask: np.ndarray,
    gray_guide: np.ndarray,
    max_reach: Optional[int] = None,
) -> np.ndarray:
    """
    Recupera con resolución nativa las ramas finas y follaje exterior que los modelos
    de red neuronal (downsampleados a 320x320) omiten por falta de resolución espacial.
    Utiliza referencia local de cielo (resistente a gradientes de polución lumínica)
    y conectividad 8-vecina anclada al suelo para evitar falsos positivos en ruido estelar.
    """
    bin_gnd = (mask < 0.35).astype(np.uint8)
    if not np.any(bin_gnd):
        bin_gnd = (mask < 0.5).astype(np.uint8)
    if not np.any(bin_gnd) or np.all(bin_gnd):
        return mask

    h, w = gray_guide.shape[:2]
    reach = max(35, min(260, int(0.04 * max(h, w)))) if max_reach is None else max(1, int(max_reach))

    # Distancia desde el suelo sólido hacia el cielo
    dist_to_gnd = cv2.distanceTransform(1 - bin_gnd, cv2.DIST_L2, 5)
    fringe = (dist_to_gnd > 0) & (dist_to_gnd <= reach)
    if not np.any(fringe):
        return mask

    # Estimación local suave del brillo del cielo sin estrellas ni contaminación del suelo
    if h >= 64 and w >= 64:
        sh, sw = max(16, h // 8), max(16, w // 8)
        g_small = cv2.resize(gray_guide, (sw, sh), interpolation=cv2.INTER_AREA)
        g_nostars = cv2.morphologyEx(
            g_small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        m_small = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA)
        pure_sky_s = (m_small > 0.85).astype(np.float32)
        if not np.any(pure_sky_s):
            pure_sky_s = (m_small > 0.5).astype(np.float32)

        sky_samples = gray_guide[dist_to_gnd > reach]
        sky_fallback = float(np.median(sky_samples)) if len(sky_samples) > 0 else 0.15

        if np.any(pure_sky_s):
            sig = max(8.0, min(sh, sw) * 0.05)
            num = cv2.GaussianBlur(g_nostars * pure_sky_s, (0, 0), sigmaX=sig, sigmaY=sig)
            den = cv2.GaussianBlur(pure_sky_s, (0, 0), sigmaX=sig, sigmaY=sig)
            local_sky_s = np.where(den > 1e-3, num / np.maximum(den, 1e-3), sky_fallback)
            local_sky = cv2.resize(local_sky_s, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            local_sky = np.full((h, w), sky_fallback, dtype=np.float32)
    else:
        sky_samples = gray_guide[dist_to_gnd > reach]
        sky_val = float(np.median(sky_samples)) if len(sky_samples) > 0 else 0.15
        local_sky = np.full((h, w), sky_val, dtype=np.float32)

    gnd_val = float(np.median(gray_guide[bin_gnd > 0]))
    if h >= 64 and w >= 64:
        bin_gnd_s = cv2.resize(bin_gnd.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        pure_gnd_s = (bin_gnd_s > 0.85).astype(np.float32)
        if not np.any(pure_gnd_s):
            pure_gnd_s = (bin_gnd_s > 0.5).astype(np.float32)
        if np.any(pure_gnd_s):
            sig_g = max(8.0, min(sh, sw) * 0.05)
            num_g = cv2.GaussianBlur(g_small * pure_gnd_s, (0, 0), sigmaX=sig_g, sigmaY=sig_g)
            den_g = cv2.GaussianBlur(pure_gnd_s, (0, 0), sigmaX=sig_g, sigmaY=sig_g)
            local_gnd_s = np.where(den_g > 1e-3, num_g / np.maximum(den_g, 1e-3), gnd_val)
            local_gnd = cv2.resize(local_gnd_s, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            local_gnd = np.full((h, w), gnd_val, dtype=np.float32)
    else:
        local_gnd = np.full((h, w), gnd_val, dtype=np.float32)

    contrast = np.maximum(0.0, local_sky - local_gnd)
    out_mask = mask

    # 1. Recuperar ramas finas oscuras conectadas al suelo sólido (cielo -> suelo)
    foliage_thresh = local_gnd + contrast * 0.72
    cand = fringe & (contrast > 0.01) & (gray_guide <= foliage_thresh)
    if np.any(cand):
        conn_src = cv2.morphologyEx(
            ((bin_gnd > 0) | cand).astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        n_lbl, labels = cv2.connectedComponents(conn_src, connectivity=8)
        gnd_labels = np.unique(labels[bin_gnd > 0])
        lut = np.zeros(n_lbl, dtype=bool)
        lut[gnd_labels[gnd_labels > 0]] = True
        is_branch = lut[labels] & cand

        if np.any(is_branch):
            branch_alpha = np.clip((local_sky - gray_guide) / np.maximum(contrast, 1e-4), 0.0, 1.0)
            core_branch = gray_guide <= (local_gnd + contrast * 0.35)
            branch_f32 = np.where(is_branch, np.where(core_branch, 1.0, branch_alpha), 0.0).astype(np.float32)
            branch_soft = cv2.GaussianBlur(branch_f32, (3, 3), sigmaX=0.8)
            # Mantener núcleo opaco de rama fina (0.0) con antialiasing suave hacia fuera
            branch_cover = np.maximum(branch_f32, branch_soft)
            out_mask = np.clip(np.minimum(out_mask, 1.0 - branch_cover), 0.0, 1.0).astype(np.float32)

    # 2. Abrir bolsones/valles de cielo atrapados en el borde del suelo (suelo -> cielo)
    # Solo se aceptan píxeles 8-conexos al cielo abierto (mask > 0.85) con brillo de cielo local,
    # evitando perforar rocas o terreno iluminado aislado.
    sky_open = (out_mask > 0.85).astype(np.uint8)
    if np.any(sky_open) and not np.all(sky_open):
        reach_in = min(180, reach)
        dist_to_sky = cv2.distanceTransform(1 - sky_open, cv2.DIST_L2, 5)
        gray_sm = cv2.GaussianBlur(gray_guide, (3, 3), sigmaX=0.7)
        sky_cand = (
            (dist_to_sky > 0)
            & (dist_to_sky <= reach_in)
            & (out_mask < 0.85)
            & (contrast > 0.01)
            & (gray_sm >= local_gnd + contrast * 0.72)
        )
        if np.any(sky_cand):
            n_lbl_s, labels_s = cv2.connectedComponents(
                ((sky_open > 0) | sky_cand).astype(np.uint8), connectivity=8
            )
            sky_labels = np.unique(labels_s[sky_open > 0])
            lut_s = np.zeros(n_lbl_s, dtype=bool)
            lut_s[sky_labels[sky_labels > 0]] = True
            is_sky_pocket = lut_s[labels_s] & sky_cand
            if np.any(is_sky_pocket):
                pocket_alpha = np.clip((gray_sm - local_gnd) / np.maximum(contrast, 1e-4), 0.0, 1.0)
                core_sky = gray_sm >= (local_gnd + contrast * 0.88)
                pocket_f32 = np.where(is_sky_pocket, np.where(core_sky, 1.0, pocket_alpha), 0.0).astype(np.float32)
                pocket_soft = cv2.GaussianBlur(pocket_f32, (3, 3), sigmaX=0.8)
                pocket_cover = np.maximum(pocket_f32, pocket_soft)
                out_mask = np.clip(np.maximum(out_mask, pocket_cover), 0.0, 1.0).astype(np.float32)

    return out_mask


def detect_sky_mask_algorithmic(
    image_rgb: np.ndarray,
    feather_radius: int = 7
) -> np.ndarray:
    """
    Fallback algorítmico matemático de alta velocidad (cuando no hay modelo IA disponible).
    Atenúa estrellas mediante apertura morfológica y extrae el perfil de horizonte por
    gradiente vertical y umbralización adaptativa, refinado con Filtro Guiado.
    """
    if image_rgb.dtype == np.uint8:
        rgb_f = image_rgb.astype(np.float32) / 255.0
    else:
        rgb_f = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)

    if rgb_f.ndim == 3:
        gray = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb_f.copy()

    h, w = gray.shape[:2]

    # 1. Supresión de estrellas (apertura morfológica con elipse de 7x7)
    k_star = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    gray_nostars = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k_star)

    # 2. Análisis vertical de transición cielo/suelo
    # El cielo nocturno (con estrellas/airglow/polución) tiene mayor luminancia media que el suelo en sombra
    gray_8u = (np.clip(gray_nostars, 0.0, 1.0) * 255.0).astype(np.uint8)
    
    # Umbral de Otsu adaptativo sobre imagen sin estrellas
    otsu_val, _ = cv2.threshold(gray_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coarse_sky = (gray_8u > otsu_val).astype(np.float32)

    # Verificación de orientación: en fotografía de paisaje el cielo está arriba
    top_mean = float(coarse_sky[:h // 4, :].mean())
    bot_mean = float(coarse_sky[3 * h // 4:, :].mean())
    if bot_mean > top_mean:
        # Invertir si por iluminación local el suelo quedó blanco
        coarse_sky = 1.0 - coarse_sky

    # 3. Refinado con Filtro Guiado
    r_guide = max(5, int(feather_radius * 2))
    refined = fast_guided_filter(gray, coarse_sky, radius=r_guide, eps=1e-3)
    refined = _recover_fine_foliage(refined, gray)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def auto_detect_sky_mask(
    image_rgb: np.ndarray,
    feather_radius: int = 7,
    threshold: float = 0.5,
    force_algorithmic: bool = False
) -> Tuple[np.ndarray, str]:
    """
    Función de alto nivel para detección automática en 1 clic.
    Intenta ejecutar la red neuronal ONNX y, si no está disponible o falla,
    hace fallback automático al algoritmo fotométrico de gradientes.
    
    Retorna:
        Tuple[np.ndarray, str]: (mascara_float32, nombre_del_metodo_utilizado)
    """
    t_start = time.perf_counter()
    if not force_algorithmic and is_ai_model_available():
        try:
            mask = detect_sky_mask_ai(
                image_rgb, 
                feather_radius=feather_radius, 
                threshold=threshold
            )
            elapsed = time.perf_counter() - t_start
            return mask, f"IA U²-Net ({elapsed:.2f}s)"
        except Exception as e:
            # Fallback en caso de error imprevisto en tiempo de inferencia
            pass

    mask = detect_sky_mask_algorithmic(image_rgb, feather_radius=feather_radius)
    elapsed = time.perf_counter() - t_start
    return mask, f"Algorítmico ({elapsed:.2f}s)"
