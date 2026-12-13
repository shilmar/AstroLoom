"""Fusión HDR lineal, estirado Asinh, balance coronal y gradiente crepuscular."""
import os
import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import astroloom_rs
import cv2
import numpy as np
from PIL import ExifTags, Image

HAS_RUST = True
from core.eclipse.disk_align import align_eclipse_bracketing


def _smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    """Función de interpolación hermítica cúbica suave en [edge0, edge1]."""
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_asinh_stretch(
    image: np.ndarray,
    stretch_factor: float = 30.0,
    black_point: float = 0.0,
    shoulder_threshold: float = 0.70,
    highlight_ceiling: float = 1.0,
    white_point: float = 1.0,
    color_preserve: float = 0.0
) -> np.ndarray:
    """
    Estirado de arco seno hiperbólico (asinh) con hombro suave de altas luces (soft highlight shoulder).
    Soporta punto blanco extendido (white_point > 1.0) y preservación cromática Lupton (color_preserve en [0, 1])
    para mantener el detalle y el color H-alfa de protuberancias solares incluso con estirados altos.
    """
    img = np.ascontiguousarray(image, dtype=np.float32)
    wp = max(float(white_point), 1.0)
    cp = float(np.clip(color_preserve, 0.0, 1.0))
    return np.asarray(astroloom_rs.apply_asinh_stretch_rs(
        img,
        float(stretch_factor),
        float(black_point),
        float(shoulder_threshold),
        float(highlight_ceiling),
        wp,
        cp
    ), dtype=np.float32)


def balance_coronal_white_balance(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    ring_range: Tuple[float, float] = (1.2, 1.8),
    clip_upper: bool = True
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Neutraliza el balance de blancos de la corona solar estimando la mediana de color
    en el anillo coronal medio (1.2 - 1.8 R), eliminando dominantes cálidas o del cielo crepuscular.
    """
    img = np.ascontiguousarray(image, dtype=np.float32)
    bal, gains = astroloom_rs.balance_coronal_white_balance_rs(
        img,
        float(center_x),
        float(center_y),
        float(radius),
        float(ring_range[0]),
        float(ring_range[1]),
        bool(clip_upper)
    )
    return np.asarray(bal, dtype=np.float32), (float(gains[0]), float(gains[1]), float(gains[2]))


def balance_coronal_thermal_dual(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    corona_warmth: float = 0.0,
    sky_temp: float = 0.0,
    transition_range: Tuple[float, float] = (1.5, 4.0),
    clip_upper: bool = True
) -> np.ndarray:
    """
    Ajuste térmico lineal dual para la corona y el fondo de cielo exterior.
    - corona_warmth: [-1.0, 1.0] modula la calidez cromática de la corona (dispersión de Thomson).
      Valores > 0 confieren un tono perlado/dorado suave; < 0 un tono más frío/azulado.
    - sky_temp: [-1.0, 1.0] modula la temperatura del cielo periférico.
      Valores < 0 profundizan el azul marino crepuscular; > 0 calientan el fondo.
    - transition_range: (r_in, r_out) múltiplos del radio lunar para el traspaso gradual continuo.
    """
    if image.ndim != 3 or (abs(corona_warmth) < 1e-4 and abs(sky_temp) < 1e-4):
        return image.copy()

    img = np.ascontiguousarray(image, dtype=np.float32)
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - center_x, y - center_y)

    r_ref = max(float(radius), 1.0)
    r_norm = dist / r_ref

    r_in, r_out = float(transition_range[0]), float(transition_range[1])
    t = _smoothstep(r_norm, r_in, r_out)

    cw = float(np.clip(corona_warmth, -1.0, 1.0))
    st = float(np.clip(sky_temp, -1.0, 1.0))
    k = (1.0 - t) * cw + t * st

    # Ganancias RGB térmicas con conservación aproximada de luminancia fotométrica:
    # 0.2126 * (0.30 * k) - 0.7152 * (0.06 * k) - 0.0722 * (0.30 * k) ~ 0
    g_r = 1.0 + 0.30 * k
    g_g = 1.0 - 0.06 * k
    g_b = 1.0 - 0.30 * k

    result = np.empty_like(img)
    for c_idx, g_val in enumerate((g_r, g_g, g_b)):
        ch = img[..., c_idx] * g_val
        result[..., c_idx] = np.clip(ch, 0.0, 1.0) if clip_upper else np.maximum(ch, 0.0)

    return result.astype(np.float32)


def subtract_twilight_gradient(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    r_min_factor: float = 6.0,
    degree: int = 1,
    robust: bool = True,
    clip_upper: bool = True
) -> np.ndarray:
    """
    Modela y sustrae el plano o gradiente crepuscular 2D en el cielo exterior
    fuera de la corona activa (distancia >= r_min_factor * radius).

    Ajusta una superficie polinómica de grado 1 (plano inclinado 2D) o 2 en
    espacio lineal fotométrico por mínimos cuadrados o regresión robusta,
    sustrayendo la inclinación lumínica sin alterar el nivel medio del fondo.
    """
    if image is None:
        return image

    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape[:2]

    # 1. Mapa de distancias radiales respecto al centro del eclipse
    y_coords, x_coords = np.indices((h, w), dtype=np.float32)
    dx = x_coords - float(center_x)
    dy = y_coords - float(center_y)
    r_map = np.sqrt(dx * dx + dy * dy)

    r_ref = max(float(radius), 1.0)
    r_cut = r_ref * max(float(r_min_factor), 1.2)

    sky_mask = (r_map >= r_cut)
    if np.sum(sky_mask) < 200:
        r_cut = float(np.percentile(r_map, 85.0))
        sky_mask = (r_map >= r_cut)
        if np.sum(sky_mask) < 100:
            return img.copy()

    # 2. Filtrado de muestras para evitar estrellas hiperbrillantes
    if img.ndim == 3:
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    else:
        lum = img

    sky_lum = lum[sky_mask]
    p_lo = float(np.percentile(sky_lum, 1.0))
    p_hi = float(np.percentile(sky_lum, 97.0))
    valid_sky = sky_mask & (lum >= p_lo) & (lum <= p_hi)
    if np.sum(valid_sky) < 50:
        valid_sky = sky_mask

    # 3. Matriz de diseño polinómica 2D normalizada en [-1, 1]
    u = ((x_coords - (w * 0.5)) / (w * 0.5)).astype(np.float32)
    v = ((y_coords - (h * 0.5)) / (h * 0.5)).astype(np.float32)

    u_sub = u[valid_sky]
    v_sub = v[valid_sky]
    ones = np.ones_like(u_sub)

    if degree >= 2:
        A_sub = np.column_stack([ones, u_sub, v_sub, u_sub ** 2, v_sub ** 2, u_sub * v_sub])
        A_full = np.column_stack([
            np.ones(h * w, dtype=np.float32),
            u.ravel(), v.ravel(),
            (u ** 2).ravel(), (v ** 2).ravel(), (u * v).ravel()
        ])
    else:
        A_sub = np.column_stack([ones, u_sub, v_sub])
        A_full = np.column_stack([
            np.ones(h * w, dtype=np.float32),
            u.ravel(), v.ravel()
        ])

    result = img.copy()

    # 4. Ajuste y sustracción por canal manteniendo el nivel medio
    channels = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    for c_idx, ch in enumerate(channels):
        y_sub = ch[valid_sky].astype(np.float64)
        try:
            coeffs, _, _, _ = np.linalg.lstsq(A_sub.astype(np.float64), y_sub, rcond=None)
            if robust and len(y_sub) > 60:
                res = y_sub - A_sub.astype(np.float64) @ coeffs
                med_res = np.median(res)
                mad_res = 1.4826 * np.median(np.abs(res - med_res))
                inliers = np.abs(res - med_res) <= (2.5 * max(mad_res, 1e-5))
                if np.sum(inliers) >= 30:
                    coeffs, _, _, _ = np.linalg.lstsq(A_sub[inliers].astype(np.float64), y_sub[inliers], rcond=None)

            surf_full = (A_full.astype(np.float64) @ coeffs).reshape(h, w).astype(np.float32)
            mean_bg = float(np.median(surf_full[valid_sky]))
            tilt = surf_full - mean_bg

            sub_ch = ch - tilt
            clipped = (np.clip(sub_ch, 0.0, 1.0) if clip_upper else np.maximum(sub_ch, 0.0)).astype(np.float32)
            if img.ndim == 2:
                result = clipped
            else:
                result[..., c_idx] = clipped
        except Exception:
            pass

    return result


def fuse_hdr_bracketing(
    images: List[np.ndarray],
    exposures_s: List[float],
    saturation_threshold: float = 0.90,
    noise_floor: float = 0.015,
    asinh_stretch: float = 0.0,
    mode: str = "solar",
    lunar_mask_params: Optional[Tuple[float, float, float]] = None,
    subtract_sky: bool = True,
    auto_wb_corona: bool = True,
    gradual_handover: bool = True,
    corona_warmth: float = 0.0,
    sky_temp: float = 0.0,
    equalize_sky_gradient: bool = False,
    clip_highlights: bool = True
) -> np.ndarray:
    """
    Fusión de alto rango dinámico (HDR) para tomas de bracketing de eclipses.
    - Modo solar: Fusión lineal fotométrica con pesos unificados en luminancia (inmune a
      aberración cromática en saturación), sustracción de pedestal de cielo por fotograma
      y protección de disco lunar frente a dispersión de tomas largas.
    - Modo lunar: Fusión por exposición multiescala (Mertens-Kautz-Van Reeth),
      óptima para el contraste extremo entre la zona iluminada y la umbra rojiza.
    """
    if not images or len(images) != len(exposures_s):
        raise ValueError("La lista de imágenes y tiempos de exposición debe ser consistente.")

    if mode == "lunar":
        imgs_for_mertens = []
        for img in images:
            if img.dtype == np.uint8:
                c_img = img
            else:
                max_v = float(img.max()) if img.size > 0 else 1.0
                if max_v <= 1.05:
                    c_img = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    c_img = np.clip(img, 0.0, 255.0).astype(np.uint8)
            imgs_for_mertens.append(c_img)

        mertens = cv2.createMergeMertens(
            contrast_weight=1.0,
            saturation_weight=1.0,
            exposure_weight=1.0
        )
        fused = mertens.process(imgs_for_mertens)
        fused = np.clip(fused, 0.0, 1.0).astype(np.float32)

        if asinh_stretch > 1.0:
            fused = apply_asinh_stretch(fused, stretch_factor=asinh_stretch)

        return fused

    order = np.argsort(exposures_s)
    sorted_images = [np.asarray(images[i], dtype=np.float32) for i in order]
    sorted_exp = [float(exposures_s[i]) for i in order]

    # Pre-calcular pedestales de cielo si procede
    bg_pedestals = []
    if subtract_sky:
        for img in sorted_images:
            if img.ndim == 3:
                bg_pedestals.append(np.percentile(img, 0.5, axis=(0, 1)).astype(np.float32).tolist())
            else:
                bg_pedestals.append([float(np.percentile(img, 0.5))])

    hdr_norm = astroloom_rs.fuse_hdr_bracketing_solar_rs(
        sorted_images,
        sorted_exp,
        float(saturation_threshold),
        float(noise_floor),
        lunar_mask_params,
        bool(gradual_handover),
        bg_pedestals if subtract_sky else None,
        bool(clip_highlights)
    )
    # Balance de blancos coronal automático (anillo 1.2 - 1.8 R) para eliminar dominantes de cielo
    if auto_wb_corona and lunar_mask_params is not None and hdr_norm.ndim == 3:
        mcx, mcy, mr = lunar_mask_params
        hdr_norm, _ = balance_coronal_white_balance(
            hdr_norm, mcx, mcy, mr, ring_range=(1.2, 1.8), clip_upper=clip_highlights
        )

    if (abs(corona_warmth) > 1e-4 or abs(sky_temp) > 1e-4) and lunar_mask_params is not None and hdr_norm.ndim == 3:
        mcx, mcy, mr = lunar_mask_params
        hdr_norm = balance_coronal_thermal_dual(
            hdr_norm, mcx, mcy, mr, corona_warmth=corona_warmth, sky_temp=sky_temp, clip_upper=clip_highlights
        )

    # Ecualización opcional de gradiente crepuscular 2D en espacio lineal antes del estirado
    if equalize_sky_gradient and lunar_mask_params is not None:
        mcx, mcy, mr = lunar_mask_params
        hdr_norm = subtract_twilight_gradient(
            hdr_norm, mcx, mcy, mr, r_min_factor=6.0, degree=1, clip_upper=clip_highlights
        )

    if asinh_stretch > 1.0:
        hdr_norm = apply_asinh_stretch(hdr_norm, stretch_factor=asinh_stretch)

    return hdr_norm
