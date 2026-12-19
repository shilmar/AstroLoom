"""Fusión HDR lineal, estirado Asinh, balance coronal y gradiente crepuscular."""
from typing import List, Optional, Tuple

import astroloom_rs
import cv2
import numpy as np

HAS_RUST = True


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

    # 1. Mapa de distancias radiales respecto al centro del eclipse (broadcast 1D sin mallas 2D)
    y_1d = np.arange(h, dtype=np.float32)[:, None]
    x_1d = np.arange(w, dtype=np.float32)[None, :]
    r_map = np.hypot(x_1d - np.float32(center_x), y_1d - np.float32(center_y))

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

    # 3. Coordenadas normalizadas 1D en [-1, 1] (sin construir A_full ni mallas float64)
    u_1d = ((x_1d - np.float32(w * 0.5)) / np.float32(w * 0.5)).astype(np.float32)
    v_1d = ((y_1d - np.float32(h * 0.5)) / np.float32(h * 0.5)).astype(np.float32)
    vy, vx = np.nonzero(valid_sky)
    u_sub = u_1d[0, vx]
    v_sub = v_1d[vy, 0]
    ones = np.ones_like(u_sub)

    if degree >= 2:
        A_sub = np.column_stack([ones, u_sub, v_sub, u_sub ** 2, v_sub ** 2, u_sub * v_sub]).astype(np.float64)
        u_1d_sq = u_1d * u_1d
        v_1d_sq = v_1d * v_1d
    else:
        A_sub = np.column_stack([ones, u_sub, v_sub]).astype(np.float64)

    result = img.copy()

    # 4. Ajuste y sustracción por canal manteniendo el nivel medio
    channels = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    for c_idx, ch in enumerate(channels):
        y_sub = ch[valid_sky].astype(np.float64)
        try:
            coeffs, _, _, _ = np.linalg.lstsq(A_sub, y_sub, rcond=None)
            if robust and len(y_sub) > 60:
                res = y_sub - A_sub @ coeffs
                med_res = np.median(res)
                mad_res = 1.4826 * np.median(np.abs(res - med_res))
                inliers = np.abs(res - med_res) <= (2.5 * max(mad_res, 1e-5))
                if np.sum(inliers) >= 30:
                    coeffs, _, _, _ = np.linalg.lstsq(A_sub[inliers], y_sub[inliers], rcond=None)

            if degree >= 2:
                c0, c1, c2, c3, c4, c5 = (np.float32(val) for val in coeffs)
                surf_full = (c0 + c1 * u_1d + c3 * u_1d_sq) + (c2 * v_1d + c4 * v_1d_sq) + (c5 * v_1d) * u_1d
            else:
                c0, c1, c2 = (np.float32(val) for val in coeffs)
                surf_full = (c0 + c1 * u_1d) + c2 * v_1d
            mean_bg = float(np.median(surf_full[valid_sky]))
            tilt = surf_full - np.float32(mean_bg)

            sub_ch = ch - tilt
            clipped = (np.clip(sub_ch, 0.0, 1.0) if clip_upper else np.maximum(sub_ch, 0.0)).astype(np.float32)
            if img.ndim == 2:
                result = clipped
            else:
                result[..., c_idx] = clipped
        except Exception:
            pass

    return result


def compute_frame_gain_fields(
    images: List[np.ndarray],
    exposures_s: List[float],
    bg_pedestals: Optional[List[List[float]]] = None,
    saturation_threshold: float = 0.90,
    noise_floor: float = 0.015,
    lunar_mask_params: Optional[Tuple[float, float, float]] = None,
    valid_mask: Optional[np.ndarray] = None,
    cell_px: int = 16,
    smooth_px: float = 48.0,
) -> List[np.ndarray]:
    """
    Igualación fotométrica entre exposiciones en celdas de 16 px suavizadas a 48 px (AEL 1.6.0 `match_frames`).
    Calcula la mediana de cada celda antes de comprobar el umbral de ruido para evitar el sesgo
    positivo en tomas cortas, con fallback a factor escalar en tomas demasiado débiles.
    """
    n = len(images)
    if n < 2:
        return [np.ones((1, 1), dtype=np.float32) for _ in range(n)]

    h, w = images[0].shape[:2]
    c_px = max(2, min(int(cell_px), h // 2, w // 2)) if min(h, w) >= 8 else 1
    gh, gw = max(1, h // c_px), max(1, w // c_px)
    hc, wc = gh * c_px, gw * c_px

    sat_lo = max(0.40, float(saturation_threshold) - 0.20)
    sig_threshold = max(float(noise_floor) * 2.0, 1e-4)

    base_cell_valid = np.ones((gh, gw), dtype=bool)
    if valid_mask is not None:
        vm = valid_mask[:hc, :wc].reshape(gh, c_px, gw, c_px)
        base_cell_valid &= np.all(vm, axis=(1, 3))
    if lunar_mask_params is not None:
        mcx, mcy, mr = lunar_mask_params
        cy_c = (np.arange(gh, dtype=np.float32) + 0.5) * c_px - float(mcy)
        cx_c = (np.arange(gw, dtype=np.float32) + 0.5) * c_px - float(mcx)
        r_cell = np.hypot(cx_c[None, :], cy_c[:, None])
        base_cell_valid &= (r_cell >= float(mr) * 1.05)

    cell_meds: List[np.ndarray] = []
    cell_maxs: List[np.ndarray] = []
    cell_fluxes: List[np.ndarray] = []
    cell_weights: List[np.ndarray] = []
    usable_list: List[np.ndarray] = []

    for i, img in enumerate(images):
        t = max(float(exposures_s[i]), 1e-6)
        if img.ndim == 3:
            bg = bg_pedestals[i] if (bg_pedestals and i < len(bg_pedestals)) else [0.0, 0.0, 0.0]
            bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
            lum = 0.2126 * img[:hc, :wc, 0] + 0.7152 * img[:hc, :wc, 1] + 0.0722 * img[:hc, :wc, 2]
            max_ch = np.max(img[:hc, :wc, :], axis=2)
        else:
            bg_lum = bg_pedestals[i][0] if (bg_pedestals and i < len(bg_pedestals)) else 0.0
            lum = img[:hc, :wc]
            max_ch = lum

        clean_lum = np.maximum(lum - float(bg_lum), 0.0).astype(np.float32)
        c_med = np.median(clean_lum.reshape(gh, c_px, gw, c_px), axis=(1, 3)).astype(np.float32)
        c_max = np.max(max_ch.reshape(gh, c_px, gw, c_px), axis=(1, 3)).astype(np.float32)

        # El umbral de ruido se aplica DESPUÉS de la mediana de celda (fix AEL 1.6.0)
        usable = base_cell_valid & (c_med > sig_threshold) & (c_max < sat_lo)
        flux = c_med / t
        w_snr = np.clip((c_med - sig_threshold) / max(sig_threshold * 2.0, 1e-4), 0.05, 1.0)
        w_sat = 1.0 - _smoothstep(c_max, sat_lo * 0.85, sat_lo)
        w = np.where(usable, w_snr * np.maximum(w_sat, 0.05), 0.0).astype(np.float64)

        cell_meds.append(c_med)
        cell_maxs.append(c_max)
        cell_fluxes.append(flux)
        cell_weights.append(w)
        usable_list.append(usable)

    sum_fw = np.zeros((gh, gw), dtype=np.float64)
    sum_w = np.zeros((gh, gw), dtype=np.float64)
    for flux, w in zip(cell_fluxes, cell_weights):
        sum_fw += flux.astype(np.float64) * w
        sum_w += w

    ref_flux = np.where(sum_w > 1e-8, sum_fw / np.maximum(sum_w, 1e-8), 0.0)
    sigma_cell = max(float(smooth_px) / float(c_px), 0.8)

    fields: List[np.ndarray] = []
    frame_medians: List[float] = []
    for i in range(n):
        usable = usable_list[i] & (ref_flux > 1e-8)
        n_usable = int(np.sum(usable))
        if n_usable < 3:
            fields.append(np.ones((gh, gw), dtype=np.float32))
            frame_medians.append(1.0)
            continue

        ratio = np.where(usable, cell_fluxes[i] / np.maximum(ref_flux, 1e-8), 1.0)
        ratio = np.clip(ratio, 0.5, 2.0).astype(np.float32)
        scalar_med = float(np.median(ratio[usable]))
        frame_medians.append(scalar_med)

        if n_usable >= 16 and min(gh, gw) >= 4:
            num_g = cv2.GaussianBlur(np.where(usable, ratio, 0.0).astype(np.float32), (0, 0), sigma_cell)
            den_g = cv2.GaussianBlur(usable.astype(np.float32), (0, 0), sigma_cell)
            field = np.where(den_g > 0.05, num_g / np.maximum(den_g, 1e-4), scalar_med).astype(np.float32)
        else:
            field = np.full((gh, gw), scalar_med, dtype=np.float32)

        fields.append(np.clip(field, 0.5, 2.0).astype(np.float32))

    global_anchor = float(np.median(frame_medians)) if frame_medians else 1.0
    if global_anchor > 1e-4:
        fields = [np.clip(f / global_anchor, 0.5, 2.0).astype(np.float32) for f in fields]

    return fields


def _merge_mertens_float32(images: List[np.ndarray]) -> np.ndarray:
    """
    Fusión de exposición multiescala Mertens-Kautz-Van Reeth (2007) en float32 nativo.
    Preserva la precisión completa de 16/32 bits en sombras profundas (umbra lunar)
    sin truncar a uint8 como exige cv2.createMergeMertens.
    """
    norm_imgs: List[np.ndarray] = []
    for img in images:
        if img.dtype == np.uint8:
            f = img.astype(np.float32) * np.float32(1.0 / 255.0)
        elif img.dtype == np.uint16:
            f = img.astype(np.float32) * np.float32(1.0 / 65535.0)
        else:
            f = np.asarray(img, dtype=np.float32)
            max_v = float(np.nanmax(f)) if f.size > 0 else 1.0
            if max_v > 255.0 and max_v <= 65535.0:
                f = f * np.float32(1.0 / 65535.0)
            elif max_v > 1.05 and max_v <= 255.0:
                f = f * np.float32(1.0 / 255.0)
            f = np.clip(np.nan_to_num(f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        norm_imgs.append(np.ascontiguousarray(f, dtype=np.float32))

    if len(norm_imgs) == 1:
        return norm_imgs[0]

    h, w = norm_imgs[0].shape[:2]
    is_rgb = norm_imgs[0].ndim == 3
    inv_2sigma2 = np.float32(-1.0 / (2.0 * 0.2 * 0.2))

    weights: List[np.ndarray] = []
    w_sum = np.zeros((h, w), dtype=np.float32)
    for f in norm_imgs:
        if is_rgb:
            gray = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
            sat = np.std(f, axis=2, dtype=np.float32)
            diff = f - np.float32(0.5)
            exp_w = np.exp(np.sum(diff * diff, axis=2) * inv_2sigma2)
        else:
            gray = f
            sat = np.ones((h, w), dtype=np.float32)
            diff = f - np.float32(0.5)
            exp_w = np.exp((diff * diff) * inv_2sigma2)

        contrast = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=1))
        wk = (contrast * sat * exp_w).astype(np.float32) + np.float32(1e-12)
        weights.append(wk)
        w_sum += wk

    inv_w_sum = np.float32(1.0) / np.maximum(w_sum, np.float32(1e-12))
    for i in range(len(weights)):
        weights[i] *= inv_w_sum

    min_dim = min(h, w)
    n_levels = max(1, min(8, int(np.floor(np.log2(max(min_dim, 2)))) - 2))

    blended_pyr: Optional[List[np.ndarray]] = None
    for f, wk in zip(norm_imgs, weights):
        gp_img = [f]
        gp_w = [wk]
        for _ in range(1, n_levels):
            gp_img.append(cv2.pyrDown(gp_img[-1]))
            gp_w.append(cv2.pyrDown(gp_w[-1]))

        lp_img: List[np.ndarray] = []
        for lvl in range(n_levels - 1):
            lh, lw = gp_img[lvl].shape[:2]
            up = cv2.pyrUp(gp_img[lvl + 1], dstsize=(lw, lh))
            lp_img.append(gp_img[lvl] - up)
        lp_img.append(gp_img[-1])

        if blended_pyr is None:
            blended_pyr = [
                (lp_img[lvl] * (gp_w[lvl][..., None] if is_rgb else gp_w[lvl])).astype(np.float32)
                for lvl in range(n_levels)
            ]
        else:
            for lvl in range(n_levels):
                blended_pyr[lvl] += lp_img[lvl] * (gp_w[lvl][..., None] if is_rgb else gp_w[lvl])

    fused = blended_pyr[-1]
    for lvl in range(n_levels - 2, -1, -1):
        lh, lw = blended_pyr[lvl].shape[:2]
        fused = blended_pyr[lvl] + cv2.pyrUp(fused, dstsize=(lw, lh))

    return np.clip(fused, 0.0, 1.0).astype(np.float32)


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
    clip_highlights: bool = True,
    valid_mask: Optional[np.ndarray] = None,
    match_frames: bool = True,
    reject_hot_pixels: bool = True,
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
        fused = _merge_mertens_float32(images)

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
            if valid_mask is not None and valid_mask.shape == img.shape[:2] and np.any(valid_mask):
                sample = img[valid_mask]
                if img.ndim == 3:
                    bg_pedestals.append(np.percentile(sample, 0.5, axis=0).astype(np.float32).tolist())
                else:
                    bg_pedestals.append([float(np.percentile(sample, 0.5))])
            else:
                if img.ndim == 3:
                    bg_pedestals.append(np.percentile(img, 0.5, axis=(0, 1)).astype(np.float32).tolist())
                else:
                    bg_pedestals.append([float(np.percentile(img, 0.5))])

    valid_mask_c = np.ascontiguousarray(valid_mask, dtype=bool) if valid_mask is not None else None
    gain_fields = None
    if match_frames and len(sorted_images) >= 2:
        gain_fields = compute_frame_gain_fields(
            sorted_images,
            sorted_exp,
            bg_pedestals=bg_pedestals if subtract_sky else None,
            saturation_threshold=float(saturation_threshold),
            noise_floor=float(noise_floor),
            lunar_mask_params=lunar_mask_params,
            valid_mask=valid_mask_c,
        )

    hdr_norm = astroloom_rs.fuse_hdr_bracketing_solar_rs(
        sorted_images,
        sorted_exp,
        float(saturation_threshold),
        float(noise_floor),
        lunar_mask_params,
        bool(gradual_handover),
        bg_pedestals if subtract_sky else None,
        bool(clip_highlights),
        valid_mask_c,
        gain_fields,
        bool(reject_hot_pixels),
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
