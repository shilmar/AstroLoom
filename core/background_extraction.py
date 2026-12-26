# core/background_extraction.py
"""
Módulo de Extracción de Gradientes de Fondo por Muestreo Interactivo (DBE / RBF).
Permite modelar y sustraer gradientes espaciales complejos de polución lumínica mediante
interpolación multiescala 2D con Radial Basis Functions (RBF), preservando estructuras astronómicas
y excluyendo el suelo terrestre mediante máscaras de horizonte.
"""
from typing import Optional, List, Tuple, Dict
import cv2
import numpy as np
import astroloom_rs

HAS_RUST = True


def _effective_abe_box_size(h: int, w: int, box_size: int) -> int:
    """Escala la caja de muestreo a la resolución sin exceder 1/5 del lado menor."""
    short_side = max(1, min(h, w))
    scaled = int(round(short_side * 0.035))
    cap = max(9, short_side // 5)
    return int(min(cap, max(min(box_size, cap), min(81, max(25, scaled)))))


def _sample_patch_background(
    patch_rgb: np.ndarray,
    patch_mask: Optional[np.ndarray] = None,
    min_sky_fraction: float = 0.75,
    min_pixels: int = 9,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """
    Estima el fondo RGB de un parche mediante mediana con kappa-sigma clipping
    iterativo (rechaza estrellas sin el sesgo descendente de P25) y calcula
    su dispersión estructural (MAD) tras eliminar pendiente lineal local.

    Retorna (rgb_med, detrended_mad_norm, lum_med) o None si el parche no es válido.
    """
    ph, pw = patch_rgb.shape[:2]
    if ph == 0 or pw == 0:
        return None

    # Submuestreo ligero en parches grandes (>45 px) para mantener <20 ms en 60 MP
    if ph > 45 and pw > 45:
        patch_rgb = patch_rgb[::2, ::2]
        if patch_mask is not None:
            patch_mask = patch_mask[::2, ::2]
        ph, pw = patch_rgb.shape[:2]

    lum_2d = (
        0.2126 * patch_rgb[..., 0]
        + 0.7152 * patch_rgb[..., 1]
        + 0.0722 * patch_rgb[..., 2]
    ).astype(np.float32)

    if patch_mask is not None:
        sky_bool = patch_mask >= 0.5
        if float(np.mean(sky_bool)) < min_sky_fraction:
            return None
        px = patch_rgb[sky_bool]
        lum = lum_2d[sky_bool]
    else:
        sky_bool = None
        px = patch_rgb.reshape(-1, 3)
        lum = lum_2d.reshape(-1)

    if len(lum) < min_pixels:
        return None

    # Kappa-sigma clipping iterativo sobre luminancia (estricto por arriba para estrellas)
    keep = np.ones(len(lum), dtype=bool)
    for _ in range(2):
        l_sub = lum[keep]
        if len(l_sub) < min_pixels:
            break
        med = float(np.median(l_sub))
        mad = float(np.median(np.abs(l_sub - med))) * 1.4826
        sigma = max(mad, 1e-5)
        new_keep = (lum <= med + 2.0 * sigma) & (lum >= med - 3.0 * sigma)
        if int(new_keep.sum()) < min_pixels:
            break
        keep = new_keep

    px_clean = px[keep]
    rgb_med = np.median(px_clean, axis=0).astype(np.float64)
    lum_med = float(0.2126 * rgb_med[0] + 0.7152 * rgb_med[1] + 0.0722 * rgb_med[2])

    # Quitar pendiente plana local para no confundir el gradiente de una cúpula de LP con textura galáctica
    yy, xx = np.mgrid[:ph, :pw]
    if sky_bool is not None:
        xf = xx[sky_bool][keep].astype(np.float32)
        yf = yy[sky_bool][keep].astype(np.float32)
    else:
        xf = xx.reshape(-1)[keep].astype(np.float32)
        yf = yy.reshape(-1)[keep].astype(np.float32)
    lf = lum[keep]

    if len(lf) >= 12:
        xc = xf - float(np.mean(xf))
        yc = yf - float(np.mean(yf))
        lc = lf - float(np.mean(lf))
        dx2 = float(np.dot(xc, xc))
        dy2 = float(np.dot(yc, yc))
        bx = float(np.dot(xc, lc)) / dx2 if dx2 > 1e-6 else 0.0
        by = float(np.dot(yc, lc)) / dy2 if dy2 > 1e-6 else 0.0
        res = lc - bx * xc - by * yc
        mad_detrend = float(np.median(np.abs(res - np.median(res)))) * 1.4826
    else:
        mad_detrend = float(np.median(np.abs(lf - np.median(lf)))) * 1.4826

    # Sin dividir por sqrt(I): la Vía Láctea brillante tiene más estructura y debe conservar su MAD alta
    return rgb_med, mad_detrend, lum_med


def generate_sky_sample_points(
    h: int,
    w: int,
    sky_mask: Optional[np.ndarray] = None,
    grid_cols: int = 12,
    grid_rows: int = 9,
    img_rgb: Optional[np.ndarray] = None,
    box_size: int = 25,
    margin_ratio: float = 0.04,
    max_luminance_percentile: float = 98.0,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Tuple[float, float]]:
    """
    Genera automáticamente puntos de muestreo en cielo limpio, excluyendo suelo,
    estrellas, Vía Láctea y nebulosas mediante:
      1) Filtrado directo de máscara por parche (sin erosión gruesa en miniatura).
      2) Rechazo de estructura/varianza local (MAD sin pendiente lineal, anclado al P30).
      3) Sigma-clipping espacial iterativo y asimétrico respecto a una superficie TPS suave.

    Retorna una lista de coordenadas normalizadas (nx, ny) en rango [0.0, 1.0].
    """
    cols = max(3, int(grid_cols))
    rows = max(3, int(grid_rows))

    # Modo sin imagen: solo rejilla filtrada por sky_mask
    if img_rgb is None or img_rgb.size == 0:
        xs = np.linspace(margin_ratio, 1.0 - margin_ratio, cols, dtype=np.float32)
        ys = np.linspace(margin_ratio, 1.0 - margin_ratio, rows, dtype=np.float32)
        m_eval = None
        if sky_mask is not None:
            m_eval = np.squeeze(sky_mask).astype(np.float32)
            if m_eval.shape[:2] != (h, w):
                m_eval = cv2.resize(m_eval, (w, h), interpolation=cv2.INTER_NEAREST)
        half = max(2, min(box_size // 2, max(2, min(h, w) // 10)))
        pts: List[Tuple[float, float]] = []
        for ny in ys:
            for nx in xs:
                if m_eval is not None:
                    px = int(np.clip(round(float(nx) * (w - 1)), 0, w - 1))
                    py = int(np.clip(round(float(ny) * (h - 1)), 0, h - 1))
                    if m_eval[py, px] < 0.5:
                        continue
                    x1, x2 = max(0, px - half), min(w, px + half + 1)
                    y1, y2 = max(0, py - half), min(h, py + half + 1)
                    if float(np.mean(m_eval[y1:y2, x1:x2] >= 0.5)) < 0.85:
                        continue
                pts.append((float(nx), float(ny)))
        if stats_out is not None:
            stats_out.update({"candidates": len(pts), "kept": len(pts), "rejected_structure": 0, "rejected_spatial": 0})
        return pts

    # Usar dimensiones reales de img_rgb (puede ser preview_proxy de menor resolución)
    ih, iw = img_rgb.shape[:2]
    eff_box = _effective_abe_box_size(ih, iw, box_size)
    half = max(2, eff_box // 2)
    eff_margin = min(0.15, max(float(margin_ratio), half / max(1.0, float(min(ih, iw)))))

    xs = np.linspace(eff_margin, 1.0 - eff_margin, cols, dtype=np.float32)
    ys = np.linspace(eff_margin, 1.0 - eff_margin, rows, dtype=np.float32)

    m_img = None
    if sky_mask is not None:
        m_img = np.squeeze(sky_mask).astype(np.float32)
        if m_img.shape[:2] != (ih, iw):
            m_img = cv2.resize(m_img, (iw, ih), interpolation=cv2.INTER_NEAREST)

    cand_pts: List[Tuple[float, float]] = []
    cand_vals: List[np.ndarray] = []
    cand_mads: List[float] = []

    for ny in ys:
        for nx in xs:
            px = int(np.clip(round(float(nx) * (iw - 1)), 0, iw - 1))
            py = int(np.clip(round(float(ny) * (ih - 1)), 0, ih - 1))
            if m_img is not None and m_img[py, px] < 0.5:
                continue

            x1, x2 = max(0, px - half), min(iw, px + half + 1)
            y1, y2 = max(0, py - half), min(ih, py + half + 1)
            pm = m_img[y1:y2, x1:x2] if m_img is not None else None

            res = _sample_patch_background(img_rgb[y1:y2, x1:x2], pm, min_sky_fraction=0.75)
            if res is None:
                continue
            rgb_med, mad_norm, lum_med = res
            if not np.isfinite(lum_med) or lum_med > 0.96:
                continue

            cand_pts.append((float(nx), float(ny)))
            cand_vals.append(rgb_med)
            cand_mads.append(mad_norm)

    n_cand = len(cand_pts)
    if n_cand < 4:
        if stats_out is not None:
            stats_out.update({"candidates": n_cand, "kept": n_cand, "rejected_structure": 0, "rejected_spatial": 0})
        return cand_pts

    pts_arr = np.array(cand_pts, dtype=np.float64)
    vals_arr = np.array(cand_vals, dtype=np.float64)
    mads_arr = np.array(cand_mads, dtype=np.float64)
    min_keep = max(8, n_cand // 4)

    # 1. Filtro de estructura/varianza local (anclado al P30 para resistir Vía Láctea extensa)
    n_rej_struct = 0
    p30_mad = float(np.percentile(mads_arr, 30))
    if len(pts_arr) >= 12:
        quiet = mads_arr[mads_arr <= float(np.percentile(mads_arr, 65))]
        spread = float(np.median(np.abs(quiet - p30_mad))) * 1.4826 if len(quiet) > 0 else 0.0
        # 2.0*p30 evita falsos rechazos por ruido de disparo en cúpulas suaves 4x más brillantes que el cenit
        thresh_mad = max(p30_mad + 3.0 * max(spread, 1e-4), p30_mad * 2.0 + 1e-4)
        keep_struct = mads_arr <= thresh_mad
        if int(keep_struct.sum()) >= min_keep:
            n_rej_struct = int(len(pts_arr) - keep_struct.sum())
            pts_arr = pts_arr[keep_struct]
            vals_arr = vals_arr[keep_struct]

    # 2. Sigma-clipping espacial iterativo y asimétrico sobre superficie TPS (rigidez escalada con N)
    n_rej_spatial = 0
    if len(pts_arr) >= 10:
        eval_h, eval_w = 64, 96
        for _ in range(5):
            if len(pts_arr) <= min_keep:
                break
            s_eff = 0.09 * (len(pts_arr) / 48.0)
            proxy = astroloom_rs.fit_and_eval_rbf_proxy(
                pts_arr, vals_arr, eval_h, eval_w, "thin_plate_spline", s_eff, 1.0
            )
            ix = np.clip(np.round(pts_arr[:, 0] * (eval_w - 1)).astype(int), 0, eval_w - 1)
            iy = np.clip(np.round(pts_arr[:, 1] * (eval_h - 1)).astype(int), 0, eval_h - 1)
            pred = proxy[iy, ix].astype(np.float64)

            diff = vals_arr - pred
            res_lum = 0.2126 * diff[:, 0] + 0.7152 * diff[:, 1] + 0.0722 * diff[:, 2]
            # Combinar luminancia y exceso del canal dominante (detecta nebulosas H-alpha rojas)
            res_pos = np.maximum(res_lum, np.max(diff, axis=1) * 0.8)

            med_r = float(np.median(res_pos))
            # Escala en la mitad inferior (inmune a cola positiva de nebulosas/Vía Láctea)
            lower = res_pos[res_pos <= med_r]
            sig_lo = float(np.median(med_r - lower)) * 1.4826 if len(lower) > 2 else 0.0
            lum_all = 0.2126 * vals_arr[:, 0] + 0.7152 * vals_arr[:, 1] + 0.0722 * vals_arr[:, 2]
            bg_span = float(np.percentile(lum_all, 90) - np.percentile(lum_all, 10))
            sig_eff = max(sig_lo, p30_mad * 1.5, bg_span * 0.045, 1e-4)

            inliers = (
                (res_pos <= med_r + 1.9 * sig_eff)
                & (res_lum >= float(np.median(res_lum)) - 3.5 * sig_eff)
            )
            n_in = int(inliers.sum())
            if n_in < min_keep or n_in == len(pts_arr):
                break
            n_rej_spatial += len(pts_arr) - n_in
            pts_arr = pts_arr[inliers]
            vals_arr = vals_arr[inliers]

    if stats_out is not None:
        stats_out.update({
            "candidates": n_cand,
            "kept": len(pts_arr),
            "rejected_structure": n_rej_struct,
            "rejected_spatial": n_rej_spatial,
        })

    return [(float(p[0]), float(p[1])) for p in pts_arr]


def extract_background_rbf(
    img_rgb: np.ndarray,
    sample_points: List[Tuple[float, float]],
    sky_mask: Optional[np.ndarray] = None,
    box_size: int = 25,
    mode: str = "subtraction",
    kernel: str = "multiquadric",
    smoothing: float = 0.15,
    epsilon: float = 1.0,
    eval_scale: int = 8,
    neutralize_background: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Modela el fondo del cielo mediante interpolación 2D multiescala con funciones RBF
    a partir de puntos de muestra y neutraliza el gradiente.

    Parámetros:
    - img_rgb: Imagen RGB en float32 [0.0, 1.0] (H, W, 3).
    - sample_points: Lista de coordenadas normalizadas (nx, ny) en [0.0, 1.0].
    - sky_mask: Máscara de cielo float32 [0.0, 1.0] (1=cielo, 0=suelo).
    - box_size: Tamaño de la ventana de muestreo local en píxeles.
    - mode: "subtraction" (resta de contaminación lumínica) o "division" (viñeteo/óptica).
    - kernel: Kernel RBF ("multiquadric", "thin_plate_spline", "cubic", "linear").
    - smoothing: Parámetro de regularización de curvatura (mayor suavizado previene sobreoscilaciones).
    - epsilon: Escala de forma para kernels multiquadric/gaussian.
    - eval_scale: Factor de submuestreo de la cuadrícula de interpolación para cálculo en <50ms.
    - neutralize_background: Si es True en modo sustracción, ancla el pedestal a un tono neutro
      de cielo oscuro (P20 de luminancia) para neutralizar la dominante cromática de la LP.

    Retorna:
    - corrected_img: Imagen corregida float32 [0.0, 1.0].
    - bg_model: Superficie 2D estimada del fondo (H, W, 3).
    """
    h, w = img_rgb.shape[:2]

    # Si hay menos de 4 puntos, generar rejilla automática mínima
    valid_points = [p for p in sample_points if 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0]
    if len(valid_points) < 4:
        valid_points = generate_sky_sample_points(h, w, sky_mask=sky_mask, img_rgb=img_rgb, box_size=box_size)
        if len(valid_points) < 4:
            raise ValueError("Se requieren al menos 4 puntos de ancla en el cielo para la interpolación RBF.")

    # 1. Extracción de valores de fondo por parche con kappa-sigma clipping y exclusión de suelo
    half_r = max(2, box_size // 2)
    sampled_vals: List[np.ndarray] = []
    points_kept: List[Tuple[float, float]] = []

    m_eval = None
    if sky_mask is not None:
        m_eval = np.squeeze(sky_mask).astype(np.float32)
        if m_eval.shape[:2] != (h, w):
            m_eval = cv2.resize(m_eval, (w, h), interpolation=cv2.INTER_NEAREST)

    def _collect_samples(pts_in: List[Tuple[float, float]]) -> Tuple[List[Tuple[float, float]], List[np.ndarray]]:
        kept_p: List[Tuple[float, float]] = []
        kept_v: List[np.ndarray] = []
        for nx, ny in pts_in:
            px = int(np.clip(round(nx * (w - 1)), 0, w - 1))
            py = int(np.clip(round(ny * (h - 1)), 0, h - 1))
            x1, x2 = max(0, px - half_r), min(w, px + half_r + 1)
            y1, y2 = max(0, py - half_r), min(h, py + half_r + 1)
            patch = img_rgb[y1:y2, x1:x2]
            pm = m_eval[y1:y2, x1:x2] if m_eval is not None else None
            # En DBE manual toleramos puntos cerca del horizonte siempre que haya >=4 píxeles de cielo
            res = _sample_patch_background(patch, pm, min_sky_fraction=0.05, min_pixels=4)
            if res is None:
                continue
            kept_v.append(res[0])
            kept_p.append((nx, ny))
        return kept_p, kept_v

    points_kept, sampled_vals = _collect_samples(valid_points)

    if len(points_kept) < 4:
        # Fallback de seguridad si el usuario puso puntos en el suelo
        fallback_pts = generate_sky_sample_points(h, w, sky_mask=sky_mask, img_rgb=img_rgb, box_size=box_size)
        points_kept, sampled_vals = _collect_samples(fallback_pts)
        if len(points_kept) < 4:
            raise ValueError("Se requieren al menos 4 puntos de ancla en el cielo para la interpolación RBF.")

    pts_arr = np.array(points_kept, dtype=np.float64)
    vals_arr = np.array(sampled_vals, dtype=np.float64)

    eval_h = max(24, min(180, h // max(1, eval_scale)))
    eval_w = max(24, min(240, w // max(1, eval_scale)))

    # Aceleración nativa en Rust con Rayon + Zero-Copy
    smooth_val = max(1e-3, float(smoothing))
    eps_val = max(0.01, float(epsilon)) if kernel in ("multiquadric", "gaussian", "inverse_multiquadric") else 1.0
    bg_proxy = astroloom_rs.fit_and_eval_rbf_proxy(
        pts_arr, vals_arr, eval_h, eval_w, str(kernel), smooth_val, eps_val
    )
    bg_full = cv2.resize(bg_proxy, (w, h), interpolation=cv2.INTER_CUBIC)

    is_div = (mode == "division")
    if neutralize_background and not is_div:
        lum_vals = 0.2126 * vals_arr[:, 0] + 0.7152 * vals_arr[:, 1] + 0.0722 * vals_arr[:, 2]
        ped_scalar = float(np.percentile(lum_vals, 20))
        pedestal = np.array([ped_scalar, ped_scalar, ped_scalar], dtype=np.float32)
    else:
        pedestal = np.median(vals_arr, axis=0).astype(np.float32)

    img_c = np.ascontiguousarray(img_rgb, dtype=np.float32)
    bg_c = np.ascontiguousarray(bg_full, dtype=np.float32)
    ped_c = np.ascontiguousarray(pedestal, dtype=np.float32)

    sky_m = None
    if sky_mask is not None:
        sm = np.squeeze(sky_mask).astype(np.float32)
        if sm.shape != (h, w):
            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
        sky_m = np.ascontiguousarray(sm, dtype=np.float32)

    corrected = astroloom_rs.apply_bg_model_fused(img_c, bg_c, ped_c, is_div, sky_m)
    return corrected, bg_full


def auto_extract_background_sky(
    img_rgb: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
    mode: str = "subtraction",
    grid_cols: int = 12,
    grid_rows: int = 9,
    box_size: int = 25,
    smoothing: float = 0.015,
    kernel: str = "thin_plate_spline",
    neutralize_background: bool = True,
    stats_out: Optional[Dict[str, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracción de fondo automática (ABE 1-Clic) para cielo nocturno y astropaisaje.
    Genera automáticamente muestras en cielo limpio excluyendo estrellas, Vía Láctea,
    nebulosas y suelo, y ajusta una superficie TPS suave neutralizando el gradiente.
    """
    if img_rgb is None or img_rgb.size == 0:
        raise ValueError("img_rgb no puede ser nulo o vacío")

    h, w = img_rgb.shape[:2]
    eff_box = _effective_abe_box_size(h, w, box_size)
    pts = generate_sky_sample_points(
        h=h,
        w=w,
        sky_mask=sky_mask,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        img_rgb=img_rgb,
        box_size=eff_box,
        stats_out=stats_out,
    )

    if len(pts) < 4:
        raise ValueError("No se encontraron suficientes puntos de muestreo en el cielo para ABE.")

    corrected, bg_model = extract_background_rbf(
        img_rgb=img_rgb,
        sample_points=pts,
        sky_mask=sky_mask,
        box_size=eff_box,
        mode=mode,
        kernel=kernel,
        smoothing=smoothing,
        neutralize_background=(neutralize_background and mode != "division"),
    )
    return corrected, bg_model
