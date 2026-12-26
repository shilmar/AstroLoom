"""
Ajuste fotométrico conjunto y viñeteado radial compartido para Panorámicas.

Resuelve en espacio logarítmico sobre los solapamientos entre paneles:
    I_i(p, c) * g_{i,c} * exp(a * r_i^2 + b * r_i^4) ≈ I_j(p, c) * g_{j,c} * exp(a * r_j^2 + b * r_j^4)

Utiliza mínimos cuadrados reponderados iterativamente (IRLS con pesos Huber y
descarte de outliers severos) para rechazar paralaje, nubes o estrellas desalineadas.
"""

from typing import List, Tuple, Sequence
import numpy as np

# Cota física de realce de esquina en log-espacio: exp(0.916) ≈ 2.5x (~1.3 EV)
_MAX_LOG_CORNER_BOOST = float(np.log(2.5))
_GAIN_MIN = 0.65
_GAIN_MAX = 1.55


def build_normalized_r2_map(height: int, width: int) -> np.ndarray:
    """Genera el mapa float32 de radio cuadrado normalizado r² ∈ [0, 1] centrado en el panel."""
    cx = width * 0.5
    cy = height * 0.5
    inv_r_max_sq = 1.0 / max(1.0, cx * cx + cy * cy)
    y = (np.arange(height, dtype=np.float32) - cy) ** 2
    x = (np.arange(width, dtype=np.float32) - cx) ** 2
    r2 = (y[:, np.newaxis] + x[np.newaxis, :]) * np.float32(inv_r_max_sq)
    return np.clip(r2, 0.0, 1.0)


def _clamp_vignette_coeffs(a: float, b: float) -> Tuple[float, float]:
    """Garantiza corrección física no negativa y acotada: 0 <= a*r² + b*r⁴ <= ln(2.5) en [0, 1]."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0, 0.0
    a = float(np.clip(a, 0.0, 0.90))
    b = float(np.clip(b, -0.30, 0.60))
    if a + b < 0.0:
        b = -a
    if a + b > _MAX_LOG_CORNER_BOOST:
        scale = _MAX_LOG_CORNER_BOOST / (a + b)
        a *= scale
        b *= scale
    return a, b


def solve_joint_photometry(
    warped_imgs: Sequence[np.ndarray],
    warped_masks: Sequence[np.ndarray],
    warped_r2: Sequence[np.ndarray],
    corners: Sequence[Tuple[int, int]],
    estimate_vignette: bool = True,
    max_samples_per_pair: int = 2500,
    min_val: float = 0.015,
    max_val: float = 0.95,
    irls_iters: int = 5,
) -> Tuple[np.ndarray, float, float]:
    """
    Estima ganancias por panel y canal RGB junto al modelo radial compartido
    log V(r) = a*r² + b*r⁴ sobre los solapamientos válidos de paneles proyectados.

    Args:
        warped_imgs: Lista de N paneles proyectados float32 RGB en [0, 1].
        warped_masks: Lista de N máscaras válidas (>0 dentro del panel).
        warped_r2: Lista de N mapas float32 de r² original proyectados al lienzo.
        corners: Lista de N esquinas (x, y) en coordenadas de lienzo.
        estimate_vignette: Si True ajusta (a, b) conjuntamente; si False fija a=b=0.
        max_samples_per_pair: Tope de píxeles muestreados por par solapado.
        min_val: Umbral inferior para evitar suelo de ruido / log(0).
        max_val: Umbral superior para excluir estrellas o altas luces saturadas.
        irls_iters: Iteraciones de mínimos cuadrados reponderados (Huber).

    Returns:
        (gains_rgb, vig_a, vig_b) donde gains_rgb tiene forma (N, 3) float32.
    """
    n = len(warped_imgs)
    identity_gains = np.ones((n, 3), dtype=np.float32)
    if n < 2:
        return identity_gains, 0.0, 0.0

    # 1. Recolectar muestras válidas por par solapado
    pairs: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    total_samples = 0

    for i in range(n):
        im_i = warped_imgs[i]
        m_i = warped_masks[i]
        r2_i = warped_r2[i]
        xi, yi = int(corners[i][0]), int(corners[i][1])
        hi, wi = im_i.shape[:2]

        for j in range(i + 1, n):
            im_j = warped_imgs[j]
            m_j = warped_masks[j]
            r2_j = warped_r2[j]
            xj, yj = int(corners[j][0]), int(corners[j][1])
            hj, wj = im_j.shape[:2]

            x1 = max(xi, xj)
            y1 = max(yi, yj)
            x2 = min(xi + wi, xj + wj)
            y2 = min(yi + hi, yj + hj)
            if x2 <= x1 or y2 <= y1:
                continue

            sub_mi = m_i[y1 - yi : y2 - yi, x1 - xi : x2 - xi]
            sub_mj = m_j[y1 - yj : y2 - yj, x1 - xj : x2 - xj]
            overlap = (sub_mi > 0) & (sub_mj > 0)
            if int(np.count_nonzero(overlap)) < 20:
                continue

            sub_i = im_i[y1 - yi : y2 - yi, x1 - xi : x2 - xi]
            sub_j = im_j[y1 - yj : y2 - yj, x1 - xj : x2 - xj]
            valid = (
                overlap
                & np.all(sub_i >= min_val, axis=2)
                & np.all(sub_i <= max_val, axis=2)
                & np.all(sub_j >= min_val, axis=2)
                & np.all(sub_j <= max_val, axis=2)
            )
            ys, xs = np.nonzero(valid)
            count = len(ys)
            if count < 20:
                continue

            if count > max_samples_per_pair:
                step = max(1, count // max_samples_per_pair)
                ys = ys[::step][:max_samples_per_pair]
                xs = xs[::step][:max_samples_per_pair]

            p_i = sub_i[ys, xs].astype(np.float64)
            p_j = sub_j[ys, xs].astype(np.float64)
            d_rgb = np.log(p_j) - np.log(p_i)

            rv_i = np.clip(r2_i[y1 - yi : y2 - yi, x1 - xi : x2 - xi][ys, xs].astype(np.float64), 0.0, 1.0)
            rv_j = np.clip(r2_j[y1 - yj : y2 - yj, x1 - xj : x2 - xj][ys, xs].astype(np.float64), 0.0, 1.0)
            dr2 = rv_i - rv_j
            dr4 = (rv_i * rv_i) - (rv_j * rv_j)

            pairs.append((i, j, d_rgb, dr2, dr4))
            total_samples += len(ys)

    if not pairs or total_samples < 20:
        return identity_gains, 0.0, 0.0

    # Solo ajustar viñeteo si existe suficiente diversidad radial en los solapamientos
    use_vig = False
    if estimate_vignette and total_samples >= 80:
        all_dr2 = np.concatenate([p[3] for p in pairs])
        if float(np.std(all_dr2)) > 0.05:
            use_vig = True

    dim = 3 * n + (2 if use_vig else 0)
    idx_a = 3 * n
    idx_b = 3 * n + 1

    theta = np.zeros(dim, dtype=np.float64)
    huber_delta = 0.08
    hard_reject = 0.60

    # 2. Resolución IRLS ensamblando directamente ecuaciones normales H (dim x dim)
    for it in range(max(1, irls_iters)):
        H = np.zeros((dim, dim), dtype=np.float64)
        rhs = np.zeros(dim, dtype=np.float64)
        total_w = 0.0

        a_cur = theta[idx_a] if use_vig else 0.0
        b_cur = theta[idx_b] if use_vig else 0.0

        for i, j, d_rgb, dr2, dr4 in pairs:
            if it == 0:
                w = np.ones(len(dr2), dtype=np.float64)
            else:
                ui = theta[3 * i : 3 * i + 3]
                uj = theta[3 * j : 3 * j + 3]
                pred = (ui - uj)[np.newaxis, :]
                if use_vig:
                    pred = pred + (a_cur * dr2 + b_cur * dr4)[:, np.newaxis]
                res_px = np.max(np.abs(pred - d_rgb), axis=1)
                w = np.where(res_px <= huber_delta, 1.0, huber_delta / np.maximum(res_px, 1e-8))
                w = np.where(res_px > hard_reject, 0.0, w)

            sw = float(np.sum(w))
            if sw <= 1e-9:
                continue
            total_w += sw

            for c in range(3):
                ii = 3 * i + c
                jj = 3 * j + c
                H[ii, ii] += sw
                H[jj, jj] += sw
                H[ii, jj] -= sw
                H[jj, ii] -= sw

                wd_c = float(np.dot(w, d_rgb[:, c]))
                rhs[ii] += wd_c
                rhs[jj] -= wd_c

            if use_vig:
                w_dr2 = w * dr2
                w_dr4 = w * dr4
                s_r2 = float(np.sum(w_dr2))
                s_r4 = float(np.sum(w_dr4))
                for c in range(3):
                    ii = 3 * i + c
                    jj = 3 * j + c
                    H[ii, idx_a] += s_r2
                    H[idx_a, ii] += s_r2
                    H[jj, idx_a] -= s_r2
                    H[idx_a, jj] -= s_r2

                    H[ii, idx_b] += s_r4
                    H[idx_b, ii] += s_r4
                    H[jj, idx_b] -= s_r4
                    H[idx_b, jj] -= s_r4

                    rhs[idx_a] += float(np.dot(w_dr2, d_rgb[:, c]))
                    rhs[idx_b] += float(np.dot(w_dr4, d_rgb[:, c]))

                s_r22 = 3.0 * float(np.dot(w_dr2, dr2))
                s_r24 = 3.0 * float(np.dot(w_dr2, dr4))
                s_r44 = 3.0 * float(np.dot(w_dr4, dr4))
                H[idx_a, idx_a] += s_r22
                H[idx_a, idx_b] += s_r24
                H[idx_b, idx_a] += s_r24
                H[idx_b, idx_b] += s_r44

        if total_w <= 1e-9:
            return identity_gains, 0.0, 0.0

        # Regularización suave escalada al peso observado:
        # - Evita deriva en cadenas largas y singularidad en paneles desconectados
        # - Fija media de log-ganancia por canal en 0 para preservar brillo/WB global
        scale_w = max(1.0, total_w / float(n))
        reg_g = 1e-3 * scale_w
        reg_mean = 0.5 * scale_w / float(n)
        for c in range(3):
            idxs = np.arange(c, 3 * n, 3)
            H[idxs, idxs] += reg_g
            H[np.ix_(idxs, idxs)] += reg_mean

        if use_vig:
            H[idx_a, idx_a] += 2e-3 * scale_w
            H[idx_b, idx_b] += 5e-3 * scale_w

        try:
            theta = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            theta, *_ = np.linalg.lstsq(H, rhs, rcond=None)

    u = theta[: 3 * n].reshape(n, 3)
    # Re-centrar solo paneles conectados (los desconectados quedan exactamente en ganancia 1.0)
    connected = np.zeros(n, dtype=bool)
    for i, j, *_ in pairs:
        connected[i] = True
        connected[j] = True
    if np.any(connected):
        u[connected] -= np.mean(u[connected], axis=0, keepdims=True)
        u[~connected] = 0.0
    gains_rgb = np.clip(np.exp(u), _GAIN_MIN, _GAIN_MAX).astype(np.float32)

    if use_vig:
        vig_a, vig_b = _clamp_vignette_coeffs(float(theta[idx_a]), float(theta[idx_b]))
    else:
        vig_a, vig_b = 0.0, 0.0

    return gains_rgb, vig_a, vig_b


def apply_photometric_vignette(
    img_rgb: np.ndarray,
    vig_a: float = 0.0,
    vig_b: float = 0.0,
    gain_rgb: Sequence[float] = (1.0, 1.0, 1.0),
    strip_rows: int = 256,
) -> np.ndarray:
    """
    Aplica in-place corrección radial exp(a*r² + b*r⁴) y ganancia por canal RGB
    sobre una imagen float32 (H, W, 3) procesando por bandas para mantener RAM O(1).
    """
    h, w = img_rgb.shape[:2]
    if h == 0 or w == 0:
        return img_rgb

    g = np.asarray(gain_rgb, dtype=np.float32).reshape(3)
    has_vig = abs(vig_a) > 1e-5 or abs(vig_b) > 1e-5
    has_gain = bool(np.any(np.abs(g - 1.0) > 1e-4))
    if not has_vig and not has_gain:
        return img_rgb

    if not has_vig:
        for y0 in range(0, h, strip_rows):
            strip = img_rgb[y0 : y0 + strip_rows]
            strip *= g
            np.clip(strip, 0.0, 1.0, out=strip)
        return img_rgb

    cx = w * 0.5
    cy = h * 0.5
    inv_r_max_sq = np.float32(1.0 / max(1.0, cx * cx + cy * cy))
    dx_sq = ((np.arange(w, dtype=np.float32) - cx) ** 2) * inv_r_max_sq
    va = np.float32(vig_a)
    vb = np.float32(vig_b)

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        dy_sq = ((np.arange(y0, y1, dtype=np.float32) - cy) ** 2) * inv_r_max_sq
        r2 = dy_sq[:, np.newaxis] + dx_sq[np.newaxis, :]
        corr = np.exp(va * r2 + vb * (r2 * r2))
        strip = img_rgb[y0:y1]
        strip *= corr[:, :, np.newaxis] * g
        np.clip(strip, 0.0, 1.0, out=strip)

    return img_rgb
