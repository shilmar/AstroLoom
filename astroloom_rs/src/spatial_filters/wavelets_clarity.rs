use super::blur::{
    box_blur_2d_scratch, box_blur_h, box_blur_v, fast_gaussian_blur_2d,
    gaussian_1ch_2d_exact, reflect_idx, resample_1ch_bilinear, smoothstep_f32,
};
use crate::scratch;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Realce multiescala por ondículas À-Trous B3-Spline dispersas (5 taps reales por eje).
#[pyfunction]
#[pyo3(signature = (img_rgb, fuerza_estructura=0.0, reduccion_fondo=0.0, sky_mask=None, global_pedestal=None, step_scale=1))]
pub fn atrous_wavelets_enhance_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    fuerza_estructura: f32,
    reduccion_fondo: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
    global_pedestal: Option<f32>,
    step_scale: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous float32"))?;
    let mask_view = sky_mask.as_ref().map(|m| m.as_array());
    if let Some(ref mv) = mask_view {
        if mv.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("sky_mask shape mismatch"));
        }
    }
    let mask_slice_opt: Option<&[f32]> = mask_view.as_ref().and_then(|v| v.as_slice());
    let mask_owned: Option<Vec<f32>> = if mask_slice_opt.is_none() {
        mask_view.as_ref().map(|v| v.iter().copied().collect())
    } else {
        None
    };
    let mask_ref: Option<&[f32]> = mask_slice_opt.or(mask_owned.as_deref());

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut lum = scratch::take::<f32>(npix);
        lum.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let base = y * w * c;
            for x in 0..w {
                let i = base + x * c;
                let l = 0.2126 * img_slice[i] + 0.7152 * img_slice[i + 1] + 0.0722 * img_slice[i + 2];
                row[x] = l.clamp(0.0, 1.0);
            }
        });

        let pesos = [
            0.0f32,
            0.0f32,
            fuerza_estructura * 0.4,
            fuerza_estructura * 0.8,
            fuerza_estructura * 0.6,
        ];

        let mut cur = scratch::take_slice(&lum);
        let mut tmp = scratch::take::<f32>(npix);
        let mut next = scratch::take::<f32>(npix);
        let mut delta = scratch::take_zeroed::<f32>(npix);

        let step_mul = step_scale.max(1);
        for nivel in 0..5usize {
            let s = ((1usize << nivel) * step_mul) as isize;
            let s2 = s * 2;

            tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
                let in_row = &cur[y * w..(y + 1) * w];
                for x in 0..w {
                    let xi = x as isize;
                    let v0 = in_row[reflect_idx(xi - s2, w)];
                    let v1 = in_row[reflect_idx(xi - s, w)];
                    let v2 = in_row[x];
                    let v3 = in_row[reflect_idx(xi + s, w)];
                    let v4 = in_row[reflect_idx(xi + s2, w)];
                    out_row[x] = 0.0625 * (v0 + v4) + 0.25 * (v1 + v3) + 0.375 * v2;
                }
            });

            let w_delta = pesos[nivel];
            let acc_detail = w_delta.abs() > 1e-5;
            next.par_chunks_exact_mut(w)
                .zip(delta.par_chunks_exact_mut(w))
                .enumerate()
                .for_each(|(y, (out_row, d_row))| {
                    let yi = y as isize;
                    let r0 = reflect_idx(yi - s2, h) * w;
                    let r1 = reflect_idx(yi - s, h) * w;
                    let r2 = y * w;
                    let r3 = reflect_idx(yi + s, h) * w;
                    let r4 = reflect_idx(yi + s2, h) * w;
                    let cur_row = &cur[r2..r2 + w];
                    for x in 0..w {
                        let lp = 0.0625 * (tmp[r0 + x] + tmp[r4 + x])
                            + 0.25 * (tmp[r1 + x] + tmp[r3 + x])
                            + 0.375 * tmp[r2 + x];
                        out_row[x] = lp;
                        if acc_detail {
                            d_row[x] += (cur_row[x] - lp) * w_delta;
                        }
                    }
                });

            std::mem::swap(&mut cur, &mut next);
        }

        if reduccion_fondo > 1e-4 {
            let pedestal = if let Some(gp) = global_pedestal {
                gp
            } else {
                let mut sample = Vec::with_capacity((h / 4 + 1) * (w / 4 + 1));
                for y in (0..h).step_by(4) {
                    let row = &cur[y * w..(y + 1) * w];
                    for x in (0..w).step_by(4) {
                        sample.push(row[x]);
                    }
                }
                if sample.is_empty() {
                    0.0
                } else {
                    let k = (((sample.len() as f32) * 0.05).round() as usize).min(sample.len() - 1);
                    sample.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                    sample[k]
                }
            };
            let bg_scale = reduccion_fondo * 0.5;
            delta.par_iter_mut().zip(cur.par_iter()).for_each(|(d, &res)| {
                *d -= (res - pedestal) * bg_scale;
            });
        }

        let mut out = vec![0.0f32; npix * c];
        out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
            let row_pix = y * w;
            let row_rgb = row_pix * c;
            for x in 0..w {
                let p = row_pix + x;
                let mut d = delta[p];
                if let Some(m) = mask_ref {
                    d *= m[p];
                }
                let l = lum[p];
                let ratio = (l + d) / (l + 1e-6);
                let i = row_rgb + x * c;
                let o = x * c;
                out_row[o] = (img_slice[i] * ratio).clamp(0.0, 1.0);
                out_row[o + 1] = (img_slice[i + 1] * ratio).clamp(0.0, 1.0);
                out_row[o + 2] = (img_slice[i + 2] * ratio).clamp(0.0, 1.0);
            }
        });
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?
        .into_pyarray(py))
}

/// Contraste local (Claridad) en Rust con desenfoque Gaussiano O(1) y reconstrucción RGB fusionada.
#[pyfunction]
#[pyo3(signature = (img_rgb, strength=0.0, ref_min_dim=None))]
pub fn apply_clarity_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    strength: f32,
    ref_min_dim: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous float32"))?;

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut lum = scratch::take::<f32>(npix);
        lum.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let base = y * w * c;
            for x in 0..w {
                let i = base + x * c;
                row[x] = 0.2126 * img_slice[i] + 0.7152 * img_slice[i + 1] + 0.0722 * img_slice[i + 2];
            }
        });

        let base_dim = ref_min_dim.unwrap_or_else(|| h.min(w));
        let mut r = ((base_dim / 35) | 1).max(9);
        if r % 2 == 0 {
            r += 1;
        }
        let sigma = (r as f32) / 3.0;
        let lum_blur = fast_gaussian_blur_2d(&lum, h, w, sigma);

        let factor = strength * 0.85;
        let mut out = vec![0.0f32; npix * c];
        out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
            let row_pix = y * w;
            let row_rgb = row_pix * c;
            for x in 0..w {
                let p = row_pix + x;
                let l = lum[p];
                let new_l = (l + (l - lum_blur[p]) * factor).clamp(1e-6, 1.0);
                let ratio = new_l / l.max(1e-6);
                let i = row_rgb + x * c;
                let o = x * c;
                out_row[o] = (img_slice[i] * ratio).clamp(0.0, 1.0);
                out_row[o + 1] = (img_slice[i + 1] * ratio).clamp(0.0, 1.0);
                out_row[o + 2] = (img_slice[i + 2] * ratio).clamp(0.0, 1.0);
            }
        });
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?
        .into_pyarray(py))
}

/// Extrae el plano de detalle espacial en espacio log-luminancia: `ln(L) - blur(ln(L))`.
/// Por equivariancia al desplazamiento (`ln(g*L) = ln(g) + ln(L)`), este plano es
/// invariante a la ganancia de exposición y permite cachearlo entre cambios de EV/tono.
#[pyfunction]
#[pyo3(signature = (img_rgb, ref_min_dim=None))]
pub fn compute_log_luma_detail_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    ref_min_dim: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img_rgb must be non-empty (H, W, 3)",
        ));
    }
    let img_slice = img_view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous")
    })?;

    let detail_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut log_l = scratch::take::<f32>(npix);
        log_l.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let base = y * w * c;
            for x in 0..w {
                let i = base + x * c;
                let lum = (0.2126 * img_slice[i]
                    + 0.7152 * img_slice[i + 1]
                    + 0.0722 * img_slice[i + 2])
                    .max(1e-5f32);
                row[x] = lum.ln();
            }
        });

        let base_dim = ref_min_dim.unwrap_or_else(|| h.min(w));
        let mut r = ((base_dim / 35) | 1).max(9);
        if r % 2 == 0 {
            r += 1;
        }
        let sigma = (r as f32) / 3.0;
        let log_blur = fast_gaussian_blur_2d(&log_l, h, w, sigma);

        let mut detail = vec![0.0f32; npix];
        detail
            .par_iter_mut()
            .zip(log_l.par_iter().zip(log_blur.par_iter()))
            .for_each(|(d, (&l, &b))| {
                *d = l - b;
            });
        detail
    });

    Ok(Array2::from_shape_vec((h, w), detail_vec)
        .unwrap()
        .into_pyarray(py))
}

/// Aplica en una sola pasada O(N) un plano de detalle log-luminancia precalculado
/// sobre la imagen ya expuesta/tonalizada: `RGB_out = RGB_in * exp(strength * 0.85 * detail)`.
#[pyfunction]
#[pyo3(signature = (img_rgb, detail_log, strength=0.0, mask=None))]
pub fn apply_log_luma_detail_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    detail_log: PyReadonlyArray2<'py, f32>,
    strength: f32,
    mask: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    let (dh, dw) = detail_log.as_array().dim();
    if dh != h || dw != w || c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "detail_log dimensions must match img_rgb (H, W)",
        ));
    }
    let img_slice = img_view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous")
    })?;
    let det_view = detail_log.as_array();
    let det_slice = det_view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("detail_log must be C-contiguous")
    })?;
    let mask_slice_opt = match mask {
        Some(ref m) => {
            let (mh, mw) = m.as_array().dim();
            if mh != h || mw != w {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask dimensions must match img_rgb (H, W)",
                ));
            }
            Some(m.as_slice().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("mask must be C-contiguous: {:?}", e))
            })?)
        }
        None => None,
    };

    let factor = strength * 0.85;
    let out_vec = py.allow_threads(|| {
        let mut out = vec![0.0f32; h * w * c];
        out.par_chunks_exact_mut(w * c)
            .enumerate()
            .for_each(|(y, out_row)| {
                let row_pix = y * w;
                let row_rgb = row_pix * c;
                for x in 0..w {
                    let p = row_pix + x;
                    let i = row_rgb + x * c;
                    let o = x * c;
                    let r_in = img_slice[i];
                    let g_in = img_slice[i + 1];
                    let b_in = img_slice[i + 2];
                    let gain = (det_slice[p] * factor).clamp(-2.0, 2.0).exp();
                    let r_adj = (r_in * gain).clamp(0.0, 1.0);
                    let g_adj = (g_in * gain).clamp(0.0, 1.0);
                    let b_adj = (b_in * gain).clamp(0.0, 1.0);
                    if let Some(ms) = mask_slice_opt {
                        let w_m = ms[p].clamp(0.0, 1.0);
                        let inv_m = 1.0 - w_m;
                        out_row[o] = r_in * inv_m + r_adj * w_m;
                        out_row[o + 1] = g_in * inv_m + g_adj * w_m;
                        out_row[o + 2] = b_in * inv_m + b_adj * w_m;
                    } else {
                        out_row[o] = r_adj;
                        out_row[o + 1] = g_adj;
                        out_row[o + 2] = b_adj;
                    }
                }
            });
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .unwrap()
        .into_pyarray(py))
}

/// Borrar Neblina (Dehaze) en Rust con desenfoque O(1) del canal oscuro y compensación fusionada.
#[pyfunction]
#[pyo3(signature = (img_rgb, strength=0.0, ref_min_dim=None, global_airlight_p95=None))]
pub fn apply_dehaze_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    strength: f32,
    ref_min_dim: Option<usize>,
    global_airlight_p95: Option<f32>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous float32"))?;

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut dark = scratch::take::<f32>(npix);
        dark.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let base = y * w * c;
            for x in 0..w {
                let i = base + x * c;
                row[x] = img_slice[i].min(img_slice[i + 1]).min(img_slice[i + 2]);
            }
        });

        let base_dim = ref_min_dim.unwrap_or_else(|| h.min(w));
        let mut r = ((base_dim / 25) | 1).max(15);
        if r % 2 == 0 {
            r += 1;
        }
        let sigma = (r as f32) / 2.5;
        let haze_map = fast_gaussian_blur_2d(&dark, h, w, sigma);

        let mut out = vec![0.0f32; npix * c];
        if strength > 0.0 {
            let p95 = if let Some(gp) = global_airlight_p95 {
                gp
            } else {
                let mut sample = Vec::with_capacity((h / 4 + 1) * (w / 4 + 1));
                for y in (0..h).step_by(4) {
                    let row = &haze_map[y * w..(y + 1) * w];
                    for x in (0..w).step_by(4) {
                        sample.push(row[x]);
                    }
                }
                if sample.is_empty() {
                    0.5
                } else {
                    let k = (((sample.len() as f32) * 0.95).round() as usize).min(sample.len() - 1);
                    sample.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                    sample[k]
                }
            };
            let airlight = p95 * (0.35 * strength).min(0.65);
            let s_k = strength * 0.45;
            let sat_boost = 1.0 + strength * 0.25;

            out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
                let row_pix = y * w;
                let row_rgb = row_pix * c;
                for x in 0..w {
                    let p = row_pix + x;
                    let t = (1.0 - s_k * haze_map[p]).clamp(0.12, 1.0);
                    let inv_t = 1.0 / t;
                    let air_term = airlight * (1.0 - t);
                    let i = row_rgb + x * c;
                    let r0 = (img_slice[i] - air_term) * inv_t;
                    let g0 = (img_slice[i + 1] - air_term) * inv_t;
                    let b0 = (img_slice[i + 2] - air_term) * inv_t;
                    let l = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;
                    let o = x * c;
                    out_row[o] = (l + (r0 - l) * sat_boost).clamp(0.0, 1.0);
                    out_row[o + 1] = (l + (g0 - l) * sat_boost).clamp(0.0, 1.0);
                    out_row[o + 2] = (l + (b0 - l) * sat_boost).clamp(0.0, 1.0);
                }
            });
        } else {
            let factor = (strength.abs() * 0.35).min(0.85);
            let inv_f = 1.0 - factor;
            out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
                let row_pix = y * w;
                let row_rgb = row_pix * c;
                for x in 0..w {
                    let h_val = haze_map[row_pix + x] * factor;
                    let i = row_rgb + x * c;
                    let o = x * c;
                    out_row[o] = (img_slice[i] * inv_f + h_val).clamp(0.0, 1.0);
                    out_row[o + 1] = (img_slice[i + 1] * inv_f + h_val).clamp(0.0, 1.0);
                    out_row[o + 2] = (img_slice[i + 2] * inv_f + h_val).clamp(0.0, 1.0);
                }
            });
        }
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?
        .into_pyarray(py))
}

/// Contraste sigmoidal suave con LUT de 4096 niveles (interpolación lineal) y mezcla opcional por máscara.
#[pyfunction]
#[pyo3(signature = (img_rgb, contrast=0.0, pivot=0.35, sky_mask=None))]
pub fn adjust_contrast_masked_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    contrast: f32,
    pivot: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous float32"))?;
    let mask_view = sky_mask.as_ref().map(|m| m.as_array());
    if let Some(ref mv) = mask_view {
        if mv.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("sky_mask shape mismatch"));
        }
    }
    let mask_slice_opt: Option<&[f32]> = mask_view.as_ref().and_then(|v| v.as_slice());
    let mask_owned: Option<Vec<f32>> = if mask_slice_opt.is_none() {
        mask_view.as_ref().map(|v| v.iter().copied().collect())
    } else {
        None
    };
    let mask_ref: Option<&[f32]> = mask_slice_opt.or(mask_owned.as_deref());

    let out_vec = py.allow_threads(|| {
        const LUT_N: usize = 4096;
        let piv = pivot.clamp(0.10, 0.70);
        let mut lut = [0.0f32; LUT_N];
        if contrast > 0.0 {
            let k = 1.0 + contrast * 9.0;
            let sig_0 = 1.0 / (1.0 + (k * piv).exp());
            let sig_1 = 1.0 / (1.0 + (-k * (1.0 - piv)).exp());
            let inv_span = 1.0 / (sig_1 - sig_0).max(1e-7);
            let inv_c = 1.0 - contrast;
            for i in 0..LUT_N {
                let x = (i as f32) / ((LUT_N - 1) as f32);
                let sig = 1.0 / (1.0 + (-k * (x - piv)).exp());
                let norm_s = (sig - sig_0) * inv_span;
                lut[i] = (inv_c * x + contrast * norm_s).clamp(0.0, 1.0);
            }
        } else {
            let factor = 1.0 + contrast * 0.5;
            for i in 0..LUT_N {
                let x = (i as f32) / ((LUT_N - 1) as f32);
                lut[i] = (piv + (x - piv) * factor).clamp(0.0, 1.0);
            }
        }

        let scale = (LUT_N - 1) as f32;
        let max_idx = LUT_N - 2;
        #[inline(always)]
        fn eval_lut(lut: &[f32; LUT_N], v: f32, scale: f32, max_idx: usize) -> f32 {
            let f = v.clamp(0.0, 1.0) * scale;
            let idx = (f as usize).min(max_idx);
            let frac = f - (idx as f32);
            lut[idx] + (lut[idx + 1] - lut[idx]) * frac
        }

        let mut out = vec![0.0f32; h * w * c];
        out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
            let row_pix = y * w;
            let row_rgb = row_pix * c;
            for x in 0..w {
                let i = row_rgb + x * c;
                let o = x * c;
                let r0 = img_slice[i];
                let g0 = img_slice[i + 1];
                let b0 = img_slice[i + 2];
                let r1 = eval_lut(&lut, r0, scale, max_idx);
                let g1 = eval_lut(&lut, g0, scale, max_idx);
                let b1 = eval_lut(&lut, b0, scale, max_idx);
                if let Some(m) = mask_ref {
                    let mw = m[row_pix + x].clamp(0.0, 1.0);
                    let inv_mw = 1.0 - mw;
                    out_row[o] = r0 * inv_mw + r1 * mw;
                    out_row[o + 1] = g0 * inv_mw + g1 * mw;
                    out_row[o + 2] = b0 * inv_mw + b1 * mw;
                } else {
                    out_row[o] = r1;
                    out_row[o + 1] = g1;
                    out_row[o + 2] = b1;
                }
            }
        });
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?
        .into_pyarray(py))
}

/// Helper interno: filtro auto-guiado O(1) paralelo con Rayon.
pub(super) fn self_guided_filter_2d(src: &[f32], h: usize, w: usize, radius: usize, eps: f32) -> scratch::Buf<f32> {
    let npix = h * w;
    let r = radius.max(1);
    let epsilon = eps.max(1e-8);
    let mut tmp = scratch::take::<f32>(npix);

    // 1. mean_I = box(I)
    let mut mean_i = scratch::take::<f32>(npix);
    box_blur_h(src, &mut tmp, h, w, r);
    box_blur_v(&tmp, &mut mean_i, h, w, r);

    // 2. mean_II = box(I * I)
    let mut ii = scratch::take::<f32>(npix);
    ii.par_iter_mut().zip(src.par_iter()).for_each(|(d, &v)| {
        *d = v * v;
    });
    let mut mean_ii = scratch::take::<f32>(npix);
    box_blur_h(&ii, &mut tmp, h, w, r);
    box_blur_v(&tmp, &mut mean_ii, h, w, r);

    // 3. a = var_I / (var_I + eps), b = mean_I * (1 - a)
    let mut a = ii; // reuse buffer
    let mut b = mean_ii; // reuse buffer
    a.par_iter_mut()
        .zip(b.par_iter_mut())
        .zip(mean_i.par_iter())
        .for_each(|((a_out, b_val), &mi)| {
            let var = (*b_val - mi * mi).max(0.0);
            let av = var / (var + epsilon);
            *a_out = av;
            *b_val = mi * (1.0 - av);
        });

    // 4. mean_a = box(a), mean_b = box(b)
    let mut mean_a = mean_i; // reuse buffer
    box_blur_h(&a, &mut tmp, h, w, r);
    box_blur_v(&tmp, &mut mean_a, h, w, r);

    let mut mean_b = a; // reuse buffer
    box_blur_h(&b, &mut tmp, h, w, r);
    box_blur_v(&tmp, &mut mean_b, h, w, r);

    // 5. q = mean_a * I + mean_b
    let mut out = b; // reuse buffer
    out.par_iter_mut()
        .zip(src.par_iter())
        .zip(mean_a.par_iter())
        .zip(mean_b.par_iter())
        .for_each(|(((q, &v), &ma), &mb)| {
            *q = (ma * v + mb).clamp(0.0, 1.0);
        });
    out
}

/// Filtro auto-guiado O(1) 100% paralelo con Rayon usando box_blur_h/box_blur_v.
#[pyfunction]
#[pyo3(signature = (img_2d, radius=4, eps=0.01))]
pub fn self_guided_filter_rs<'py>(
    py: Python<'py>,
    img_2d: PyReadonlyArray2<'py, f32>,
    radius: usize,
    eps: f32,
) -> Bound<'py, numpy::PyArray2<f32>> {
    let view = img_2d.as_array();
    let (h, w) = view.dim();
    let src_opt = view.as_slice();
    let src_owned: Option<Vec<f32>> = if src_opt.is_none() {
        Some(view.iter().copied().collect())
    } else {
        None
    };
    let src: &[f32] = src_opt.unwrap_or_else(|| src_owned.as_deref().unwrap());

    let out_vec = py.allow_threads(|| self_guided_filter_2d(src, h, w, radius, eps).into_vec());

    numpy::ndarray::Array2::from_shape_vec((h, w), out_vec)
        .unwrap()
        .into_pyarray(py)
}

/// Fused RGB texture clarity: luma -> self-guided filter -> midtone-weighted high-pass -> clamp.
#[pyfunction]
#[pyo3(signature = (image_rgb, strength, radius=3, eps=0.0144))]
pub fn apply_texture_clarity_rs<'py>(
    py: Python<'py>,
    image_rgb: PyReadonlyArray3<'py, f32>,
    strength: f32,
    radius: usize,
    eps: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let view = image_rgb.as_array();
    let (h, w, c) = view.dim();
    if c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("image_rgb must have shape (H, W, >=3)"));
    }
    if h == 0 || w == 0 || strength.abs() < 1e-4 {
        return Ok(view.to_owned().into_pyarray(py));
    }

    let factor = strength * 0.85;
    let r = radius.max(1);
    let epsilon = eps.max(1e-8);
    let out_vec = py.allow_threads(|| {
        let img_owned;
        let img_slice: &[f32] = match view.as_slice() {
            Some(s) => s,
            None => {
                img_owned = view.to_owned();
                img_owned.as_slice().unwrap()
            }
        };
        let n = h * w;
        let mut luma = scratch::take::<f32>(n);
        luma.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let off = i * c;
            let l = 0.2126 * img_slice[off] + 0.7152 * img_slice[off + 1] + 0.0722 * img_slice[off + 2];
            *dst = l.clamp(0.0, 1.0);
        });
        let luma_smooth = self_guided_filter_2d(&luma, h, w, r, epsilon);
        let mut out = vec![0.0f32; n * c];
        out.par_chunks_mut(c)
            .zip(img_slice.par_chunks(c))
            .zip(luma.par_iter().zip(luma_smooth.par_iter()))
            .for_each(|((dst, src), (&l, &ls))| {
                let mid = (4.0 * l * (1.0 - l)).clamp(0.0, 1.0);
                let delta = (l - ls) * factor * mid;
                for ch in 0..c {
                    dst[ch] = (src[ch] + delta).clamp(0.0, 1.0);
                }
            });
        out
    });

    let out_arr = numpy::ndarray::Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Shape error: {}", e)))?;
    Ok(out_arr.into_pyarray(py))
}


/// Unclamped self-guided filter coefficients (mean_a, mean_b) in log2 luminance space.
fn guided_self_ab_2d(
    l_buf: &[f32],
    ll_buf: &[f32],
    h: usize,
    w: usize,
    radius: usize,
    eps: f32,
) -> (scratch::Buf<f32>, scratch::Buf<f32>) {
    let npix = h * w;
    let mean_i = box_blur_2d_scratch(l_buf, h, w, radius);
    let mean_ii = box_blur_2d_scratch(ll_buf, h, w, radius);
    let mut a_buf = scratch::take::<f32>(npix);
    let mut b_buf = scratch::take::<f32>(npix);
    a_buf
        .par_iter_mut()
        .zip(b_buf.par_iter_mut())
        .zip(mean_i.par_iter().zip(mean_ii.par_iter()))
        .for_each(|((a_out, b_out), (&mi, &mii))| {
            let var = (mii - mi * mi).max(0.0);
            let a = var / (var + eps);
            *a_out = a;
            *b_out = mi * (1.0 - a);
        });
    let mean_a = box_blur_2d_scratch(&a_buf, h, w, radius);
    let mean_b = box_blur_2d_scratch(&b_buf, h, w, radius);
    (mean_a, mean_b)
}

/// Computes canonical downsampled working grid factor so preview (<=1600px) and full-res (<=24MP+)
/// evaluate multi-band guided clarity and Gaussian texture at a fixed <=1232px working grid.
#[inline]
pub(crate) fn guided_log_work_dims(h: usize, w: usize, fit_scale: f32) -> (usize, usize, f32) {
    const WORK_SIDE: usize = 1232;
    let max_d = h.max(w);
    let fs = fit_scale.max(0.25);
    let ds_factor = if fs > 1.25 {
        // 1:1 native buffer (full export or zoomed tile): map 1600*fit_scale -> 1232
        (0.77 / fs).clamp(0.125, 1.0)
    } else if max_d > WORK_SIDE {
        (WORK_SIDE as f32) / (max_d as f32)
    } else {
        1.0
    };
    let wh = ((h as f32) * ds_factor).round().max(16.0) as usize;
    let ww = ((w as f32) * ds_factor).round().max(16.0) as usize;
    let rad_scale = if fs > 1.25 {
        1.0
    } else {
        ((wh.max(ww) as f32) / (WORK_SIDE as f32)).clamp(0.20, 1.0)
    };
    (wh, ww, rad_scale)
}

/// Multi-scale log2(Y) Guided Filter Clarity (4 bands + Guided Upsampling) and
/// midtone-weighted Gaussian Texture (6 sigmas), accelerated with Rayon + scratch::Buf pool.
#[pyfunction]
#[pyo3(signature = (img_rgb, clarity=0.0, texture=0.0, mask=None, scope="global", fit_scale=1.0))]
pub fn apply_guided_log_clarity_texture_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    clarity: f32,
    texture: f32,
    mask: Option<PyReadonlyArray2<'py, f32>>,
    scope: &str,
    fit_scale: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img_rgb must be non-empty (H, W, 3)",
        ));
    }
    let img_slice = img_view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous")
    })?;
    let mask_opt = match mask {
        Some(ref m) => {
            let mv = m.as_array();
            if mv.dim() != (h, w) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask shape mismatch with img_rgb",
                ));
            }
            Some(m.as_slice().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("mask must be C-contiguous: {:?}", e))
            })?)
        }
        None => None,
    };

    if clarity.abs() < 1e-4 && texture.abs() < 1e-4 {
        let out_vec = py.allow_threads(|| img_slice.to_vec());
        return Ok(Array3::from_shape_vec((h, w, c), out_vec)
            .unwrap()
            .into_pyarray(py));
    }

    let scope_code: u8 = match scope {
        "ground" => 0,
        "sky" | "sky_starless" => 1,
        _ => 2,
    };

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        const Y_FLOOR: f32 = 1.5258789e-5; // 2^-16
        let mut l_full = scratch::take::<f32>(npix);
        l_full.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let base = y * w * c;
            for x in 0..w {
                let i = base + x * c;
                let lum = (0.2126 * img_slice[i]
                    + 0.7152 * img_slice[i + 1]
                    + 0.0722 * img_slice[i + 2])
                    .max(Y_FLOOR);
                row[x] = lum.log2();
            }
        });

        let (wh, ww, rad_scale) = guided_log_work_dims(h, w, fit_scale);
        let l_work = resample_1ch_bilinear(&l_full, h, w, wh, ww);
        let wpix = wh * ww;

        // Weighted Clarity linear guided model accumulation on work grid:
        // sum_k wk * (mean_a_k * L + mean_b_k) = (sum_k wk * mean_a_k) * L + (sum_k wk * mean_b_k)
        let mut a_up_opt: Option<scratch::Buf<f32>> = None;
        let mut b_up_opt: Option<scratch::Buf<f32>> = None;
        if clarity.abs() >= 1e-4 {
            const CLARITY_RADII: [f32; 4] = [2.0, 8.0, 32.0, 128.0];
            const CLARITY_WEIGHTS: [f32; 4] = [0.16, 0.28, 0.32, 0.24];
            const EPS_GUIDED: f32 = 1.0;

            let mut ll_work = scratch::take::<f32>(wpix);
            ll_work.par_iter_mut().zip(l_work.par_iter()).for_each(|(dst, &v)| {
                *dst = v * v;
            });

            let mut a_sum = scratch::take_zeroed::<f32>(wpix);
            let mut b_sum = scratch::take_zeroed::<f32>(wpix);
            // Tile-safe effective radius cap avoids full-frame wrap/reflection skew on small crops
            let r_cap = (wh.min(ww) / 2).max(1);
            for idx in 0..4 {
                let r = ((CLARITY_RADII[idx] * rad_scale).round() as usize).clamp(1, r_cap);
                let wt = CLARITY_WEIGHTS[idx];
                let (ma, mb) = guided_self_ab_2d(&l_work, &ll_work, wh, ww, r, EPS_GUIDED);
                a_sum
                    .par_iter_mut()
                    .zip(b_sum.par_iter_mut())
                    .zip(ma.par_iter().zip(mb.par_iter()))
                    .for_each(|((asum, bsum), (&va, &vb))| {
                        *asum += va * wt;
                        *bsum += vb * wt;
                    });
            }
            a_up_opt = Some(resample_1ch_bilinear(&a_sum, wh, ww, h, w));
            b_up_opt = Some(resample_1ch_bilinear(&b_sum, wh, ww, h, w));
        }

        // Texture multi-sigma lowpass base in log2(Y) on work grid, bilinearly upsampled to 1:1
        // so L_full - tex_base_up retains crisp native pixel detail at zero 1:1 blur cost.
        let mut tex_base_up_opt: Option<scratch::Buf<f32>> = None;
        if texture.abs() >= 1e-4 {
            const TEX_SIGMAS: [f32; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
            const TEX_WEIGHTS: [f32; 6] = [0.10, 0.16, 0.22, 0.22, 0.18, 0.12];
            let mut tex_base_sum = scratch::take_zeroed::<f32>(wpix);
            let sig_cap = ((wh.min(ww) as f32) * 0.25).max(0.5);
            for idx in 0..6 {
                let sig = (TEX_SIGMAS[idx] * rad_scale).clamp(0.35, sig_cap);
                let wt = TEX_WEIGHTS[idx];
                let blurred = if sig <= 2.5 {
                    gaussian_1ch_2d_exact(&l_work, wh, ww, sig)
                } else {
                    fast_gaussian_blur_2d(&l_work, wh, ww, sig)
                };
                tex_base_sum
                    .par_iter_mut()
                    .zip(blurred.par_iter())
                    .for_each(|(acc, &vb)| {
                        *acc += vb * wt;
                    });
            }
            tex_base_up_opt = Some(resample_1ch_bilinear(&tex_base_sum, wh, ww, h, w));
        }

        let clarity_gain = clarity * 0.65;
        let texture_gain = texture * 0.55;
        let a_up_slice = a_up_opt.as_deref();
        let b_up_slice = b_up_opt.as_deref();
        let tex_up_slice = tex_base_up_opt.as_deref();

        let mut out = vec![0.0f32; npix * c];
        out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
            let row_pix = y * w;
            let row_rgb = row_pix * c;
            for x in 0..w {
                let p = row_pix + x;
                let lv = l_full[p];
                let mut d_log = 0.0f32;

                if let (Some(au), Some(bu)) = (a_up_slice, b_up_slice) {
                    let base_c = au[p] * lv + bu[p];
                    let d_c = lv - base_c;
                    let w_c = smoothstep_f32(-10.0, -5.5, lv) * (1.0 - 0.5 * smoothstep_f32(-0.35, -0.03, lv));
                    d_log += clarity_gain * w_c * d_c;
                }
                if let Some(tu) = tex_up_slice {
                    let d_t = lv - tu[p];
                    let w_t = smoothstep_f32(-7.5, -4.0, lv) * (1.0 - smoothstep_f32(-0.40, -0.05, lv));
                    d_log += texture_gain * w_t * d_t;
                }

                if scope_code != 2 {
                    if let Some(m) = mask_opt {
                        let sm = m[p].clamp(0.0, 1.0);
                        let sw = if scope_code == 0 { 1.0 - sm } else { sm };
                        d_log *= sw;
                    }
                }

                let ratio = d_log.clamp(-2.0, 2.0).exp2();
                let i = row_rgb + x * c;
                let o = x * c;
                out_row[o] = (img_slice[i] * ratio).clamp(0.0, 1.0);
                out_row[o + 1] = (img_slice[i + 1] * ratio).clamp(0.0, 1.0);
                out_row[o + 2] = (img_slice[i + 2] * ratio).clamp(0.0, 1.0);
            }
        });
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .unwrap()
        .into_pyarray(py))
}

#[inline]
fn cv_gauss_ksize(sigma: f32) -> usize {
    let r = (sigma * 3.0).ceil().max(1.0) as usize;
    (2 * r + 1).max(3)
}

/// Máscara de bordes (Sobel 3x3 + suavizado gaussiano + smoothstep + scope) fusionada en Rust.
#[pyfunction]
#[pyo3(signature = (img_rgb, masking=0.0, sky_mask=None, stars_mask=None, scope="ground", global_p99=None, fit_scale=1.0))]
pub fn compute_edge_mask_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    masking: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
    stars_mask: Option<PyReadonlyArray2<'py, f32>>,
    scope: &str,
    global_p99: Option<f32>,
    fit_scale: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous float32"))?;

    let sky_view = sky_mask.as_ref().map(|m| m.as_array());
    let stars_view = stars_mask.as_ref().map(|m| m.as_array());
    if let Some(ref sv) = sky_view {
        if sv.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("sky_mask shape mismatch"));
        }
    }
    if let Some(ref stv) = stars_view {
        if stv.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("stars_mask shape mismatch"));
        }
    }
    let scope_code: u8 = match scope {
        "ground" => 0,
        "sky_starless" => 1,
        _ => 2,
    };

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut out = vec![1.0f32; npix];

        if masking > 1e-4 {
            let mut luma = scratch::take::<f32>(npix);
            luma.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let base = y * w * c;
                for x in 0..w {
                    let i = base + x * c;
                    let l = 0.299 * img_slice[i] + 0.587 * img_slice[i + 1] + 0.114 * img_slice[i + 2];
                    row[x] = l.clamp(0.0, 1.0);
                }
            });

            let s_fit = fit_scale.max(0.25);
            let luma_grad = if s_fit > 1.05 {
                let sig = 0.55 * s_fit;
                crate::common::gaussian_blur_2d_separable(&luma, h, w, cv_gauss_ksize(sig), sig)
            } else {
                luma
            };
            let mag_scale = if s_fit > 1.05 { s_fit } else { 1.0 };

            let mut mag = scratch::take::<f32>(npix);
            mag.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                let yi = y as isize;
                let ym = reflect_idx(yi - 1, h) * w;
                let yc = y * w;
                let yp = reflect_idx(yi + 1, h) * w;
                for x in 0..w {
                    let xi = x as isize;
                    let xm = reflect_idx(xi - 1, w);
                    let xp = reflect_idx(xi + 1, w);
                    let tl = luma_grad[ym + xm];
                    let tc = luma_grad[ym + x];
                    let tr = luma_grad[ym + xp];
                    let ml = luma_grad[yc + xm];
                    let mr = luma_grad[yc + xp];
                    let bl = luma_grad[yp + xm];
                    let bc = luma_grad[yp + x];
                    let br = luma_grad[yp + xp];
                    let gx = (tr - tl) + 2.0 * (mr - ml) + (br - bl);
                    let gy = (bl - tl) + 2.0 * (bc - tc) + (br - tr);
                    row[x] = (gx * gx + gy * gy).sqrt() * mag_scale;
                }
            });

            let blur_sig = if s_fit > 1.05 { 0.8 * s_fit } else { 0.8 };
            let mag_smooth =
                crate::common::gaussian_blur_2d_separable(&mag, h, w, cv_gauss_ksize(blur_sig), blur_sig);

            let p99 = if let Some(gp) = global_p99 {
                gp
            } else {
                let step = if npix >= 16384 { 4 } else { 1 };
                let mut sample = Vec::with_capacity((h / step + 1) * (w / step + 1));
                for y in (0..h).step_by(step) {
                    let row_off = y * w;
                    for x in (0..w).step_by(step) {
                        sample.push(mag_smooth[row_off + x]);
                    }
                }
                if sample.is_empty() {
                    0.5
                } else {
                    let pos = 0.995 * (sample.len() - 1) as f64;
                    let k0 = pos.floor() as usize;
                    let k1 = (k0 + 1).min(sample.len() - 1);
                    let frac = (pos - k0 as f64) as f32;
                    sample.select_nth_unstable_by(k0, |a, b| a.total_cmp(b));
                    let v0 = sample[k0];
                    if k1 == k0 {
                        v0
                    } else {
                        let v1 = *sample[k0 + 1..]
                            .iter()
                            .min_by(|a, b| a.total_cmp(b))
                            .unwrap_or(&v0);
                        v0 + (v1 - v0) * frac
                    }
                }
            };

            let m_ref = p99.max(0.08);
            let threshold = (masking / 100.0) * m_ref;
            let trans_width = (0.15 * m_ref).max(1e-4);
            let edge1 = threshold + trans_width;

            out.par_iter_mut()
                .zip(mag_smooth.par_iter())
                .for_each(|(o, &mv)| {
                    *o = smoothstep_f32(threshold, edge1, mv);
                });
        }

        if scope_code == 0 {
            if let Some(ref sv) = sky_view {
                out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                    for x in 0..w {
                        let sm = unsafe { *sv.uget((y, x)) }.clamp(0.0, 1.0);
                        row[x] = (row[x] * (1.0 - sm)).clamp(0.0, 1.0);
                    }
                });
            }
        } else if scope_code == 1 {
            out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let mut v = row[x];
                    if let Some(ref sv) = sky_view {
                        v *= unsafe { *sv.uget((y, x)) }.clamp(0.0, 1.0);
                    }
                    if let Some(ref stv) = stars_view {
                        v *= 1.0 - unsafe { *stv.uget((y, x)) }.clamp(0.0, 1.0);
                    }
                    row[x] = v.clamp(0.0, 1.0);
                }
            });
        }
        out
    });

    Ok(Array2::from_shape_vec((h, w), out_vec)
        .unwrap()
        .into_pyarray(py))
}

/// Máscara de enfoque USM sobre luminancia fusionada en una sola pasada Rust (sin buffers RGB intermedios).
#[pyfunction]
#[pyo3(signature = (img_rgb, amount=0.0, radius=1.0, detail=25.0, edge_mask=None, fit_scale=1.0))]
pub fn apply_unsharp_mask_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    amount: f32,
    radius: f32,
    detail: f32,
    edge_mask: Option<PyReadonlyArray2<'py, f32>>,
    fit_scale: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("img_rgb must be non-empty (H, W, 3)"));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("img_rgb must be C-contiguous float32"))?;

    if amount <= 1e-4 {
        return Ok(img_view.to_owned().into_pyarray(py));
    }

    let edge_view = edge_mask.as_ref().map(|m| m.as_array());
    if let Some(ref ev) = edge_view {
        if ev.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("edge_mask shape mismatch"));
        }
    }

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut luma = scratch::take::<f32>(npix);
        luma.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
            let base = y * w * c;
            for x in 0..w {
                let i = base + x * c;
                row[x] = 0.299 * img_slice[i] + 0.587 * img_slice[i + 1] + 0.114 * img_slice[i + 2];
            }
        });

        let sigma = (radius * fit_scale.max(0.25)).clamp(0.1, 12.0);
        let luma_blur =
            crate::common::gaussian_blur_2d_separable(&luma, h, w, cv_gauss_ksize(sigma), sigma);

        let noise_thresh = ((100.0 - detail) / 100.0) * 0.015;
        let use_thresh = noise_thresh > 1e-5;
        let inv_thresh = if use_thresh { 1.0 / noise_thresh } else { 0.0 };
        let strength = amount / 50.0;

        let mut out = vec![0.0f32; npix * c];
        out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
            let row_pix = y * w;
            let row_rgb = row_pix * c;
            for x in 0..w {
                let p = row_pix + x;
                let mut diff = luma[p] - luma_blur[p];
                if use_thresh {
                    let ad = diff.abs();
                    if ad < noise_thresh {
                        diff *= ad * inv_thresh;
                    }
                }
                let mut delta = diff * strength;
                if let Some(ref ev) = edge_view {
                    delta *= unsafe { *ev.uget((y, x)) }.clamp(0.0, 1.0);
                }
                let i = row_rgb + x * c;
                let o = x * c;
                out_row[o] = (img_slice[i] + delta).clamp(0.0, 1.0);
                out_row[o + 1] = (img_slice[i + 1] + delta).clamp(0.0, 1.0);
                out_row[o + 2] = (img_slice[i + 2] + delta).clamp(0.0, 1.0);
            }
        });
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .unwrap()
        .into_pyarray(py))
}
