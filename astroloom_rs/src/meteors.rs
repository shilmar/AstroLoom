use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn,
};
use pyo3::prelude::*;
use rayon::prelude::*;

// ============================================================================
// DETECCIÓN Y FUSIÓN FOTOMÉTRICA DE LLUVIAS DE METEOROS (core/meteors.py)
// ============================================================================

use crate::common::median_f32;
use crate::scratch;

/// Pesos 1D exactos de `cv2.GaussianBlur(..., (3, 3), 0.8)`
const GAUSS3_SIGMA08_SIDE: f32 = 0.238_994_27;
const GAUSS3_SIGMA08_CENTER: f32 = 0.522_011_46;
const RAYON_PIX_THRESH: usize = 65_536;

#[inline(always)]
fn sample_bilinear_2d(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];

    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

#[inline(always)]
fn sample_bilinear_rgb(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let stride = w * 3;
    let i00 = y0 * stride + x0 * 3;
    let i10 = y0 * stride + x1 * 3;
    let i01 = y1 * stride + x0 * 3;
    let i11 = y1 * stride + x1 * 3;

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = img[i00 + c] + fx * (img[i10 + c] - img[i00 + c]);
        let bot = img[i01 + c] + fx * (img[i11 + c] - img[i01 + c]);
        out[c] = top + fy * (bot - top);
    }
    out
}

fn fill_capsule_mask(
    mask_slice: &mut [f32],
    height: usize,
    width: usize,
    p_start: (f32, f32),
    p_end: (f32, f32),
    thick: f32,
    feather_px: f32,
) {
    if height == 0 || width == 0 {
        return;
    }
    let (x1, y1) = p_start;
    let (x2, y2) = p_end;
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len_sq = dx * dx + dy * dy;

    let r0 = (thick * 0.5).max(1.0);
    let r1 = r0 + feather_px.max(1.0);
    let inv_r_diff = 1.0 / (r1 - r0);

    let fill_row = |(y_idx, row): (usize, &mut [f32])| {
        let y = y_idx as f32;
        for (x_idx, dst) in row.iter_mut().enumerate() {
            let x = x_idx as f32;
            let dist = if len_sq < 1e-6 {
                let px = x - x1;
                let py = y - y1;
                (px * px + py * py).sqrt()
            } else {
                let t = (((x - x1) * dx + (y - y1) * dy) / len_sq).clamp(0.0, 1.0);
                let px = x - (x1 + t * dx);
                let py = y - (y1 + t * dy);
                (px * px + py * py).sqrt()
            };

            *dst = if dist <= r0 {
                1.0
            } else if dist >= r1 {
                0.0
            } else {
                let u = (dist - r0) * inv_r_diff;
                1.0 - u * u * (3.0 - 2.0 * u)
            };
        }
    };

    if height * width < RAYON_PIX_THRESH {
        mask_slice
            .chunks_exact_mut(width)
            .enumerate()
            .for_each(fill_row);
    } else {
        mask_slice
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(fill_row);
    }
}

fn percentile_select(vals: &mut [f32], percentile: f32) -> f32 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let rank = (percentile / 100.0) * ((n - 1) as f32);
    let i0 = rank as usize;
    let i1 = (i0 + 1).min(n - 1);
    let frac = rank - (i0 as f32);
    if i0 == i1 {
        vals.select_nth_unstable_by(i0, |a, b| a.total_cmp(b));
        vals[i0]
    } else {
        vals.select_nth_unstable_by(i1, |a, b| a.total_cmp(b));
        let v1 = vals[i1];
        let v0 = *vals[..i1].iter().max_by(|a, b| a.total_cmp(b)).unwrap_or(&v1);
        v0 + frac * (v1 - v0)
    }
}

fn gaussian_blur_3x3_sigma08(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let mut temp = scratch::take::<f32>(h * w);
    let mut out = vec![0.0f32; h * w];
    let horiz = |(y, row_slice): (usize, &mut [f32])| {
        let base = y * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            row_slice[x] = GAUSS3_SIGMA08_SIDE * src[base + xm]
                + GAUSS3_SIGMA08_CENTER * src[base + x]
                + GAUSS3_SIGMA08_SIDE * src[base + xp];
        }
    };
    if h * w < RAYON_PIX_THRESH {
        temp.chunks_exact_mut(w).enumerate().for_each(horiz);
    } else {
        temp.par_chunks_exact_mut(w).enumerate().for_each(horiz);
    }

    let temp_slice: &[f32] = &temp;
    let vert = |(y, row_slice): (usize, &mut [f32])| {
        let ym = y.saturating_sub(1) * w;
        let yc = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            row_slice[x] = GAUSS3_SIGMA08_SIDE * temp_slice[ym + x]
                + GAUSS3_SIGMA08_CENTER * temp_slice[yc + x]
                + GAUSS3_SIGMA08_SIDE * temp_slice[yp + x];
        }
    };
    if h * w < RAYON_PIX_THRESH {
        out.chunks_exact_mut(w).enumerate().for_each(vert);
    } else {
        out.par_chunks_exact_mut(w).enumerate().for_each(vert);
    }
    out
}

/// 1. meteor_positive_diff_and_stats_rs:
/// Diferencia positiva max(0, curr - bg), media, desviación típica y
/// estimación robusta de ruido de fondo (mediana y MAD) en una sola pasada.
#[pyfunction]
pub fn meteor_positive_diff_and_stats_rs<'py>(
    py: Python<'py>,
    arr_curr: PyReadonlyArray2<'py, f32>,
    arr_bg: PyReadonlyArray2<'py, f32>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, f32, f32, f32, f32)> {
    let curr_view = arr_curr.as_array();
    let bg_view = arr_bg.as_array();
    let (h, w) = curr_view.dim();

    if bg_view.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Dimension mismatch: curr ({}, {}) vs bg ({}, {})",
            h, w, bg_view.dim().0, bg_view.dim().1
        )));
    }

    let mut out_diff = Array2::<f32>::zeros((h, w));

    let (mean_val, std_val, med_val, mad_val) = py.allow_threads(|| {
        let curr_slice = if let Some(s) = curr_view.as_slice() {
            s
        } else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let bg_slice = if let Some(s) = bg_view.as_slice() {
            s
        } else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let out_slice = out_diff.as_slice_mut().unwrap();

        let total_pixels = (h * w) as f64;
        if h == 0 || w == 0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let (sum_diff, sum_sq): (f64, f64) = out_slice
            .par_chunks_mut(w)
            .zip(curr_slice.par_chunks(w))
            .zip(bg_slice.par_chunks(w))
            .map(|((out_row, c_row), b_row)| {
                let mut s = 0.0f64;
                let mut sq = 0.0f64;
                for i in 0..w {
                    let d = c_row[i] - b_row[i];
                    if d > 0.0 {
                        out_row[i] = d;
                        let df = d as f64;
                        s += df;
                        sq += df * df;
                    }
                }
                (s, sq)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        let mean = if total_pixels > 0.0 {
            (sum_diff / total_pixels) as f32
        } else {
            0.0
        };
        let var = if total_pixels > 0.0 {
            ((sum_sq / total_pixels) - (mean as f64 * mean as f64)).max(0.0)
        } else {
            0.0
        };
        let std = var.sqrt() as f32;

        // Muestreo paso 4 para estimación robusta del ruido (mediana y MAD)
        let sample_cap = h.div_ceil(4) * w.div_ceil(4);
        let mut sample = Vec::with_capacity(sample_cap);
        for r in (0..h).step_by(4) {
            let row_offset = r * w;
            for c in (0..w).step_by(4) {
                sample.push(curr_slice[row_offset + c] - bg_slice[row_offset + c]);
            }
        }

        let med = median_f32(&mut sample);
        for x in sample.iter_mut() {
            *x = (*x - med).abs();
        }
        let mad = median_f32(&mut sample);

        (mean, std, med, mad)
    });

    Ok((out_diff.into_pyarray(py), mean_val, std_val, med_val, mad_val))
}

/// 2. compute_meteor_capsule_mask_rs:
/// Generación continua subpíxel de máscara de cápsula con desvanecimiento suave Hermite (smoothstep).
#[pyfunction]
#[pyo3(signature = (height, width, p_start, p_end, thick, feather_px=10.0))]
pub fn compute_meteor_capsule_mask_rs<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
    p_start: (f32, f32),
    p_end: (f32, f32),
    thick: f32,
    feather_px: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let mut mask = Array2::<f32>::zeros((height, width));

    py.allow_threads(|| {
        let mask_slice = mask.as_slice_mut().unwrap();
        fill_capsule_mask(mask_slice, height, width, p_start, p_end, thick, feather_px);
    });

    Ok(mask.into_pyarray(py))
}

/// 3. estimate_channel_percentile_rs:
/// Cálculo del percentil especificado (ej. 30%) por canal RGB sobre píxeles no enmascarados.
#[pyfunction]
#[pyo3(signature = (patch, mask=None, percentile=30.0))]
pub fn estimate_channel_percentile_rs<'py>(
    py: Python<'py>,
    patch: PyReadonlyArray3<'py, f32>,
    mask: Option<PyReadonlyArray2<'py, u8>>,
    percentile: f32,
) -> PyResult<Vec<f32>> {
    let patch_view = patch.as_array();
    let (h, w, c) = patch_view.dim();
    let mask_opt = mask.as_ref().map(|m| m.as_array());

    let res = py.allow_threads(|| {
        // Vía rápida de una sola pasada para RGB C-contiguo
        if c == 3 {
            if let Some(p_slice) = patch_view.as_slice() {
                let m_slice = mask_opt.as_ref().and_then(|m| m.as_slice());
                let n_pix = h * w;
                let mut v0 = Vec::with_capacity(n_pix);
                let mut v1 = Vec::with_capacity(n_pix);
                let mut v2 = Vec::with_capacity(n_pix);
                if let Some(ms) = m_slice {
                    for i in 0..n_pix {
                        if ms[i] == 0 {
                            let b = i * 3;
                            v0.push(p_slice[b]);
                            v1.push(p_slice[b + 1]);
                            v2.push(p_slice[b + 2]);
                        }
                    }
                } else {
                    for i in 0..n_pix {
                        let b = i * 3;
                        v0.push(p_slice[b]);
                        v1.push(p_slice[b + 1]);
                        v2.push(p_slice[b + 2]);
                    }
                }
                if v0.is_empty() && n_pix > 0 {
                    for i in 0..n_pix {
                        let b = i * 3;
                        v0.push(p_slice[b]);
                        v1.push(p_slice[b + 1]);
                        v2.push(p_slice[b + 2]);
                    }
                }
                return vec![
                    percentile_select(&mut v0, percentile),
                    percentile_select(&mut v1, percentile),
                    percentile_select(&mut v2, percentile),
                ];
            }
        }

        let mut out = vec![0.0f32; c];
        for ch in 0..c {
            let mut vals = Vec::with_capacity(h * w);
            for y in 0..h {
                for x in 0..w {
                    let is_valid = mask_opt.as_ref().map_or(true, |m| m[(y, x)] == 0);
                    if is_valid {
                        vals.push(patch_view[(y, x, ch)]);
                    }
                }
            }
            if vals.is_empty() {
                for y in 0..h {
                    for x in 0..w {
                        vals.push(patch_view[(y, x, ch)]);
                    }
                }
            }
            out[ch] = percentile_select(&mut vals, percentile);
        }
        out
    });

    Ok(res)
}

/// 4. blend_meteor_capsule_lighten_rs:
/// Fusión en modo Aclarar (Lighten) ponderada por máscara adaptativa.
/// Soporta:
/// - Mapeo homográfico inverso (Zero-Allocation de matrices full-frame).
/// - Fusión directa con desplazamiento local (x_offset, y_offset).
/// - Fusión en paralelo sobre imágenes pre-deformadas.
#[pyfunction]
#[pyo3(signature = (out_img, patch, mask, homography=None, x_offset=0, y_offset=0))]
pub fn blend_meteor_capsule_lighten_rs<'py>(
    py: Python<'py>,
    out_img: Bound<'py, PyArray3<f32>>,
    patch: PyReadonlyArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, f32>,
    homography: Option<PyReadonlyArray2<'py, f32>>,
    x_offset: usize,
    y_offset: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let patch_view = patch.as_array();
    let mask_view = mask.as_array();
    let (h_p, w_p, c_p) = patch_view.dim();
    let (h_m, w_m) = mask_view.dim();

    if (h_p, w_p) != (h_m, w_m) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Dimension mismatch between patch ({}, {}) and mask ({}, {})",
            h_p, w_p, h_m, w_m
        )));
    }

    let out_shape = unsafe { out_img.as_array().dim() };
    let (h_out, w_out, c_out) = out_shape;

    if c_p != 3 || c_out != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "blend_meteor_capsule_lighten_rs requires 3-channel RGB (got patch={}, out={})",
            c_p, c_out
        )));
    }

    let patch_slice = patch_view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("patch must be C-contiguous")
    })?;
    let mask_slice = mask_view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("mask must be C-contiguous")
    })?;

    // Inversión y preparación de matriz de homografía si está presente
    let h_inv_opt = if let Some(ref h_arr) = homography {
        let h_view = h_arr.as_array();
        if h_view.dim() == (3, 3) {
            let h_mat = nalgebra::Matrix3::new(
                h_view[(0, 0)] as f64, h_view[(0, 1)] as f64, h_view[(0, 2)] as f64,
                h_view[(1, 0)] as f64, h_view[(1, 1)] as f64, h_view[(1, 2)] as f64,
                h_view[(2, 0)] as f64, h_view[(2, 1)] as f64, h_view[(2, 2)] as f64,
            );
            let det = h_mat.determinant();
            // Graceful Fallback: si det es nulo, NaN o degenerado, cae en fallback directo
            if det.is_finite() && det.abs() > 1e-5 {
                h_mat.try_inverse().map(|inv| (h_mat, inv))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let out_slice = unsafe {
        out_img.as_slice_mut().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("out_img must be C-contiguous: {:?}", e))
        })?
    };

    py.allow_threads(move || {
        if let Some((h_mat, h_inv)) = h_inv_opt {
            // Caso 1: Proyección Homográfica Inversa sobre Bounding Box Acotada
            let corners = [
                nalgebra::Vector3::new(0.0f64, 0.0f64, 1.0f64),
                nalgebra::Vector3::new((w_p - 1) as f64, 0.0f64, 1.0f64),
                nalgebra::Vector3::new((w_p - 1) as f64, (h_p - 1) as f64, 1.0f64),
                nalgebra::Vector3::new(0.0f64, (h_p - 1) as f64, 1.0f64),
            ];

            let mut min_x = f64::MAX;
            let mut max_x = f64::MIN;
            let mut min_y = f64::MAX;
            let mut max_y = f64::MIN;

            for c in &corners {
                let p = h_mat * c;
                if p.z.abs() > 1e-9 {
                    let px = p.x / p.z;
                    let py = p.y / p.z;
                    if px < min_x { min_x = px; }
                    if px > max_x { max_x = px; }
                    if py < min_y { min_y = py; }
                    if py > max_y { max_y = py; }
                }
            }

            let bx1 = (min_x.floor() as isize - 2).max(0) as usize;
            let bx2 = ((max_x.ceil() as isize + 3).max(0) as usize).min(w_out);
            let by1 = (min_y.floor() as isize - 2).max(0) as usize;
            let by2 = ((max_y.ceil() as isize + 3).max(0) as usize).min(h_out);

            if bx1 < bx2 && by1 < by2 {
                let row_stride = w_out * 3;
                let m00 = h_inv[(0, 0)];
                let m01 = h_inv[(0, 1)];
                let m02 = h_inv[(0, 2)];
                let m10 = h_inv[(1, 0)];
                let m11 = h_inv[(1, 1)];
                let m12 = h_inv[(1, 2)];
                let m20 = h_inv[(2, 0)];
                let m21 = h_inv[(2, 1)];
                let m22 = h_inv[(2, 2)];
                let x0_f = bx1 as f64;
                let max_sx = (w_p - 1) as f32;
                let max_sy = (h_p - 1) as f32;

                out_slice[by1 * row_stride..by2 * row_stride]
                    .par_chunks_exact_mut(row_stride)
                    .enumerate()
                    .for_each(|(dy, row_dst)| {
                        let y_f = (by1 + dy) as f64;
                        let mut hx = m00 * x0_f + m01 * y_f + m02;
                        let mut hy = m10 * x0_f + m11 * y_f + m12;
                        let mut hz = m20 * x0_f + m21 * y_f + m22;
                        for x_dst in bx1..bx2 {
                            if hz.abs() > 1e-9 {
                                let inv_z = 1.0 / hz;
                                let sx = (hx * inv_z) as f32;
                                let sy = (hy * inv_z) as f32;

                                if sx >= 0.0 && sx < max_sx && sy >= 0.0 && sy < max_sy {
                                    let m = sample_bilinear_2d(mask_slice, w_p, h_p, sx, sy);
                                    if m > 1e-5 {
                                        let px = x_dst * 3;
                                        let rgb = sample_bilinear_rgb(patch_slice, w_p, h_p, sx, sy);
                                        for ch in 0..3 {
                                            let diff = rgb[ch] - row_dst[px + ch];
                                            if diff > 0.0 {
                                                row_dst[px + ch] += m * diff;
                                            }
                                        }
                                    }
                                }
                            }
                            hx += m00;
                            hy += m10;
                            hz += m20;
                        }
                    });
            }
        } else if x_offset == 0 && y_offset == 0 && (h_p, w_p) == (h_out, w_out) {
            // Caso 2: Imágenes del mismo tamaño (ej. parche pre-proyectado)
            out_slice
                .par_chunks_mut(w_out * 3)
                .zip(patch_slice.par_chunks(w_out * 3))
                .zip(mask_slice.par_chunks(w_out))
                .for_each(|((out_row, patch_row), mask_row)| {
                    for x in 0..w_out {
                        let m = mask_row[x];
                        if m > 1e-5 {
                            let base_idx = x * 3;
                            for ch in 0..3 {
                                let diff = patch_row[base_idx + ch] - out_row[base_idx + ch];
                                if diff > 0.0 {
                                    out_row[base_idx + ch] += m * diff;
                                }
                            }
                        }
                    }
                });
        } else {
            // Caso 3: Inserción directa con offset (x_offset, y_offset) acotada a filas activas
            let max_y = (y_offset + h_p).min(h_out);
            let max_x = (x_offset + w_p).min(w_out);
            let valid_w = max_x.saturating_sub(x_offset);

            if y_offset < max_y && valid_w > 0 {
                let row_stride = w_out * 3;
                out_slice[y_offset * row_stride..max_y * row_stride]
                    .par_chunks_exact_mut(row_stride)
                    .enumerate()
                    .for_each(|(y_local, row_dst)| {
                        let row_p_offset = y_local * w_p * 3;
                        let row_m_offset = y_local * w_p;

                        for x_local in 0..valid_w {
                            let m = mask_slice[row_m_offset + x_local];
                            if m > 1e-5 {
                                let px_dst = (x_offset + x_local) * 3;
                                let px_p = row_p_offset + x_local * 3;

                                for ch in 0..3 {
                                    let diff = patch_slice[px_p + ch] - row_dst[px_dst + ch];
                                    if diff > 0.0 {
                                        row_dst[px_dst + ch] += m * diff;
                                    }
                                }
                            }
                        }
                    });
            }
        }
    });

    Ok(out_img)
}

type SegmentInput = ((f64, f64), (f64, f64), f64, f64);
type SegmentMerged = ((f64, f64), (f64, f64), f64, f64, Vec<(f64, f64)>);

fn max_diameter_pair(pts: &[(f64, f64)]) -> ((f64, f64), (f64, f64), f64) {
    let mut best_d2 = -1.0f64;
    let mut p_start = pts[0];
    let mut p_end = pts[0];
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let dx = pts[j].0 - pts[i].0;
            let dy = pts[j].1 - pts[i].1;
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
                p_start = pts[i];
                p_end = pts[j];
            }
        }
    }
    (p_start, p_end, best_d2.max(0.0).sqrt())
}

/// 5. merge_collinear_segments_rs:
/// Fusiona segmentos colineales fragmentados evitando matrices de distancia NxN en Python.
#[pyfunction]
#[pyo3(signature = (segments, max_gap=24.0, angle_tol=10.0, min_seed_len=12.0))]
pub fn merge_collinear_segments_rs(
    segments: Vec<SegmentInput>,
    max_gap: f64,
    angle_tol: f64,
    min_seed_len: f64,
) -> Vec<SegmentMerged> {
    if segments.is_empty() {
        return Vec::new();
    }

    struct Item {
        p1: (f64, f64),
        p2: (f64, f64),
        ang: f64,
        len: f64,
        w: f64,
    }

    let items: Vec<Item> = segments
        .into_iter()
        .map(|(p1, p2, _l, w)| {
            let dx = p2.0 - p1.0;
            let dy = p2.1 - p1.1;
            let len = dx.hypot(dy);
            let ang = dy.atan2(dx).to_degrees().rem_euclid(180.0);
            Item { p1, p2, ang, len, w }
        })
        .collect();

    let n = items.len();
    let mut used = vec![false; n];
    let mut merged = Vec::new();
    let max_gap_sq = max_gap * max_gap;
    let min_seed_len_sq = min_seed_len * min_seed_len;

    #[inline(always)]
    fn dist_sq(a: (f64, f64), b: (f64, f64)) -> f64 {
        let dx = a.0 - b.0;
        let dy = a.1 - b.1;
        dx * dx + dy * dy
    }

    for i in 0..n {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut track_pts = vec![items[i].p1, items[i].p2];
        let ang_base = items[i].ang;
        let rad = ang_base.to_radians();
        let (ux, uy) = (rad.cos(), rad.sin());
        let mut max_w = items[i].w;

        let proj1 = items[i].p1.0 * ux + items[i].p1.1 * uy;
        let proj2 = items[i].p2.0 * ux + items[i].p2.1 * uy;
        let (mut min_proj, mut p_start, mut max_proj, mut p_end) = if proj1 <= proj2 {
            (proj1, items[i].p1, proj2, items[i].p2)
        } else {
            (proj2, items[i].p2, proj1, items[i].p1)
        };
        let mut curr_len_sq = dist_sq(p_start, p_end);

        let mut changed = true;
        while changed {
            changed = false;

            for j in 0..n {
                if used[j] {
                    continue;
                }
                let cand = &items[j];
                let mut ang_diff = (cand.ang - ang_base).abs();
                if ang_diff > 90.0 {
                    ang_diff = 180.0 - ang_diff;
                }
                if ang_diff > angle_tol {
                    continue;
                }

                let min_d2 = dist_sq(cand.p1, p_end)
                    .min(dist_sq(cand.p2, p_end))
                    .min(dist_sq(cand.p1, p_start))
                    .min(dist_sq(cand.p2, p_start));

                if min_d2 > 16.0 && curr_len_sq < min_seed_len_sq && cand.len < min_seed_len {
                    continue;
                }

                if min_d2 <= max_gap_sq {
                    track_pts.push(cand.p1);
                    track_pts.push(cand.p2);
                    for &pt in &[cand.p1, cand.p2] {
                        let pr = pt.0 * ux + pt.1 * uy;
                        if pr < min_proj {
                            min_proj = pr;
                            p_start = pt;
                        }
                        if pr > max_proj {
                            max_proj = pr;
                            p_end = pt;
                        }
                    }
                    curr_len_sq = dist_sq(p_start, p_end);
                    used[j] = true;
                    if cand.w > max_w {
                        max_w = cand.w;
                    }
                    changed = true;
                    break;
                }
            }
        }

        let (pt_start, pt_end, tot_len) = max_diameter_pair(&track_pts);
        merged.push((pt_start, pt_end, tot_len, max_w, track_pts));
    }

    merged
}

/// 6. extract_meteor_net_patch_rs:
/// Fusiona máscara de cápsula + percentil 30% RGB de cielo + delta + puerta de ruido MAD negativa + blur 3x3.
#[pyfunction]
#[pyo3(signature = (patch_rgb, p_start, p_end, thick, feather_px=10.0))]
pub fn extract_meteor_net_patch_rs<'py>(
    py: Python<'py>,
    patch_rgb: PyReadonlyArray3<'py, f32>,
    p_start: (f32, f32),
    p_end: (f32, f32),
    thick: f32,
    feather_px: f32,
) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<f32>>)> {
    let p_arr = patch_rgb.as_array();
    let (h, w, ch) = p_arr.dim();
    if ch != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "extract_meteor_net_patch_rs requires 3-channel RGB, got {}",
            ch
        )));
    }
    if h == 0 || w == 0 {
        return Ok((
            Array3::<f32>::zeros((h, w, 3)).into_pyarray(py),
            Array2::<f32>::zeros((h, w)).into_pyarray(py),
        ));
    }
    let p_std = p_arr.as_standard_layout();
    let p_slice = p_std.as_slice().unwrap();

    let (delta_arr, mask_arr) = py.allow_threads(|| {
        let n_pix = h * w;
        let mut mask_capsule = scratch::take::<f32>(n_pix);
        fill_capsule_mask(&mut mask_capsule, h, w, p_start, p_end, thick, feather_px);

        // 1. Percentil 30% por canal RGB en píxeles de cielo (mask_capsule <= 0.5)
        let mut v0 = Vec::with_capacity(n_pix);
        let mut v1 = Vec::with_capacity(n_pix);
        let mut v2 = Vec::with_capacity(n_pix);
        let mut sky_count = 0usize;
        for i in 0..n_pix {
            if mask_capsule[i] <= 0.5 {
                let b = i * 3;
                v0.push(p_slice[b]);
                v1.push(p_slice[b + 1]);
                v2.push(p_slice[b + 2]);
                sky_count += 1;
            }
        }
        if sky_count == 0 {
            for i in 0..n_pix {
                let b = i * 3;
                v0.push(p_slice[b]);
                v1.push(p_slice[b + 1]);
                v2.push(p_slice[b + 2]);
            }
        }
        let bg = [
            percentile_select(&mut v0, 30.0),
            percentile_select(&mut v1, 30.0),
            percentile_select(&mut v2, 30.0),
        ];

        // 2. Delta RGB + luma diferencial + estadística MAD sobre la cola negativa del cielo
        let mut delta_vec = vec![0.0f32; n_pix * 3];
        let mut delta_lum = scratch::take::<f32>(n_pix);
        let use_sky_subset = sky_count > 25;
        let mut neg_abs = Vec::with_capacity(n_pix / 2);
        let mut sum_sky = 0.0f64;
        let mut sum_sq_sky = 0.0f64;
        let mut cnt_sky = 0usize;

        for i in 0..n_pix {
            let b = i * 3;
            let d0 = p_slice[b] - bg[0];
            let d1 = p_slice[b + 1] - bg[1];
            let d2 = p_slice[b + 2] - bg[2];
            delta_vec[b] = d0;
            delta_vec[b + 1] = d1;
            delta_vec[b + 2] = d2;
            let dl = 0.299 * d0 + 0.587 * d1 + 0.114 * d2;
            delta_lum[i] = dl;

            if !use_sky_subset || mask_capsule[i] <= 0.5 {
                let dl64 = dl as f64;
                sum_sky += dl64;
                sum_sq_sky += dl64 * dl64;
                cnt_sky += 1;
                if dl < 0.0 {
                    neg_abs.push(-dl);
                }
            }
        }

        let sigma_sky = if neg_abs.len() > 10 {
            1.4826 * median_f32(&mut neg_abs)
        } else if cnt_sky > 0 {
            let mean = sum_sky / cnt_sky as f64;
            ((sum_sq_sky / cnt_sky as f64) - mean * mean).max(0.0).sqrt() as f32
        } else {
            0.003
        };

        let noise_floor = (2.0 * sigma_sky).max(0.003);
        let noise_ceil = (3.5 * sigma_sky).max(0.008);
        let inv_span = 1.0 / (noise_ceil - noise_floor).max(1e-5);

        for i in 0..n_pix {
            let gate = ((delta_lum[i] - noise_floor) * inv_span).clamp(0.0, 1.0);
            mask_capsule[i] *= gate;
        }

        let mask_blur = gaussian_blur_3x3_sigma08(&mask_capsule, h, w);
        (
            Array3::from_shape_vec((h, w, 3), delta_vec).unwrap(),
            Array2::from_shape_vec((h, w), mask_blur).unwrap(),
        )
    });

    Ok((delta_arr.into_pyarray(py), mask_arr.into_pyarray(py)))
}

/// 7. meteor_detect_preprocess_rs:
/// Fusiona RGB->Gray (o 2D directo) + diferencia positiva + mediana/MAD paso 4 + sky_mask +
/// GaussianBlur(3x3, sigma=0.8) + umbralizado binario u8 (0/255) en una sola llamada Rust.
#[pyfunction]
#[pyo3(signature = (img_curr, img_bg, sky_mask_u8=None, sensitivity_sigma=4.0))]
pub fn meteor_detect_preprocess_rs<'py>(
    py: Python<'py>,
    img_curr: PyReadonlyArrayDyn<'py, f32>,
    img_bg: PyReadonlyArrayDyn<'py, f32>,
    sky_mask_u8: Option<PyReadonlyArray2<'py, u8>>,
    sensitivity_sigma: f32,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u8>>, f32, f32, f32)> {
    let c_arr = img_curr.as_array();
    let b_arr = img_bg.as_array();
    let c_shape = c_arr.shape();
    let b_shape = b_arr.shape();

    if c_shape.len() < 2 || c_shape.len() > 3 || b_shape.len() < 2 || b_shape.len() > 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img_curr and img_bg must be 2D or 3D float32 arrays",
        ));
    }
    let (h, w) = (c_shape[0], c_shape[1]);
    if b_shape[0] != h || b_shape[1] != w {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Dimension mismatch: curr ({}, {}) vs bg ({}, {})",
            h, w, b_shape[0], b_shape[1]
        )));
    }
    let c_ch = if c_shape.len() == 3 { c_shape[2] } else { 1 };
    let b_ch = if b_shape.len() == 3 { b_shape[2] } else { 1 };
    if (c_ch != 1 && c_ch < 3) || (b_ch != 1 && b_ch < 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "3D arrays must have at least 3 channels",
        ));
    }

    let mask_view = sky_mask_u8.as_ref().map(|m| m.as_array());
    if let Some(ref ma) = mask_view {
        if ma.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "sky_mask_u8 shape {:?} != ({}, {})",
                ma.dim(),
                h,
                w
            )));
        }
    }
    let mask_std = mask_view.as_ref().map(|ma| ma.as_standard_layout());
    let mask_slice = mask_std.as_ref().and_then(|m| m.as_slice());

    let c_std = c_arr.as_standard_layout();
    let b_std = b_arr.as_standard_layout();
    let c_slice = c_std.as_slice().unwrap();
    let b_slice = b_std.as_slice().unwrap();

    if h == 0 || w == 0 {
        return Ok((
            Array2::<f32>::zeros((h, w)).into_pyarray(py),
            Array2::<u8>::zeros((h, w)).into_pyarray(py),
            0.0,
            0.0,
            0.0,
        ));
    }

    let (diff_arr, bin_arr, med, mad, thresh_val) = py.allow_threads(|| {
        #[inline(always)]
        fn luma_at(slice: &[f32], ch: usize, pix_idx: usize) -> f32 {
            if ch == 1 {
                slice[pix_idx]
            } else {
                let b = pix_idx * ch;
                0.299 * slice[b] + 0.587 * slice[b + 1] + 0.114 * slice[b + 2]
            }
        }

        // 1. Muestreo paso 4 de diferencia firmada (curr - bg) para mediana y MAD robustos
        let mut sample = Vec::with_capacity(h.div_ceil(4) * w.div_ceil(4));
        for r in (0..h).step_by(4) {
            let row_base = r * w;
            for c in (0..w).step_by(4) {
                let idx = row_base + c;
                sample.push(luma_at(c_slice, c_ch, idx) - luma_at(b_slice, b_ch, idx));
            }
        }
        let med = median_f32(&mut sample);
        for v in sample.iter_mut() {
            *v = (*v - med).abs();
        }
        let mad = median_f32(&mut sample);
        let sigma_robust = 1.4826 * mad;
        let thresh_val = med + (sensitivity_sigma * 0.72) * sigma_robust.max(0.0025);

        // 2. Diferencia positiva + aplicación de máscara de cielo en una pasada paralela
        let mut diff_vec = vec![0.0f32; h * w];
        diff_vec
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(r, d_row)| {
                let row_base = r * w;
                let m_row = mask_slice.map(|ms| &ms[row_base..row_base + w]);
                for c in 0..w {
                    let idx = row_base + c;
                    let d = (luma_at(c_slice, c_ch, idx) - luma_at(b_slice, b_ch, idx)).max(0.0);
                    d_row[c] = match m_row {
                        Some(mr) => {
                            let mv = mr[c];
                            if mv == 0 {
                                0.0
                            } else if mv == 1 {
                                d
                            } else {
                                d * (mv as f32)
                            }
                        }
                        None => d,
                    };
                }
            });

        // 3. Blur 3x3 (sigma=0.8) fusionado con umbralizado directo a bin_u8 (ahorra diff_smooth y bin_mask f32)
        let mut temp = scratch::take::<f32>(h * w);
        temp.par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, t_row)| {
                let base = y * w;
                for x in 0..w {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    t_row[x] = GAUSS3_SIGMA08_SIDE * diff_vec[base + xm]
                        + GAUSS3_SIGMA08_CENTER * diff_vec[base + x]
                        + GAUSS3_SIGMA08_SIDE * diff_vec[base + xp];
                }
            });

        let mut bin_vec = vec![0u8; h * w];
        bin_vec
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, b_row)| {
                let ym = y.saturating_sub(1) * w;
                let yc = y * w;
                let yp = (y + 1).min(h - 1) * w;
                for x in 0..w {
                    let sm = GAUSS3_SIGMA08_SIDE * temp[ym + x]
                        + GAUSS3_SIGMA08_CENTER * temp[yc + x]
                        + GAUSS3_SIGMA08_SIDE * temp[yp + x];
                    b_row[x] = if sm > thresh_val { 255 } else { 0 };
                }
            });

        (
            Array2::from_shape_vec((h, w), diff_vec).unwrap(),
            Array2::from_shape_vec((h, w), bin_vec).unwrap(),
            med,
            mad,
            thresh_val,
        )
    });

    Ok((
        diff_arr.into_pyarray(py),
        bin_arr.into_pyarray(py),
        med,
        mad,
        thresh_val,
    ))
}
