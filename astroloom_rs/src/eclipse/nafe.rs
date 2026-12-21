use num_complex::Complex;
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::common::{next_fast_len_235, RealFft2dPlan};
use crate::scratch;
use super::hdr::percentile_exact_f32;
use super::median_f32;

#[inline(always)]
fn sanitize_01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline(always)]
fn fast_ndtr(x: f32) -> f32 {
    let z = (x.abs() / std::f32::consts::SQRT_2) as f64;
    let p = 0.3275911f64;
    let a1 = 0.254829592f64;
    let a2 = -0.284496736f64;
    let a3 = 1.421413741f64;
    let a4 = -1.453152027f64;
    let a5 = 1.061405429f64;
    let t = 1.0f64 / (1.0f64 + p * z);
    let poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    let erf_val = 1.0f64 - poly * (-z * z).exp();
    let phi = 0.5f64 * (1.0f64 + erf_val);
    let res = if x >= 0.0 { phi } else { 1.0f64 - phi };
    res as f32
}

fn nafe_neighbourhood_raw(n: usize) -> Vec<f32> {
    let half = (n / 2) as isize;
    let mut sig = [0.0f64; 12];
    for m in 1..=12 {
        sig[m - 1] = 2.0f64.powf((m as f64) / 2.0);
    }
    let norm_factor = 2.0f64 * std::f64::consts::PI
        / sig.iter().map(|&s| s.powf(-0.5)).sum::<f64>();

    let mut kernel = vec![0.0f32; n * n];
    for y in 0..n {
        let dy = (y as isize - half) as f64;
        let dy2 = dy * dy;
        for x in 0..n {
            let dx = (x as isize - half) as f64;
            let r2 = dx * dx + dy2;
            let mut g = 0.0f64;
            for &s in &sig {
                let term = (-0.5 * r2 / (s * s)).exp() / (2.0 * std::f64::consts::PI * s.sqrt());
                g += term;
            }
            kernel[y * n + x] = (g * norm_factor) as f32;
        }
    }
    kernel
}

pub struct RealFft2DHelper {
    plan: RealFft2dPlan,
    pub spec_w: usize,
}

impl RealFft2DHelper {
    pub fn new(ph: usize, pw: usize) -> Self {
        let plan = RealFft2dPlan::new(ph, pw);
        let spec_w = plan.spec_w;
        Self { plan, spec_w }
    }

    pub fn forward_2d(&self, in_real: &[f32], out_spec: &mut [Complex<f32>]) {
        self.plan.forward_2d(in_real, out_spec);
    }

    pub fn inverse_2d(&self, in_spec: &[Complex<f32>], out_real: &mut [f32]) {
        self.plan.inverse_2d(in_spec, out_real);
    }

    pub fn convolve_with_kernel(
        &self,
        x: &[f32],
        h: usize,
        w: usize,
        n: usize,
        kf: &[Complex<f32>],
        out_cropped: &mut [f32],
    ) {
        let ph = self.plan.ph;
        let pw = self.plan.pw;
        let spec_w = self.spec_w;
        let half = n / 2;

        let mut padded_x = scratch::take_zeroed::<f32>(ph * pw);
        for y in 0..h {
            padded_x[y * pw..y * pw + w].copy_from_slice(&x[y * w..(y + 1) * w]);
        }

        let mut spec_x = scratch::take_zeroed::<Complex<f32>>(ph * spec_w);
        self.forward_2d(&padded_x, &mut spec_x);

        spec_x.par_iter_mut().zip(kf.par_iter()).for_each(|(sx, k)| {
            *sx *= *k;
        });

        let mut out_padded = scratch::take_zeroed::<f32>(ph * pw);
        self.inverse_2d(&spec_x, &mut out_padded);

        out_cropped
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row_out)| {
                let src_y = half + y;
                let src_offset = src_y * pw + half;
                row_out.copy_from_slice(&out_padded[src_offset..src_offset + w]);
            });
    }
}

/// 18. apply_nafe_rs:
/// Ecualización difusa adaptativa al ruido (NAFE - Miloslav Druckmüller 2013) en Rust con Rayon.
/// Evalúa el vecindario difuso multiescala mediante FFT 2D en memoria realfft/rustfft,
/// paraleliza la convolución de niveles a lo largo de los núcleos de CPU y aplica modo Overlay.
#[pyfunction]
#[pyo3(signature = (
    image,
    center_x,
    center_y,
    radius_min = 10.0,
    sigma = None,
    n = 129,
    level_step = 0.01,
    blend_ratio = 0.79,
    use_overlay = true,
    valid_mask = None
))]
pub fn apply_nafe_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    center_x: f32,
    center_y: f32,
    radius_min: f32,
    sigma: Option<f32>,
    n: usize,
    level_step: f32,
    blend_ratio: f32,
    use_overlay: bool,
    valid_mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    if n % 2 != 1 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "n debe ser impar",
        ));
    }

    let shape = image.shape().to_vec();
    let is_3d = shape.len() == 3;
    let (h, w) = if is_3d {
        if shape[2] != 3 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "3D image must have 3 channels",
            ));
        }
        (shape[0], shape[1])
    } else if shape.len() == 2 {
        (shape[0], shape[1])
    } else {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "image must have 2 or 3 dimensions",
        ));
    };
    if h == 0 || w == 0 || n == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "image dimensions and n must be > 0",
        ));
    }

    let img_slice = image.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("Array must be C-contiguous"))?;
    let ext_mask_slice = match valid_mask.as_ref() {
        Some(vm) => {
            if vm.shape() != [h, w] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "valid_mask no coincide con las dimensiones de la imagen",
                ));
            }
            Some(vm.as_slice().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("valid_mask must be C-contiguous")
            })?)
        }
        None => None,
    };

    let out_vec = py.allow_threads(|| {
        let n_pixels = h * w;
        let mut lum = scratch::take_zeroed::<f32>(n_pixels);
        if is_3d {
            lum.par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, lum_row)| {
                    let base_idx = y * w * 3;
                    for x in 0..w {
                        let idx3 = base_idx + x * 3;
                        let r = sanitize_01(img_slice[idx3]);
                        let g = sanitize_01(img_slice[idx3 + 1]);
                        let b = sanitize_01(img_slice[idx3 + 2]);
                        lum_row[x] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    }
                });
        } else {
            for i in 0..n_pixels {
                lum[i] = sanitize_01(img_slice[i]);
            }
        }

        let min_r = (radius_min - 2.5).max(0.0);
        let min_r_sq = min_r * min_r;
        let mut m = vec![false; n_pixels];
        let mut dist = scratch::take_zeroed::<f32>(n_pixels);

        dist.par_chunks_exact_mut(w)
            .zip(m.par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(y, (d_row, m_row))| {
                let dy = y as f32 - center_y;
                let dy2 = dy * dy;
                let row_off = y * w;
                for x in 0..w {
                    let dx = x as f32 - center_x;
                    let d = (dx * dx + dy2).sqrt();
                    let ext_ok = ext_mask_slice.map_or(true, |em| em[row_off + x]);
                    d_row[x] = d;
                    m_row[x] = ext_ok && (dx * dx + dy2) >= min_r_sq;
                }
            });

        let any_m = m.iter().any(|&v| v);
        if !any_m {
            return if is_3d {
                img_slice.to_vec()
            } else {
                lum.into_vec()
            };
        }

        let sigma_val = match sigma {
            Some(s) if s.is_finite() && s > 0.0 => s.max(1e-4),
            _ => {
                let mut dist_samples: Vec<f32> = dist
                    .iter()
                    .zip(m.iter())
                    .filter_map(|(&d, &is_m)| if is_m { Some(d) } else { None })
                    .collect();
                if dist_samples.is_empty() {
                    0.035
                } else {
                    let far_r = percentile_exact_f32(&mut dist_samples, 85.0);
                    let mut sky_samples: Vec<f32> = lum
                        .iter()
                        .zip(dist.iter())
                        .zip(m.iter())
                        .filter_map(|((&l, &d), &is_m)| if is_m && d >= far_r { Some(l) } else { None })
                        .collect();
                    if sky_samples.len() > 50 {
                        let med_sky = median_f32(&mut sky_samples);
                        let mut diffs: Vec<f32> = sky_samples.iter().map(|&v| (v - med_sky).abs()).collect();
                        let mad_sky = 1.4826f32 * median_f32(&mut diffs);
                        (12.0f32 * mad_sky).max(0.02)
                    } else {
                        0.035
                    }
                }
            }
        };

        let mut a0 = scratch::take_zeroed::<f32>(n_pixels);
        let mut mf = scratch::take_zeroed::<f32>(n_pixels);
        for i in 0..n_pixels {
            if m[i] {
                a0[i] = lum[i];
                mf[i] = 1.0;
            }
        }

        let ph = next_fast_len_235(h + n - 1, false);
        let pw = next_fast_len_235(w + n - 1, false);
        let fft_helper = RealFft2DHelper::new(ph, pw);

        let kernel_spatial = nafe_neighbourhood_raw(n);
        let mut padded_k = scratch::take_zeroed::<f32>(ph * pw);
        for y in 0..n {
            padded_k[y * pw..y * pw + n].copy_from_slice(&kernel_spatial[y * n..(y + 1) * n]);
        }
        let mut kf = scratch::take_zeroed::<Complex<f32>>(ph * fft_helper.spec_w);
        fft_helper.forward_2d(&padded_k, &mut kf);

        let mut norm = scratch::take_zeroed::<f32>(n_pixels);
        fft_helper.convolve_with_kernel(&mf, h, w, n, &kf, &mut norm);
        for v in norm.iter_mut() {
            *v = v.max(1e-12);
        }

        let mut v_vals = Vec::new();
        for i in 0..n_pixels {
            if m[i] {
                v_vals.push(a0[i] as f64);
            }
        }
        let lo = v_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let mut t = vec![lo - sigma_val as f64];
        while (t.last().copied().unwrap() < hi || t.len() < 2) && t.len() < 16384 {
            let last = *t.last().unwrap();
            let step = ((sigma_val as f64) / 2.0)
                .max((level_step.max(0.0) as f64) * (last - lo))
                .max(1e-6);
            t.push(last + step);
        }

        let n_intervals = t.len() - 1;
        let mut bucket_pixels: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_intervals];

        for i in 0..n_pixels {
            if m[i] {
                let val = a0[i] as f64;
                let k = t.partition_point(|&tv| tv <= val).saturating_sub(1).min(n_intervals - 1);
                bucket_pixels[k].push((i, val));
            }
        }

        let mut needed_levels = vec![false; t.len()];
        for (k, bucket) in bucket_pixels.iter().enumerate() {
            if !bucket.is_empty() {
                needed_levels[k] = true;
                needed_levels[k + 1] = true;
            }
        }

        // Streaming secuencial por niveles con solo 2 buffers activos (prev/cur) y Rayon
        // solo dentro de cada paso/FFT: evita Rayon anidado y picos de >4 GB.
        let mut out = vec![0.5f32; n_pixels];
        let mut tmp = scratch::take_zeroed::<f32>(n_pixels);
        let mut prev_buf = scratch::take_zeroed::<f32>(n_pixels);
        let mut cur_buf = scratch::take_zeroed::<f32>(n_pixels);
        let mut prev_level_idx: Option<usize> = None;

        for j in 0..t.len() {
            if !needed_levels[j] {
                prev_level_idx = None;
                continue;
            }
            let tj = t[j] as f32;
            tmp.par_iter_mut()
                .zip(m.par_iter())
                .zip(a0.par_iter())
                .for_each(|((dst, &is_m), &av)| {
                    *dst = if is_m {
                        fast_ndtr((tj - av) / sigma_val)
                    } else {
                        0.0
                    };
                });

            fft_helper.convolve_with_kernel(&tmp, h, w, n, &kf, &mut cur_buf);
            cur_buf
                .par_iter_mut()
                .zip(norm.par_iter())
                .for_each(|(c, &nv)| {
                    *c /= nv;
                });

            if j > 0 && prev_level_idx == Some(j - 1) && !bucket_pixels[j - 1].is_empty() {
                let k = j - 1;
                let tj0 = t[k];
                let tj1 = t[k + 1];
                let inv_dt = 1.0 / (tj1 - tj0).max(1e-12);
                for &(p, vp) in &bucket_pixels[k] {
                    let f = ((vp - tj0) * inv_dt) as f32;
                    let val = prev_buf[p] + f * (cur_buf[p] - prev_buf[p]);
                    out[p] = if val.is_finite() { val } else { 0.5 };
                }
            }

            std::mem::swap(&mut prev_buf, &mut cur_buf);
            prev_level_idx = Some(j);
        }

        for v in out.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }

        let blend = blend_ratio.clamp(0.0, 1.0);
        let total_out_size = if is_3d { n_pixels * 3 } else { n_pixels };
        let mut final_out = vec![0.0f32; total_out_size];

        if use_overlay {
            if is_3d {
                final_out
                    .par_chunks_exact_mut(w * 3)
                    .enumerate()
                    .for_each(|(y, row_out)| {
                        let base_pix = y * w;
                        let base_src = y * w * 3;
                        for x in 0..w {
                            let pix_idx = base_pix + x;
                            let src_idx = base_src + x * 3;
                            let eq = out[pix_idx];
                            let is_valid = m[pix_idx];

                            for c in 0..3 {
                                if !is_valid {
                                    row_out[x * 3 + c] = 0.0;
                                } else {
                                    let orig = sanitize_01(img_slice[src_idx + c]);
                                    let ov = if orig < 0.5 {
                                        2.0 * orig * eq
                                    } else {
                                        1.0 - 2.0 * (1.0 - orig) * (1.0 - eq)
                                    };
                                    let fin = (1.0 - blend) * orig + blend * ov;
                                    row_out[x * 3 + c] = fin.clamp(0.0, 1.0);
                                }
                            }
                        }
                    });
            } else {
                final_out
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(y, row_out)| {
                        let base_pix = y * w;
                        for x in 0..w {
                            let pix_idx = base_pix + x;
                            let eq = out[pix_idx];
                            let is_valid = m[pix_idx];
                            if !is_valid {
                                row_out[x] = 0.0;
                            } else {
                                let orig = sanitize_01(img_slice[pix_idx]);
                                let ov = if orig < 0.5 {
                                    2.0 * orig * eq
                                } else {
                                    1.0 - 2.0 * (1.0 - orig) * (1.0 - eq)
                                };
                                let fin = (1.0 - blend) * orig + blend * ov;
                                row_out[x] = fin.clamp(0.0, 1.0);
                            }
                        }
                    });
            }
        } else {
            if is_3d {
                final_out
                    .par_chunks_exact_mut(w * 3)
                    .enumerate()
                    .for_each(|(y, row_out)| {
                        let base_pix = y * w;
                        let base_src = y * w * 3;
                        for x in 0..w {
                            let pix_idx = base_pix + x;
                            let src_idx = base_src + x * 3;
                            let eq = out[pix_idx];
                            let is_valid = m[pix_idx];

                            for c in 0..3 {
                                if !is_valid {
                                    row_out[x * 3 + c] = 0.0;
                                } else {
                                    let orig = sanitize_01(img_slice[src_idx + c]);
                                    let fin = (1.0 - blend) * orig + blend * eq;
                                    row_out[x * 3 + c] = fin.clamp(0.0, 1.0);
                                }
                            }
                        }
                    });
            } else {
                final_out
                    .par_chunks_exact_mut(w)
                    .enumerate()
                    .for_each(|(y, row_out)| {
                        let base_pix = y * w;
                        for x in 0..w {
                            let pix_idx = base_pix + x;
                            let eq = out[pix_idx];
                            let is_valid = m[pix_idx];
                            if !is_valid {
                                row_out[x] = 0.0;
                            } else {
                                let orig = sanitize_01(img_slice[pix_idx]);
                                let fin = (1.0 - blend) * orig + blend * eq;
                                row_out[x] = fin.clamp(0.0, 1.0);
                            }
                        }
                    });
            }
        }

        final_out
    });

    let arr = ArrayD::from_shape_vec(IxDyn(&shape), out_vec).map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Failed to create ArrayD: {}", e))
    })?;
    Ok(arr.into_pyarray(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_fft_2d_inverse_recovers_even_and_odd_widths_with_non_zero_dc_imag_drift() {
        for &(ph, pw) in &[(16usize, 16usize), (16usize, 15usize)] {
            let helper = RealFft2DHelper::new(ph, pw);
            let mut spatial = vec![0.0f32; ph * pw];
            for y in 0..ph {
                for x in 0..pw {
                    spatial[y * pw + x] = ((x + y) as f32) * 0.02 + 0.1;
                }
            }
            let mut spec = vec![Complex::new(0.0f32, 0.0f32); ph * helper.spec_w];
            helper.forward_2d(&spatial, &mut spec);
            // Inject small numerical drift on DC/Nyquist imaginary components
            spec[0].im = 1e-6;
            if pw % 2 == 0 {
                spec[helper.spec_w - 1].im = -1e-6;
            }
            let mut recovered = vec![0.0f32; ph * pw];
            helper.inverse_2d(&spec, &mut recovered);
            let max_err = spatial
                .iter()
                .zip(recovered.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "max_err={} for {}x{}", max_err, ph, pw);
        }
    }
}
