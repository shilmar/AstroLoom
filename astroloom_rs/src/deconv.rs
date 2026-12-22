use crate::common::{
    next_fast_len_235, reflect_border as reflect_index, transpose_complex_blocked, RealFft2dPlan,
};
use crate::scratch;
use num_complex::Complex;
use numpy::ndarray::{Array2, Array3, ArrayView2};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

// ============================================================================
// DECONVOLUCIÓN ÓPTICA REGULARIZADA Y MODELADO PSF (core/deconvolution.py)
// ============================================================================

/// Detects if an odd square PSF is rank-1 separable (`K[y,x] ≈ ky[y] * kx[x]`).
pub(crate) fn try_factor_separable(psf: &[f32], ksize: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    if ksize < 3 || ksize % 2 == 0 || ksize > 31 {
        return None;
    }
    let rad = ksize / 2;
    let center = psf[rad * ksize + rad] as f64;
    if center <= 1e-12 {
        return None;
    }
    let mut ky = vec![0.0f64; ksize];
    let mut kx = vec![0.0f64; ksize];
    let mut sum_y = 0.0f64;
    let mut sum_x = 0.0f64;
    for i in 0..ksize {
        let vy = psf[i * ksize + rad] as f64;
        let vx = psf[rad * ksize + i] as f64;
        ky[i] = vy;
        kx[i] = vx;
        sum_y += vy;
        sum_x += vx;
    }
    if sum_y.abs() <= 1e-12 || sum_x.abs() <= 1e-12 {
        return None;
    }
    for i in 0..ksize {
        ky[i] /= sum_y;
        kx[i] /= sum_x;
    }
    let max_val = psf.iter().copied().fold(0.0f32, f32::max).max(1e-6) as f64;
    let tol = 1e-6 * max_val;
    for y in 0..ksize {
        let ky_y = ky[y];
        let row = y * ksize;
        for x in 0..ksize {
            let err = ((psf[row + x] as f64) - ky_y * kx[x]).abs();
            if err > tol {
                return None;
            }
        }
    }
    Some((
        ky.into_iter().map(|v| v as f32).collect(),
        kx.into_iter().map(|v| v as f32).collect(),
    ))
}

/// Exact separable 1D+1D convolution with `BORDER_REFLECT` matching `convolve2d_reflect`.
fn convolve_sep_reflect(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    h: usize,
    w: usize,
    ky: &[f32],
    kx: &[f32],
) {
    let ksize = kx.len();
    let rad = (ksize / 2) as isize;
    let x_int_start = (rad as usize).min(w);
    let x_int_end = w.saturating_sub(rad as usize);

    // Horizontal pass (rows stay hot in L1)
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src[y * w..(y + 1) * w];
            for x in 0..x_int_start {
                let mut sum = 0.0f32;
                for (ki, &kv) in kx.iter().enumerate() {
                    sum += in_row[reflect_index(x as isize + ki as isize - rad, w)] * kv;
                }
                out_row[x] = sum;
            }
            for x in x_int_start..x_int_end {
                let base = (x as isize - rad) as usize;
                let mut sum = 0.0f32;
                for (ki, &kv) in kx.iter().enumerate() {
                    sum += unsafe { *in_row.get_unchecked(base + ki) } * kv;
                }
                out_row[x] = sum;
            }
            for x in x_int_end..w {
                let mut sum = 0.0f32;
                for (ki, &kv) in kx.iter().enumerate() {
                    sum += in_row[reflect_index(x as isize + ki as isize - rad, w)] * kv;
                }
                out_row[x] = sum;
            }
        });

    // Vertical pass: outer loop over kernel taps, inner loop sequential over x for AVX2 FMA SIMD.
    dst.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ry0 = reflect_index(yi - rad, h) * w;
            let kv0 = ky[0];
            let s0 = &tmp[ry0..ry0 + w];
            for (o, &s) in out_row.iter_mut().zip(s0.iter()) {
                *o = s * kv0;
            }
            for (ki, &kv) in ky.iter().enumerate().skip(1) {
                if kv == 0.0 {
                    continue;
                }
                let ry = reflect_index(yi + ki as isize - rad, h) * w;
                let s_row = &tmp[ry..ry + w];
                for (o, &s) in out_row.iter_mut().zip(s_row.iter()) {
                    *o += s * kv;
                }
            }
        });
}

fn convolve2d_reflect(
    src: &[f32],
    dst: &mut [f32],
    h: usize,
    w: usize,
    kernel: &[f32],
    ksize: usize,
) {
    let rad = (ksize / 2) as isize;
    let interior_y_start = (rad as usize).min(h);
    let interior_y_end = h.saturating_sub(rad as usize);
    let interior_x_start = (rad as usize).min(w);
    let interior_x_end = w.saturating_sub(rad as usize);

    dst.par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row_dst)| {
            if y >= interior_y_start && y < interior_y_end {
                // Fila interior
                // 1. Frontera izquierda
                for x in 0..interior_x_start {
                    let mut sum = 0.0f64;
                    let mut k_idx = 0;
                    for ky in -rad..=rad {
                        let ry = (y as isize + ky) as usize;
                        let row_offset = ry * w;
                        for kx in -rad..=rad {
                            let rx = reflect_index(x as isize + kx, w);
                            sum += (src[row_offset + rx] as f64) * (kernel[k_idx] as f64);
                            k_idx += 1;
                        }
                    }
                    row_dst[x] = sum as f32;
                }

                // 2. Interior con acumulador f64 por fila
                if interior_x_end > interior_x_start {
                    let dst_interior = &mut row_dst[interior_x_start..interior_x_end];
                    let mut row_acc = vec![0.0f64; dst_interior.len()];

                    for ky in -rad..=rad {
                        let src_row = ((y as isize + ky) as usize) * w;
                        let k_row = ((ky + rad) as usize) * ksize;
                        for kx in -rad..=rad {
                            let k_val = unsafe { *kernel.get_unchecked(k_row + (kx + rad) as usize) } as f64;
                            let start_src = (interior_x_start as isize + kx) as usize;
                            let src_slice = unsafe {
                                std::slice::from_raw_parts(src.as_ptr().add(src_row + start_src), row_acc.len())
                            };
                            for (d, &s) in row_acc.iter_mut().zip(src_slice.iter()) {
                                *d += (s as f64) * k_val;
                            }
                        }
                    }
                    for (d, &acc) in dst_interior.iter_mut().zip(row_acc.iter()) {
                        *d = acc as f32;
                    }
                }

                // 3. Frontera derecha
                for x in interior_x_end..w {
                    let mut sum = 0.0f64;
                    let mut k_idx = 0;
                    for ky in -rad..=rad {
                        let ry = (y as isize + ky) as usize;
                        let row_offset = ry * w;
                        for kx in -rad..=rad {
                            let rx = reflect_index(x as isize + kx, w);
                            sum += (src[row_offset + rx] as f64) * (kernel[k_idx] as f64);
                            k_idx += 1;
                        }
                    }
                    row_dst[x] = sum as f32;
                }
            } else {
                // Fila completa de frontera superior / inferior
                for x in 0..w {
                    let mut sum = 0.0f64;
                    let mut k_idx = 0;
                    for ky in -rad..=rad {
                        let ry = reflect_index(y as isize + ky, h);
                        let row_offset = ry * w;
                        for kx in -rad..=rad {
                            let rx = reflect_index(x as isize + kx, w);
                            sum += (src[row_offset + rx] as f64) * (kernel[k_idx] as f64);
                            k_idx += 1;
                        }
                    }
                    row_dst[x] = sum as f32;
                }
            }
        });
}

struct Fft2dConvolver {
    h: usize,
    w: usize,
    pad: usize,
    plan: RealFft2dPlan,
    psf_spec: scratch::Buf<Complex<f32>>,
    real_buf: scratch::Buf<f32>,
    freq_row: scratch::Buf<Complex<f32>>,
    freq_col: scratch::Buf<Complex<f32>>,
}

impl Fft2dConvolver {
    fn new(h: usize, w: usize, psf: &[f32], ksize: usize) -> Self {
        let pad = ksize / 2;
        let ph = next_fast_len_235(h + 2 * pad, false);
        let pw = next_fast_len_235(w + 2 * pad, true);
        let plan = RealFft2dPlan::new(ph, pw);
        let pw_c = plan.spec_w;

        // Construir PSF en formato wrap-around centrada en (0, 0) y pre-escalar por 1/(ph*pw)
        let mut psf_pad = scratch::take_zeroed::<f32>(ph * pw);
        let rad_i = pad as isize;
        let inv_norm = 1.0f32 / ((ph * pw) as f32);
        for ky in 0..ksize {
            let dy = (ky as isize - rad_i).rem_euclid(ph as isize) as usize;
            for kx in 0..ksize {
                let dx = (kx as isize - rad_i).rem_euclid(pw as isize) as usize;
                psf_pad[dy * pw + dx] = psf[ky * ksize + kx] * inv_norm;
            }
        }

        let mut freq_row = scratch::take_zeroed::<Complex<f32>>(ph * pw_c);
        let mut psf_spec = scratch::take_zeroed::<Complex<f32>>(pw_c * ph);

        // R2C por filas
        let r2c = &plan.r2c;
        freq_row
            .par_chunks_mut(pw_c)
            .zip(psf_pad.par_chunks_mut(pw))
            .for_each_init(|| r2c.make_scratch_vec(), |scratch, (out_r, in_r)| {
                let _ = r2c.process_with_scratch(in_r, out_r, scratch);
            });
        // Transponer (ph, pw_c) -> (pw_c, ph) y FFT por columnas
        transpose_complex_blocked(&freq_row, &mut psf_spec, ph, pw_c);
        let fft_col = &plan.c2c_fwd;
        let col_scratch_len = fft_col.get_inplace_scratch_len();
        psf_spec
            .par_chunks_mut(ph)
            .for_each_init(
                || vec![Complex::new(0.0f32, 0.0f32); col_scratch_len],
                |scratch, col| {
                    fft_col.process_with_scratch(col, scratch);
                },
            );

        Self {
            h,
            w,
            pad,
            plan,
            psf_spec,
            real_buf: scratch::take_zeroed::<f32>(ph * pw),
            freq_row,
            freq_col: scratch::take_zeroed::<Complex<f32>>(pw_c * ph),
        }
    }

    fn convolve(&mut self, src: &[f32], dst: &mut [f32], conjugate_psf: bool) {
        let h = self.h;
        let w = self.w;
        let pad = self.pad;
        let pad_i = pad as isize;
        let ph = self.plan.ph;
        let pw = self.plan.pw;
        let pw_c = self.plan.spec_w;

        // 1. Rellenar buffer real con frontera reflectiva (idéntica a convolve2d_reflect)
        self.real_buf
            .par_chunks_mut(pw)
            .enumerate()
            .for_each(|(py, row_out)| {
                if py < h + 2 * pad {
                    let sy = reflect_index(py as isize - pad_i, h);
                    let src_row = &src[sy * w..(sy + 1) * w];
                    for px in 0..pad {
                        row_out[px] = src_row[reflect_index(px as isize - pad_i, w)];
                    }
                    row_out[pad..pad + w].copy_from_slice(src_row);
                    let x_end = (w + 2 * pad).min(pw);
                    for px in (pad + w)..x_end {
                        row_out[px] = src_row[reflect_index(px as isize - pad_i, w)];
                    }
                    if x_end < pw {
                        row_out[x_end..pw].fill(0.0);
                    }
                } else {
                    row_out.fill(0.0);
                }
            });

        // 2. R2C por filas
        let r2c = &self.plan.r2c;
        self.freq_row
            .par_chunks_mut(pw_c)
            .zip(self.real_buf.par_chunks_mut(pw))
            .for_each_init(|| r2c.make_scratch_vec(), |scratch, (out_r, in_r)| {
                let _ = r2c.process_with_scratch(in_r, out_r, scratch);
            });

        // 3. Transponer (ph, pw_c) -> (pw_c, ph), FFT columnas, producto espectral, IFFT columnas
        transpose_complex_blocked(&self.freq_row, &mut self.freq_col, ph, pw_c);
        let fft_col = &self.plan.c2c_fwd;
        let ifft_col = &self.plan.c2c_inv;
        let col_scratch_len = fft_col
            .get_inplace_scratch_len()
            .max(ifft_col.get_inplace_scratch_len());
        self.freq_col
            .par_chunks_mut(ph)
            .zip(self.psf_spec.par_chunks(ph))
            .for_each_init(
                || vec![Complex::new(0.0f32, 0.0f32); col_scratch_len],
                |scratch, (col, k_col)| {
                    fft_col.process_with_scratch(col, scratch);
                    if conjugate_psf {
                        for (v, &kv) in col.iter_mut().zip(k_col.iter()) {
                            *v *= kv.conj();
                        }
                    } else {
                        for (v, &kv) in col.iter_mut().zip(k_col.iter()) {
                            *v *= kv;
                        }
                    }
                    ifft_col.process_with_scratch(col, scratch);
                },
            );

        // 4. Transponer (pw_c, ph) -> (ph, pw_c) y C2R por filas (forzando parte imaginaria 0 en DC/Nyquist)
        transpose_complex_blocked(&self.freq_col, &mut self.freq_row, pw_c, ph);
        let c2r = &self.plan.c2r;
        self.freq_row
            .par_chunks_mut(pw_c)
            .zip(self.real_buf.par_chunks_mut(pw))
            .for_each_init(|| c2r.make_scratch_vec(), |scratch, (in_r, out_r)| {
                in_r[0].im = 0.0;
                if pw.is_multiple_of(2) {
                    in_r[pw_c - 1].im = 0.0;
                }
                let _ = c2r.process_with_scratch(in_r, out_r, scratch);
            });

        // 5. Extraer región válida [pad..pad+h, pad..pad+w]
        let real_buf = &self.real_buf;
        dst.par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row_dst)| {
                let src_start = (y + pad) * pw + pad;
                row_dst.copy_from_slice(&real_buf[src_start..src_start + w]);
            });
    }
}

#[pyfunction]
#[pyo3(signature = (fwhm=3.0, beta=4.5, aspect_ratio=1.0, angle_deg=0.0, kernel_size=None))]
pub fn generate_moffat_psf_rs<'py>(
    py: Python<'py>,
    fwhm: f32,
    beta: f32,
    aspect_ratio: f32,
    angle_deg: f32,
    kernel_size: Option<usize>,
) -> Bound<'py, PyArray2<f32>> {
    let fwhm_d = (fwhm as f64).max(0.35);
    let beta_d = (beta as f64).max(1.1);
    let aspect_d = (aspect_ratio as f64).clamp(1.0, 3.0);

    let alpha = fwhm_d / (2.0 * (2.0f64.powf(1.0 / beta_d) - 1.0).sqrt());

    let rad = match kernel_size {
        Some(ks) => {
            let k = if ks % 2 == 1 { ks } else { ks + 1 };
            (k / 2) as isize
        }
        None => {
            let r = (fwhm_d * 3.5).ceil() as isize;
            let min_rad = if fwhm_d < 1.0 { 1 } else { 7 };
            r.clamp(min_rad, 25)
        }
    };
    let ksize = (2 * rad + 1) as usize;

    let (cos_t, sin_t) = if angle_deg != 0.0 {
        let theta = (angle_deg as f64).to_radians();
        (theta.cos(), theta.sin())
    } else {
        (1.0, 0.0)
    };

    let ax = alpha * aspect_d.sqrt();
    let ay = alpha / aspect_d.sqrt();

    let mut buf = vec![0.0f32; ksize * ksize];
    let mut sum = 0.0f64;

    for y_idx in 0..ksize {
        let y = (y_idx as isize - rad) as f64;
        for x_idx in 0..ksize {
            let x = (x_idx as isize - rad) as f64;
            let (xr, yr) = if angle_deg != 0.0 {
                (x * cos_t + y * sin_t, -x * sin_t + y * cos_t)
            } else {
                (x, y)
            };
            let r_sq = (xr / ax).powi(2) + (yr / ay).powi(2);
            let val = (1.0 + r_sq).powf(-beta_d);
            buf[y_idx * ksize + x_idx] = val as f32;
            sum += val;
        }
    }

    if sum > 0.0 {
        let inv_sum = (1.0 / sum) as f32;
        for v in buf.iter_mut() {
            *v *= inv_sum;
        }
    } else {
        buf.fill(0.0);
        let center = (rad as usize) * ksize + (rad as usize);
        buf[center] = 1.0;
    }

    let arr = Array2::from_shape_vec((ksize, ksize), buf).unwrap();
    arr.into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (fwhm=3.0, aspect_ratio=1.0, angle_deg=0.0, kernel_size=None))]
pub fn generate_gaussian_psf_rs<'py>(
    py: Python<'py>,
    fwhm: f32,
    aspect_ratio: f32,
    angle_deg: f32,
    kernel_size: Option<usize>,
) -> Bound<'py, PyArray2<f32>> {
    let fwhm_d = (fwhm as f64).max(0.35);
    let sigma = fwhm_d / (2.0 * (2.0 * 2.0f64.ln()).sqrt());
    let aspect_d = (aspect_ratio as f64).clamp(1.0, 3.0);

    let rad = match kernel_size {
        Some(ks) => {
            let k = if ks % 2 == 1 { ks } else { ks + 1 };
            (k / 2) as isize
        }
        None => {
            let r = (sigma * 3.5).ceil() as isize;
            let min_rad = if fwhm_d < 1.0 { 1 } else { 7 };
            r.clamp(min_rad, 25)
        }
    };
    let ksize = (2 * rad + 1) as usize;

    let (cos_t, sin_t) = if angle_deg != 0.0 {
        let theta = (angle_deg as f64).to_radians();
        (theta.cos(), theta.sin())
    } else {
        (1.0, 0.0)
    };

    let sx = sigma * aspect_d.sqrt();
    let sy = sigma / aspect_d.sqrt();

    let mut buf = vec![0.0f32; ksize * ksize];
    let mut sum = 0.0f64;

    for y_idx in 0..ksize {
        let y = (y_idx as isize - rad) as f64;
        for x_idx in 0..ksize {
            let x = (x_idx as isize - rad) as f64;
            let (xr, yr) = if angle_deg != 0.0 {
                (x * cos_t + y * sin_t, -x * sin_t + y * cos_t)
            } else {
                (x, y)
            };
            let val = (-0.5 * ((xr / sx).powi(2) + (yr / sy).powi(2))).exp();
            buf[y_idx * ksize + x_idx] = val as f32;
            sum += val;
        }
    }

    if sum > 0.0 {
        let inv_sum = (1.0 / sum) as f32;
        for v in buf.iter_mut() {
            *v *= inv_sum;
        }
    } else {
        buf.fill(0.0);
        let center = (rad as usize) * ksize + (rad as usize);
        buf[center] = 1.0;
    }

    let arr = Array2::from_shape_vec((ksize, ksize), buf).unwrap();
    arr.into_pyarray(py)
}

#[inline]
fn copy_view2_flat(view: &ArrayView2<'_, f32>, h: usize, w: usize) -> scratch::Buf<f32> {
    let mut buf = scratch::take::<f32>(h * w);
    buf.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        for x in 0..w {
            row_out[x] = unsafe { *view.uget((y, x)) };
        }
    });
    buf
}

struct SepConvolver {
    ky: Vec<f32>,
    kx: Vec<f32>,
    ky_rev: Vec<f32>,
    kx_rev: Vec<f32>,
    tmp: scratch::Buf<f32>,
}

impl SepConvolver {
    fn new(ky: Vec<f32>, kx: Vec<f32>, npix: usize) -> Self {
        let mut ky_rev = ky.clone();
        ky_rev.reverse();
        let mut kx_rev = kx.clone();
        kx_rev.reverse();
        Self {
            ky,
            kx,
            ky_rev,
            kx_rev,
            tmp: scratch::take::<f32>(npix),
        }
    }

    fn convolve(&mut self, src: &[f32], dst: &mut [f32], h: usize, w: usize, flip: bool) {
        if flip {
            convolve_sep_reflect(src, &mut self.tmp, dst, h, w, &self.ky_rev, &self.kx_rev);
        } else {
            convolve_sep_reflect(src, &mut self.tmp, dst, h, w, &self.ky, &self.kx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rl_2d_with_convolver(
    sep_conv: &mut Option<SepConvolver>,
    fft_conv: &mut Option<Fft2dConvolver>,
    work_flat: &[f32],
    psf_flat: &[f32],
    psf_flipped: &[f32],
    ksize: usize,
    h: usize,
    w: usize,
    iterations: usize,
    noise_threshold_sq: f32,
    sm_slice: Option<&[f32]>,
    df_slice: Option<&[f32]>,
    est_buf: &mut [f32],
    conv_buf: &mut [f32],
    b_proj_buf: &mut [f32],
    step_callback: Option<&PyObject>,
    callback_interval: usize,
    ch_idx: Option<usize>,
) -> PyResult<()> {
    let has_deringing = sm_slice.is_some() && df_slice.is_some();
    let iv = callback_interval.max(1);

    for it in 0..iterations {
        // 1. Convolución de est_buf con la PSF -> conv_buf
        if let Some(ref mut sc) = sep_conv {
            sc.convolve(est_buf, conv_buf, h, w, false);
        } else if let Some(ref mut fc) = fft_conv {
            fc.convolve(est_buf, conv_buf, false);
        } else {
            convolve2d_reflect(est_buf, conv_buf, h, w, psf_flat, ksize);
        }

        // 2. Fusión de ratio: conv_buf = work / (conv + 1e-6)
        conv_buf
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row_conv)| {
                let row_offset = y * w;
                for x in 0..w {
                    let w_val = unsafe { *work_flat.get_unchecked(row_offset + x) };
                    row_conv[x] = w_val / (row_conv[x] + 1e-6);
                }
            });

        // 3. Convolución del ratio con la PSF invertida -> b_proj_buf
        if let Some(ref mut sc) = sep_conv {
            sc.convolve(conv_buf, b_proj_buf, h, w, true);
        } else if let Some(ref mut fc) = fft_conv {
            fc.convolve(conv_buf, b_proj_buf, true);
        } else {
            convolve2d_reflect(conv_buf, b_proj_buf, h, w, psf_flipped, ksize);
        }

        // 4. Actualización fusionada: amortiguación bayesiana + clamping + deringing
        est_buf
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row_est)| {
                let row_offset = y * w;
                for x in 0..w {
                    let idx = row_offset + x;
                    let b_proj = unsafe { *b_proj_buf.get_unchecked(idx) };
                    let delta = b_proj - 1.0;

                    let update_factor = if noise_threshold_sq > 0.0 {
                        let cur_est = row_est[x].max(0.05);
                        let local_thresh_sq = noise_threshold_sq / (cur_est * cur_est);
                        let delta_sq = delta * delta;
                        let damp_weight = delta_sq / (delta_sq + local_thresh_sq + 1e-7);
                        1.0 + delta * damp_weight
                    } else {
                        b_proj
                    };

                    let mut new_est = (row_est[x] * update_factor).clamp(0.0, 1.0);

                    if has_deringing {
                        let mask_val = unsafe { *sm_slice.unwrap().get_unchecked(idx) };
                        if mask_val > 0.1 {
                            let floor_val = unsafe { *df_slice.unwrap().get_unchecked(idx) };
                            if new_est < floor_val {
                                new_est = floor_val;
                            }
                        }
                    }

                    row_est[x] = new_est;
                }
            });

        let done = it + 1;
        if let Some(cb) = step_callback {
            if done % iv == 0 || done == iterations {
                Python::with_gil(|py_cb| -> PyResult<()> {
                    match ch_idx {
                        Some(ch) => cb.call1(py_cb, (ch, done, iterations))?,
                        None => cb.call1(py_cb, (done, iterations))?,
                    };
                    Ok(())
                })?;
            }
        }
    }

    Ok(())
}

#[pyfunction]
#[pyo3(signature = (
    work_channel,
    psf_kernel,
    iterations=15,
    noise_threshold_sq=0.0,
    bright_star_mask=None,
    deringing_floor=None,
    est_initial=None,
    step_callback=None,
    callback_interval=2
))]
pub fn richardson_lucy_deconv_rs<'py>(
    py: Python<'py>,
    work_channel: PyReadonlyArray2<'py, f32>,
    psf_kernel: PyReadonlyArray2<'py, f32>,
    iterations: usize,
    noise_threshold_sq: f32,
    bright_star_mask: Option<PyReadonlyArray2<'py, f32>>,
    deringing_floor: Option<PyReadonlyArray2<'py, f32>>,
    est_initial: Option<PyReadonlyArray2<'py, f32>>,
    step_callback: Option<PyObject>,
    callback_interval: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let work_view = work_channel.as_array();
    let (h, w) = work_view.dim();
    if h == 0 || w == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("work_channel must be non-empty"));
    }
    let total_pixels = h * w;

    let psf_view = psf_kernel.as_array();
    let (kh, kw) = psf_view.dim();
    if kh != kw || kh == 0 || kh % 2 == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("PSF kernel must be non-empty, square, and odd-sized"));
    }
    let ksize = kh;

    let star_mask_view = bright_star_mask.as_ref().map(|sm| sm.as_array());
    if let Some(ref sm) = star_mask_view {
        if sm.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("bright_star_mask shape mismatch"));
        }
    }
    let floor_view = deringing_floor.as_ref().map(|df| df.as_array());
    if let Some(ref df) = floor_view {
        if df.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("deringing_floor shape mismatch"));
        }
    }
    let init_view = est_initial.as_ref().map(|iv| iv.as_array());
    if let Some(ref iv) = init_view {
        if iv.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("est_initial shape mismatch"));
        }
    }

    let out_vec = py.allow_threads(|| -> PyResult<Vec<f32>> {
        let mut psf_flat = Vec::with_capacity(ksize * ksize);
        for y in 0..ksize {
            for x in 0..ksize {
                psf_flat.push(unsafe { *psf_view.uget((y, x)) });
            }
        }
        let mut psf_flipped = psf_flat.clone();
        psf_flipped.reverse();

        let star_mask_flat = star_mask_view.as_ref().map(|v| copy_view2_flat(v, h, w));
        let floor_flat = floor_view.as_ref().map(|v| copy_view2_flat(v, h, w));
        let work_flat = copy_view2_flat(&work_view, h, w);
        let mut est_buf = match init_view {
            Some(ref v) => copy_view2_flat(v, h, w).into_vec(),
            None => work_flat.to_vec(),
        };

        let mut conv_buf = scratch::take::<f32>(total_pixels);
        let mut b_proj_buf = scratch::take::<f32>(total_pixels);
        let mut sep_conv = try_factor_separable(&psf_flat, ksize)
            .map(|(ky, kx)| SepConvolver::new(ky, kx, total_pixels));
        let mut fft_conv = if sep_conv.is_none() && ksize >= 11 && h >= 16 && w >= 16 {
            Some(Fft2dConvolver::new(h, w, &psf_flat, ksize))
        } else {
            None
        };

        run_rl_2d_with_convolver(
            &mut sep_conv,
            &mut fft_conv,
            &work_flat,
            &psf_flat,
            &psf_flipped,
            ksize,
            h,
            w,
            iterations,
            noise_threshold_sq,
            star_mask_flat.as_deref(),
            floor_flat.as_deref(),
            &mut est_buf,
            &mut conv_buf,
            &mut b_proj_buf,
            step_callback.as_ref(),
            callback_interval,
            None,
        )?;

        Ok(est_buf)
    })?;

    let arr = Array2::from_shape_vec((h, w), out_vec).unwrap();
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (
    work_rgb,
    psf_kernel,
    iterations=15,
    noise_threshold_sq=0.0,
    bright_star_mask_rgb=None,
    deringing_floor_rgb=None,
    step_callback=None,
    callback_interval=2
))]
pub fn richardson_lucy_deconv_rgb_rs<'py>(
    py: Python<'py>,
    work_rgb: PyReadonlyArray3<'py, f32>,
    psf_kernel: PyReadonlyArray2<'py, f32>,
    iterations: usize,
    noise_threshold_sq: f32,
    bright_star_mask_rgb: Option<PyReadonlyArray3<'py, f32>>,
    deringing_floor_rgb: Option<PyReadonlyArray3<'py, f32>>,
    step_callback: Option<PyObject>,
    callback_interval: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let work_view = work_rgb.as_array();
    let (h, w, c) = work_view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("work_rgb must be non-empty (H, W, 3)"));
    }
    let total_pixels = h * w;

    let psf_view = psf_kernel.as_array();
    let (kh, kw) = psf_view.dim();
    if kh != kw || kh == 0 || kh % 2 == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("PSF kernel must be non-empty, square, and odd-sized"));
    }
    let ksize = kh;

    let sm_view = bright_star_mask_rgb.as_ref().map(|sm| sm.as_array());
    if let Some(ref sm) = sm_view {
        if sm.dim() != (h, w, 3) {
            return Err(pyo3::exceptions::PyValueError::new_err("bright_star_mask_rgb shape mismatch"));
        }
    }
    let df_view = deringing_floor_rgb.as_ref().map(|df| df.as_array());
    if let Some(ref df) = df_view {
        if df.dim() != (h, w, 3) {
            return Err(pyo3::exceptions::PyValueError::new_err("deringing_floor_rgb shape mismatch"));
        }
    }

    let out_vec = py.allow_threads(|| -> PyResult<Vec<f32>> {
        let mut psf_flat = Vec::with_capacity(ksize * ksize);
        for y in 0..ksize {
            for x in 0..ksize {
                psf_flat.push(unsafe { *psf_view.uget((y, x)) });
            }
        }
        let mut psf_flipped = psf_flat.clone();
        psf_flipped.reverse();

        let mut sep_conv = try_factor_separable(&psf_flat, ksize)
            .map(|(ky, kx)| SepConvolver::new(ky, kx, total_pixels));
        let mut fft_conv = if sep_conv.is_none() && ksize >= 11 && h >= 16 && w >= 16 {
            Some(Fft2dConvolver::new(h, w, &psf_flat, ksize))
        } else {
            None
        };

        let mut work_ch = scratch::take::<f32>(total_pixels);
        let mut est_ch = scratch::take::<f32>(total_pixels);
        let mut conv_buf = scratch::take::<f32>(total_pixels);
        let mut b_proj_buf = scratch::take::<f32>(total_pixels);
        let mut sm_ch = sm_view.as_ref().map(|_| scratch::take::<f32>(total_pixels));
        let mut df_ch = df_view.as_ref().map(|_| scratch::take::<f32>(total_pixels));
        let mut out_rgb = vec![0.0f32; total_pixels * 3];

        for ch in 0..3 {
            work_ch.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                for x in 0..w {
                    row_out[x] = unsafe { *work_view.uget((y, x, ch)) };
                }
            });
            est_ch.copy_from_slice(&work_ch);

            if let (Some(ref smv), Some(ref mut smb)) = (&sm_view, &mut sm_ch) {
                smb.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                    for x in 0..w {
                        row_out[x] = unsafe { *smv.uget((y, x, ch)) };
                    }
                });
            }
            if let (Some(ref dfv), Some(ref mut dfb)) = (&df_view, &mut df_ch) {
                dfb.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                    for x in 0..w {
                        row_out[x] = unsafe { *dfv.uget((y, x, ch)) };
                    }
                });
            }

            run_rl_2d_with_convolver(
                &mut sep_conv,
                &mut fft_conv,
                &work_ch,
                &psf_flat,
                &psf_flipped,
                ksize,
                h,
                w,
                iterations,
                noise_threshold_sq,
                sm_ch.as_deref(),
                df_ch.as_deref(),
                &mut est_ch,
                &mut conv_buf,
                &mut b_proj_buf,
                step_callback.as_ref(),
                callback_interval,
                Some(ch),
            )?;

            out_rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, row_out)| {
                let src_off = y * w;
                for x in 0..w {
                    row_out[x * 3 + ch] = unsafe { *est_ch.get_unchecked(src_off + x) };
                }
            });
        }

        Ok(out_rgb)
    })?;

    let arr = Array3::from_shape_vec((h, w, 3), out_vec).unwrap();
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (
    image_rgb,
    est_luma,
    work_luma,
    star_mask=None,
    target_scope="all"
))]
pub fn reconstruct_deconv_color_rs<'py>(
    py: Python<'py>,
    image_rgb: PyReadonlyArray3<'py, f32>,
    est_luma: PyReadonlyArray2<'py, f32>,
    work_luma: PyReadonlyArray2<'py, f32>,
    star_mask: Option<PyReadonlyArray2<'py, f32>>,
    target_scope: &str,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = image_rgb.as_array();
    let est_view = est_luma.as_array();
    let work_view = work_luma.as_array();
    let mask_view = star_mask.as_ref().map(|sm| sm.as_array());
    let (h, w, c) = img_view.dim();
    if h == 0 || w == 0 || c == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("image_rgb must be non-empty"));
    }
    if est_view.dim() != (h, w) || work_view.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err("est_luma/work_luma shape mismatch"));
    }
    if let Some(ref sm) = mask_view {
        if sm.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("star_mask shape mismatch"));
        }
    }

    let scope_mode = match target_scope {
        "stars_only" => 1,
        "background_only" => 2,
        _ => 0,
    };

    let out_vec = py.allow_threads(|| {
        let row_stride = w * c;
        let mut buf = vec![0.0f32; h * row_stride];

        buf.par_chunks_mut(row_stride)
            .enumerate()
            .for_each(|(y, row_slice)| {
                for x in 0..w {
                    let base_idx = x * c;
                    let est_val = unsafe { *est_view.uget((y, x)) };
                    let orig_lum = unsafe { *work_view.uget((y, x)) };

                    let final_lum = if let Some(mask) = mask_view.as_ref().filter(|_| scope_mode > 0) {
                        let sm = unsafe { *mask.uget((y, x)) };
                        if scope_mode == 1 {
                            est_val * sm + orig_lum * (1.0 - sm)
                        } else {
                            est_val * (1.0 - sm) + orig_lum * sm
                        }
                    } else {
                        est_val
                    };

                    // Blend multiplicative ratio toward additive luma delta on dark/chromatic pixels
                    // so noisy blue sky does not collapse when orig_lum (BT.709) is much smaller than B.
                    let luma_conf = (orig_lum / 0.08).clamp(0.0, 1.0);
                    let max_ch = if c >= 3 {
                        let r0 = unsafe { *img_view.uget((y, x, 0)) };
                        let g0 = unsafe { *img_view.uget((y, x, 1)) };
                        let b0 = unsafe { *img_view.uget((y, x, 2)) };
                        r0.max(g0).max(b0)
                    } else {
                        orig_lum
                    };
                    let chroma_conf = ((orig_lum / (max_ch + 1e-6) - 0.15) / 0.35).clamp(0.0, 1.0);
                    let w_ratio = luma_conf * chroma_conf;
                    let safe_ratio = (final_lum / (orig_lum + 1e-6)).clamp(0.25, 4.0);
                    let lum_delta = final_lum - orig_lum;

                    for ch in 0..c {
                        let orig_val = unsafe { *img_view.uget((y, x, ch)) };
                        let mult_val = orig_val * safe_ratio;
                        let add_val = orig_val + lum_delta;
                        row_slice[base_idx + ch] = (mult_val * w_ratio + add_val * (1.0 - w_ratio)).clamp(0.0, 1.0);
                    }
                }
            });

        buf
    });

    let arr = Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    Ok(arr.into_pyarray(py))
}
