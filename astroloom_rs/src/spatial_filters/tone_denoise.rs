use super::blur::{
    downsample_area_2d, fast_gaussian_blur_2d, gaussian_blur_7x7_sigma15,
    reflect_idx, upsample_bilinear_2d,
};
use super::wavelets_clarity::self_guided_filter_2d;
use crate::scratch;
use numpy::ndarray::{Array3, ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray3, PyArrayDyn, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;

// ============================================================================
// FASE 3B: ESTIRADO MTF PARALELO Y DENOISE ASTRONÓMICO FUSIONADO EN RUST
// ============================================================================

/// Estirado MTF manual con punto negro y protección suave de altas luces en un solo paso paralelo.
#[pyfunction]
#[pyo3(signature = (img_float, black_point=0.0, midtone=0.1, highlight_protection=0.0))]
pub fn manual_stretch_rs<'py>(
    py: Python<'py>,
    img_float: PyReadonlyArrayDyn<'py, f32>,
    black_point: f32,
    midtone: f32,
    highlight_protection: f32,
) -> Bound<'py, PyArrayDyn<f32>> {
    let view = img_float.as_array();
    let shape: Vec<usize> = view.shape().to_vec();
    let src_opt = view.as_slice();
    let src_owned: Option<Vec<f32>> = if src_opt.is_none() {
        Some(view.iter().copied().collect())
    } else {
        None
    };
    let src: &[f32] = src_opt.unwrap_or_else(|| src_owned.as_deref().unwrap());

    let out_vec = py.allow_threads(|| {
        let n = src.len();
        let inv_span = 1.0f32 / (1.0f32 - black_point).max(1e-6);
        let m = midtone.clamp(1e-5, 0.9999);
        let m_minus_1 = m - 1.0f32;
        let two_m_minus_1 = 2.0f32 * m - 1.0f32;

        let hp = highlight_protection.clamp(0.0, 1.0);
        let use_hp = hp > 1e-4;
        let knee = 1.0f32 - 0.35f32 * hp;
        let scale = 1.0f32 - knee;
        let inv_scale = if use_hp { 1.0f32 / scale } else { 0.0f32 };
        let c_hp = 0.40f32 * hp;

        #[inline(always)]
        fn eval_px(
            v: f32,
            bp: f32,
            inv_span: f32,
            m: f32,
            m_minus_1: f32,
            two_m_minus_1: f32,
            use_hp: bool,
            knee: f32,
            scale: f32,
            inv_scale: f32,
            c_hp: f32,
        ) -> f32 {
            let x = ((v - bp) * inv_span).clamp(0.0, 1.0);
            let den = two_m_minus_1 * x - m;
            let mut s = if den.abs() > 1e-7 {
                (m_minus_1 * x) / den
            } else {
                0.0
            };
            if use_hp && s > knee {
                let u = (s - knee) * inv_scale;
                s = knee + scale * (u - c_hp * u * (1.0 - u));
            }
            s.clamp(0.0, 1.0)
        }

        let mut out = vec![0.0f32; n];
        if n < 8192 {
            for i in 0..n {
                out[i] = eval_px(
                    src[i],
                    black_point,
                    inv_span,
                    m,
                    m_minus_1,
                    two_m_minus_1,
                    use_hp,
                    knee,
                    scale,
                    inv_scale,
                    c_hp,
                );
            }
        } else {
            out.par_chunks_mut(16384)
                .zip(src.par_chunks(16384))
                .for_each(|(o_chunk, s_chunk)| {
                    for i in 0..s_chunk.len() {
                        o_chunk[i] = eval_px(
                            s_chunk[i],
                            black_point,
                            inv_span,
                            m,
                            m_minus_1,
                            two_m_minus_1,
                            use_hp,
                            knee,
                            scale,
                            inv_scale,
                            c_hp,
                        );
                    }
                });
        }
        out
    });

    ArrayD::from_shape_vec(IxDyn(&shape), out_vec)
        .unwrap()
        .into_pyarray(py)
}


/// Denoise astronómico fusionado en Rust: RGB->YCrCb + croma multiescala + máscara Sobel/luma + self-guided + YCrCb->RGB.
#[pyfunction]
#[pyo3(signature = (img_rgb, strength=0.0, color_strength=0.5, masking=0.5, sky_mask=None, is_draft=false, is_full_res=false))]
pub fn astro_denoise_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    strength: f32,
    color_strength: f32,
    masking: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
    is_draft: bool,
    is_full_res: bool,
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
        let do_chroma = color_strength > 1e-4;
        let do_luma = strength > 1e-4;

        // 1. RGB -> Y, Cr, Cb (BT.601 exact reversible coefficients)
        let mut y_ch = scratch::take::<f32>(npix);
        let mut cr_ch = scratch::take::<f32>(npix);
        let mut cb_ch = scratch::take::<f32>(npix);

        y_ch.par_chunks_exact_mut(w)
            .zip(cr_ch.par_chunks_exact_mut(w))
            .zip(cb_ch.par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(y, ((y_row, cr_row), cb_row))| {
                let base = y * w * c;
                for x in 0..w {
                    let i = base + x * c;
                    let r = img_slice[i].clamp(0.0, 1.0);
                    let g = img_slice[i + 1].clamp(0.0, 1.0);
                    let b = img_slice[i + 2].clamp(0.0, 1.0);
                    let yv = 0.299 * r + 0.587 * g + 0.114 * b;
                    y_row[x] = yv;
                    cr_row[x] = (r - yv) * 0.71326676 + 0.5;
                    cb_row[x] = (b - yv) * 0.5643341 + 0.5;
                }
            });

        // 2. Reducción de ruido cromático (Cr/Cb)
        let (cr_final, cb_final) = if do_chroma {
            let blend_c = color_strength.clamp(0.0, 1.0);
            let inv_bc = 1.0 - blend_c;
            let (cr_clean, cb_clean) = if is_draft || h.min(w) < 64 {
                let sigma = 1.0 + 3.5 * color_strength;
                (
                    fast_gaussian_blur_2d(&cr_ch, h, w, sigma.min(3.0)),
                    fast_gaussian_blur_2d(&cb_ch, h, w, sigma.min(3.0)),
                )
            } else {
                let factor = if is_full_res && h.min(w) >= 128 { 4 } else { 2 };
                let sigma_sub = 1.2 + 2.8 * color_strength;
                let (cr_sub, sh, sw) = downsample_area_2d(&cr_ch, h, w, factor);
                let (cb_sub, _, _) = downsample_area_2d(&cb_ch, h, w, factor);
                let cr_sub_b = fast_gaussian_blur_2d(&cr_sub, sh, sw, sigma_sub);
                let cb_sub_b = fast_gaussian_blur_2d(&cb_sub, sh, sw, sigma_sub);
                (
                    upsample_bilinear_2d(&cr_sub_b, sh, sw, h, w),
                    upsample_bilinear_2d(&cb_sub_b, sh, sw, h, w),
                )
            };
            cr_ch.par_iter_mut().zip(cr_clean.par_iter()).for_each(|(dst, &cl)| {
                *dst = *dst * inv_bc + cl * blend_c;
            });
            cb_ch.par_iter_mut().zip(cb_clean.par_iter()).for_each(|(dst, &cl)| {
                *dst = *dst * inv_bc + cl * blend_c;
            });
            (cr_ch, cb_ch)
        } else {
            (cr_ch, cb_ch)
        };

        // 3. Reducción de ruido de luminancia + máscara Sobel/luma fusionada con reconstrucción RGB
        let mut out = vec![0.0f32; npix * c];
        if do_luma {
            let r_gf = if is_draft { 2 } else if is_full_res { 4 } else { 3 };
            let sigma_color = 0.03 + 0.12 * strength;
            let eps_gf = sigma_color * sigma_color;

            let y_filtered = self_guided_filter_2d(&y_ch, h, w, r_gf, eps_gf);
            let y_smooth = gaussian_blur_7x7_sigma15(&y_ch, h, w);

            let lum_exp = 1.0 + masking * 1.5;
            let edge_sens = 2.0 + 18.0 * masking;
            let mut lum_lut = [0.0f32; 1024];
            for i in 0..1024 {
                let v = 1.0 - (i as f32) / 1023.0;
                lum_lut[i] = v.powf(lum_exp);
            }

            out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
                let yi = y as isize;
                let rm1 = reflect_idx(yi - 1, h) * w;
                let r0 = y * w;
                let rp1 = reflect_idx(yi + 1, h) * w;
                for x in 0..w {
                    let xi = x as isize;
                    let xm1 = reflect_idx(xi - 1, w);
                    let xp1 = reflect_idx(xi + 1, w);

                    let p00 = y_smooth[rm1 + xm1];
                    let p01 = y_smooth[rm1 + x];
                    let p02 = y_smooth[rm1 + xp1];
                    let p10 = y_smooth[r0 + xm1];
                    let p12 = y_smooth[r0 + xp1];
                    let p20 = y_smooth[rp1 + xm1];
                    let p21 = y_smooth[rp1 + x];
                    let p22 = y_smooth[rp1 + xp1];

                    let gx = -p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22;
                    let gy = -p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22;
                    let grad = (gx * gx + gy * gy).sqrt();

                    let p = r0 + x;
                    let yv = y_ch[p];
                    let lut_idx = ((yv.clamp(0.0, 1.0) * 1023.0) as usize).min(1023);
                    let lum_mask = lum_lut[lut_idx];
                    let edge_prot = (1.0 - grad * edge_sens).clamp(0.0, 1.0);
                    let mut mask_val = lum_mask * edge_prot;
                    if let Some(m) = mask_ref {
                        mask_val *= m[p];
                    }
                    let blend_y = (strength * mask_val.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let y_out = yv * (1.0 - blend_y) + y_filtered[p] * blend_y;

                    let cr_d = cr_final[p] - 0.5;
                    let cb_d = cb_final[p] - 0.5;
                    let o = x * c;
                    out_row[o] = (y_out + 1.402 * cr_d).clamp(0.0, 1.0);
                    out_row[o + 1] = (y_out - 0.7141363 * cr_d - 0.3441363 * cb_d).clamp(0.0, 1.0);
                    out_row[o + 2] = (y_out + 1.772 * cb_d).clamp(0.0, 1.0);
                }
            });
        } else {
            out.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, out_row)| {
                let r0 = y * w;
                for x in 0..w {
                    let p = r0 + x;
                    let y_out = y_ch[p];
                    let cr_d = cr_final[p] - 0.5;
                    let cb_d = cb_final[p] - 0.5;
                    let o = x * c;
                    out_row[o] = (y_out + 1.402 * cr_d).clamp(0.0, 1.0);
                    out_row[o + 1] = (y_out - 0.7141363 * cr_d - 0.3441363 * cb_d).clamp(0.0, 1.0);
                    out_row[o + 2] = (y_out + 1.772 * cb_d).clamp(0.0, 1.0);
                }
            });
        }
        out
    });

    Ok(Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?
        .into_pyarray(py))
}

#[inline(always)]
fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let d = max_c - min_c;
    let s = if max_c > 1e-6 { d / max_c } else { 0.0 };
    let h = if d <= 1e-6 {
        0.0
    } else if max_c == r {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if max_c == g {
        60.0 * (((b - r) / d) + 2.0)
    } else {
        60.0 * (((r - g) / d) + 4.0)
    };
    (h, s, max_c)
}

#[inline(always)]
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let c = v * s;
    let hp = (h.rem_euclid(360.0)) / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r1, g1, b1) = if hp < 1.0 {
        (c, x, 0.0)
    } else if hp < 2.0 {
        (x, c, 0.0)
    } else if hp < 3.0 {
        (0.0, c, x)
    } else if hp < 4.0 {
        (0.0, x, c)
    } else if hp < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    let m = v - c;
    (r1 + m, g1 + m, b1 + m)
}

/// Fused star diffusion seed builder in Rust: smoothstep gating + spectral color boost + 3x3 ellipse dilate.
/// Returns None if no pixel exceeds threshold.
#[pyfunction]
#[pyo3(signature = (emission_rgb, star_peaks, threshold=0.45, color_boost=0.5, sky_mask=None))]
pub fn prepare_star_diffusion_seed_rs<'py>(
    py: Python<'py>,
    emission_rgb: PyReadonlyArray3<'py, f32>,
    star_peaks: PyReadonlyArray2<'py, f32>,
    threshold: f32,
    color_boost: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Option<Bound<'py, PyArray3<f32>>>> {
    let em_view = emission_rgb.as_array();
    let (h, w, c) = em_view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("emission_rgb must be non-empty (H, W, 3)"));
    }
    let em_slice = em_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("emission_rgb must be C-contiguous float32"))?;
    let pk_view = star_peaks.as_array();
    if pk_view.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err("star_peaks shape mismatch"));
    }
    let pk_slice = pk_view
        .as_slice()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("star_peaks must be C-contiguous float32"))?;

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

    let out_opt = py.allow_threads(|| {
        let npix = h * w;
        let thr = threshold.max(0.05);
        let inv_knee = 1.0f32 / 0.12f32;
        let do_color = color_boost > 1e-4;

        // 1. Compute gated weights & detect if any star exceeds threshold
        let mut weights = scratch::take_zeroed::<f32>(npix);
        let mut peaks_masked = scratch::take_zeroed::<f32>(npix);
        let any_star = weights
            .par_chunks_exact_mut(w)
            .zip(peaks_masked.par_chunks_exact_mut(w))
            .enumerate()
            .map(|(y, (w_row, p_row))| {
                let row_off = y * w;
                let mut found = false;
                for x in 0..w {
                    let p = row_off + x;
                    let m = mask_ref.map_or(1.0, |mr| mr[p]);
                    let pk = pk_slice[p] * m;
                    p_row[x] = pk;
                    if pk > thr {
                        let t = ((pk - thr) * inv_knee).clamp(0.0, 1.0);
                        let sw = t * t * (3.0 - 2.0 * t) * m;
                        if sw >= 1e-4 {
                            w_row[x] = sw;
                            found = true;
                        }
                    }
                }
                found
            })
            .reduce(|| false, |a, b| a || b);

        if !any_star {
            return None;
        }

        // 2. Build star_source (with optional spectral color recovery from star wings)
        let mut star_source = scratch::take::<f32>(npix * 3);
        if do_color {
            let mut u_ch = scratch::take_zeroed::<f32>(npix);
            let mut v_ch = scratch::take_zeroed::<f32>(npix);
            let mut w_ch = scratch::take_zeroed::<f32>(npix);
            let any_sat = u_ch
                .par_chunks_exact_mut(w)
                .zip(v_ch.par_chunks_exact_mut(w))
                .zip(w_ch.par_chunks_exact_mut(w))
                .enumerate()
                .map(|(y, ((u_row, v_row), wt_row))| {
                    let row_off = y * w;
                    let mut found = false;
                    for x in 0..w {
                        let p = row_off + x;
                        if peaks_masked[p] > 0.12 {
                            let m = mask_ref.map_or(1.0, |mr| mr[p]);
                            let i = p * c;
                            let r = (em_slice[i] * m).clamp(0.0, 1.0);
                            let g = (em_slice[i + 1] * m).clamp(0.0, 1.0);
                            let b = (em_slice[i + 2] * m).clamp(0.0, 1.0);
                            let (hh, ss, _) = rgb_to_hsv(r, g, b);
                            if ss > 0.06 {
                                let rad = hh.to_radians();
                                u_row[x] = ss * rad.cos();
                                v_row[x] = ss * rad.sin();
                                wt_row[x] = 1.0;
                                found = true;
                            }
                        }
                    }
                    found
                })
                .reduce(|| false, |a, b| a || b);

            if any_sat {
                // 7x7 Gaussian blur (sigma ~1.5-2.0) on (u, v, w)
                let u_b = gaussian_blur_7x7_sigma15(&u_ch, h, w);
                let v_b = gaussian_blur_7x7_sigma15(&v_ch, h, w);
                let w_b = gaussian_blur_7x7_sigma15(&w_ch, h, w);
                let sat_mul_desat = 1.0 + color_boost * 2.0;
                let sat_mul_norm = 1.0 + color_boost * 1.5;
                let thr_desat = thr * 0.8;

                star_source.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, out_row)| {
                    let row_off = y * w;
                    for x in 0..w {
                        let p = row_off + x;
                        let sw = weights[p];
                        if sw > 0.0 {
                            let i = p * c;
                            let r = em_slice[i].clamp(0.0, 1.0);
                            let g = em_slice[i + 1].clamp(0.0, 1.0);
                            let b = em_slice[i + 2].clamp(0.0, 1.0);
                            let (h_em, s_em, v_em) = rgb_to_hsv(r, g, b);
                            let is_desat = v_em > 0.50 && peaks_masked[p] > thr_desat;
                            let (fh, fs) = if is_desat {
                                let wb = w_b[p] + 1e-4;
                                let ur = u_b[p] / wb;
                                let vr = v_b[p] / wb;
                                let rec_s = ((ur * ur + vr * vr).sqrt() * sat_mul_desat).clamp(0.0, 1.0);
                                let rec_h = vr.atan2(ur).to_degrees().rem_euclid(360.0);
                                (rec_h, s_em.max(rec_s).clamp(0.0, 1.0))
                            } else {
                                (h_em, (s_em * sat_mul_norm).clamp(0.0, 1.0))
                            };
                            let (br, bg, bb) = hsv_to_rgb(fh, fs, v_em);
                            let o = x * 3;
                            out_row[o] = br * sw;
                            out_row[o + 1] = bg * sw;
                            out_row[o + 2] = bb * sw;
                        }
                    }
                });
            } else {
                star_source.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, out_row)| {
                    let row_off = y * w;
                    for x in 0..w {
                        let p = row_off + x;
                        let sw = weights[p];
                        if sw > 0.0 {
                            let i = p * c;
                            let o = x * 3;
                            out_row[o] = em_slice[i] * sw;
                            out_row[o + 1] = em_slice[i + 1] * sw;
                            out_row[o + 2] = em_slice[i + 2] * sw;
                        }
                    }
                });
            }
        } else {
            star_source.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, out_row)| {
                let row_off = y * w;
                for x in 0..w {
                    let p = row_off + x;
                    let sw = weights[p];
                    if sw > 0.0 {
                        let i = p * c;
                        let o = x * 3;
                        out_row[o] = em_slice[i] * sw;
                        out_row[o + 1] = em_slice[i + 1] * sw;
                        out_row[o + 2] = em_slice[i + 2] * sw;
                    }
                }
            });
        }

        // 3. 3x3 MORPH_ELLIPSE dilation (5-tap '+' cross: center, up, down, left, right)
        let mut seed = vec![0.0f32; npix * 3];
        seed.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, out_row)| {
            let ym1 = y.saturating_sub(1) * w * 3;
            let y0 = y * w * 3;
            let yp1 = (y + 1).min(h - 1) * w * 3;
            for x in 0..w {
                let xm1 = x.saturating_sub(1) * 3;
                let x0 = x * 3;
                let xp1 = (x + 1).min(w - 1) * 3;
                for ch in 0..3 {
                    let v = star_source[y0 + x0 + ch]
                        .max(star_source[ym1 + x0 + ch])
                        .max(star_source[yp1 + x0 + ch])
                        .max(star_source[y0 + xm1 + ch])
                        .max(star_source[y0 + xp1 + ch]);
                    out_row[x0 + ch] = v;
                }
            }
        });
        Some(seed)
    });

    Ok(out_opt.map(|vec| Array3::from_shape_vec((h, w, 3), vec).unwrap().into_pyarray(py)))
}
