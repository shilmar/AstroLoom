use crate::scratch;
use numpy::ndarray::{Array2, Array3, ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyArrayDyn, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn, PyReadwriteArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

// ============================================================================
// FASE 8: SUPRESIÓN DE BANDING CMOS Y FRONTERA CIELO/SUELO SDF
// (core/banding.py, core/masking.py y core/stacking.py)
// ============================================================================

#[inline(always)]
fn median_f32_slice(data: &mut [f32]) -> f32 {
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    data.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        data[mid]
    } else {
        let val1 = data[mid];
        let val0 = *data[..mid].iter().max_by(|a, b| a.total_cmp(b)).unwrap_or(&val1);
        0.5 * (val0 + val1)
    }
}

// ----------------------------------------------------------------------------
// 1D Gaussian smoothing with nearest-neighbor boundary condition
// ----------------------------------------------------------------------------
fn gaussian_filter_1d(profile: &[f32], sigma: f32) -> Vec<f32> {
    let n = profile.len();
    if n == 0 {
        return Vec::new();
    }
    let s = sigma.max(1.0);
    let radius = (4.0 * s + 0.5) as usize;
    let k_size = 2 * radius + 1;

    let mut kernel = Vec::with_capacity(k_size);
    let mut sum = 0.0f32;
    for i in 0..k_size {
        let x = (i as i32 - radius as i32) as f32;
        let w = (-0.5 * (x / s).powi(2)).exp();
        kernel.push(w);
        sum += w;
    }
    let inv_sum = 1.0 / sum;
    for w in &mut kernel {
        *w *= inv_sum;
    }

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for (k_idx, &w) in kernel.iter().enumerate() {
            let src_idx = (i as i32 + (k_idx as i32 - radius as i32)).clamp(0, (n - 1) as i32) as usize;
            acc += profile[src_idx] * w;
        }
        out[i] = acc;
    }

    out
}

// ----------------------------------------------------------------------------
// Core 1D Banding Suppression on a 2D float32 slice (rows)
// ----------------------------------------------------------------------------
fn suppress_1d_banding_rows(
    data: &mut [f32],
    h: usize,
    w: usize,
    amount: f32,
    protect_sigma: f32,
    smooth_sigma: f32,
    sky_mask: Option<&[f32]>,
    subsample_step: usize,
) {
    if amount <= 1e-4 {
        return;
    }

    // 1. Sky background estimation (Median and MAD)
    let mut sky_pts = Vec::new();
    if let Some(mask) = sky_mask {
        for i in 0..(h * w) {
            if mask[i] > 0.5 {
                sky_pts.push(data[i]);
            }
        }
    }
    if sky_pts.len() < 100 {
        sky_pts = data.to_vec();
    }

    let n_pts = sky_pts.len();
    let step = (n_pts / 50_000).max(1);
    let mut sample: Vec<f32> = sky_pts.iter().step_by(step).copied().collect();
    let med_bg = median_f32_slice(&mut sample);

    let mut dev: Vec<f32> = sample.iter().map(|&v| (v - med_bg).abs()).collect();
    let mad_bg = median_f32_slice(&mut dev);
    let sigma_bg = (1.4826 * mad_bg).clamp(1e-4, 0.020);

    // 2. Bounds
    let lo_bound = med_bg - 2.5 * sigma_bg;
    let hi_bound = med_bg + protect_sigma * sigma_bg;

    let sub_step = subsample_step.clamp(1, (w / 50).max(1));
    let sub_cols = w.div_ceil(sub_step);
    let min_valid_cols = ((sub_cols as f32 * 0.15).round() as usize).max(10);

    // 3. Row medians
    let mut row_medians = vec![f32::NAN; h];

    row_medians.par_iter_mut().enumerate().for_each(|(y, row_med)| {
        let row_offset = y * w;
        let mut row_valid = Vec::with_capacity(sub_cols);

        for x in (0..w).step_by(sub_step) {
            let idx = row_offset + x;
            let val = data[idx];
            let in_mask = if let Some(mask) = sky_mask {
                mask[idx] > 0.5
            } else {
                true
            };

            if in_mask && val >= lo_bound && val <= hi_bound {
                row_valid.push(val);
            }
        }

        if row_valid.len() >= min_valid_cols {
            *row_med = median_f32_slice(&mut row_valid);
        }
    });

    // 4. Interpolate NaN rows
    let valid_indices: Vec<usize> = (0..h).filter(|&i| !row_medians[i].is_nan()).collect();
    if valid_indices.is_empty() {
        for v in &mut row_medians {
            *v = med_bg;
        }
    } else if valid_indices.len() < h {
        // Nearest or linear interpolation for NaN entries
        for i in 0..h {
            if row_medians[i].is_nan() {
                // Find previous and next valid
                let prev = valid_indices.iter().filter(|&&idx| idx < i).max().copied();
                let next = valid_indices.iter().filter(|&&idx| idx > i).min().copied();

                match (prev, next) {
                    (Some(p), Some(n)) => {
                        let t = (i - p) as f32 / (n - p) as f32;
                        row_medians[i] = row_medians[p] * (1.0 - t) + row_medians[n] * t;
                    }
                    (Some(p), None) => row_medians[i] = row_medians[p],
                    (None, Some(n)) => row_medians[i] = row_medians[n],
                    (None, None) => row_medians[i] = med_bg,
                }
            }
        }
    }

    // 5. Frequency separation: Gaussian low-pass vs high frequency banding
    let smooth_profile = gaussian_filter_1d(&row_medians, smooth_sigma.max(3.0));

    // 6. Subtract banding pattern along rows
    let mut banding_pattern = vec![0.0f32; h];
    for i in 0..h {
        let raw_diff = row_medians[i] - smooth_profile[i];
        banding_pattern[i] = raw_diff.clamp(-0.015, 0.015) * amount;
    }

    data.par_chunks_mut(w).enumerate().for_each(|(y, row_slice)| {
        let pat = banding_pattern[y];
        for x in 0..w {
            row_slice[x] -= pat;
        }
    });
}

#[pyfunction]
#[pyo3(signature = (image, direction="horizontal", amount=1.0, protect_sigma=2.5, smooth_sigma=35.0, sky_mask=None))]
pub fn suppress_cmos_banding_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, f32>,
    direction: &str,
    amount: f32,
    protect_sigma: f32,
    smooth_sigma: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img_view = image.as_array();
    let shape = img_view.shape();
    let dir_lower = direction.trim().to_lowercase();

    let mask_opt = sky_mask.as_ref().map(|m| m.as_array());

    let (h, w, c, is_2d) = if shape.len() == 2 {
        (shape[0], shape[1], 1, true)
    } else if shape.len() == 3 {
        (shape[0], shape[1], shape[2], false)
    } else {
        return Err(pyo3::exceptions::PyValueError::new_err("Image must be 2D or 3D"));
    };
    if h == 0 || w == 0 || c == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("Image must be non-empty"));
    }
    if let Some(ref m) = mask_opt {
        if m.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err("sky_mask shape mismatch"));
        }
    }

    let out_vec = py.allow_threads(|| {
        let total = h * w * c;
        let mut out = vec![0.0f32; total];

        let mask_flat: Option<scratch::Buf<f32>> = mask_opt.map(|m| {
            let mut mf = scratch::take::<f32>(h * w);
            mf.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                for x in 0..w {
                    row_out[x] = unsafe { *m.uget((y, x)) };
                }
            });
            mf
        });

        // Copy channel by channel and process
        for ch in 0..c {
            let mut ch_data = scratch::take::<f32>(h * w);
            ch_data.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                for x in 0..w {
                    let val = if is_2d {
                        unsafe { *img_view.uget([y, x]) }
                    } else {
                        unsafe { *img_view.uget([y, x, ch]) }
                    };
                    row_out[x] = val;
                }
            });

            if dir_lower == "horizontal" || dir_lower == "both" {
                suppress_1d_banding_rows(
                    &mut ch_data,
                    h,
                    w,
                    amount,
                    protect_sigma,
                    smooth_sigma,
                    mask_flat.as_deref(),
                    4,
                );
            }

            if dir_lower == "vertical" || dir_lower == "both" {
                // Transpose in parallel to apply row suppression on columns
                let mut transposed = scratch::take::<f32>(w * h);
                transposed.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
                    for y in 0..h {
                        col[y] = unsafe { *ch_data.get_unchecked(y * w + x) };
                    }
                });
                let mask_transposed: Option<scratch::Buf<f32>> = mask_flat.as_ref().map(|mf| {
                    let mut mt = scratch::take::<f32>(w * h);
                    mt.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
                        for y in 0..h {
                            col[y] = unsafe { *mf.get_unchecked(y * w + x) };
                        }
                    });
                    mt
                });

                suppress_1d_banding_rows(
                    &mut transposed,
                    w,
                    h,
                    amount,
                    protect_sigma,
                    smooth_sigma,
                    mask_transposed.as_deref(),
                    4,
                );

                // Transpose back in parallel
                ch_data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                    for x in 0..w {
                        row[x] = unsafe { *transposed.get_unchecked(x * h + y) };
                    }
                });
            }

            // Put into out
            if is_2d {
                out.copy_from_slice(&ch_data);
            } else {
                out.par_chunks_mut(w * c).enumerate().for_each(|(y, out_row)| {
                    let src_off = y * w;
                    for x in 0..w {
                        out_row[x * c + ch] = unsafe { *ch_data.get_unchecked(src_off + x) };
                    }
                });
            }
        }

        out
    });

    let shape_dyn = if is_2d {
        vec![h, w]
    } else {
        vec![h, w, c]
    };
    let out_arr = ArrayD::from_shape_vec(IxDyn(&shape_dyn), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    Ok(out_arr.into_pyarray(py))
}

// ----------------------------------------------------------------------------
// 2D Gaussian Blur (3x3)
// ----------------------------------------------------------------------------
fn gaussian_blur_3x3(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut temp = vec![0.0f32; h * w];
    let mut out = vec![0.0f32; h * w];

    temp.par_chunks_mut(w).enumerate().for_each(|(y, row_slice)| {
        let base = y * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            row_slice[x] = 0.25 * src[base + xm] + 0.5 * src[base + x] + 0.25 * src[base + xp];
        }
    });

    out.par_chunks_mut(w).enumerate().for_each(|(y, row_slice)| {
        let ym = y.saturating_sub(1) * w;
        let yc = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            row_slice[x] = 0.25 * temp[ym + x] + 0.5 * temp[yc + x] + 0.25 * temp[yp + x];
        }
    });

    out
}

// ----------------------------------------------------------------------------
// SDF Sky/Ground Anti-Ghosting Composite (core/stacking.py)
// ----------------------------------------------------------------------------
fn compute_sky_ground_weights(
    sky: &numpy::ndarray::ArrayView3<'_, f32>,
    gnd: &numpy::ndarray::ArrayView3<'_, f32>,
    sdf: &numpy::ndarray::ArrayView2<'_, f32>,
    mask: &numpy::ndarray::ArrayView2<'_, f32>,
    boundary_radius: f32,
    tree_sensitivity: f32,
) -> Vec<f32> {
    let (h, w, _) = sky.dim();
    let total = h * w;

    // 1. Estimate local horizontal sky luminances in ground_layer (invariant to LP subtraction on sky_stacked)
    const N_BINS: usize = 16;
    let mut gnd_sky_bins: Vec<Vec<f32>> = (0..N_BINS).map(|_| Vec::new()).collect();
    let mut gnd_sky_all = Vec::new();
    let mut gnd_lum_samples = Vec::new();
    let w_safe = w.max(1);

    for y in 0..h {
        for x in 0..w {
            let m = unsafe { *mask.uget((y, x)) };
            if m > 0.6 {
                let r_g = unsafe { *gnd.uget((y, x, 0)) };
                let g_g = unsafe { *gnd.uget((y, x, 1)) };
                let b_g = unsafe { *gnd.uget((y, x, 2)) };
                let lum_g = 0.299 * r_g + 0.587 * g_g + 0.114 * b_g;
                let bin = (x * N_BINS / w_safe).min(N_BINS - 1);
                gnd_sky_bins[bin].push(lum_g);
                gnd_sky_all.push(lum_g);
            } else if m < 0.4 {
                let r_g = unsafe { *gnd.uget((y, x, 0)) };
                let g_g = unsafe { *gnd.uget((y, x, 1)) };
                let b_g = unsafe { *gnd.uget((y, x, 2)) };
                let lum_g = 0.299 * r_g + 0.587 * g_g + 0.114 * b_g;
                gnd_lum_samples.push(lum_g);
            }
        }
    }

    let gnd_sky_global = if gnd_sky_all.is_empty() {
        0.15f32
    } else {
        median_f32_slice(&mut gnd_sky_all)
    };
    let mut gnd_sky_ref = [gnd_sky_global; N_BINS];
    for b in 0..N_BINS {
        if !gnd_sky_bins[b].is_empty() {
            gnd_sky_ref[b] = median_f32_slice(&mut gnd_sky_bins[b]);
        }
    }
    let gnd_ref_val = if gnd_lum_samples.is_empty() {
        0.02f32
    } else {
        median_f32_slice(&mut gnd_lum_samples)
    };
    drop(gnd_sky_bins);
    drop(gnd_sky_all);
    drop(gnd_lum_samples);

    let sens = tree_sensitivity.clamp(0.1, 1.0);
    let blend_ratio = 0.20 + 0.30 * sens;
    let rad = boundary_radius.max(4.0);

    let mut w_smooth = vec![0.0f32; total];
    let mut dark_branch = vec![0.0f32; total];
    let mut has_branch = false;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let s_val = unsafe { *sdf.uget((y, x)) };

            // Geometric cosine feather baseline
            let w_lin = ((s_val / 5.0) + 0.5).clamp(0.0, 1.0);
            let w_geo = 0.5 - 0.5 * (std::f32::consts::PI * w_lin).cos();

            let need_gnd_lum = (s_val > -2.5 && s_val < 2.5)
                || (s_val > 0.0 && s_val <= rad && tree_sensitivity > 0.05);

            if !need_gnd_lum {
                w_smooth[idx] = w_geo;
                continue;
            }

            let r_g = unsafe { *gnd.uget((y, x, 0)) };
            let g_g = unsafe { *gnd.uget((y, x, 1)) };
            let b_g = unsafe { *gnd.uget((y, x, 2)) };
            let lum_g = 0.299 * r_g + 0.587 * g_g + 0.114 * b_g;
            let bin = (x * N_BINS / w_safe).min(N_BINS - 1);
            let gnd_sky_local = gnd_sky_ref[bin];
            let contrast = gnd_sky_local - gnd_ref_val;

            // Luminance-guided edge matting: keeps dark leaves opaque (no sky wash-out)
            // and pure sky outside leaves at 1.0 (no bright halo from ground_layer).
            if s_val > -2.5 && s_val < 2.5 && contrast > 0.015 {
                let alpha_phys = ((lum_g - gnd_ref_val) / contrast).clamp(0.0, 1.0);
                w_smooth[idx] = if s_val < 0.0 {
                    w_geo.min(alpha_phys)
                } else {
                    w_geo.max(alpha_phys)
                };
            } else {
                w_smooth[idx] = w_geo;
            }

            if s_val > 0.0 && s_val <= rad && tree_sensitivity > 0.05 {
                let r_s = unsafe { *sky.uget((y, x, 0)) };
                let g_s = unsafe { *sky.uget((y, x, 1)) };
                let b_s = unsafe { *sky.uget((y, x, 2)) };
                let lum_s = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s;

                let thresh = gnd_ref_val + contrast.max(0.0) * blend_ratio;
                if lum_g < thresh && lum_g < (lum_s - 0.005) {
                    dark_branch[idx] = 1.0;
                    has_branch = true;
                }
            }
        }
    }

    if has_branch {
        // Suppress isolated 1-pixel noise speckles not touching horizon or another branch pixel
        let mut dark_clean = vec![0.0f32; total];
        let mut has_clean = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if dark_branch[idx] <= 0.5 {
                    continue;
                }
                let s_val = unsafe { *sdf.uget((y, x)) };
                if s_val <= 1.5 {
                    dark_clean[idx] = 1.0;
                    has_clean = true;
                    continue;
                }
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut has_nbr = false;
                'nbr_loop: for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        if (ny != y || nx != x) && dark_branch[ny * w + nx] > 0.5 {
                            has_nbr = true;
                            break 'nbr_loop;
                        }
                    }
                }
                if has_nbr {
                    dark_clean[idx] = 1.0;
                    has_clean = true;
                }
            }
        }
        drop(dark_branch);
        if has_clean {
            let branch_smooth = gaussian_blur_3x3(&dark_clean, h, w);
            for i in 0..total {
                let branch_cover = dark_clean[i].max(branch_smooth[i]);
                w_smooth[i] = w_smooth[i].min(1.0 - branch_cover);
            }
            drop(dark_clean);
        } else {
            drop(dark_clean);
        }
    }

    w_smooth
}

#[pyfunction]
#[pyo3(signature = (sky_stacked, ground_layer, sdf_map, raw_mask, boundary_radius=25.0, tree_sensitivity=0.5))]
pub fn compose_sky_ground_sdf_rs<'py>(
    py: Python<'py>,
    sky_stacked: PyReadonlyArray3<'py, f32>,
    ground_layer: PyReadonlyArray3<'py, f32>,
    sdf_map: PyReadonlyArray2<'py, f32>,
    raw_mask: PyReadonlyArray2<'py, f32>,
    boundary_radius: f32,
    tree_sensitivity: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sky = sky_stacked.as_array();
    let gnd = ground_layer.as_array();
    let sdf = sdf_map.as_array();
    let mask = raw_mask.as_array();

    let (h, w, c) = sky.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("sky_stacked must be non-empty (H, W, 3)"));
    }
    if gnd.dim() != (h, w, 3) || sdf.dim() != (h, w) || mask.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err("compose_sky_ground_sdf_rs shape mismatch"));
    }

    let out_vec = py.allow_threads(|| {
        let total = h * w;
        let w_smooth = compute_sky_ground_weights(&sky, &gnd, &sdf, &mask, boundary_radius, tree_sensitivity);

        let mut buf = vec![0.0f32; total * 3];
        buf.par_chunks_mut(w * 3).enumerate().for_each(|(y, row_slice)| {
            let offset = y * w;
            for x in 0..w {
                let w_val = w_smooth[offset + x].clamp(0.0, 1.0);
                let inv_w = 1.0 - w_val;
                let idx = x * 3;

                for ch in 0..3 {
                    let s_px = unsafe { *sky.uget((y, x, ch)) };
                    let g_px = unsafe { *gnd.uget((y, x, ch)) };
                    row_slice[idx + ch] = s_px * w_val + g_px * inv_w;
                }
            }
        });

        buf
    });

    let out_arr = Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    Ok(out_arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (sky_stacked, ground_layer, sdf_map, raw_mask, boundary_radius=25.0, tree_sensitivity=0.5))]
pub fn compose_sky_ground_sdf_inplace_rs<'py>(
    py: Python<'py>,
    mut sky_stacked: PyReadwriteArray3<'py, f32>,
    ground_layer: PyReadonlyArray3<'py, f32>,
    sdf_map: PyReadonlyArray2<'py, f32>,
    raw_mask: PyReadonlyArray2<'py, f32>,
    boundary_radius: f32,
    tree_sensitivity: f32,
) -> PyResult<()> {
    let mut sky_mut = sky_stacked.as_array_mut();
    let gnd = ground_layer.as_array();
    let sdf = sdf_map.as_array();
    let mask = raw_mask.as_array();

    let (h, w, c) = sky_mut.dim();
    if c != 3 || gnd.dim() != (h, w, 3) || sdf.dim() != (h, w) || mask.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch in compose_sky_ground_sdf_inplace_rs",
        ));
    }

    py.allow_threads(|| {
        let w_smooth = {
            let sky_view = sky_mut.view();
            compute_sky_ground_weights(&sky_view, &gnd, &sdf, &mask, boundary_radius, tree_sensitivity)
        };

        if let (Some(sky_slice), Some(gnd_slice)) = (sky_mut.as_slice_mut(), gnd.as_slice()) {
            sky_slice
                .par_chunks_mut(w * 3)
                .zip(gnd_slice.par_chunks(w * 3))
                .enumerate()
                .for_each(|(y, (s_row, g_row))| {
                    let offset = y * w;
                    for x in 0..w {
                        let w_val = w_smooth[offset + x].clamp(0.0, 1.0);
                        let inv_w = 1.0 - w_val;
                        let idx = x * 3;
                        s_row[idx] = s_row[idx] * w_val + g_row[idx] * inv_w;
                        s_row[idx + 1] = s_row[idx + 1] * w_val + g_row[idx + 1] * inv_w;
                        s_row[idx + 2] = s_row[idx + 2] * w_val + g_row[idx + 2] * inv_w;
                    }
                });
        } else {
            for y in 0..h {
                let offset = y * w;
                for x in 0..w {
                    let w_val = w_smooth[offset + x].clamp(0.0, 1.0);
                    let inv_w = 1.0 - w_val;
                    for ch in 0..3 {
                        let s_px = sky_mut[(y, x, ch)];
                        let g_px = gnd[(y, x, ch)];
                        sky_mut[(y, x, ch)] = s_px * w_val + g_px * inv_w;
                    }
                }
            }
        }
    });

    Ok(())
}

// ----------------------------------------------------------------------------
// Horizon Anti-Halo Suppression (core/masking.py)
// ----------------------------------------------------------------------------
#[pyfunction]
#[pyo3(signature = (image_rgb, sky_mask, radius=3, strength=0.8, suppress_dark_halos=false))]
pub fn suppress_horizon_halos_rs<'py>(
    py: Python<'py>,
    image_rgb: PyReadonlyArray3<'py, f32>,
    sky_mask: PyReadonlyArray2<'py, f32>,
    radius: i32,
    strength: f32,
    suppress_dark_halos: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img = image_rgb.as_array();
    let mask = sky_mask.as_array();
    let (h, w, c) = img.dim();
    if h == 0 || w == 0 || c != 3 || mask.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "image_rgb must be non-empty (H, W, 3) and sky_mask must match (H, W)",
        ));
    }

    if strength <= 1e-4 || radius < 1 {
        return Ok(img.to_owned().into_pyarray(py));
    }

    let out_vec = py.allow_threads(|| {
        let total = h * w;
        let img_owned;
        let img_slice: &[f32] = match img.as_slice() {
            Some(s) => s,
            None => {
                img_owned = img.to_owned();
                img_owned.as_slice().unwrap()
            }
        };
        let mask_owned;
        let mask_slice: &[f32] = match mask.as_slice() {
            Some(s) => s,
            None => {
                mask_owned = mask.to_owned();
                mask_owned.as_slice().unwrap()
            }
        };

        let mut buf = img_slice.to_vec();

        let r = radius.max(1);
        let r_sq = r * r;
        let mut offsets: Vec<(i32, i32)> = Vec::new();
        for dy in -r..=r {
            for dx in -r..=r {
                if (dy != 0 || dx != 0) && (dy * dy + dx * dx) <= r_sq {
                    offsets.push((dy, dx));
                }
            }
        }

        // Parallel boundary detection with early exit per pixel
        let mut boundary = vec![0u8; total];
        boundary
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row_b)| {
                let yi = y as i32;
                let h_max = (h - 1) as i32;
                let w_max = (w - 1) as i32;
                for x in 0..w {
                    let center_sky = mask_slice[y * w + x] > 0.5;
                    let xi = x as i32;
                    for &(dy, dx) in &offsets {
                        let ny = (yi + dy).clamp(0, h_max) as usize;
                        let nx = (xi + dx).clamp(0, w_max) as usize;
                        if (mask_slice[ny * w + nx] > 0.5) != center_sky {
                            row_b[x] = 1;
                            break;
                        }
                    }
                }
            });

        let mut min_y = h;
        let mut max_y = 0usize;
        let mut min_x = w;
        let mut max_x = 0usize;
        let mut has_boundary = false;
        for y in 0..h {
            let row_off = y * w;
            for x in 0..w {
                if boundary[row_off + x] != 0 {
                    has_boundary = true;
                    if y < min_y { min_y = y; }
                    if y > max_y { max_y = y; }
                    if x < min_x { min_x = x; }
                    if x > max_x { max_x = x; }
                }
            }
        }

        if !has_boundary {
            return buf;
        }

        let pad = (r * 3) as usize;
        let y1 = min_y.saturating_sub(pad);
        let y2 = (max_y + pad + 1).min(h);
        let x1 = min_x.saturating_sub(pad);
        let x2 = (max_x + pad + 1).min(w);

        let sub_h = y2 - y1;
        let sub_w = x2 - x1;

        // Compute inner ground in sub-region (ground eroded by r) in parallel
        let mut inner_gnd = vec![false; sub_h * sub_w];
        inner_gnd
            .par_chunks_mut(sub_w)
            .enumerate()
            .for_each(|(sy, row_ig)| {
                let y = y1 + sy;
                let yi = y as i32;
                let h_max = (h - 1) as i32;
                let w_max = (w - 1) as i32;
                for sx in 0..sub_w {
                    let x = x1 + sx;
                    if mask_slice[y * w + x] > 0.5 {
                        continue;
                    }
                    let xi = x as i32;
                    let mut is_pure_gnd = true;
                    for &(dy, dx) in &offsets {
                        let ny = (yi + dy).clamp(0, h_max) as usize;
                        let nx = (xi + dx).clamp(0, w_max) as usize;
                        if mask_slice[ny * w + nx] > 0.5 {
                            is_pure_gnd = false;
                            break;
                        }
                    }
                    row_ig[sx] = is_pure_gnd;
                }
            });
        let any_inner_gnd = inner_gnd.iter().any(|&v| v);

        // Parallel bounding-box clamping reading from immutable img_slice
        let h_max = (h - 1) as i32;
        let w_max = (w - 1) as i32;
        buf[y1 * w * 3..y2 * w * 3]
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(sy, row_out)| {
                let y = y1 + sy;
                let yi = y as i32;
                for sx in 0..sub_w {
                    let x = x1 + sx;
                    let idx = y * w + x;
                    if boundary[idx] == 0 {
                        continue;
                    }
                    let m_val = mask_slice[idx];
                    let xi = x as i32;
                    let c_row = x * 3;
                    let src_r = img_slice[idx * 3];
                    let src_g = img_slice[idx * 3 + 1];
                    let src_b = img_slice[idx * 3 + 2];

                    if m_val < 0.5 {
                        let mut min_r = 1.0f32;
                        let mut min_g = 1.0f32;
                        let mut min_b = 1.0f32;
                        for &(dy, dx) in &offsets {
                            let ny = (yi + dy).clamp(0, h_max) as usize;
                            let nx = (xi + dx).clamp(0, w_max) as usize;
                            let is_gnd_candidate = if any_inner_gnd {
                                if ny >= y1 && ny < y2 && nx >= x1 && nx < x2 {
                                    inner_gnd[(ny - y1) * sub_w + (nx - x1)]
                                } else {
                                    mask_slice[ny * w + nx] <= 0.5
                                }
                            } else {
                                mask_slice[ny * w + nx] <= 0.5
                            };
                            if is_gnd_candidate {
                                let cidx = (ny * w + nx) * 3;
                                min_r = min_r.min(img_slice[cidx]);
                                min_g = min_g.min(img_slice[cidx + 1]);
                                min_b = min_b.min(img_slice[cidx + 2]);
                            }
                        }
                        let w_blend = ((1.0 - m_val) * strength).clamp(0.0, 1.0);
                        let inv_w = 1.0 - w_blend;
                        row_out[c_row] = src_r * inv_w + min_r.min(src_r) * w_blend;
                        row_out[c_row + 1] = src_g * inv_w + min_g.min(src_g) * w_blend;
                        row_out[c_row + 2] = src_b * inv_w + min_b.min(src_b) * w_blend;
                    } else if suppress_dark_halos {
                        let mut max_r = 0.0f32;
                        let mut max_g = 0.0f32;
                        let mut max_b = 0.0f32;
                        for &(dy, dx) in &offsets {
                            let ny = (yi + dy).clamp(0, h_max) as usize;
                            let nx = (xi + dx).clamp(0, w_max) as usize;
                            if mask_slice[ny * w + nx] >= 0.5 {
                                let cidx = (ny * w + nx) * 3;
                                max_r = max_r.max(img_slice[cidx]);
                                max_g = max_g.max(img_slice[cidx + 1]);
                                max_b = max_b.max(img_slice[cidx + 2]);
                            }
                        }
                        let w_blend = (m_val * strength).clamp(0.0, 1.0);
                        let inv_w = 1.0 - w_blend;
                        row_out[c_row] = src_r * inv_w + max_r.max(src_r) * w_blend;
                        row_out[c_row + 1] = src_g * inv_w + max_g.max(src_g) * w_blend;
                        row_out[c_row + 2] = src_b * inv_w + max_b.max(src_b) * w_blend;
                    }
                }
            });

        buf
    });

    let out_arr = Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    Ok(out_arr.into_pyarray(py))
}


// ============================================================================
// FASE 2 (ZOOM 1:1): ONDÍCULAS À-TROUS DISPERSAS, CLARITY/DEHAZE O(1) Y CONTRASTE LUT
// ============================================================================

#[inline(always)]
fn reflect_idx(pos: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let m = (len - 1) as isize;
    let mut v = pos;
    if v < 0 {
        v = -v;
    }
    if v > m {
        let cycle = 2 * m;
        v %= cycle;
        if v > m {
            v = cycle - v;
        }
    }
    v as usize
}

/// 1D horizontal sliding-window box blur (O(1) per pixel regardless of radius), Rayon parallelized.
fn box_blur_h(src: &[f32], dst: &mut [f32], _h: usize, w: usize, r: usize) {
    if r == 0 || w <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let inv_k = 1.0f32 / (2 * r + 1) as f32;
    let ri = r as isize;
    dst.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        let mut acc = 0.0f64;
        for dx in -ri..=ri {
            acc += in_row[reflect_idx(dx, w)] as f64;
        }
        out_row[0] = (acc as f32) * inv_k;
        for x in 1..w {
            let add_i = reflect_idx(x as isize + ri, w);
            let sub_i = reflect_idx(x as isize - ri - 1, w);
            acc += in_row[add_i] as f64 - in_row[sub_i] as f64;
            out_row[x] = (acc as f32) * inv_k;
        }
    });
}

/// 1D vertical sliding-window box blur (O(1) per pixel regardless of radius), Rayon parallelized over column strips.
fn box_blur_v(src: &[f32], dst: &mut [f32], h: usize, w: usize, r: usize) {
    if r == 0 || h <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let inv_k = 1.0f32 / (2 * r + 1) as f32;
    let ri = r as isize;
    let strip = 64usize;
    let n_strips = w.div_ceil(strip);
    let dst_ptr = dst.as_mut_ptr() as usize;

    (0..n_strips).into_par_iter().for_each(|s| {
        let x0 = s * strip;
        let x1 = (x0 + strip).min(w);
        let sw = x1 - x0;
        let mut acc = vec![0.0f64; sw];
        for dy in -ri..=ri {
            let ry = reflect_idx(dy, h) * w + x0;
            for j in 0..sw {
                acc[j] += src[ry + j] as f64;
            }
        }
        let ptr = dst_ptr as *mut f32;
        unsafe {
            for j in 0..sw {
                *ptr.add(x0 + j) = (acc[j] as f32) * inv_k;
            }
            for y in 1..h {
                let add_row = reflect_idx(y as isize + ri, h) * w + x0;
                let sub_row = reflect_idx(y as isize - ri - 1, h) * w + x0;
                let out_row = y * w + x0;
                for j in 0..sw {
                    acc[j] += src[add_row + j] as f64 - src[sub_row + j] as f64;
                    *ptr.add(out_row + j) = (acc[j] as f32) * inv_k;
                }
            }
        }
    });
}

/// Fast O(1) Gaussian approximation via 3-pass separable box blur.
fn fast_gaussian_blur_2d(src: &[f32], h: usize, w: usize, sigma: f32) -> scratch::Buf<f32> {
    if sigma < 0.5 || h <= 1 || w <= 1 {
        return scratch::take_slice(src);
    }
    let n = 3.0f32;
    let w_ideal = ((12.0 * sigma * sigma / n) + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl % 2 == 0 {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - n * (wl * wl) as f32 - 4.0 * n * wl as f32 - 3.0 * n)
        / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round().clamp(0.0, n) as usize;

    let mut cur = scratch::take_slice(src);
    let mut tmp = scratch::take::<f32>(h * w);
    for pass in 0..3 {
        let box_w = if pass < m { wl } else { wu };
        let r = box_w / 2;
        if r > 0 {
            box_blur_h(&cur, &mut tmp, h, w, r);
            box_blur_v(&tmp, &mut cur, h, w, r);
        }
    }
    cur
}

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
fn self_guided_filter_2d(src: &[f32], h: usize, w: usize, radius: usize, eps: f32) -> scratch::Buf<f32> {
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

/// 7-tap separable Gaussian blur with sigma=1.5 for Sobel pre-smoothing.
fn gaussian_blur_7x7_sigma15(src: &[f32], h: usize, w: usize) -> scratch::Buf<f32> {
    const K: [f32; 7] = [
        0.03663286, 0.11128075, 0.21674521, 0.27068236, 0.21674521, 0.11128075, 0.03663286,
    ];
    let npix = h * w;
    let mut tmp = scratch::take::<f32>(npix);
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let xi = x as isize;
            let mut acc = 0.0f32;
            for (ki, &kw) in K.iter().enumerate() {
                acc += in_row[reflect_idx(xi + ki as isize - 3, w)] * kw;
            }
            out_row[x] = acc;
        }
    });

    let mut out = scratch::take::<f32>(npix);
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let yi = y as isize;
        let rows = [
            reflect_idx(yi - 3, h) * w,
            reflect_idx(yi - 2, h) * w,
            reflect_idx(yi - 1, h) * w,
            y * w,
            reflect_idx(yi + 1, h) * w,
            reflect_idx(yi + 2, h) * w,
            reflect_idx(yi + 3, h) * w,
        ];
        for x in 0..w {
            out_row[x] = K[0] * tmp[rows[0] + x]
                + K[1] * tmp[rows[1] + x]
                + K[2] * tmp[rows[2] + x]
                + K[3] * tmp[rows[3] + x]
                + K[4] * tmp[rows[4] + x]
                + K[5] * tmp[rows[5] + x]
                + K[6] * tmp[rows[6] + x];
        }
    });
    out
}

/// Fast area downsample by integer factor (2 or 4) for multiscale chroma smoothing.
fn downsample_area_2d(src: &[f32], h: usize, w: usize, factor: usize) -> (scratch::Buf<f32>, usize, usize) {
    let sh = (h / factor).max(16).min(h);
    let sw = (w / factor).max(16).min(w);
    let mut dst = scratch::take::<f32>(sh * sw);
    let sy_scale = h as f32 / sh as f32;
    let sx_scale = w as f32 / sw as f32;
    dst.par_chunks_exact_mut(sw).enumerate().for_each(|(sy, row)| {
        let y0 = ((sy as f32 * sy_scale) as usize).min(h - 1);
        let y1 = ((((sy + 1) as f32 * sy_scale).ceil() as usize).max(y0 + 1)).min(h);
        for sx in 0..sw {
            let x0 = ((sx as f32 * sx_scale) as usize).min(w - 1);
            let x1 = ((((sx + 1) as f32 * sx_scale).ceil() as usize).max(x0 + 1)).min(w);
            let mut sum = 0.0f32;
            for y in y0..y1 {
                let off = y * w;
                for x in x0..x1 {
                    sum += src[off + x];
                }
            }
            row[sx] = sum / ((y1 - y0) * (x1 - x0)) as f32;
        }
    });
    (dst, sh, sw)
}

/// Fast bilinear upsample back to (h, w).
fn upsample_bilinear_2d(src: &[f32], sh: usize, sw: usize, h: usize, w: usize) -> scratch::Buf<f32> {
    let mut dst = scratch::take::<f32>(h * w);
    let y_scale = sh as f32 / h as f32;
    let x_scale = sw as f32 / w as f32;
    let max_sy = (sh - 1) as f32;
    let max_sx = (sw - 1) as f32;
    dst.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * y_scale - 0.5).clamp(0.0, max_sy);
        let y0 = fy as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        let inv_wy = 1.0 - wy;
        let off0 = y0 * sw;
        let off1 = y1 * sw;
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * x_scale - 0.5).clamp(0.0, max_sx);
            let x0 = fx as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let v0 = src[off0 + x0] * (1.0 - wx) + src[off0 + x1] * wx;
            let v1 = src[off1 + x0] * (1.0 - wx) + src[off1 + x1] * wx;
            row[x] = v0 * inv_wy + v1 * wy;
        }
    });
    dst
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

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear single-channel resampler aligned with GPU pixel centers so CPU/GPU downsampling
/// and Guided Upsampling match within floating-point rounding.
fn resample_1ch_bilinear(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> scratch::Buf<f32> {
    if sh == dh && sw == dw {
        let mut out = scratch::take::<f32>(dh * dw);
        out.copy_from_slice(src);
        return out;
    }
    let mut out = scratch::take::<f32>(dh * dw);
    let sx_scale = (sw as f32) / (dw as f32);
    let sy_scale = (sh as f32) / (dh as f32);
    out.par_chunks_exact_mut(dw).enumerate().for_each(|(dy, row)| {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        let r0 = y0 * sw;
        let r1 = y1 * sw;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let v00 = src[r0 + x0];
            let v10 = src[r0 + x1];
            let v01 = src[r1 + x0];
            let v11 = src[r1 + x1];
            let top = v00 + (v10 - v00) * wx;
            let bot = v01 + (v11 - v01) * wx;
            row[dx] = top + (bot - top) * wy;
        }
    });
    out
}

fn gaussian_1ch_2d_exact(src: &[f32], h: usize, w: usize, sigma: f32) -> scratch::Buf<f32> {
    let r = ((sigma * 2.8).ceil() as usize).clamp(1, 8);
    let inv2s2 = 0.5 / (sigma * sigma).max(1e-4);
    let mut k = Vec::with_capacity(2 * r + 1);
    let mut wsum = 0.0f32;
    for d in -(r as isize)..=(r as isize) {
        let df = d as f32;
        let wt = (-df * df * inv2s2).exp();
        k.push(wt);
        wsum += wt;
    }
    let inv_w = 1.0 / wsum;
    for v in k.iter_mut() {
        *v *= inv_w;
    }

    let mut tmp = scratch::take::<f32>(h * w);
    let ri = r as isize;
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0f32;
            for (idx, wt) in k.iter().enumerate() {
                let dx = idx as isize - ri;
                acc += in_row[reflect_idx(x as isize + dx, w)] * (*wt);
            }
            out_row[x] = acc;
        }
    });

    let mut dst = scratch::take::<f32>(h * w);
    dst.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (idx, wt) in k.iter().enumerate() {
                let dy = idx as isize - ri;
                let gy = reflect_idx(y as isize + dy, h);
                acc += tmp[gy * w + x] * (*wt);
            }
            out_row[x] = acc;
        }
    });
    dst
}

fn box_blur_2d_scratch(src: &[f32], h: usize, w: usize, r: usize) -> scratch::Buf<f32> {
    let mut tmp = scratch::take::<f32>(h * w);
    let mut dst = scratch::take::<f32>(h * w);
    box_blur_h(src, &mut tmp, h, w, r);
    box_blur_v(&tmp, &mut dst, h, w, r);
    dst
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
