use super::blur::{box_blur_2d_scratch, gaussian_blur_3x3, median_f32_slice};
use crate::scratch;
use numpy::ndarray::{Array3, ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray3, PyArrayDyn, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn, PyReadwriteArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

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
    let kernel = crate::common::gaussian_kernel_1d(2 * radius + 1, s);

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

    // 1. Estimate local horizontal sky luminances in ground_layer (subsampled 4x for low RAM & speed)
    const N_BINS: usize = 16;
    let step = if h >= 32 && w >= 32 { 4 } else { 1 };
    let est_samples = (h / step + 1) * (w / step + 1);
    let mut gnd_sky_bins: Vec<Vec<f32>> = (0..N_BINS)
        .map(|_| Vec::with_capacity(est_samples / N_BINS + 16))
        .collect();
    let mut gnd_sky_all = Vec::with_capacity(est_samples / 2 + 16);
    let mut gnd_lum_samples = Vec::with_capacity(est_samples / 2 + 16);
    let w_safe = w.max(1);

    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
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
    let has_branch_atomic = std::sync::atomic::AtomicBool::new(false);

    w_smooth
        .par_chunks_exact_mut(w)
        .zip(dark_branch.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (w_row, db_row))| {
            let mut local_branch = false;
            for x in 0..w {
                let s_val = unsafe { *sdf.uget((y, x)) };

                // Geometric cosine feather baseline
                let w_lin = ((s_val / 5.0) + 0.5).clamp(0.0, 1.0);
                let w_geo = 0.5 - 0.5 * (std::f32::consts::PI * w_lin).cos();

                let need_gnd_lum = (s_val > -2.5 && s_val < 2.5)
                    || (s_val > 0.0 && s_val <= rad && tree_sensitivity > 0.05);

                if !need_gnd_lum {
                    w_row[x] = w_geo;
                    continue;
                }

                let r_g = unsafe { *gnd.uget((y, x, 0)) };
                let g_g = unsafe { *gnd.uget((y, x, 1)) };
                let b_g = unsafe { *gnd.uget((y, x, 2)) };
                let lum_g = 0.299 * r_g + 0.587 * g_g + 0.114 * b_g;
                let bin = (x * N_BINS / w_safe).min(N_BINS - 1);
                let gnd_sky_local = gnd_sky_ref[bin];
                let contrast = gnd_sky_local - gnd_ref_val;

                if s_val > -2.5 && s_val < 2.5 && contrast > 0.015 {
                    let alpha_phys = ((lum_g - gnd_ref_val) / contrast).clamp(0.0, 1.0);
                    w_row[x] = if s_val < 0.0 {
                        w_geo.min(alpha_phys)
                    } else {
                        w_geo.max(alpha_phys)
                    };
                } else {
                    w_row[x] = w_geo;
                }

                if s_val > 0.0 && s_val <= rad && tree_sensitivity > 0.05 {
                    let r_s = unsafe { *sky.uget((y, x, 0)) };
                    let g_s = unsafe { *sky.uget((y, x, 1)) };
                    let b_s = unsafe { *sky.uget((y, x, 2)) };
                    let lum_s = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s;

                    let thresh = gnd_ref_val + contrast.max(0.0) * blend_ratio;
                    if lum_g < thresh && lum_g < (lum_s - 0.005) {
                        db_row[x] = 1.0;
                        local_branch = true;
                    }
                }
            }
            if local_branch {
                has_branch_atomic.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });

    if has_branch_atomic.load(std::sync::atomic::Ordering::Relaxed) {
        // Suppress isolated 1-pixel noise speckles in parallel
        let mut dark_clean = vec![0.0f32; total];
        let has_clean_atomic = std::sync::atomic::AtomicBool::new(false);
        dark_clean
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, dc_row)| {
                let row_off = y * w;
                let mut local_clean = false;
                for x in 0..w {
                    if dark_branch[row_off + x] <= 0.5 {
                        continue;
                    }
                    let s_val = unsafe { *sdf.uget((y, x)) };
                    if s_val <= 1.5 {
                        dc_row[x] = 1.0;
                        local_clean = true;
                        continue;
                    }
                    let y0 = y.saturating_sub(1);
                    let y1 = (y + 1).min(h - 1);
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(w - 1);
                    let mut has_nbr = false;
                    'nbr_loop: for ny in y0..=y1 {
                        let n_off = ny * w;
                        for nx in x0..=x1 {
                            if (ny != y || nx != x) && dark_branch[n_off + nx] > 0.5 {
                                has_nbr = true;
                                break 'nbr_loop;
                            }
                        }
                    }
                    if has_nbr {
                        dc_row[x] = 1.0;
                        local_clean = true;
                    }
                }
                if local_clean {
                    has_clean_atomic.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        drop(dark_branch);
        if has_clean_atomic.load(std::sync::atomic::Ordering::Relaxed) {
            let branch_smooth = gaussian_blur_3x3(&dark_clean, h, w);
            w_smooth
                .par_iter_mut()
                .zip(dark_clean.par_iter())
                .zip(branch_smooth.par_iter())
                .for_each(|((w_out, &dc), &bs)| {
                    let branch_cover = dc.max(bs);
                    *w_out = w_out.min(1.0 - branch_cover);
                });
        }
        drop(dark_clean);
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

fn guided_filter_pair_2d(
    guide: &[f32],
    src_a: &[f32],
    src_b: &[f32],
    h: usize,
    w: usize,
    r: usize,
    eps: f32,
) -> (scratch::Buf<f32>, scratch::Buf<f32>) {
    let n = h * w;
    let mean_i = box_blur_2d_scratch(guide, h, w, r);
    let mut ii = scratch::take::<f32>(n);
    let mut ip_a = scratch::take::<f32>(n);
    let mut ip_b = scratch::take::<f32>(n);
    ii.par_iter_mut()
        .zip(ip_a.par_iter_mut())
        .zip(ip_b.par_iter_mut())
        .zip(guide.par_iter().zip(src_a.par_iter().zip(src_b.par_iter())))
        .for_each(|(((d_ii, d_a), d_b), (&g, (&sa, &sb)))| {
            *d_ii = g * g;
            *d_a = g * sa;
            *d_b = g * sb;
        });
    let mean_ii = box_blur_2d_scratch(&ii, h, w, r);
    let mean_pa = box_blur_2d_scratch(src_a, h, w, r);
    let mean_pb = box_blur_2d_scratch(src_b, h, w, r);
    let mean_ipa = box_blur_2d_scratch(&ip_a, h, w, r);
    let mean_ipb = box_blur_2d_scratch(&ip_b, h, w, r);

    let mut aa = ii;
    let mut ba = ip_a;
    let mut ab = ip_b;
    let mut bb = scratch::take::<f32>(n);
    aa.par_iter_mut()
        .zip(ba.par_iter_mut())
        .zip(ab.par_iter_mut())
        .zip(bb.par_iter_mut())
        .zip(
            mean_i.par_iter()
                .zip(mean_ii.par_iter())
                .zip(mean_pa.par_iter())
                .zip(mean_pb.par_iter())
                .zip(mean_ipa.par_iter())
                .zip(mean_ipb.par_iter()),
        )
        .for_each(|((((o_aa, o_ba), o_ab), o_bb), (((((&mi, &mii), &mpa), &mpb), &mipa), &mipb))| {
            let var_i = (mii - mi * mi).max(0.0);
            let denom = var_i + eps;
            let a_a = ((mipa - mi * mpa) / denom).clamp(-0.75, 0.75);
            let a_b = ((mipb - mi * mpb) / denom).clamp(-0.75, 0.75);
            *o_aa = a_a;
            *o_ba = mpa - a_a * mi;
            *o_ab = a_b;
            *o_bb = mpb - a_b * mi;
        });
    let maa = box_blur_2d_scratch(&aa, h, w, r);
    let mba = box_blur_2d_scratch(&ba, h, w, r);
    let mab = box_blur_2d_scratch(&ab, h, w, r);
    let mbb = box_blur_2d_scratch(&bb, h, w, r);

    let mut out_a = scratch::take::<f32>(n);
    let mut out_b = scratch::take::<f32>(n);
    out_a
        .par_iter_mut()
        .zip(out_b.par_iter_mut())
        .zip(
            guide.par_iter()
                .zip(maa.par_iter())
                .zip(mba.par_iter())
                .zip(mab.par_iter())
                .zip(mbb.par_iter()),
        )
        .for_each(|((oa, ob), ((((&g, &a1), &b1), &a2), &b2))| {
            *oa = a1 * g + b1;
            *ob = a2 * g + b2;
        });
    (out_a, out_b)
}

// ----------------------------------------------------------------------------
// Horizon Anti-Halo Suppression (core/masking.py)
// ----------------------------------------------------------------------------
#[pyfunction]
#[pyo3(signature = (image_rgb, sky_mask, radius=3, strength=0.8, suppress_dark_halos=false, chroma_blend=true))]
pub fn suppress_horizon_halos_rs<'py>(
    py: Python<'py>,
    image_rgb: PyReadonlyArray3<'py, f32>,
    sky_mask: PyReadonlyArray2<'py, f32>,
    radius: i32,
    strength: f32,
    suppress_dark_halos: bool,
    chroma_blend: bool,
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

        let r = radius.max(1);
        let r_u = r as usize;
        let r_sq = r * r;
        let mut offsets: Vec<(i32, i32)> = Vec::new();
        for dy in -r..=r {
            for dx in -r..=r {
                if (dy != 0 || dx != 0) && (dy * dy + dx * dx) <= r_sq {
                    offsets.push((dy, dx));
                }
            }
        }
        // Check nearest neighbors first so horizon pixels exit early
        offsets.sort_unstable_by_key(|&(dy, dx)| dy * dy + dx * dx);

        // Pre-scan per-row uniformity (0=all ground, 1=all sky, 2=mixed) to skip pure bands
        let row_state: Vec<u8> = mask_slice
            .par_chunks(w)
            .map(|row_m| {
                let first_sky = row_m[0] > 0.5;
                for &mv in &row_m[1..] {
                    if (mv > 0.5) != first_sky {
                        return 2u8;
                    }
                }
                if first_sky { 1u8 } else { 0u8 }
            })
            .collect();

        let first_rs = row_state[0];
        if first_rs != 2 && row_state.iter().all(|&s| s == first_rs) {
            return img_slice.to_vec();
        }

        // Parallel boundary detection skipping uniform row windows + fused bbox reduction
        let h_max = (h - 1) as i32;
        let w_max = (w - 1) as i32;
        let mut boundary = vec![0u8; total];
        let (min_y, max_y, min_x, max_x, has_boundary) = boundary
            .par_chunks_mut(w)
            .enumerate()
            .fold(
                || (h, 0usize, w, 0usize, false),
                |(mut my0, mut my1, mut mx0, mut mx1, mut any_b), (y, row_b)| {
                    let rs = row_state[y];
                    let ry0 = y.saturating_sub(r_u);
                    let ry1 = (y + r_u).min(h - 1);
                    if rs != 2 && (ry0..=ry1).all(|yy| row_state[yy] == rs) {
                        return (my0, my1, mx0, mx1, any_b);
                    }
                    let yi = y as i32;
                    let row_off = y * w;
                    for x in 0..w {
                        let center_sky = mask_slice[row_off + x] > 0.5;
                        let xi = x as i32;
                        let is_b = if yi >= r && yi <= h_max - r && xi >= r && xi <= w_max - r {
                            offsets.iter().any(|&(dy, dx)| {
                                let ny = (yi + dy) as usize;
                                let nx = (xi + dx) as usize;
                                (mask_slice[ny * w + nx] > 0.5) != center_sky
                            })
                        } else {
                            offsets.iter().any(|&(dy, dx)| {
                                let ny = (yi + dy).clamp(0, h_max) as usize;
                                let nx = (xi + dx).clamp(0, w_max) as usize;
                                (mask_slice[ny * w + nx] > 0.5) != center_sky
                            })
                        };
                        if is_b {
                            row_b[x] = 1;
                            any_b = true;
                            if y < my0 { my0 = y; }
                            if y > my1 { my1 = y; }
                            if x < mx0 { mx0 = x; }
                            if x > mx1 { mx1 = x; }
                        }
                    }
                    (my0, my1, mx0, mx1, any_b)
                },
            )
            .reduce(
                || (h, 0usize, w, 0usize, false),
                |a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3), a.4 || b.4),
            );

        if !has_boundary {
            return img_slice.to_vec();
        }
        let mut buf = img_slice.to_vec();

        let pad = (r * 3) as usize;
        let y1 = min_y.saturating_sub(pad);
        let y2 = (max_y + pad + 1).min(h);
        let x1 = min_x.saturating_sub(pad);
        let x2 = (max_x + pad + 1).min(w);

        let sub_h = y2 - y1;
        let sub_w = x2 - x1;

        let r_erode = (r / 2).max(1);
        let mut erode_offsets: Vec<(i32, i32)> = Vec::new();
        for dy in -r_erode..=r_erode {
            for dx in -r_erode..=r_erode {
                if (dy != 0 || dx != 0) && (dy * dy + dx * dx) <= r_erode * r_erode {
                    erode_offsets.push((dy, dx));
                }
            }
        }

        // Compute inner ground in sub-region (ground eroded by r_erode) in parallel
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
                    for &(dy, dx) in &erode_offsets {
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

        // Compute inner sky in sub-region (sky eroded by r_erode) when dark-halo suppression is enabled
        let mut inner_sky = if suppress_dark_halos {
            vec![false; sub_h * sub_w]
        } else {
            Vec::new()
        };
        let any_inner_sky = if suppress_dark_halos {
            inner_sky
                .par_chunks_mut(sub_w)
                .enumerate()
                .for_each(|(sy, row_is)| {
                    let y = y1 + sy;
                    let yi = y as i32;
                    let h_max = (h - 1) as i32;
                    let w_max = (w - 1) as i32;
                    for sx in 0..sub_w {
                        let x = x1 + sx;
                        if mask_slice[y * w + x] <= 0.5 {
                            continue;
                        }
                        let xi = x as i32;
                        let mut is_pure_sky = true;
                        for &(dy, dx) in &erode_offsets {
                            let ny = (yi + dy).clamp(0, h_max) as usize;
                            let nx = (xi + dx).clamp(0, w_max) as usize;
                            if mask_slice[ny * w + nx] <= 0.5 {
                                is_pure_sky = false;
                                break;
                            }
                        }
                        row_is[sx] = is_pure_sky;
                    }
                });
            inner_sky.iter().any(|&v| v)
        } else {
            false
        };

        // Parallel bounding-box clamping reading from immutable img_slice
        let h_max = (h - 1) as i32;
        let w_max = (w - 1) as i32;
        let max_nbrs = offsets.len();
        buf[y1 * w * 3..y2 * w * 3]
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(sy, row_out)| {
                let y = y1 + sy;
                let yi = y as i32;
                let mut r_buf = Vec::with_capacity(max_nbrs);
                let mut g_buf = Vec::with_capacity(max_nbrs);
                let mut b_buf = Vec::with_capacity(max_nbrs);
                let mut sky_lums = Vec::with_capacity(max_nbrs);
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
                        r_buf.clear();
                        g_buf.clear();
                        b_buf.clear();
                        sky_lums.clear();
                        for &(dy, dx) in &offsets {
                            let ny = (yi + dy).clamp(0, h_max) as usize;
                            let nx = (xi + dx).clamp(0, w_max) as usize;
                            let m_n = mask_slice[ny * w + nx];
                            let is_gnd_candidate = if any_inner_gnd {
                                if ny >= y1 && ny < y2 && nx >= x1 && nx < x2 {
                                    inner_gnd[(ny - y1) * sub_w + (nx - x1)]
                                } else {
                                    m_n <= 0.5
                                }
                            } else {
                                m_n <= 0.5
                            };
                            if is_gnd_candidate {
                                let cidx = (ny * w + nx) * 3;
                                r_buf.push(img_slice[cidx]);
                                g_buf.push(img_slice[cidx + 1]);
                                b_buf.push(img_slice[cidx + 2]);
                            } else if m_n > 0.5 {
                                let cidx = (ny * w + nx) * 3;
                                sky_lums.push(
                                    0.2126 * img_slice[cidx]
                                        + 0.7152 * img_slice[cidx + 1]
                                        + 0.0722 * img_slice[cidx + 2],
                                );
                            }
                        }
                        if !r_buf.is_empty() {
                            // 75th percentile protects genuine sunlit rock edges beside dark crevices
                            let k = (((r_buf.len() as f32) * 0.75).floor() as usize).min(r_buf.len() - 1);
                            r_buf.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                            g_buf.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                            b_buf.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                            let ref_r = r_buf[k];
                            let ref_g = g_buf[k];
                            let ref_b = b_buf[k];
                            let ref_lum = 0.2126 * ref_r + 0.7152 * ref_g + 0.0722 * ref_b;
                            let sky_lum = if sky_lums.is_empty() {
                                1.0f32
                            } else {
                                median_f32_slice(&mut sky_lums)
                            };
                            if sky_lums.is_empty() || sky_lum > ref_lum + 0.02 {
                                let w_blend = ((1.0 - m_val) * strength).clamp(0.0, 1.0);
                                let inv_w = 1.0 - w_blend;
                                row_out[c_row] = src_r * inv_w + ref_r.min(src_r) * w_blend;
                                row_out[c_row + 1] = src_g * inv_w + ref_g.min(src_g) * w_blend;
                                row_out[c_row + 2] = src_b * inv_w + ref_b.min(src_b) * w_blend;
                            }
                        }
                    } else if suppress_dark_halos {
                        r_buf.clear();
                        g_buf.clear();
                        b_buf.clear();
                        for &(dy, dx) in &offsets {
                            let ny = (yi + dy).clamp(0, h_max) as usize;
                            let nx = (xi + dx).clamp(0, w_max) as usize;
                            let is_sky_candidate = if any_inner_sky {
                                if ny >= y1 && ny < y2 && nx >= x1 && nx < x2 {
                                    inner_sky[(ny - y1) * sub_w + (nx - x1)]
                                } else {
                                    mask_slice[ny * w + nx] >= 0.5
                                }
                            } else {
                                mask_slice[ny * w + nx] >= 0.5
                            };
                            if is_sky_candidate {
                                let cidx = (ny * w + nx) * 3;
                                r_buf.push(img_slice[cidx]);
                                g_buf.push(img_slice[cidx + 1]);
                                b_buf.push(img_slice[cidx + 2]);
                            }
                        }
                        if !r_buf.is_empty() {
                            // Median avoids pulling nearby bright stars into a sky-side rim
                            let med_r = median_f32_slice(&mut r_buf);
                            let med_g = median_f32_slice(&mut g_buf);
                            let med_b = median_f32_slice(&mut b_buf);
                            let w_blend = (m_val * strength).clamp(0.0, 1.0);
                            let inv_w = 1.0 - w_blend;
                            row_out[c_row] = src_r * inv_w + med_r.max(src_r) * w_blend;
                            row_out[c_row + 1] = src_g * inv_w + med_g.max(src_g) * w_blend;
                            row_out[c_row + 2] = src_b * inv_w + med_b.max(src_b) * w_blend;
                        }
                    }
                }
            });

        if chroma_blend && sub_h >= 3 && sub_w >= 3 {
            let sub_n = sub_h * sub_w;
            let mut roi_y = scratch::take::<f32>(sub_n);
            let mut roi_cr = scratch::take::<f32>(sub_n);
            let mut roi_cb = scratch::take::<f32>(sub_n);
            let buf_ref: &[f32] = &buf;
            roi_y
                .par_chunks_exact_mut(sub_w)
                .zip(roi_cr.par_chunks_exact_mut(sub_w))
                .zip(roi_cb.par_chunks_exact_mut(sub_w))
                .enumerate()
                .for_each(|(sy, ((ry_row, rcr_row), rcb_row))| {
                    let y = y1 + sy;
                    for sx in 0..sub_w {
                        let x = x1 + sx;
                        let cidx = (y * w + x) * 3;
                        let r_v = buf_ref[cidx];
                        let g_v = buf_ref[cidx + 1];
                        let b_v = buf_ref[cidx + 2];
                        let luma = 0.2126 * r_v + 0.7152 * g_v + 0.0722 * b_v;
                        ry_row[sx] = luma;
                        rcr_row[sx] = r_v - luma;
                        rcb_row[sx] = b_v - luma;
                    }
                });
            let r_c = ((r as usize) * 2).max(3).min(sub_h.min(sub_w) / 2).max(1);
            // Higher eps + clamped slope avoids amplifying luma noise into color speckles in porous foliage
            let (cr_g, cb_g) = guided_filter_pair_2d(&roi_y, &roi_cr, &roi_cb, sub_h, sub_w, r_c, 0.01);
            buf[y1 * w * 3..y2 * w * 3]
                .par_chunks_mut(w * 3)
                .enumerate()
                .for_each(|(sy, row_out)| {
                    let y = y1 + sy;
                    let k_row = sy * sub_w;
                    for sx in 0..sub_w {
                        let x = x1 + sx;
                        let idx = y * w + x;
                        if boundary[idx] == 0 {
                            continue;
                        }
                        let m_val = mask_slice[idx];
                        let edge_proximity = (1.0 - (m_val - 0.5).abs() * 2.0).clamp(0.75, 1.0);
                        let cw = (edge_proximity * strength).clamp(0.0, 1.0);
                        let k = k_row + sx;
                        let luma = roi_y[k];
                        let cr_new = roi_cr[k] * (1.0 - cw) + cr_g[k] * cw;
                        let cb_new = roi_cb[k] * (1.0 - cw) + cb_g[k] * cw;
                        let c_row = x * 3;
                        row_out[c_row] = (luma + cr_new).clamp(0.0, 1.0);
                        row_out[c_row + 1] = (luma - (0.2126 * cr_new + 0.0722 * cb_new) / 0.7152).clamp(0.0, 1.0);
                        row_out[c_row + 2] = (luma + cb_new).clamp(0.0, 1.0);
                    }
                });
        }

        buf
    });

    let out_arr = Array3::from_shape_vec((h, w, c), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {}", e)))?;
    Ok(out_arr.into_pyarray(py))
}
