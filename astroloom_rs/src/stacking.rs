use numpy::ndarray::{Array1, Array2, ArrayView2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadwriteArray3,
};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Tamaño máximo de sub-tomas en pila (Stack L1) sin asignar memoria en Heap.
pub const STACK_BUF_CAP: usize = 128;
/// Tamaño de tile contiguo para transposición en caché L1 (evita thrashing TLB/L3).
const TILE_ELEMS: usize = 64;

pub use crate::common::median_f32 as compute_median_in_place;

// ============================================================================
// KERNELS DE APILADO (core/stacking.py)
// ============================================================================

#[pyfunction]
pub fn kappa_sigma_kernel<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    kappa: f32,
    weights: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let data_view: ArrayView2<f32> = data.as_array();
    let weights_slice = weights.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("weights must be C-contiguous")
    })?;
    let (n_frames, total_items) = data_view.dim();
    if weights_slice.len() < n_frames {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "weights length ({}) < n_frames ({})",
            weights_slice.len(),
            n_frames
        )));
    }
    let data_slice_opt = data_view.as_slice();

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_chunks_mut(TILE_ELEMS)
            .enumerate()
            .for_each_init(
                || {
                    let cap = if n_frames > STACK_BUF_CAP { n_frames } else { 0 };
                    (
                        vec![0.0f32; TILE_ELEMS * n_frames],
                        vec![0.0f32; cap],
                        vec![0.0f32; cap],
                        vec![0.0f32; cap],
                        vec![0.0f32; cap],
                    )
                },
                |(tile_buf, heap_v, heap_d, heap_ov, heap_ow), (tile_idx, out_tile)| {
                    let p_start = tile_idx * TILE_ELEMS;
                    let t_len = out_tile.len();

                    // Lectura secuencial por fila de frame -> transposición en L1
                    if let Some(ds) = data_slice_opt {
                        for i in 0..n_frames {
                            let row = &ds[i * total_items + p_start..i * total_items + p_start + t_len];
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) = *row.get_unchecked(k);
                                }
                            }
                        }
                    } else {
                        for i in 0..n_frames {
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) =
                                        *data_view.uget((i, p_start + k));
                                }
                            }
                        }
                    }

                    let mut stack_v = [0.0f32; STACK_BUF_CAP];
                    let mut stack_d = [0.0f32; STACK_BUF_CAP];
                    let mut stack_ov = [0.0f32; STACK_BUF_CAP];
                    let mut stack_ow = [0.0f32; STACK_BUF_CAP];

                    let (v_buf, d_buf, orig_v, orig_w): (
                        &mut [f32],
                        &mut [f32],
                        &mut [f32],
                        &mut [f32],
                    ) = if n_frames <= STACK_BUF_CAP {
                        (
                            &mut stack_v[..n_frames],
                            &mut stack_d[..n_frames],
                            &mut stack_ov[..n_frames],
                            &mut stack_ow[..n_frames],
                        )
                    } else {
                        (
                            &mut heap_v[..n_frames],
                            &mut heap_d[..n_frames],
                            &mut heap_ov[..n_frames],
                            &mut heap_ow[..n_frames],
                        )
                    };

                    for k in 0..t_len {
                        let col = &tile_buf[k * n_frames..(k + 1) * n_frames];
                        let mut cnt_val = 0usize;
                        for i in 0..n_frames {
                            let val = col[i];
                            if val > -0.5 {
                                v_buf[cnt_val] = val;
                                orig_v[cnt_val] = val;
                                orig_w[cnt_val] = unsafe { *weights_slice.get_unchecked(i) };
                                cnt_val += 1;
                            }
                        }

                        if cnt_val == 0 {
                            out_tile[k] = 0.0;
                            continue;
                        }

                        let mut cur_cnt = cnt_val;
                        let mut med = 0.0f32;
                        let mut low = f32::NEG_INFINITY;
                        let mut high = f32::INFINITY;

                        for iter in 0..3 {
                            let valid_v = &mut v_buf[..cur_cnt];
                            med = compute_median_in_place(valid_v);

                            let valid_d = &mut d_buf[..cur_cnt];
                            for i in 0..cur_cnt {
                                valid_d[i] = (valid_v[i] - med).abs();
                            }

                            let mad = compute_median_in_place(valid_d);
                            let sigma = 1.4826 * mad + 1e-6;
                            low = med - kappa * sigma;
                            high = med + kappa * sigma;

                            if iter < 2 && cur_cnt >= 5 {
                                let mut next_cnt = 0usize;
                                for i in 0..cur_cnt {
                                    let val = v_buf[i];
                                    if val >= low && val <= high {
                                        v_buf[next_cnt] = val;
                                        next_cnt += 1;
                                    }
                                }
                                if next_cnt == cur_cnt || next_cnt < 3 {
                                    break;
                                }
                                cur_cnt = next_cnt;
                            } else {
                                break;
                            }
                        }

                        let mut s = 0.0f64;
                        let mut w_sum = 0.0f64;
                        for i in 0..cnt_val {
                            let val = orig_v[i];
                            if val >= low && val <= high {
                                let w = orig_w[i] as f64;
                                s += (val as f64) * w;
                                w_sum += w;
                            }
                        }

                        out_tile[k] = if w_sum > 0.0 { (s / w_sum) as f32 } else { med };
                    }
                },
            );

        result
    });

    Ok(Array1::from_vec(out_vec).into_pyarray(py))
}

#[pyfunction]
pub fn percentile_kernel<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    target_p: f32,
) -> Bound<'py, PyArray1<f32>> {
    let data_view = data.as_array();
    let (n_frames, total_items) = data_view.dim();
    let data_slice_opt = data_view.as_slice();

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_chunks_mut(TILE_ELEMS)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0f32; TILE_ELEMS * n_frames],
                        vec![0.0f32; if n_frames > STACK_BUF_CAP { n_frames } else { 0 }],
                    )
                },
                |(tile_buf, heap_v), (tile_idx, out_tile)| {
                    let p_start = tile_idx * TILE_ELEMS;
                    let t_len = out_tile.len();

                    if let Some(ds) = data_slice_opt {
                        for i in 0..n_frames {
                            let row = &ds[i * total_items + p_start..i * total_items + p_start + t_len];
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) = *row.get_unchecked(k);
                                }
                            }
                        }
                    } else {
                        for i in 0..n_frames {
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) =
                                        *data_view.uget((i, p_start + k));
                                }
                            }
                        }
                    }

                    let mut stack_v = [0.0f32; STACK_BUF_CAP];
                    let v_buf: &mut [f32] = if n_frames <= STACK_BUF_CAP {
                        &mut stack_v[..n_frames]
                    } else {
                        &mut heap_v[..n_frames]
                    };

                    for k in 0..t_len {
                        let col = &tile_buf[k * n_frames..(k + 1) * n_frames];
                        let mut cnt_val = 0usize;
                        for i in 0..n_frames {
                            let val = col[i];
                            if val > -0.5 {
                                v_buf[cnt_val] = val;
                                cnt_val += 1;
                            }
                        }

                        if cnt_val == 0 {
                            out_tile[k] = 0.0;
                            continue;
                        }

                        let valid_v = &mut v_buf[..cnt_val];
                        let rank = (target_p.clamp(0.0, 100.0) / 100.0) * ((cnt_val - 1) as f32);
                        let i0 = (rank as usize).min(cnt_val - 1);
                        let (_, &mut v0, right) =
                            valid_v.select_nth_unstable_by(i0, |a, b| a.total_cmp(b));
                        if i0 + 1 < cnt_val {
                            let frac = rank - (i0 as f32);
                            if frac > 1e-7 {
                                let v1 = right.iter().copied().fold(f32::INFINITY, f32::min);
                                out_tile[k] = v0 + frac * (v1 - v0);
                            } else {
                                out_tile[k] = v0;
                            }
                        } else {
                            out_tile[k] = v0;
                        }
                    }
                },
            );

        result
    });

    Array1::from_vec(out_vec).into_pyarray(py)
}

#[pyfunction]
pub fn median_kernel<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
) -> Bound<'py, PyArray1<f32>> {
    let data_view = data.as_array();
    let (n_frames, total_items) = data_view.dim();
    let data_slice_opt = data_view.as_slice();

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_chunks_mut(TILE_ELEMS)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0f32; TILE_ELEMS * n_frames],
                        vec![0.0f32; if n_frames > STACK_BUF_CAP { n_frames } else { 0 }],
                    )
                },
                |(tile_buf, heap_v), (tile_idx, out_tile)| {
                    let p_start = tile_idx * TILE_ELEMS;
                    let t_len = out_tile.len();

                    if let Some(ds) = data_slice_opt {
                        for i in 0..n_frames {
                            let row = &ds[i * total_items + p_start..i * total_items + p_start + t_len];
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) = *row.get_unchecked(k);
                                }
                            }
                        }
                    } else {
                        for i in 0..n_frames {
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) =
                                        *data_view.uget((i, p_start + k));
                                }
                            }
                        }
                    }

                    let mut stack_v = [0.0f32; STACK_BUF_CAP];
                    let v_buf: &mut [f32] = if n_frames <= STACK_BUF_CAP {
                        &mut stack_v[..n_frames]
                    } else {
                        &mut heap_v[..n_frames]
                    };

                    for k in 0..t_len {
                        let col = &tile_buf[k * n_frames..(k + 1) * n_frames];
                        let mut cnt_val = 0usize;
                        for i in 0..n_frames {
                            let val = col[i];
                            if val > -0.5 {
                                v_buf[cnt_val] = val;
                                cnt_val += 1;
                            }
                        }

                        out_tile[k] = if cnt_val == 0 {
                            0.0
                        } else {
                            compute_median_in_place(&mut v_buf[..cnt_val])
                        };
                    }
                },
            );

        result
    });

    Array1::from_vec(out_vec).into_pyarray(py)
}

/// Mediana L1-tiled directamente sobre matriz CFA `uint16` (50% menos I/O y RAM en calibración RAW).
#[pyfunction]
pub fn median_kernel_u16<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, u16>,
) -> Bound<'py, PyArray1<f32>> {
    let data_view = data.as_array();
    let (n_frames, total_items) = data_view.dim();
    let data_slice_opt = data_view.as_slice();

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_chunks_mut(TILE_ELEMS)
            .enumerate()
            .for_each_init(
                || vec![0u16; TILE_ELEMS * n_frames],
                |tile_buf, (tile_idx, out_tile)| {
                    let p_start = tile_idx * TILE_ELEMS;
                    let t_len = out_tile.len();

                    if let Some(ds) = data_slice_opt {
                        for i in 0..n_frames {
                            let row = &ds[i * total_items + p_start..i * total_items + p_start + t_len];
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) = *row.get_unchecked(k);
                                }
                            }
                        }
                    } else {
                        for i in 0..n_frames {
                            for k in 0..t_len {
                                unsafe {
                                    *tile_buf.get_unchecked_mut(k * n_frames + i) =
                                        *data_view.uget((i, p_start + k));
                                }
                            }
                        }
                    }

                    for k in 0..t_len {
                        let col = &mut tile_buf[k * n_frames..(k + 1) * n_frames];
                        if n_frames == 0 {
                            out_tile[k] = 0.0;
                            continue;
                        }
                        let mid = n_frames / 2;
                        let (_, &mut v_hi, _) = col.select_nth_unstable(mid);
                        if n_frames % 2 == 1 {
                            out_tile[k] = v_hi as f32;
                        } else {
                            let v_lo = col[..mid].iter().copied().max().unwrap_or(v_hi);
                            out_tile[k] = 0.5 * ((v_lo as f32) + (v_hi as f32));
                        }
                    }
                },
            );

        result
    });

    Array1::from_vec(out_vec).into_pyarray(py)
}

/// Prepara `(gray_u8, stretched_u8)` en una sola pasada Rayon para `detect_sky_stars`,
/// eliminando múltiples copias intermedias RGB->Gray, clip, cast u16 y LUT en Python.
#[pyfunction]
pub fn prepare_star_detection_u8_rs<'py>(
    py: Python<'py>,
    rgb_f32: PyReadonlyArray3<'py, f32>,
    mask_u8: PyReadonlyArray2<'py, u8>,
) -> PyResult<(Bound<'py, PyArray2<u8>>, Bound<'py, PyArray2<u8>>)> {
    let rgb = rgb_f32.as_array();
    let mask = mask_u8.as_array();
    let (h, w, c) = rgb.dim();
    if c != 3 || mask.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "prepare_star_detection_u8_rs requires rgb (H,W,3) and mask (H,W)",
        ));
    }
    let rgb_slice = rgb.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("rgb_f32 must be C-contiguous")
    })?;
    let mask_slice = mask.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("mask_u8 must be C-contiguous")
    })?;

    let (gray_vec, stretched_vec) = py.allow_threads(|| {
        let mut lut = [0u8; 4096];
        for i in 0..4096 {
            let v = ((i as f32) / 4095.0).powf(0.6) * 255.0;
            lut[i] = v.clamp(0.0, 255.0) as u8;
        }
        let mut gray = vec![0u8; h * w];
        let mut stretched = vec![0u8; h * w];

        gray.par_chunks_exact_mut(w)
            .zip(stretched.par_chunks_exact_mut(w))
            .zip(rgb_slice.par_chunks_exact(w * 3))
            .zip(mask_slice.par_chunks_exact(w))
            .for_each(|(((g_row, s_row), rgb_row), m_row)| {
                for x in 0..w {
                    let base = x * 3;
                    let lum = 0.299 * rgb_row[base] + 0.587 * rgb_row[base + 1] + 0.114 * rgb_row[base + 2];
                    g_row[x] = (lum * 255.0).clamp(0.0, 255.0) as u8;
                    if m_row[x] != 0 {
                        let idx = (lum * 4095.0).clamp(0.0, 4095.0) as usize;
                        s_row[x] = lut[idx];
                    }
                }
            });
        (gray, stretched)
    });

    let gray_arr = Array2::from_shape_vec((h, w), gray_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let stretched_arr = Array2::from_shape_vec((h, w), stretched_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((gray_arr.into_pyarray(py), stretched_arr.into_pyarray(py)))
}

/// Acumulación ponderada FMA in-place para la ventana deslizante de Substacking (0 buffers temporales).
#[pyfunction]
#[pyo3(signature = (sky_accum, sky_weight_accum, warped_sky, weight, warped_mask=None, ground_accum=None, frame_j=None))]
pub fn accumulate_weighted_window_inplace_rs(
    py: Python<'_>,
    mut sky_accum: PyReadwriteArray3<f32>,
    mut sky_weight_accum: PyReadwriteArray3<f32>,
    warped_sky: PyReadonlyArray3<f32>,
    weight: f32,
    warped_mask: Option<PyReadonlyArray2<f32>>,
    mut ground_accum: Option<PyReadwriteArray3<f32>>,
    frame_j: Option<PyReadonlyArray3<f32>>,
) -> PyResult<()> {
    let (h, w, c) = sky_accum.as_array().dim();
    if c != 3 || warped_sky.as_array().dim() != (h, w, 3) {
        return Err(pyo3::exceptions::PyValueError::new_err("sky_accum/warped_sky shape mismatch"));
    }
    let (wh, ww, wc) = sky_weight_accum.as_array().dim();
    if wh != h || ww != w || (wc != 1 && wc != 3) {
        return Err(pyo3::exceptions::PyValueError::new_err("sky_weight_accum must be (H,W,1) or (H,W,3)"));
    }

    let sky_slice = sky_accum.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("sky_accum must be C-contiguous"))?;
    let w_slice = sky_weight_accum.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("sky_weight_accum must be C-contiguous"))?;
    let src_slice = warped_sky.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("warped_sky must be C-contiguous"))?;
    let mask_slice = match warped_mask.as_ref() {
        Some(m) => {
            if m.as_array().dim() != (h, w) {
                return Err(pyo3::exceptions::PyValueError::new_err("warped_mask shape mismatch"));
            }
            Some(m.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("warped_mask must be C-contiguous"))?)
        }
        None => None,
    };

    let gnd_slice = match ground_accum.as_mut() {
        Some(g) => {
            if g.as_array().dim() != (h, w, 3) {
                return Err(pyo3::exceptions::PyValueError::new_err("ground_accum shape mismatch"));
            }
            Some(g.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("ground_accum must be C-contiguous"))?)
        }
        None => None,
    };
    let fj_slice = match frame_j.as_ref() {
        Some(fj) => {
            if fj.as_array().dim() != (h, w, 3) {
                return Err(pyo3::exceptions::PyValueError::new_err("frame_j shape mismatch"));
            }
            Some(fj.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("frame_j must be C-contiguous"))?)
        }
        None => None,
    };

    py.allow_threads(|| {
        sky_slice
            .par_chunks_exact_mut(w * 3)
            .zip(w_slice.par_chunks_exact_mut(w * wc))
            .zip(src_slice.par_chunks_exact(w * 3))
            .enumerate()
            .for_each(|(y, ((s_row, sw_row), src_row))| {
                let m_row = mask_slice.map(|ms| &ms[y * w..(y + 1) * w]);
                for x in 0..w {
                    let eff_w = match m_row {
                        Some(mr) => mr[x] * weight,
                        None => weight,
                    };
                    let px = x * 3;
                    s_row[px] += src_row[px] * eff_w;
                    s_row[px + 1] += src_row[px + 1] * eff_w;
                    s_row[px + 2] += src_row[px + 2] * eff_w;
                    if wc == 1 {
                        sw_row[x] += eff_w;
                    } else {
                        sw_row[px] += eff_w;
                        sw_row[px + 1] += eff_w;
                        sw_row[px + 2] += eff_w;
                    }
                }
            });

        if let (Some(gs), Some(fjs)) = (gnd_slice, fj_slice) {
            gs.par_chunks_mut(16384)
                .zip(fjs.par_chunks(16384))
                .for_each(|(g_c, f_c)| {
                    for i in 0..g_c.len() {
                        g_c[i] += f_c[i] * weight;
                    }
                });
        }
    });

    Ok(())
}

/// Aplica in-place `frame += scale * (upsample_bilinear(bg_low) - anchor)` y opcionalmente acota [min_val, max_val].
/// Reemplaza múltiples pasadas strided + resizes full-res en preprocess_subframe_lp y apply_sky_gradient_offset.
#[pyfunction]
#[pyo3(signature = (frame_rgb, bg_low, anchor, scale, min_val=None, max_val=None))]
pub fn subframe_bg_offset_inplace_rs<'py>(
    py: Python<'py>,
    frame_rgb: Bound<'py, numpy::PyArray3<f32>>,
    bg_low: numpy::PyReadonlyArray3<'py, f32>,
    anchor: [f32; 3],
    scale: f32,
    min_val: Option<f32>,
    max_val: Option<f32>,
) -> PyResult<()> {
    let mut rw_frame = frame_rgb.readwrite();
    let (h, w, c) = rw_frame.as_array().dim();
    let (sh, sw, sc) = bg_low.as_array().dim();
    if h == 0 || w == 0 || c != 3 || sh == 0 || sw == 0 || sc != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "frame_rgb and bg_low must be non-empty (H, W, 3)",
        ));
    }
    let frame_slice = rw_frame
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("frame_rgb must be C-contiguous"))?;
    let bg_slice = bg_low
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("bg_low must be C-contiguous"))?;

    py.allow_threads(|| {
        let sy_scale = (sh as f32) / (h as f32);
        let sx_scale = (sw as f32) / (w as f32);
        let max_y = (sh - 1) as f32;
        let max_x = (sw - 1) as f32;

        frame_slice
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let fy = (((y as f32) + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let wy = fy - (y0 as f32);
                let wy0 = 1.0 - wy;
                let row0 = y0 * sw * 3;
                let row1 = y1 * sw * 3;

                for x in 0..w {
                    let fx = (((x as f32) + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let wx = fx - (x0 as f32);
                    let wx0 = 1.0 - wx;

                    let w00 = wy0 * wx0;
                    let w01 = wy0 * wx;
                    let w10 = wy * wx0;
                    let w11 = wy * wx;

                    let i00 = row0 + x0 * 3;
                    let i01 = row0 + x1 * 3;
                    let i10 = row1 + x0 * 3;
                    let i11 = row1 + x1 * 3;
                    let px = x * 3;

                    for ch in 0..3 {
                        let bg = bg_slice[i00 + ch] * w00
                            + bg_slice[i01 + ch] * w01
                            + bg_slice[i10 + ch] * w10
                            + bg_slice[i11 + ch] * w11;
                        let mut v = row[px + ch] + scale * (bg - anchor[ch]);
                        if let Some(lo) = min_val {
                            if v < lo {
                                v = lo;
                            }
                        }
                        if let Some(hi) = max_val {
                            if v > hi {
                                v = hi;
                            }
                        }
                        row[px + ch] = v;
                    }
                }
            });
    });

    Ok(())
}

/// Aplica in-place `px[c] = (px[c] * scale[c] + offset[c]).clamp(0.0, 1.0)` en una sola pasada RGB contigua.
#[pyfunction]
pub fn apply_affine_clamp_inplace_rs<'py>(
    py: Python<'py>,
    frame_rgb: Bound<'py, numpy::PyArray3<f32>>,
    scale: [f32; 3],
    offset: [f32; 3],
) -> PyResult<()> {
    let mut rw_frame = frame_rgb.readwrite();
    let (h, w, c) = rw_frame.as_array().dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "frame_rgb must be non-empty (H, W, 3)",
        ));
    }
    let frame_slice = rw_frame
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("frame_rgb must be C-contiguous"))?;

    py.allow_threads(|| {
        frame_slice.par_chunks_mut(w * 3).for_each(|row| {
            for px in row.chunks_exact_mut(3) {
                px[0] = (px[0] * scale[0] + offset[0]).clamp(0.0, 1.0);
                px[1] = (px[1] * scale[1] + offset[1]).clamp(0.0, 1.0);
                px[2] = (px[2] * scale[2] + offset[2]).clamp(0.0, 1.0);
            }
        });
    });

    Ok(())
}


