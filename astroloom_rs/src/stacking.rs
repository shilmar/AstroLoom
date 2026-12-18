use numpy::ndarray::{Array1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Tamaño máximo de sub-tomas en pila (Stack L1) sin asignar memoria en Heap.
pub const STACK_BUF_CAP: usize = 128;

#[inline(always)]
pub fn compute_median_in_place(slice: &mut [f32]) -> f32 {
    let n = slice.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, &mut med_hi, _) = slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        med_hi
    } else {
        let max_lo = slice[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        0.5 * (max_lo + med_hi)
    }
}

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

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_iter_mut()
            .enumerate()
            .for_each(|(p, out_pixel)| {
                let mut stack_v = [0.0f32; STACK_BUF_CAP];
                let mut stack_d = [0.0f32; STACK_BUF_CAP];
                let mut heap_v: Vec<f32>;
                let mut heap_d: Vec<f32>;

                let (v_buf, d_buf): (&mut [f32], &mut [f32]) = if n_frames <= STACK_BUF_CAP {
                    (&mut stack_v[..n_frames], &mut stack_d[..n_frames])
                } else {
                    heap_v = vec![0.0f32; n_frames];
                    heap_d = vec![0.0f32; n_frames];
                    (&mut heap_v[..], &mut heap_d[..])
                };

                let mut cnt_val = 0usize;
                for i in 0..n_frames {
                    let val = unsafe { *data_view.uget((i, p)) };
                    if val > -0.5 {
                        v_buf[cnt_val] = val;
                        cnt_val += 1;
                    }
                }

                if cnt_val == 0 {
                    *out_pixel = 0.0;
                    return;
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

                let mut s = 0.0f32;
                let mut w_sum = 0.0f32;
                for i in 0..n_frames {
                    let val = unsafe { *data_view.uget((i, p)) };
                    if val > -0.5 && val >= low && val <= high {
                        let w = unsafe { *weights_slice.get_unchecked(i) };
                        s += val * w;
                        w_sum += w;
                    }
                }

                *out_pixel = if w_sum > 0.0 { s / w_sum } else { med };
            });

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

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_iter_mut()
            .enumerate()
            .for_each(|(p, out_pixel)| {
                let mut stack_v = [0.0f32; STACK_BUF_CAP];
                let mut heap_v: Vec<f32>;
                let v_buf: &mut [f32] = if n_frames <= STACK_BUF_CAP {
                    &mut stack_v[..n_frames]
                } else {
                    heap_v = vec![0.0f32; n_frames];
                    &mut heap_v[..]
                };

                let mut cnt_val = 0usize;
                for i in 0..n_frames {
                    let val = unsafe { *data_view.uget((i, p)) };
                    if val > -0.5 {
                        v_buf[cnt_val] = val;
                        cnt_val += 1;
                    }
                }

                if cnt_val == 0 {
                    *out_pixel = 0.0;
                    return;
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
                        *out_pixel = v0 + frac * (v1 - v0);
                    } else {
                        *out_pixel = v0;
                    }
                } else {
                    *out_pixel = v0;
                }
            });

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

    let out_vec: Vec<f32> = py.allow_threads(|| {
        let mut result = vec![0.0f32; total_items];

        result
            .par_iter_mut()
            .enumerate()
            .for_each(|(p, out_pixel)| {
                let mut stack_v = [0.0f32; STACK_BUF_CAP];
                let mut heap_v: Vec<f32>;
                let v_buf: &mut [f32] = if n_frames <= STACK_BUF_CAP {
                    &mut stack_v[..n_frames]
                } else {
                    heap_v = vec![0.0f32; n_frames];
                    &mut heap_v[..]
                };

                let mut cnt_val = 0usize;
                for i in 0..n_frames {
                    let val = unsafe { *data_view.uget((i, p)) };
                    if val > -0.5 {
                        v_buf[cnt_val] = val;
                        cnt_val += 1;
                    }
                }

                if cnt_val == 0 {
                    *out_pixel = 0.0;
                    return;
                }

                *out_pixel = compute_median_in_place(&mut v_buf[..cnt_val]);
            });

        result
    });

    Array1::from_vec(out_vec).into_pyarray(py)
}


