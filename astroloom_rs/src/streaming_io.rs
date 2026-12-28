use std::cell::RefCell;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use numpy::ndarray::{Array3, ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray3, PyArrayDyn, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyReadwriteArray2, PyReadwriteArray3,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

// ============================================================================
// FASE 10: CALIBRACIÓN PURA CFA uint16, STARTRAILS E ICC BRADFORD
// (core/stacking.py, core/startrails.py y core/icc_manager.py)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Calibración RAW CFA uint16 In-Place (0 bytes de asignación en RAM)
// ----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (raw_cfa_u16, master_dark=None, master_flat=None, master_bias=None, black_level=0.0, dark_pedestal=0.0, bias_pedestal=0.0))]
pub fn calibrate_raw_cfa_inplace_rs(
    py: Python<'_>,
    mut raw_cfa_u16: PyReadwriteArray2<u16>,
    master_dark: Option<PyReadonlyArray2<f32>>,
    master_flat: Option<PyReadonlyArray2<f32>>,
    master_bias: Option<PyReadonlyArray2<f32>>,
    black_level: f32,
    dark_pedestal: f32,
    bias_pedestal: f32,
) -> PyResult<()> {
    let (h, w) = raw_cfa_u16.as_array().dim();
    if h == 0 || w == 0 {
        return Ok(());
    }
    let cfa_slice = raw_cfa_u16.as_slice_mut().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("raw_cfa_u16 must be C-contiguous: {:?}", e))
    })?;

    let expected_len = cfa_slice.len();
    let dark_slice = match master_dark.as_ref() {
        Some(d) => {
            let s = d.as_slice().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("master_dark must be C-contiguous: {:?}", e))
            })?;
            if s.len() != expected_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "master_dark length ({}) != raw_cfa_u16 length ({})",
                    s.len(), expected_len
                )));
            }
            Some(s)
        }
        None => None,
    };
    let flat_slice = match master_flat.as_ref() {
        Some(f) => {
            let s = f.as_slice().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("master_flat must be C-contiguous: {:?}", e))
            })?;
            if s.len() != expected_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "master_flat length ({}) != raw_cfa_u16 length ({})",
                    s.len(), expected_len
                )));
            }
            Some(s)
        }
        None => None,
    };
    let bias_slice = match master_bias.as_ref() {
        Some(b) => {
            let s = b.as_slice().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("master_bias must be C-contiguous: {:?}", e))
            })?;
            if s.len() != expected_len {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "master_bias length ({}) != raw_cfa_u16 length ({})",
                    s.len(), expected_len
                )));
            }
            Some(s)
        }
        None => None,
    };

    let eff_bias_ped = if dark_slice.is_none() && bias_pedestal == 0.0 && dark_pedestal != 0.0 {
        dark_pedestal
    } else {
        bias_pedestal
    };

    py.allow_threads(|| {
        cfa_slice
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(r, row)| {
                let row_offset = r * w;
                for c in 0..w {
                    let idx = row_offset + c;
                    let mut val = row[c] as f32;

                    // 1. Sustracción térmica / bias preservando el nivel negro del sensor
                    if let Some(dark) = dark_slice {
                        val -= dark[idx] - dark_pedestal;
                    }
                    if let Some(bias) = bias_slice {
                        val -= bias[idx] - eff_bias_ped;
                    }

                    // 2. Corrección de Flat en espacio de fotositos CFA
                    if let Some(flat) = flat_slice {
                        let f = flat[idx];
                        let safe_flat = if f > 1e-4 { f } else { 1.0 };
                        let sig = val - black_level;
                        val = sig / safe_flat + black_level;
                    }

                    row[c] = val.round().clamp(0.0, 65535.0) as u16;
                }
            });
    });

    Ok(())
}

// ----------------------------------------------------------------------------
// 2. Acumulación Progresiva de Startrails y Efecto Cometa (core/startrails.py)
// ----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (sky_acc, frame_img, weight=1.0, prev_dilated=None, curr_dilated=None, w_bridge=1.0, ground_acc=None))]
pub fn accumulate_startrail_step_rs(
    py: Python<'_>,
    mut sky_acc: PyReadwriteArray3<f32>,
    frame_img: PyReadonlyArray3<f32>,
    weight: f32,
    prev_dilated: Option<PyReadonlyArray3<f32>>,
    curr_dilated: Option<PyReadonlyArray3<f32>>,
    w_bridge: f32,
    mut ground_acc: Option<PyReadwriteArray3<f32>>,
) -> PyResult<()> {
    let acc_slice = sky_acc.as_slice_mut().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("sky_acc must be C-contiguous: {:?}", e))
    })?;
    let frame_slice = frame_img.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("frame_img must be C-contiguous: {:?}", e))
    })?;
    if frame_slice.len() != acc_slice.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "frame_img length ({}) != sky_acc length ({})",
            frame_slice.len(),
            acc_slice.len()
        )));
    }

    let pd_slice = prev_dilated.as_ref().and_then(|p| p.as_slice().ok());
    let cd_slice = curr_dilated.as_ref().and_then(|c| c.as_slice().ok());
    let g_slice = match ground_acc.as_mut() {
        Some(g) => {
            let s = g.as_slice_mut().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "ground_acc must be C-contiguous: {:?}",
                    e
                ))
            })?;
            if s.len() != acc_slice.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "ground_acc length ({}) != sky_acc length ({})",
                    s.len(),
                    acc_slice.len()
                )));
            }
            Some(s)
        }
        None => None,
    };

    py.allow_threads(|| {
        // Bloque de trabajo óptimo para saturar la caché L1/L2 (16.384 floats = 64 KB).
        // Fusionar ground_acc += frame_img en el mismo bucle evita una segunda lectura full-frame de RAM.
        const CHUNK_SIZE: usize = 16384;

        let has_bridge = matches!((pd_slice, cd_slice), (Some(pd), Some(cd)) if pd.len() == acc_slice.len() && cd.len() == acc_slice.len());

        match (has_bridge, g_slice) {
            (true, Some(gnd)) => {
                let (pd, cd) = (pd_slice.unwrap(), cd_slice.unwrap());
                acc_slice
                    .par_chunks_mut(CHUNK_SIZE)
                    .zip(gnd.par_chunks_mut(CHUNK_SIZE))
                    .zip(frame_slice.par_chunks(CHUNK_SIZE))
                    .zip(pd.par_chunks(CHUNK_SIZE))
                    .zip(cd.par_chunks(CHUNK_SIZE))
                    .for_each(|((((acc_c, gnd_c), frame_c), pd_c), cd_c)| {
                        for i in 0..acc_c.len() {
                            let fv = frame_c[i];
                            gnd_c[i] += fv;
                            let f_val = fv * weight;
                            let m_val = pd_c[i].min(cd_c[i]);
                            let b_val = if m_val >= 0.005 { m_val * w_bridge } else { 0.0 };
                            acc_c[i] = acc_c[i].max(f_val).max(b_val);
                        }
                    });
            }
            (true, None) => {
                let (pd, cd) = (pd_slice.unwrap(), cd_slice.unwrap());
                acc_slice
                    .par_chunks_mut(CHUNK_SIZE)
                    .zip(frame_slice.par_chunks(CHUNK_SIZE))
                    .zip(pd.par_chunks(CHUNK_SIZE))
                    .zip(cd.par_chunks(CHUNK_SIZE))
                    .for_each(|(((acc_c, frame_c), pd_c), cd_c)| {
                        for i in 0..acc_c.len() {
                            let f_val = frame_c[i] * weight;
                            let m_val = pd_c[i].min(cd_c[i]);
                            let b_val = if m_val >= 0.005 { m_val * w_bridge } else { 0.0 };
                            acc_c[i] = acc_c[i].max(f_val).max(b_val);
                        }
                    });
            }
            (false, Some(gnd)) => {
                acc_slice
                    .par_chunks_mut(CHUNK_SIZE)
                    .zip(gnd.par_chunks_mut(CHUNK_SIZE))
                    .zip(frame_slice.par_chunks(CHUNK_SIZE))
                    .for_each(|((acc_c, gnd_c), frame_c)| {
                        for i in 0..acc_c.len() {
                            let fv = frame_c[i];
                            gnd_c[i] += fv;
                            acc_c[i] = acc_c[i].max(fv * weight);
                        }
                    });
            }
            (false, None) => {
                acc_slice
                    .par_chunks_mut(CHUNK_SIZE)
                    .zip(frame_slice.par_chunks(CHUNK_SIZE))
                    .for_each(|(acc_c, frame_c)| {
                        for i in 0..acc_c.len() {
                            acc_c[i] = acc_c[i].max(frame_c[i] * weight);
                        }
                    });
            }
        }
    });

    Ok(())
}

/// Fusión alfa cielo/suelo in-place sobre `sky_acc` usando máscara 2D (evita expandir mask_3c y buffers temporales).
#[pyfunction]
#[pyo3(signature = (sky_acc, ground_clean, mask_2d))]
pub fn blend_sky_ground_inplace_rs(
    py: Python<'_>,
    mut sky_acc: PyReadwriteArray3<f32>,
    ground_clean: PyReadonlyArray3<f32>,
    mask_2d: PyReadonlyArray2<f32>,
) -> PyResult<()> {
    let (h, w, ch) = sky_acc.as_array().dim();
    if ground_clean.as_array().dim() != (h, w, ch) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "ground_clean shape {:?} != sky_acc shape ({}, {}, {})",
            ground_clean.as_array().dim(),
            h,
            w,
            ch
        )));
    }
    if mask_2d.as_array().dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "mask_2d shape {:?} != ({}, {})",
            mask_2d.as_array().dim(),
            h,
            w
        )));
    }
    if h == 0 || w == 0 || ch == 0 {
        return Ok(());
    }

    let sky_slice = sky_acc.as_slice_mut().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("sky_acc must be C-contiguous: {:?}", e))
    })?;
    let gnd_slice = ground_clean.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("ground_clean must be C-contiguous: {:?}", e))
    })?;
    let mask_slice = mask_2d.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("mask_2d must be C-contiguous: {:?}", e))
    })?;

    let row_elems = w * ch;
    py.allow_threads(|| {
        sky_slice
            .par_chunks_exact_mut(row_elems)
            .zip(gnd_slice.par_chunks_exact(row_elems))
            .zip(mask_slice.par_chunks_exact(w))
            .for_each(|((sky_row, gnd_row), mask_row)| {
                for x in 0..w {
                    let m = mask_row[x].clamp(0.0, 1.0);
                    let inv_m = 1.0 - m;
                    let base = x * ch;
                    for c in 0..ch {
                        sky_row[base + c] =
                            (sky_row[base + c] * m + gnd_row[base + c] * inv_m).clamp(0.0, 1.0);
                    }
                }
            });
    });

    Ok(())
}

/// Extrae estrellas sobre umbral adaptativo (mediana + MAD submuestreado 1:8) y dilata con kernel elíptico.
/// Recorre solo píxeles estelares activos en la dilatación (skip de cielo vacío ~99%).
#[pyfunction]
#[pyo3(signature = (img_rgb, radius=3, threshold_factor=3.0, sky_mask=None))]
pub fn extract_dilated_stars_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    radius: usize,
    threshold_factor: f32,
    sky_mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_arr = img_rgb.as_array();
    let (h, w, ch) = img_arr.dim();
    if ch != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "extract_dilated_stars_rs requires 3 channels, got {}",
            ch
        )));
    }
    if h == 0 || w == 0 {
        return Ok(Array3::<f32>::zeros((h, w, 3)).into_pyarray(py));
    }

    let img_std = img_arr.as_standard_layout();
    let img_slice = img_std.as_slice().unwrap();

    let mask_view = sky_mask.as_ref().map(|m| m.as_array());
    if let Some(ref ma) = mask_view {
        if ma.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "sky_mask shape {:?} != ({}, {})",
                ma.dim(),
                h,
                w
            )));
        }
    }
    let mask_std = mask_view.as_ref().map(|ma| ma.as_standard_layout());
    let mask_slice = mask_std.as_ref().and_then(|m| m.as_slice());

    let out = py.allow_threads(|| {
        // 1. Muestreo 1:8 directo de luminancia (sin reservar buffer full-res de luma)
        let cap = h.div_ceil(8) * w.div_ceil(8);
        let mut sample = Vec::with_capacity(cap);
        if let Some(ms) = mask_slice {
            for r in (0..h).step_by(8) {
                let row_m = r * w;
                let row_i = r * w * 3;
                for c in (0..w).step_by(8) {
                    if ms[row_m + c] {
                        let base = row_i + c * 3;
                        sample.push(
                            0.299 * img_slice[base]
                                + 0.587 * img_slice[base + 1]
                                + 0.114 * img_slice[base + 2],
                        );
                    }
                }
            }
        }
        if sample.is_empty() {
            for r in (0..h).step_by(8) {
                let row_i = r * w * 3;
                for c in (0..w).step_by(8) {
                    let base = row_i + c * 3;
                    sample.push(
                        0.299 * img_slice[base]
                            + 0.587 * img_slice[base + 1]
                            + 0.114 * img_slice[base + 2],
                    );
                }
            }
        }

        let bg = median_f32_slice(&mut sample);
        for v in sample.iter_mut() {
            *v = (*v - bg).abs();
        }
        let mad = 1.4826 * median_f32_slice(&mut sample);
        let thresh = bg + (mad * threshold_factor).max(0.015);

        // 2. Umbralizado y lista dispersa de columnas activas por fila
        let mut stars = scratch::take::<f32>(h * w * 3);
        let mut row_nz: Vec<Vec<u32>> = vec![Vec::new(); h];

        stars
            .par_chunks_exact_mut(w * 3)
            .zip(row_nz.par_iter_mut())
            .enumerate()
            .for_each(|(r, (s_row, nz_cols))| {
                let in_row = &img_slice[r * w * 3..(r + 1) * w * 3];
                let m_row = mask_slice.map(|ms| &ms[r * w..(r + 1) * w]);
                for c in 0..w {
                    let base = c * 3;
                    if let Some(mr) = m_row {
                        if !mr[c] {
                            s_row[base] = 0.0;
                            s_row[base + 1] = 0.0;
                            s_row[base + 2] = 0.0;
                            continue;
                        }
                    }
                    let sr = (in_row[base] - thresh).max(0.0);
                    let sg = (in_row[base + 1] - thresh).max(0.0);
                    let sb = (in_row[base + 2] - thresh).max(0.0);
                    s_row[base] = sr;
                    s_row[base + 1] = sg;
                    s_row[base + 2] = sb;
                    if sr > 0.0 || sg > 0.0 || sb > 0.0 {
                        nz_cols.push(c as u32);
                    }
                }
            });

        // 3. Dilatación elíptica paralela por fila de salida recorriendo solo píxeles estelares activos
        let r_eff = radius.max(1) as isize;
        let r_f = r_eff as f64;
        let inv_r2 = 1.0 / (r_f * r_f);
        let dx_bounds: Vec<(isize, isize)> = (-r_eff..=r_eff)
            .map(|dy| {
                let dy_f = dy as f64;
                let dx_max = ((1.0 - dy_f * dy_f * inv_r2).max(0.0).sqrt() * r_f).round() as isize;
                (dy, dx_max)
            })
            .collect();

        let mut out_vec = vec![0.0f32; h * w * 3];
        let h_i = h as isize;
        let w_i = w as isize;

        out_vec
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y_out, out_row)| {
                let y_out_i = y_out as isize;
                for &(dy, dx_max) in &dx_bounds {
                    let y_in = y_out_i + dy;
                    if y_in < 0 || y_in >= h_i {
                        continue;
                    }
                    let y_in_u = y_in as usize;
                    let nz = &row_nz[y_in_u];
                    if nz.is_empty() {
                        continue;
                    }
                    let src_row = &stars[y_in_u * w * 3..(y_in_u + 1) * w * 3];
                    for &x_in_u32 in nz {
                        let x_in = x_in_u32 as usize;
                        let sb_idx = x_in * 3;
                        let sr = src_row[sb_idx];
                        let sg = src_row[sb_idx + 1];
                        let sb = src_row[sb_idx + 2];

                        let x0 = (x_in as isize - dx_max).max(0) as usize;
                        let x1 = (x_in as isize + dx_max).min(w_i - 1) as usize;
                        for x_out in x0..=x1 {
                            let ob = x_out * 3;
                            if sr > out_row[ob] {
                                out_row[ob] = sr;
                            }
                            if sg > out_row[ob + 1] {
                                out_row[ob + 1] = sg;
                            }
                            if sb > out_row[ob + 2] {
                                out_row[ob + 2] = sb;
                            }
                        }
                    }
                }
            });

        Array3::from_shape_vec((h, w, 3), out_vec).unwrap()
    });

    Ok(out.into_pyarray(py))
}

/// Sustituye únicamente los píxeles marcados en `streak_mask_u8 > 0` por `min(prev, next)` (o el vecino disponible),
/// evitando reservar y calcular `np.minimum(prev_img, next_img)` sobre todo el fotograma.
#[pyfunction]
#[pyo3(signature = (curr_img, streak_mask_u8, prev_img=None, next_img=None))]
pub fn replace_streaks_rs<'py>(
    py: Python<'py>,
    curr_img: PyReadonlyArray3<'py, f32>,
    streak_mask_u8: PyReadonlyArray2<'py, u8>,
    prev_img: Option<PyReadonlyArray3<'py, f32>>,
    next_img: Option<PyReadonlyArray3<'py, f32>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let curr_arr = curr_img.as_array();
    let (h, w, ch) = curr_arr.dim();
    let mask_arr = streak_mask_u8.as_array();
    if mask_arr.dim() != (h, w) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "streak_mask_u8 shape {:?} != ({}, {})",
            mask_arr.dim(),
            h,
            w
        )));
    }
    let curr_std = curr_arr.as_standard_layout();
    let curr_slice = curr_std.as_slice().unwrap();
    let mask_std = mask_arr.as_standard_layout();
    let mask_slice = mask_std.as_slice().unwrap();

    let prev_view = prev_img.as_ref().map(|p| p.as_array());
    if let Some(ref pa) = prev_view {
        if pa.dim() != (h, w, ch) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "prev_img shape {:?} != ({}, {}, {})",
                pa.dim(),
                h,
                w,
                ch
            )));
        }
    }
    let next_view = next_img.as_ref().map(|n| n.as_array());
    if let Some(ref na) = next_view {
        if na.dim() != (h, w, ch) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "next_img shape {:?} != ({}, {}, {})",
                na.dim(),
                h,
                w,
                ch
            )));
        }
    }
    let prev_std = prev_view.as_ref().map(|pa| pa.as_standard_layout());
    let next_std = next_view.as_ref().map(|na| na.as_standard_layout());
    let prev_slice = prev_std.as_ref().and_then(|p| p.as_slice());
    let next_slice = next_std.as_ref().and_then(|n| n.as_slice());

    let out = py.allow_threads(|| {
        let mut out_vec = vec![0.0f32; h * w * ch];
        if h == 0 || w == 0 || ch == 0 {
            return Array3::from_shape_vec((h, w, ch), out_vec).unwrap();
        }
        let row_elems = w * ch;
        out_vec
            .par_chunks_exact_mut(row_elems)
            .enumerate()
            .for_each(|(r, out_row)| {
                let r_off = r * row_elems;
                let curr_row = &curr_slice[r_off..r_off + row_elems];
                out_row.copy_from_slice(curr_row);

                let m_row = &mask_slice[r * w..(r + 1) * w];
                if !m_row.iter().any(|&v| v > 0) {
                    return;
                }

                match (prev_slice, next_slice) {
                    (Some(ps), Some(ns)) => {
                        let p_row = &ps[r_off..r_off + row_elems];
                        let n_row = &ns[r_off..r_off + row_elems];
                        for x in 0..w {
                            if m_row[x] > 0 {
                                let base = x * ch;
                                for c in 0..ch {
                                    out_row[base + c] = p_row[base + c].min(n_row[base + c]);
                                }
                            }
                        }
                    }
                    (Some(ps), None) => {
                        let p_row = &ps[r_off..r_off + row_elems];
                        for x in 0..w {
                            if m_row[x] > 0 {
                                let base = x * ch;
                                out_row[base..base + ch].copy_from_slice(&p_row[base..base + ch]);
                            }
                        }
                    }
                    (None, Some(ns)) => {
                        let n_row = &ns[r_off..r_off + row_elems];
                        for x in 0..w {
                            if m_row[x] > 0 {
                                let base = x * ch;
                                out_row[base..base + ch].copy_from_slice(&n_row[base..base + ch]);
                            }
                        }
                    }
                    (None, None) => {}
                }
            });

        Array3::from_shape_vec((h, w, ch), out_vec).unwrap()
    });

    Ok(out.into_pyarray(py))
}

// ----------------------------------------------------------------------------
// 3. Recuperación y Realce de Color Estelar (Star Color Recovery & Boost)
// ----------------------------------------------------------------------------

use crate::common::median_f32 as median_f32_slice;
use crate::scratch;
use crate::spatial_filters::blur::fast_gaussian_blur_2d;

#[pyfunction]
#[pyo3(signature = (img_rgb, saturation_boost=1.5, core_recovery=0.5, sky_mask=None, bg_protect=true))]
pub fn recover_star_trail_colors_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    saturation_boost: f32,
    core_recovery: f32,
    sky_mask: Option<PyReadonlyArray2<'py, f32>>,
    bg_protect: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img = img_rgb.as_array();
    let shape = img.shape();
    let (h, w, ch) = (shape[0], shape[1], shape[2]);
    if ch < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img_rgb must have at least 3 channels",
        ));
    }

    if saturation_boost <= 1.0 && core_recovery <= 0.0 {
        let mut out = Array3::<f32>::zeros((h, w, 3));
        out.assign(&img);
        return Ok(out.into_pyarray(py));
    }

    let mask_view = sky_mask.as_ref().map(|m| m.as_array());
    if let Some(ref m) = mask_view {
        if m.dim() != (h, w) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "sky_mask shape {:?} != ({}, {})",
                m.dim(),
                h,
                w
            )));
        }
    }

    let img_std = img.as_standard_layout();
    let img_slice = img_std.as_slice().unwrap();
    let mask_std = mask_view.as_ref().map(|m| m.as_standard_layout());
    let mask_slice = mask_std.as_ref().and_then(|m| m.as_slice());

    let out = py.allow_threads(|| {
        // 1. Muestreo subpixel 1:8 directo de luminancia (sin reservar buffer full-res `lum`)
        let mut sample = Vec::with_capacity(h.div_ceil(8) * w.div_ceil(8));
        for r in (0..h).step_by(8) {
            let row_off = r * w * ch;
            for c in (0..w).step_by(8) {
                let base = row_off + c * ch;
                sample.push(
                    0.299 * img_slice[base]
                        + 0.587 * img_slice[base + 1]
                        + 0.114 * img_slice[base + 2],
                );
            }
        }

        let med_bg = median_f32_slice(&mut sample);
        for v in sample.iter_mut() {
            *v = (*v - med_bg).abs();
        }
        let mad_bg = 1.4826 * median_f32_slice(&mut sample);

        let star_thresh = med_bg + (mad_bg * 2.5).max(0.025);

        // 2. Máscara de peso estelar suave y conversión HSV (buffers reciclados del scratch pool)
        let n_pix = h * w;
        let mut star_weight = scratch::take::<f32>(n_pix);
        let mut h_chan = scratch::take::<f32>(n_pix);
        let mut s_chan = scratch::take::<f32>(n_pix);
        let mut v_chan = scratch::take::<f32>(n_pix);

        let has_core_flag = std::sync::atomic::AtomicBool::new(false);
        let has_valid_flag = std::sync::atomic::AtomicBool::new(false);

        star_weight
            .par_chunks_exact_mut(w)
            .zip(h_chan.par_chunks_exact_mut(w))
            .zip(s_chan.par_chunks_exact_mut(w))
            .zip(v_chan.par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(r, (((sw_row, h_row), s_row), v_row))| {
                let row_i = r * w * ch;
                let m_row = mask_slice.map(|ms| &ms[r * w..(r + 1) * w]);
                let mut local_core = false;
                let mut local_valid = false;
                for c in 0..w {
                    let base = row_i + c * ch;
                    let raw_r = img_slice[base];
                    let raw_g = img_slice[base + 1];
                    let raw_b = img_slice[base + 2];
                    let l = 0.299 * raw_r + 0.587 * raw_g + 0.114 * raw_b;

                    let mut sw = if bg_protect {
                        let w_norm = ((l - star_thresh) / star_thresh.max(0.04)).clamp(0.0, 1.0);
                        w_norm * w_norm * (3.0 - 2.0 * w_norm)
                    } else {
                        1.0
                    };

                    if let Some(mr) = m_row {
                        let mut sm_val = mr[c];
                        if sm_val > 1.05 {
                            sm_val /= 255.0;
                        }
                        sw *= sm_val.clamp(0.0, 1.0);
                    }
                    sw_row[c] = sw;

                    let red = raw_r.clamp(0.0, 1.0);
                    let grn = raw_g.clamp(0.0, 1.0);
                    let blu = raw_b.clamp(0.0, 1.0);

                    let max_val = red.max(grn).max(blu);
                    let min_val = red.min(grn).min(blu);
                    let delta = max_val - min_val;

                    let v = max_val;
                    let s = if max_val > 1e-6 { delta / max_val } else { 0.0 };
                    let mut h_deg = if delta < 1e-6 {
                        0.0
                    } else if (max_val - red).abs() < 1e-6 {
                        60.0 * ((grn - blu) / delta)
                    } else if (max_val - grn).abs() < 1e-6 {
                        60.0 * ((blu - red) / delta + 2.0)
                    } else {
                        60.0 * ((red - grn) / delta + 4.0)
                    };
                    if h_deg < 0.0 {
                        h_deg += 360.0;
                    }

                    h_row[c] = h_deg;
                    s_row[c] = s;
                    v_row[c] = v;

                    if core_recovery > 0.0 {
                        if v > 0.75 && s < 0.35 && sw > 0.15 {
                            local_core = true;
                        }
                        if sw > 0.20 && s > 0.15 && v > star_thresh {
                            local_valid = true;
                        }
                    }
                }
                if local_core {
                    has_core_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                if local_valid {
                    has_valid_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });

        let has_core = has_core_flag.load(std::sync::atomic::Ordering::Relaxed);
        let has_valid_star = has_valid_flag.load(std::sync::atomic::Ordering::Relaxed);

        // 3. Recuperación de color en núcleos quemados (Core Recovery con fast_gaussian_blur_2d O(1))
        if core_recovery > 0.0 && has_core && has_valid_star {
            let mut u_src = scratch::take_zeroed::<f32>(n_pix);
            let mut v_src = scratch::take_zeroed::<f32>(n_pix);
            let mut norm_src = scratch::take_zeroed::<f32>(n_pix);

            u_src
                .par_iter_mut()
                .zip(v_src.par_iter_mut())
                .zip(norm_src.par_iter_mut())
                .enumerate()
                .for_each(|(i, ((u_o, v_o), n_o))| {
                    let sw = star_weight[i];
                    let s = s_chan[i];
                    let v = v_chan[i];
                    if sw > 0.20 && s > 0.15 && v > star_thresh {
                        let rad = h_chan[i].to_radians();
                        *u_o = s * rad.cos();
                        *v_o = s * rad.sin();
                        *n_o = 1.0;
                    }
                });

            let mut k_size = (h.min(w) / 100).max(11);
            if k_size % 2 == 0 {
                k_size += 1;
            }
            let sigma = k_size as f32 / 2.5;

            let u_diffused = fast_gaussian_blur_2d(&u_src, h, w, sigma);
            let v_diffused = fast_gaussian_blur_2d(&v_src, h, w, sigma);
            let norm_diffused = fast_gaussian_blur_2d(&norm_src, h, w, sigma);

            h_chan
                .par_iter_mut()
                .zip(s_chan.par_iter_mut())
                .enumerate()
                .for_each(|(i, (h_out, s_out))| {
                    let v = v_chan[i];
                    let s = *s_out;
                    let sw = star_weight[i];
                    if v > 0.75 && s < 0.35 && sw > 0.15 {
                        let nd = norm_diffused[i].max(1e-5);
                        let u_rec = u_diffused[i] / nd;
                        let v_rec = v_diffused[i] / nd;
                        let rec_s = (u_rec * u_rec + v_rec * v_rec).sqrt().clamp(0.0, 1.0);
                        let mut rec_h = v_rec.atan2(u_rec).to_degrees();
                        if rec_h < 0.0 {
                            rec_h += 360.0;
                        }

                        let confidence = (nd * 2.0).clamp(0.0, 1.0);
                        let infuse = (core_recovery * confidence).clamp(0.0, 1.0);

                        if infuse > 0.0 {
                            // Interpolación angular circular para evitar artefactos cian en 355° <-> 5°
                            let mut dh = rec_h - *h_out;
                            if dh > 180.0 {
                                dh -= 360.0;
                            } else if dh < -180.0 {
                                dh += 360.0;
                            }
                            let mut nh = *h_out + infuse * dh;
                            if nh < 0.0 {
                                nh += 360.0;
                            } else if nh >= 360.0 {
                                nh -= 360.0;
                            }
                            *h_out = nh;
                            let target_core_s = (rec_s * 1.25).clamp(0.15, 0.75);
                            *s_out = s.max(target_core_s * infuse);
                        }
                    }
                });
        }

        // 4. Amplificación de Saturación y Reconstrucción RGB (paralelo)
        let mut out_vec = vec![0.0f32; h * w * 3];
        let boost_factor = saturation_boost - 1.0;

        out_vec
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(r, out_row)| {
                let row_offset = r * w;
                let row_i = r * w * ch;
                let m_row = mask_slice.map(|ms| &ms[row_offset..row_offset + w]);
                for c in 0..w {
                    let idx = row_offset + c;
                    let mut s = s_chan[idx];
                    if saturation_boost > 1.0 {
                        let boost_mult = 1.0 + boost_factor * star_weight[idx];
                        s = (s * boost_mult).clamp(0.0, 1.0);
                    }

                    let v = v_chan[idx];
                    let h_deg = h_chan[idx];

                    let chroma = v * s;
                    let h_prime = h_deg / 60.0;
                    let x = chroma * (1.0 - ((h_prime % 2.0) - 1.0).abs());
                    let m = v - chroma;

                    let (r1, g1, b1) = if h_prime < 1.0 {
                        (chroma, x, 0.0)
                    } else if h_prime < 2.0 {
                        (x, chroma, 0.0)
                    } else if h_prime < 3.0 {
                        (0.0, chroma, x)
                    } else if h_prime < 4.0 {
                        (0.0, x, chroma)
                    } else if h_prime < 5.0 {
                        (x, 0.0, chroma)
                    } else {
                        (chroma, 0.0, x)
                    };

                    let mut final_r = (r1 + m).clamp(0.0, 1.0);
                    let mut final_g = (g1 + m).clamp(0.0, 1.0);
                    let mut final_b = (b1 + m).clamp(0.0, 1.0);

                    if let Some(mr) = m_row {
                        let mut sm_val = mr[c];
                        if sm_val > 1.05 {
                            sm_val /= 255.0;
                        }
                        sm_val = sm_val.clamp(0.0, 1.0);
                        let orig_base = row_i + c * ch;
                        let orig_r = img_slice[orig_base];
                        let orig_g = img_slice[orig_base + 1];
                        let orig_b = img_slice[orig_base + 2];
                        final_r = final_r * sm_val + orig_r * (1.0 - sm_val);
                        final_g = final_g * sm_val + orig_g * (1.0 - sm_val);
                        final_b = final_b * sm_val + orig_b * (1.0 - sm_val);
                    }

                    let base = c * 3;
                    out_row[base] = final_r;
                    out_row[base + 1] = final_g;
                    out_row[base + 2] = final_b;
                }
            });

        Array3::from_shape_vec((h, w, 3), out_vec).unwrap()
    });

    Ok(out.into_pyarray(py))
}

// ----------------------------------------------------------------------------
// 4. Conversión Cromática Bradford LUT (core/icc_manager.py)
// ----------------------------------------------------------------------------

#[inline(always)]
fn srgb_to_lin_val(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline(always)]
fn lin_to_srgb_val(lin: f32) -> f32 {
    let lin = lin.clamp(0.0, 1.0);
    if lin <= 0.0031308 {
        lin * 12.92
    } else {
        (1.055 * lin.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn adobe_to_lin_val(a: f32) -> f32 {
    a.clamp(0.0, 1.0).powf(2.19921875)
}

#[inline(always)]
fn lin_to_adobe_val(lin: f32) -> f32 {
    lin.clamp(0.0, 1.0).powf(1.0 / 2.19921875)
}

#[inline(always)]
fn prophoto_to_lin_val(p: f32) -> f32 {
    let p = p.clamp(0.0, 1.0);
    if p < 0.031248 {
        p / 16.0
    } else {
        p.powf(1.8)
    }
}

#[inline(always)]
fn lin_to_prophoto_val(lin: f32) -> f32 {
    let lin = lin.clamp(0.0, 1.0);
    if lin < 0.001953 {
        16.0 * lin
    } else {
        lin.powf(1.0 / 1.8).clamp(0.0, 1.0)
    }
}

fn get_trc_fns(space: &str) -> (fn(f32) -> f32, fn(f32) -> f32) {
    match space {
        "adobe" => (adobe_to_lin_val, lin_to_adobe_val),
        "prophoto" => (prophoto_to_lin_val, lin_to_prophoto_val),
        _ => (srgb_to_lin_val, lin_to_srgb_val),
    }
}

fn get_default_matrix(src_space: &str, dst_space: &str) -> [[f32; 3]; 3] {
    match (src_space, dst_space) {
        ("srgb", "adobe") => [
            [0.7151626, 0.2848374, 0.0000000],
            [0.0000000, 1.0000000, 0.0000000],
            [0.0000000, 0.0411705, 0.9588295],
        ],
        ("adobe", "srgb") => [
            [1.3982835, -0.39828342, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.04293829, 1.0429382],
        ],
        ("srgb", "prophoto") => [
            [0.529346, 0.33007282, 0.14058122],
            [0.09837437, 0.87346095, 0.02816469],
            [0.0168832, 0.1176725, 0.8654443],
        ],
        ("prophoto", "srgb") => [
            [2.0340757, -0.72733426, -0.30674154],
            [-0.2288134, 1.2317303, -0.00291693],
            [-0.00856978, -0.15328665, 1.1618564],
        ],
        ("adobe", "prophoto") => [
            [0.7401757, 0.11320677, 0.14661753],
            [0.13755526, 0.83307076, 0.02937404],
            [0.0236075, 0.07378752, 0.902605],
        ],
        ("prophoto", "adobe") => [
            [1.3895203, -0.16931938, -0.22020091],
            [-0.22881338, 1.2317302, -0.00291693],
            [-0.01763732, -0.09626482, 1.1139021],
        ],
        _ => [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    }
}

#[pyfunction]
#[pyo3(signature = (img_data, src_space="srgb", dst_space="srgb", matrix=None))]
pub fn convert_colorspace_bradford_rs<'py>(
    py: Python<'py>,
    img_data: PyReadonlyArrayDyn<'py, f32>,
    src_space: &str,
    dst_space: &str,
    matrix: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let arr = img_data.as_array();
    let shape = arr.shape();
    let ndim = shape.len();

    if src_space == dst_space || arr.is_empty() {
        let mut out = ArrayD::<f32>::zeros(IxDyn(shape));
        out.assign(&arr);
        return Ok(out.into_pyarray(py));
    }

    let (to_lin, _) = get_trc_fns(src_space);
    let (_, from_lin) = get_trc_fns(dst_space);

    let mat = if let Some(ref m) = matrix {
        let ma = m.as_array();
        if ma.dim() != (3, 3) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "matrix must have shape (3, 3), got {:?}",
                ma.dim()
            )));
        }
        [
            [ma[[0, 0]], ma[[0, 1]], ma[[0, 2]]],
            [ma[[1, 0]], ma[[1, 1]], ma[[1, 2]]],
            [ma[[2, 0]], ma[[2, 1]], ma[[2, 2]]],
        ]
    } else {
        get_default_matrix(src_space, dst_space)
    };

    let mut out = ArrayD::<f32>::zeros(IxDyn(shape));

    if ndim == 3 {
        let c = shape[2];
        if c < 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "3D img_data must have at least 3 channels, got {}",
                c
            )));
        }
        let in_slice = arr.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("img_data must be C-contiguous")
        })?;
        let out_slice = out.as_slice_mut().unwrap();

        py.allow_threads(|| {
            out_slice
                .par_chunks_mut(c)
                .zip(in_slice.par_chunks(c))
                .for_each(|(out_pix, in_pix)| {
                    let r_in = in_pix[0];
                    let g_in = in_pix[1];
                    let b_in = in_pix[2];

                    let lin_r = to_lin(r_in);
                    let lin_g = to_lin(g_in);
                    let lin_b = to_lin(b_in);

                    let c_r = mat[0][0] * lin_r + mat[0][1] * lin_g + mat[0][2] * lin_b;
                    let c_g = mat[1][0] * lin_r + mat[1][1] * lin_g + mat[1][2] * lin_b;
                    let c_b = mat[2][0] * lin_r + mat[2][1] * lin_g + mat[2][2] * lin_b;

                    out_pix[0] = from_lin(c_r).clamp(0.0, 1.0);
                    out_pix[1] = from_lin(c_g).clamp(0.0, 1.0);
                    out_pix[2] = from_lin(c_b).clamp(0.0, 1.0);

                    if c == 4 {
                        out_pix[3] = in_pix[3];
                    }
                });
        });

        Ok(out.into_pyarray(py))
    } else {
        out.assign(&arr);
        Ok(out.into_pyarray(py))
    }
}

fn convert_colorspace_int_bradford<'py, T>(
    py: Python<'py>,
    img_data: PyReadonlyArrayDyn<'py, T>,
    src_space: &str,
    dst_space: &str,
    matrix: Option<PyReadonlyArray2<'py, f32>>,
    max_val: f32,
    lut_len: usize,
    to_idx: fn(T) -> usize,
    from_val: fn(f32) -> T,
) -> PyResult<Bound<'py, PyArrayDyn<T>>>
where
    T: Copy + Default + Send + Sync + numpy::Element,
{
    let arr = img_data.as_array();
    let shape = arr.shape();
    let ndim = shape.len();

    if src_space == dst_space || arr.is_empty() {
        let mut out = ArrayD::<T>::default(IxDyn(shape));
        out.assign(&arr);
        return Ok(out.into_pyarray(py));
    }

    let (to_lin, _) = get_trc_fns(src_space);
    let (_, from_lin) = get_trc_fns(dst_space);

    let mat = if let Some(ref m) = matrix {
        let ma = m.as_array();
        if ma.dim() != (3, 3) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "matrix must have shape (3, 3), got {:?}",
                ma.dim()
            )));
        }
        [
            [ma[[0, 0]], ma[[0, 1]], ma[[0, 2]]],
            [ma[[1, 0]], ma[[1, 1]], ma[[1, 2]]],
            [ma[[2, 0]], ma[[2, 1]], ma[[2, 2]]],
        ]
    } else {
        get_default_matrix(src_space, dst_space)
    };

    let lut: Vec<f32> = (0..lut_len)
        .map(|i| to_lin(i as f32 / max_val))
        .collect();

    let mut out = ArrayD::<T>::default(IxDyn(shape));

    if ndim == 3 {
        let c = shape[2];
        if c < 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "3D img_data must have at least 3 channels, got {}",
                c
            )));
        }
        let in_slice = arr.as_slice().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("img_data must be C-contiguous")
        })?;
        let out_slice = out.as_slice_mut().unwrap();

        py.allow_threads(|| {
            out_slice
                .par_chunks_mut(c)
                .zip(in_slice.par_chunks(c))
                .for_each(|(out_pix, in_pix)| {
                    let lin_r = lut[to_idx(in_pix[0])];
                    let lin_g = lut[to_idx(in_pix[1])];
                    let lin_b = lut[to_idx(in_pix[2])];

                    let c_r = mat[0][0] * lin_r + mat[0][1] * lin_g + mat[0][2] * lin_b;
                    let c_g = mat[1][0] * lin_r + mat[1][1] * lin_g + mat[1][2] * lin_b;
                    let c_b = mat[2][0] * lin_r + mat[2][1] * lin_g + mat[2][2] * lin_b;

                    out_pix[0] = from_val((from_lin(c_r) * max_val + 0.5).clamp(0.0, max_val));
                    out_pix[1] = from_val((from_lin(c_g) * max_val + 0.5).clamp(0.0, max_val));
                    out_pix[2] = from_val((from_lin(c_b) * max_val + 0.5).clamp(0.0, max_val));

                    if c == 4 {
                        out_pix[3] = in_pix[3];
                    }
                });
        });

        Ok(out.into_pyarray(py))
    } else {
        out.assign(&arr);
        Ok(out.into_pyarray(py))
    }
}

#[pyfunction]
#[pyo3(signature = (img_data, src_space="srgb", dst_space="srgb", matrix=None))]
pub fn convert_colorspace_u16_bradford_rs<'py>(
    py: Python<'py>,
    img_data: PyReadonlyArrayDyn<'py, u16>,
    src_space: &str,
    dst_space: &str,
    matrix: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArrayDyn<u16>>> {
    convert_colorspace_int_bradford(
        py,
        img_data,
        src_space,
        dst_space,
        matrix,
        65535.0,
        65536,
        |v| v as usize,
        |v| v as u16,
    )
}

#[pyfunction]
#[pyo3(signature = (img_data, src_space="srgb", dst_space="srgb", matrix=None))]
pub fn convert_colorspace_u8_bradford_rs<'py>(
    py: Python<'py>,
    img_data: PyReadonlyArrayDyn<'py, u8>,
    src_space: &str,
    dst_space: &str,
    matrix: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    convert_colorspace_int_bradford(
        py,
        img_data,
        src_space,
        dst_space,
        matrix,
        255.0,
        256,
        |v| v as usize,
        |v| v as u8,
    )
}

// ============================================================================
// FASE 17: INGESTA CONCURRENTE DE RAWS Y METADATOS (Rayon Batch Scanner)
// (core/stacking.py y core/startrails.py)
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct RawFileMetadata {
    pub filepath: String,
    pub is_valid: bool,
    pub is_raw: bool,
    pub width: usize,
    pub height: usize,
    pub raw_width: usize,
    pub raw_height: usize,
    pub black_level: f64,
    pub white_balance: [f64; 3],
    pub color_temp: u32,
    pub make: String,
    pub model: String,
    pub iso: Option<u32>,
    pub exposure_time: Option<f64>,
    pub orientation: u16,
    pub focal_length: Option<f64>,
    pub focal_length_35mm: Option<u32>,
    pub f_number: Option<f64>,
    pub lens_model: String,
    pub datetime: String,
    pub fits_bitpix: Option<i32>,
    pub fits_bscale: Option<f64>,
    pub fits_bzero: Option<f64>,
    pub error: Option<String>,
}

fn is_raw_extension(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".nef")
        || lower.ends_with(".cr2")
        || lower.ends_with(".cr3")
        || lower.ends_with(".arw")
        || lower.ends_with(".dng")
        || lower.ends_with(".raw")
        || lower.ends_with(".rw2")
        || lower.ends_with(".pef")
        || lower.ends_with(".orf")
        || lower.ends_with(".raf")
        || lower.ends_with(".kdc")
        || lower.ends_with(".mrw")
        || lower.ends_with(".sr2")
}

struct TiffReader<'a> {
    data: &'a [u8],
    is_le: bool,
    file: Option<RefCell<&'a mut File>>,
}

impl<'a> TiffReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8], is_le: bool, file: Option<&'a mut File>) -> Self {
        Self {
            data,
            is_le,
            file: file.map(RefCell::new),
        }
    }

    #[inline(always)]
    fn read_bytes(&self, off: usize, dst: &mut [u8]) -> bool {
        if let Some(end) = off.checked_add(dst.len()) {
            if end <= self.data.len() {
                dst.copy_from_slice(&self.data[off..end]);
                return true;
            }
        }
        if let Some(ref f_cell) = self.file {
            let mut f = f_cell.borrow_mut();
            if f.seek(SeekFrom::Start(off as u64)).is_ok() && f.read_exact(dst).is_ok() {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn u16(&self, off: usize) -> Option<u16> {
        let mut b = [0u8; 2];
        if !self.read_bytes(off, &mut b) {
            return None;
        }
        Some(if self.is_le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    #[inline(always)]
    fn u32(&self, off: usize) -> Option<u32> {
        let mut b = [0u8; 4];
        if !self.read_bytes(off, &mut b) {
            return None;
        }
        Some(if self.is_le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    #[inline(always)]
    fn rational(&self, off: usize) -> Option<f64> {
        let num = self.u32(off)?;
        let den = self.u32(off + 4)?;
        if den == 0 {
            return None;
        }
        Some(num as f64 / den as f64)
    }

    fn ascii(&self, off: usize, count: usize) -> String {
        let len = count.min(256);
        if len == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; len];
        if let Some(end) = off.checked_add(len) {
            if end <= self.data.len() {
                buf.copy_from_slice(&self.data[off..end]);
            } else if let Some(ref f_cell) = self.file {
                let mut f = f_cell.borrow_mut();
                if f.seek(SeekFrom::Start(off as u64)).is_err() {
                    return String::new();
                }
                let n = f.read(&mut buf).unwrap_or(0);
                buf.truncate(n);
            } else {
                let avail = self.data.len().saturating_sub(off);
                if avail == 0 {
                    return String::new();
                }
                buf.truncate(avail);
                buf.copy_from_slice(&self.data[off..off + avail]);
            }
        } else {
            return String::new();
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).trim().to_string()
    }
}

fn parse_tiff_metadata_with_file(
    buf: &[u8],
    file: Option<&mut File>,
    is_raw_ext: bool,
) -> Option<RawFileMetadata> {
    if buf.len() < 16 {
        return None;
    }
    let is_le = match &buf[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => {
            if &buf[0..4] == b"IIRO" {
                true
            } else if &buf[0..4] == b"MMOR" {
                false
            } else {
                return None;
            }
        }
    };

    let reader = TiffReader::new(buf, is_le, file);
    let version = reader.u16(2).unwrap_or(0);
    if version != 42 && version != 0x55 && version != 0x4F52 && &buf[0..4] != b"IIRO" && &buf[0..4] != b"MMOR" {
        return None;
    }

    let ifd0_off = reader.u32(4)? as usize;
    let n_entries = reader.u16(ifd0_off)? as usize;
    let mut w0 = 0usize;
    let mut h0 = 0usize;
    let mut make = String::new();
    let mut model = String::new();
    let mut orientation = 1u16;
    let mut datetime = String::new();
    let mut subifd_offsets = Vec::new();
    let mut exif_offset: Option<usize> = None;
    let mut dng_black_level: Option<f64> = None;
    let mut dng_wb: Option<[f64; 3]> = None;

    for i in 0..n_entries {
        let entry_off = ifd0_off + 2 + i * 12;
        let Some(tag) = reader.u16(entry_off) else {
            break;
        };
        let typ = reader.u16(entry_off + 2).unwrap_or(0);
        let cnt = reader.u32(entry_off + 4).unwrap_or(0) as usize;
        let val_or_off = reader.u32(entry_off + 8).unwrap_or(0);

        match tag {
            0x0100 => {
                w0 = if typ == 3 {
                    reader.u16(entry_off + 8).unwrap_or(0) as usize
                } else {
                    val_or_off as usize
                };
            }
            0x0101 => {
                h0 = if typ == 3 {
                    reader.u16(entry_off + 8).unwrap_or(0) as usize
                } else {
                    val_or_off as usize
                };
            }
            0x010F => {
                make = reader.ascii(val_or_off as usize, cnt);
            }
            0x0110 => {
                model = reader.ascii(val_or_off as usize, cnt);
            }
            0x0112 => {
                orientation = reader.u16(entry_off + 8).unwrap_or(1);
            }
            0x0132 => {
                if datetime.is_empty() {
                    datetime = reader.ascii(val_or_off as usize, cnt);
                }
            }
            0x014A => {
                if cnt == 1 {
                    subifd_offsets.push(val_or_off as usize);
                } else if cnt > 1 {
                    let sub_base = val_or_off as usize;
                    for k in 0..cnt {
                        if let Some(off) = reader.u32(sub_base + k * 4) {
                            subifd_offsets.push(off as usize);
                        }
                    }
                }
            }
            0x8769 => {
                exif_offset = Some(val_or_off as usize);
            }
            0xC61A => {
                if typ == 3 {
                    dng_black_level = Some(reader.u16(entry_off + 8).unwrap_or(0) as f64);
                } else if typ == 4 {
                    dng_black_level = Some(val_or_off as f64);
                } else if typ == 5 {
                    dng_black_level = reader.rational(val_or_off as usize);
                }
            }
            0xC628 => {
                if cnt >= 3 {
                    let off_wb = val_or_off as usize;
                    if let (Some(r), Some(g), Some(b)) = (
                        reader.rational(off_wb),
                        reader.rational(off_wb + 8),
                        reader.rational(off_wb + 16),
                    ) {
                        if r > 1e-6 && g > 1e-6 && b > 1e-6 {
                            let r_gain = (1.0 / r) / (1.0 / g);
                            let b_gain = (1.0 / b) / (1.0 / g);
                            dng_wb = Some([r_gain, 1.0, b_gain]);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut raw_w = w0;
    let mut raw_h = h0;

    // Check Canon CR2 RAW IFD pointer at offset 12
    if buf.len() >= 16 && &buf[8..12] == b"CR\x02\x00" {
        if let Some(cr2_raw_off) = reader.u32(12) {
            let cr2_off = cr2_raw_off as usize;
            if let Some(n_cr2) = reader.u16(cr2_off) {
                for i in 0..(n_cr2 as usize) {
                    let off = cr2_off + 2 + i * 12;
                    let Some(tag) = reader.u16(off) else {
                        break;
                    };
                    let typ = reader.u16(off + 2).unwrap_or(0);
                    let val_or_off = reader.u32(off + 8).unwrap_or(0);
                    if tag == 0x0100 {
                        raw_w = if typ == 3 {
                            reader.u16(off + 8).unwrap_or(0) as usize
                        } else {
                            val_or_off as usize
                        };
                    } else if tag == 0x0101 {
                        raw_h = if typ == 3 {
                            reader.u16(off + 8).unwrap_or(0) as usize
                        } else {
                            val_or_off as usize
                        };
                    }
                }
            }
        }
    }

    // Check SubIFDs for full sensor dimensions (Nikon NEF, Sony ARW, DNG)
    for sub_off in subifd_offsets.iter() {
        let off_val = *sub_off;
        if let Some(n_sub) = reader.u16(off_val) {
            let mut sw = 0usize;
            let mut sh = 0usize;
            for i in 0..(n_sub as usize) {
                let off = off_val + 2 + i * 12;
                let Some(tag) = reader.u16(off) else {
                    break;
                };
                let typ = reader.u16(off + 2).unwrap_or(0);
                let val_or_off = reader.u32(off + 8).unwrap_or(0);
                if tag == 0x0100 {
                    sw = if typ == 3 {
                        reader.u16(off + 8).unwrap_or(0) as usize
                    } else {
                        val_or_off as usize
                    };
                } else if tag == 0x0101 {
                    sh = if typ == 3 {
                        reader.u16(off + 8).unwrap_or(0) as usize
                    } else {
                        val_or_off as usize
                    };
                } else if tag == 0xC61A && dng_black_level.is_none() {
                    if typ == 3 {
                        dng_black_level = Some(reader.u16(off + 8).unwrap_or(0) as f64);
                    } else if typ == 4 {
                        dng_black_level = Some(val_or_off as f64);
                    } else if typ == 5 {
                        dng_black_level = reader.rational(val_or_off as usize);
                    }
                }
            }
            if sw * sh > raw_w * raw_h {
                raw_w = sw;
                raw_h = sh;
            }
        }
    }

    // Exif tags: ISO, ExposureTime, FNumber, FocalLength, FocalLength35mm, LensModel, DateTimeOriginal, MakerNote
    let mut iso: Option<u32> = None;
    let mut exposure_time: Option<f64> = None;
    let mut focal_length: Option<f64> = None;
    let mut focal_length_35mm: Option<u32> = None;
    let mut f_number: Option<f64> = None;
    let mut lens_model = String::new();
    let mut wb = dng_wb.unwrap_or([2.0, 1.0, 1.5]);

    if let Some(exif_off) = exif_offset {
        if let Some(n_exif) = reader.u16(exif_off) {
            let mut mkn_offset: Option<usize> = None;
            for i in 0..(n_exif as usize) {
                let off = exif_off + 2 + i * 12;
                let Some(tag) = reader.u16(off) else {
                    break;
                };
                let cnt = reader.u32(off + 4).unwrap_or(0) as usize;
                let val_or_off = reader.u32(off + 8).unwrap_or(0);
                match tag {
                    0x829A => {
                        exposure_time = reader.rational(val_or_off as usize);
                    }
                    0x829D => {
                        f_number = reader.rational(val_or_off as usize);
                    }
                    0x8827 => {
                        iso = Some(reader.u16(off + 8).unwrap_or(val_or_off as u16) as u32);
                    }
                    0x9003 => {
                        let dt = reader.ascii(val_or_off as usize, cnt);
                        if !dt.is_empty() {
                            datetime = dt;
                        }
                    }
                    0x920A => {
                        focal_length = reader.rational(val_or_off as usize);
                    }
                    0xA405 => {
                        let f35 = reader.u16(off + 8).unwrap_or(val_or_off as u16) as u32;
                        if f35 > 0 {
                            focal_length_35mm = Some(f35);
                        }
                    }
                    0xA434 => {
                        lens_model = reader.ascii(val_or_off as usize, cnt);
                    }
                    0x927C => {
                        mkn_offset = Some(val_or_off as usize);
                    }
                    _ => {}
                }
            }

            if let Some(mkn_off) = mkn_offset {
                let mut mkn_hdr = [0u8; 6];
                if reader.read_bytes(mkn_off, &mut mkn_hdr) && &mkn_hdr == b"Nikon\0" {
                    let mkn_base = mkn_off + 10;
                    if let Some(n_mkn) = reader.u16(mkn_base + 8) {
                        for i in 0..(n_mkn as usize) {
                            let off = mkn_base + 10 + i * 12;
                            let Some(tag) = reader.u16(off) else {
                                break;
                            };
                            let val_or_off = reader.u32(off + 8).unwrap_or(0);
                            if tag == 0x000C {
                                let wb_off = mkn_base + val_or_off as usize;
                                if let (Some(r), Some(b), Some(g)) = (
                                    reader.rational(wb_off),
                                    reader.rational(wb_off + 8),
                                    reader.rational(wb_off + 16),
                                ) {
                                    if g > 1e-6 {
                                        wb = [r / g, 1.0, b / g];
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    let make_upper = make.to_uppercase();
    let black_level = if let Some(bl) = dng_black_level {
        bl
    } else if make_upper.contains("NIKON") {
        if model.contains('Z') || model.contains("D850") || model.contains("D750") {
            1008.0
        } else if model.contains("D7000") || model.contains("D5100") {
            600.0
        } else {
            1008.0
        }
    } else if make_upper.contains("CANON") {
        1024.0
    } else if make_upper.contains("SONY") {
        512.0
    } else {
        0.0
    };

    let r_gain = wb[0].max(0.1);
    let b_gain = wb[2].max(0.1);
    let ratio = (r_gain / b_gain) / 1.44;
    let color_temp = (5500.0 * ratio.powf(0.85)).round().clamp(2000.0, 15000.0) as u32;

    let (width, height) = if matches!(orientation, 5 | 6 | 7 | 8) {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };

    let is_raw = is_raw_ext
        || !subifd_offsets.is_empty()
        || make_upper.contains("NIKON")
        || make_upper.contains("CANON")
        || make_upper.contains("SONY");

    Some(RawFileMetadata {
        filepath: String::new(),
        is_valid: raw_w > 0 && raw_h > 0,
        is_raw,
        width,
        height,
        raw_width: raw_w,
        raw_height: raw_h,
        black_level,
        white_balance: wb,
        color_temp,
        make,
        model,
        iso,
        exposure_time,
        orientation,
        focal_length,
        focal_length_35mm,
        f_number,
        lens_model,
        datetime,
        ..Default::default()
    })
}

#[cfg(test)]
fn parse_fits_metadata(buf: &[u8]) -> Option<RawFileMetadata> {
    parse_fits_metadata_with_file(buf, None)
}

fn parse_fits_metadata_with_file(buf: &[u8], mut file: Option<&mut File>) -> Option<RawFileMetadata> {
    if buf.len() < 80 {
        return None;
    }
    let header_str = String::from_utf8_lossy(&buf[..80.min(buf.len())]);
    if !header_str.starts_with("SIMPLE  ") && !header_str.starts_with("XTENSION") {
        return None;
    }

    let mut w = 0usize;
    let mut h = 0usize;
    let mut exp_time: Option<f64> = None;
    let mut bitpix: Option<i32> = None;
    let mut bscale: Option<f64> = None;
    let mut bzero: Option<f64> = None;
    let mut instr = String::new();
    let mut tele = String::new();
    let mut date_obs = String::new();
    let mut found_end = false;

    let mut process_block = |block: &[u8]| -> bool {
        for chunk in block.chunks_exact(80) {
            let card = String::from_utf8_lossy(chunk);
            if card.starts_with("END ") || card == "END".repeat(1) || card.trim_end() == "END" {
                return true;
            }
            if let Some(val_str) = card.split('=').nth(1) {
                let clean = val_str.split('/').next().unwrap_or("").trim();
                if card.starts_with("NAXIS1  =") {
                    w = clean.parse().unwrap_or(w);
                } else if card.starts_with("NAXIS2  =") {
                    h = clean.parse().unwrap_or(h);
                } else if card.starts_with("BITPIX  =") {
                    bitpix = clean.parse().ok();
                } else if card.starts_with("BSCALE  =") {
                    bscale = clean.parse().ok();
                } else if card.starts_with("BZERO   =") {
                    bzero = clean.parse().ok();
                } else if card.starts_with("EXPTIME =") || card.starts_with("EXPOSURE=") {
                    if exp_time.is_none() {
                        exp_time = clean.parse().ok();
                    }
                } else if card.starts_with("INSTRUME=") {
                    instr = clean.replace('\'', "").trim().to_string();
                } else if card.starts_with("TELESCOP=") {
                    tele = clean.replace('\'', "").trim().to_string();
                } else if card.starts_with("DATE-OBS=") {
                    date_obs = clean.replace('\'', "").trim().to_string();
                }
            }
        }
        false
    };

    if process_block(buf) {
        found_end = true;
    }

    // Si la cabecera FITS supera los 256 KB iniciales, continuar leyendo bloques de 2880 bytes con Seek
    if !found_end {
        if let Some(ref mut f) = file {
            if f.seek(SeekFrom::Start(buf.len() as u64)).is_ok() {
                let mut blk = [0u8; 2880];
                for _ in 0..700 {
                    match f.read_exact(&mut blk) {
                        Ok(_) => {
                            if process_block(&blk) {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    }

    if w == 0 || h == 0 {
        return None;
    }

    Some(RawFileMetadata {
        is_valid: true,
        width: w,
        height: h,
        raw_width: w,
        raw_height: h,
        white_balance: [1.0, 1.0, 1.0],
        color_temp: 5500,
        make: tele,
        model: instr,
        exposure_time: exp_time,
        orientation: 1,
        datetime: date_obs,
        fits_bitpix: bitpix,
        fits_bscale: bscale,
        fits_bzero: bzero,
        ..Default::default()
    })
}

fn parse_png_metadata(buf: &[u8]) -> Option<RawFileMetadata> {
    if buf.len() < 24 || &buf[0..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    if &buf[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]) as usize;
    let h = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]) as usize;

    Some(RawFileMetadata {
        is_valid: w > 0 && h > 0,
        width: w,
        height: h,
        raw_width: w,
        raw_height: h,
        white_balance: [1.0, 1.0, 1.0],
        color_temp: 5500,
        orientation: 1,
        ..Default::default()
    })
}

fn parse_jpeg_metadata(buf: &[u8]) -> Option<RawFileMetadata> {
    if buf.len() < 4 || buf[0] != 0xFF || buf[1] != 0xD8 {
        return None;
    }
    let mut off = 2usize;
    let mut w = 0usize;
    let mut h = 0usize;

    while off + 4 < buf.len() {
        if buf[off] != 0xFF {
            off += 1;
            continue;
        }
        let marker = buf[off + 1];
        if marker == 0xC0 || marker == 0xC2 {
            if off + 9 <= buf.len() {
                h = u16::from_be_bytes([buf[off + 5], buf[off + 6]]) as usize;
                w = u16::from_be_bytes([buf[off + 7], buf[off + 8]]) as usize;
                break;
            }
        }
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        let len = u16::from_be_bytes([buf[off + 2], buf[off + 3]]) as usize;
        off += 2 + len;
    }

    if w == 0 || h == 0 {
        return None;
    }

    Some(RawFileMetadata {
        is_valid: true,
        width: w,
        height: h,
        raw_width: w,
        raw_height: h,
        white_balance: [1.0, 1.0, 1.0],
        color_temp: 5500,
        orientation: 1,
        ..Default::default()
    })
}

fn parse_file_metadata_with_buf(path_str: &str, buf: &mut [u8]) -> RawFileMetadata {
    let is_raw_ext = is_raw_extension(path_str);
    let mut file = match File::open(path_str) {
        Ok(f) => f,
        Err(e) => {
            return RawFileMetadata {
                filepath: path_str.to_string(),
                is_raw: is_raw_ext,
                white_balance: [1.0, 1.0, 1.0],
                color_temp: 5500,
                orientation: 1,
                error: Some(format!("No se pudo abrir el archivo: {}", e)),
                ..Default::default()
            };
        }
    };

    let n = match file.read(buf) {
        Ok(n) => n,
        Err(e) => {
            return RawFileMetadata {
                filepath: path_str.to_string(),
                is_raw: is_raw_ext,
                white_balance: [1.0, 1.0, 1.0],
                color_temp: 5500,
                orientation: 1,
                error: Some(format!("Error leyendo cabecera: {}", e)),
                ..Default::default()
            };
        }
    };
    let slice = &buf[..n];

    let mut meta = parse_tiff_metadata_with_file(slice, Some(&mut file), is_raw_ext)
        .or_else(|| parse_fits_metadata_with_file(slice, Some(&mut file)))
        .or_else(|| parse_png_metadata(slice))
        .or_else(|| parse_jpeg_metadata(slice))
        .unwrap_or_else(|| RawFileMetadata {
            filepath: path_str.to_string(),
            is_valid: is_raw_ext,
            is_raw: is_raw_ext,
            white_balance: [1.0, 1.0, 1.0],
            color_temp: 5500,
            orientation: 1,
            error: if is_raw_ext {
                None
            } else {
                Some("Formato de archivo no soportado o desconocido".to_string())
            },
            ..Default::default()
        });

    meta.filepath = path_str.to_string();
    meta
}

pub fn parse_file_metadata(path_str: &str) -> RawFileMetadata {
    let mut buf = vec![0u8; 262144];
    parse_file_metadata_with_buf(path_str, &mut buf)
}

fn metadata_to_pydict<'py>(py: Python<'py>, meta: &RawFileMetadata) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("filepath", &meta.filepath)?;
    item.set_item("is_valid", meta.is_valid)?;
    item.set_item("is_raw", meta.is_raw)?;
    item.set_item("width", meta.width)?;
    item.set_item("height", meta.height)?;
    item.set_item("raw_width", meta.raw_width)?;
    item.set_item("raw_height", meta.raw_height)?;
    item.set_item("black_level", meta.black_level)?;
    item.set_item("white_balance", meta.white_balance.to_vec())?;
    item.set_item("color_temp", meta.color_temp)?;
    item.set_item("make", &meta.make)?;
    item.set_item("model", &meta.model)?;
    item.set_item("iso", meta.iso)?;
    item.set_item("exposure_time", meta.exposure_time)?;
    item.set_item("orientation", meta.orientation)?;
    item.set_item("focal_length", meta.focal_length)?;
    item.set_item("focal_length_35mm", meta.focal_length_35mm)?;
    item.set_item("f_number", meta.f_number)?;
    item.set_item("lens_model", &meta.lens_model)?;
    item.set_item("datetime", &meta.datetime)?;
    item.set_item("fits_bitpix", meta.fits_bitpix)?;
    item.set_item("fits_bscale", meta.fits_bscale)?;
    item.set_item("fits_bzero", meta.fits_bzero)?;
    item.set_item("error", &meta.error)?;
    Ok(item)
}

#[pyfunction]
#[pyo3(signature = (file_paths))]
pub fn scan_raw_batch_metadata_rs(
    py: Python<'_>,
    file_paths: Vec<String>,
) -> PyResult<PyObject> {
    let results: Vec<(String, RawFileMetadata)> = py.allow_threads(|| {
        file_paths
            .par_iter()
            .map_init(
                || vec![0u8; 262144],
                |buf, p| {
                    let meta = parse_file_metadata_with_buf(p, buf);
                    (p.clone(), meta)
                },
            )
            .collect()
    });

    let py_dict = PyDict::new(py);
    for (path, meta) in results {
        let item = metadata_to_pydict(py, &meta)?;
        py_dict.set_item(path, item)?;
    }

    Ok(py_dict.into())
}

#[pyfunction]
#[pyo3(signature = (file_path))]
pub fn scan_raw_metadata_rs(
    py: Python<'_>,
    file_path: String,
) -> PyResult<PyObject> {
    let meta = py.allow_threads(|| parse_file_metadata(&file_path));
    let item = metadata_to_pydict(py, &meta)?;
    Ok(item.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fits_card(text: &str) -> [u8; 80] {
        let mut card = [b' '; 80];
        let bytes = text.as_bytes();
        let n = bytes.len().min(80);
        card[..n].copy_from_slice(&bytes[..n]);
        card
    }

    #[test]
    fn parse_fits_metadata_extracts_dimensions_and_exposure() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&fits_card("SIMPLE  =                    T / standard FITS"));
        buf.extend_from_slice(&fits_card("NAXIS1  =                 1920 / width"));
        buf.extend_from_slice(&fits_card("NAXIS2  =                 1080 / height"));
        buf.extend_from_slice(&fits_card("EXPTIME =                 30.5 / seconds"));
        buf.extend_from_slice(&fits_card("INSTRUME= 'ASI2600MC'"));
        buf.extend_from_slice(&fits_card("END"));

        let meta = parse_fits_metadata(&buf).expect("valid FITS header");
        assert_eq!(meta.width, 1920);
        assert_eq!(meta.height, 1080);
        assert_eq!(meta.exposure_time, Some(30.5));
        assert_eq!(meta.model, "ASI2600MC");
        assert!(parse_fits_metadata(b"NOTAFITS").is_none());
    }

    #[test]
    fn parse_png_and_jpeg_metadata_validate_headers() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&640u32.to_be_bytes());
        png.extend_from_slice(&480u32.to_be_bytes());
        let pmeta = parse_png_metadata(&png).expect("valid PNG header");
        assert_eq!((pmeta.width, pmeta.height), (640, 480));
        assert!(parse_png_metadata(b"\x89PNG\r\n\x1a\nshort").is_none());

        // Minimal JPEG with APP0 (len 4) followed by SOF0 (480x640)
        let jpeg: Vec<u8> = vec![
            0xFF, 0xD8,
            0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00,
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x01, 0xE0, 0x02, 0x80, 0x03,
        ];
        let jmeta = parse_jpeg_metadata(&jpeg).expect("valid JPEG SOF0");
        assert_eq!((jmeta.width, jmeta.height), (640, 480));
        assert!(parse_jpeg_metadata(b"\xFF\xD8").is_none());
    }

    #[test]
    fn parse_file_metadata_with_buf_reuses_buffer_without_stale_bytes() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let fits_path = dir.join(format!("astroloom_buf_reuse_{}.fits", pid));
        let short_path = dir.join(format!("astroloom_buf_reuse_{}.png", pid));

        let mut fits_bytes = Vec::new();
        fits_bytes.extend_from_slice(&fits_card("SIMPLE  =                    T"));
        fits_bytes.extend_from_slice(&fits_card("NAXIS1  =                  320"));
        fits_bytes.extend_from_slice(&fits_card("NAXIS2  =                  240"));
        fits_bytes.extend_from_slice(&fits_card("END"));
        std::fs::write(&fits_path, &fits_bytes).unwrap();
        // Shorter invalid file written after the larger valid FITS must not read stale FITS bytes.
        std::fs::write(&short_path, b"SHORT").unwrap();

        let mut shared_buf = vec![0u8; 262144];
        let m1 = parse_file_metadata_with_buf(fits_path.to_str().unwrap(), &mut shared_buf);
        let m2 = parse_file_metadata_with_buf(short_path.to_str().unwrap(), &mut shared_buf);

        let _ = std::fs::remove_file(&fits_path);
        let _ = std::fs::remove_file(&short_path);

        assert!(m1.is_valid);
        assert_eq!((m1.width, m1.height), (320, 240));
        assert!(!m2.is_valid);
        assert_eq!((m2.width, m2.height), (0, 0));
    }
}
