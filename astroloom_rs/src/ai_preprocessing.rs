use numpy::ndarray::{Array2, Array3, Array4, ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArray4, PyArrayDyn, PyArrayMethods, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArrayDyn, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rayon::prelude::*;

// ============================================================================
// FASE 13: TILING ONNX Y FILTRO GUIADO (core/starnet_onnx.py, core/ai_horizon.py)
// Pre y post-procesado acelerado para redes neuronales (StarNet, NAFNet, U2-Net)
// 1. Tiling Hann 2D: Partición, ventana Hann simétrica y recomposición ponderada con Rayon.
// 2. Fast Guided Filter: Filtrado guiado O(1) por píxel mediante imágenes integrales.
// ============================================================================

use crate::common::{median_f32 as compute_median_slice, reflect_101, reflect_border};

/// Construye una imagen de área sumada (SAT / Integral Image) con extensión BORDER_REFLECT_101.
fn build_sat_reflected(
    input: &[f32],
    h: usize,
    w: usize,
    r: usize,
    h_pad: usize,
    w_pad: usize,
    sat: &mut [f64],
) {
    let sat_stride = w_pad + 1;
    sat[..sat_stride].fill(0.0);

    for yp in 0..h_pad {
        let yo = reflect_101(yp as isize - r as isize, h);
        let in_offset = yo * w;
        let prev_offset = yp * sat_stride;
        let curr_offset = (yp + 1) * sat_stride;

        sat[curr_offset] = 0.0;
        let mut row_sum = 0.0f64;

        for xp in 0..w_pad {
            let xo = reflect_101(xp as isize - r as isize, w);
            row_sum += input[in_offset + xo] as f64;
            sat[curr_offset + xp + 1] = sat[prev_offset + xp + 1] + row_sum;
        }
    }
}

/// Evalúa en paralelo el promedio de cada píxel en un radio r usando la SAT.
fn query_box_filter(
    sat: &[f64],
    w_pad: usize,
    _h: usize,
    w: usize,
    r: usize,
    inv_area: f32,
    out: &mut [f32],
) {
    let sat_stride = w_pad + 1;
    let r_step = 2 * r + 1;

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let y0 = y;
            let y1 = y + r_step;
            let r0_offset = y0 * sat_stride;
            let r1_offset = y1 * sat_stride;

            for (x, out_val) in row.iter_mut().enumerate() {
                let x0 = x;
                let x1 = x + r_step;
                let sum = sat[r1_offset + x1]
                    - sat[r0_offset + x1]
                    - sat[r1_offset + x0]
                    + sat[r0_offset + x0];
                *out_val = (sum as f32) * inv_area;
            }
        });
}

/// Ejecuta el Filtro Guiado (He et al., ECCV 2010) ultrarrápido en tiempo O(1) con Rayon.
/// Soporta guía 2D y fuente 2D o 3D (procesando cada canal con el modelo afín).
#[pyfunction]
#[pyo3(signature = (guide, src, radius=15, eps=1e-3))]
pub fn fast_guided_filter_rs<'py>(
    py: Python<'py>,
    guide: PyReadonlyArrayDyn<'py, f32>,
    src: PyReadonlyArrayDyn<'py, f32>,
    radius: usize,
    eps: f32,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let g_view = guide.as_array();
    let s_view = src.as_array();

    let (h, w) = match g_view.ndim() {
        2 => (g_view.shape()[0], g_view.shape()[1]),
        3 if g_view.shape()[2] == 1 => (g_view.shape()[0], g_view.shape()[1]),
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "guide debe ser 2D (H, W) o 3D con 1 canal (H, W, 1)",
            ));
        }
    };

    let (s_h, s_w, c, is_2d) = match s_view.ndim() {
        2 => (s_view.shape()[0], s_view.shape()[1], 1, true),
        3 => (s_view.shape()[0], s_view.shape()[1], s_view.shape()[2], false),
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "src debe ser 2D (H, W) o 3D (H, W, C)",
            ));
        }
    };

    if s_h != h || s_w != w {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Dimensiones incompatibles: guide ({}, {}) != src ({}, {})",
            h, w, s_h, s_w
        )));
    }

    let r = radius.max(1);
    let epsilon = eps.max(1e-8);

    // Aplanar guía contigua
    let guide_flat: Vec<f32> = if let Some(slice) = g_view.as_slice() {
        slice.to_vec()
    } else {
        g_view.iter().copied().collect()
    };

    let total_pixels = h * w;
    let mut out_vec = vec![0.0f32; total_pixels * c];

    py.allow_threads(|| {
        use crate::spatial_filters::blur::{box_blur_h, box_blur_v};

        let mut tmp = crate::scratch::take::<f32>(total_pixels);
        let mut mean_i = crate::scratch::take::<f32>(total_pixels);
        let mut mean_ii = crate::scratch::take::<f32>(total_pixels);
        let mut var_i = crate::scratch::take::<f32>(total_pixels);

        // 1. mean_I = box_filter(I) (paralelo O(1) con acumulador f64)
        box_blur_h(&guide_flat, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_i, h, w, r);

        // 2. mean_II = box_filter(I * I)
        let mut ii = crate::scratch::take::<f32>(total_pixels);
        ii.par_iter_mut()
            .zip(guide_flat.par_iter())
            .for_each(|(val, &g)| *val = g * g);
        box_blur_h(&ii, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_ii, h, w, r);

        // 3. var_I = mean_II - mean_I * mean_I
        var_i
            .par_iter_mut()
            .zip(mean_ii.par_iter())
            .zip(mean_i.par_iter())
            .for_each(|((v, &mii), &mi)| *v = mii - mi * mi);

        // Búferes temporales reutilizables por canal (pooled scratch)
        let mut p_ch = crate::scratch::take::<f32>(total_pixels);
        let mut ip_ch = crate::scratch::take::<f32>(total_pixels);
        let mut mean_p = crate::scratch::take::<f32>(total_pixels);
        let mut mean_ip = crate::scratch::take::<f32>(total_pixels);
        let mut a = crate::scratch::take::<f32>(total_pixels);
        let mut b = crate::scratch::take::<f32>(total_pixels);
        let mut mean_a = crate::scratch::take::<f32>(total_pixels);
        let mut mean_b = crate::scratch::take::<f32>(total_pixels);

        // 4. Procesar cada canal
        for ch in 0..c {
            // Extraer canal ch
            if is_2d {
                if let Some(slice) = s_view.as_slice() {
                    p_ch.copy_from_slice(slice);
                } else {
                    for (idx, &v) in s_view.iter().enumerate() {
                        p_ch[idx] = v;
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        p_ch[y * w + x] = unsafe { *s_view.uget([y, x, ch]) };
                    }
                }
            }

            // mean_p = box_filter(p)
            box_blur_h(&p_ch, &mut tmp, h, w, r);
            box_blur_v(&tmp, &mut mean_p, h, w, r);

            // mean_Ip = box_filter(I * p)
            ip_ch
                .par_iter_mut()
                .zip(guide_flat.par_iter())
                .zip(p_ch.par_iter())
                .for_each(|((val, &g), &p)| *val = g * p);
            box_blur_h(&ip_ch, &mut tmp, h, w, r);
            box_blur_v(&tmp, &mut mean_ip, h, w, r);

            // a = (mean_Ip - mean_I * mean_p) / (var_I + eps)
            // b = mean_p - a * mean_I
            a.par_iter_mut()
                .zip(b.par_iter_mut())
                .zip(mean_ip.par_iter())
                .zip(mean_i.par_iter())
                .zip(mean_p.par_iter())
                .zip(var_i.par_iter())
                .for_each(|(((((out_a, out_b), &mip), &mi), &mp), &vi)| {
                    let cov = mip - mi * mp;
                    let a_val = cov / (vi + epsilon);
                    *out_a = a_val;
                    *out_b = mp - a_val * mi;
                });

            // mean_a = box_filter(a)
            box_blur_h(&a, &mut tmp, h, w, r);
            box_blur_v(&tmp, &mut mean_a, h, w, r);

            // mean_b = box_filter(b)
            box_blur_h(&b, &mut tmp, h, w, r);
            box_blur_v(&tmp, &mut mean_b, h, w, r);

            // q = mean_a * I + mean_b
            if is_2d {
                out_vec
                    .par_iter_mut()
                    .zip(mean_a.par_iter())
                    .zip(mean_b.par_iter())
                    .zip(guide_flat.par_iter())
                    .for_each(|(((q, &ma), &mb), &g)| {
                        *q = (ma * g + mb).clamp(0.0, 1.0);
                    });
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let idx = y * w + x;
                        let ma = mean_a[idx];
                        let mb = mean_b[idx];
                        let g = guide_flat[idx];
                        out_vec[idx * c + ch] = (ma * g + mb).clamp(0.0, 1.0);
                    }
                }
            }
        }
    });

    let shape_dyn = if is_2d { vec![h, w] } else { vec![h, w, c] };
    let out_arr = ArrayD::from_shape_vec(IxDyn(&shape_dyn), out_vec).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error construyendo ArrayD: {:?}", e))
    })?;
    Ok(out_arr.into_pyarray(py))
}

/// Fused mask edge refinement (`refine_mask_guided_cross`): computes log-luminance guide,
/// runs O(1) guided filter with pooled scratch buffers, and applies sqrt-weighted blend.
#[pyfunction]
#[pyo3(signature = (mask, image_rgb, strength=1.0, radius=0, eps=0.02))]
pub fn refine_mask_guided_cross_rs<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, f32>,
    image_rgb: PyReadonlyArray3<'py, f32>,
    strength: f32,
    radius: usize,
    eps: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let m_view = mask.as_array();
    let img_view = image_rgb.as_array();
    let (h, w) = m_view.dim();
    let (ih, iw, c) = img_view.dim();
    if ih != h || iw != w || c < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "mask ({}, {}) and image_rgb ({}, {}, {}) must match with C>=3",
            h, w, ih, iw, c
        )));
    }
    if h == 0 || w == 0 || strength <= 1e-4 {
        return Ok(m_view.mapv(|v| v.clamp(0.0, 1.0)).into_pyarray(py));
    }

    let r = if radius == 0 {
        ((0.04 * (h.max(w) as f32)).round() as usize).max(3)
    } else {
        radius.max(1)
    };
    let epsilon = eps.max(1e-8);
    let blend_k = strength.clamp(0.0, 1.0).sqrt();

    let out_vec = py.allow_threads(|| {
        use crate::spatial_filters::blur::{box_blur_h, box_blur_v};

        let n = h * w;
        let inv_log256 = 1.0f32 / 256.0f32.ln();
        let m_owned;
        let m_slice: &[f32] = match m_view.as_slice() {
            Some(s) => s,
            None => {
                m_owned = m_view.to_owned();
                m_owned.as_slice().unwrap()
            }
        };
        let img_owned;
        let img_slice: &[f32] = match img_view.as_slice() {
            Some(s) => s,
            None => {
                img_owned = img_view.to_owned();
                img_owned.as_slice().unwrap()
            }
        };

        let mut g = crate::scratch::take::<f32>(n);
        let mut ii = crate::scratch::take::<f32>(n);
        let mut p = crate::scratch::take::<f32>(n);
        let mut ip = crate::scratch::take::<f32>(n);
        g.par_iter_mut()
            .zip(ii.par_iter_mut())
            .zip(p.par_iter_mut())
            .zip(ip.par_iter_mut())
            .zip(m_slice.par_iter())
            .enumerate()
            .for_each(|(i, ((((dg, dii), dp), dip), &mv))| {
                let off = i * c;
                let rv = img_slice[off].clamp(0.0, 1.0);
                let gv = img_slice[off + 1].clamp(0.0, 1.0);
                let bv = img_slice[off + 2].clamp(0.0, 1.0);
                let lum = 0.2126 * rv + 0.7152 * gv + 0.0722 * bv;
                let gl = (255.0 * lum).ln_1p() * inv_log256;
                let mf = mv.clamp(0.0, 1.0);
                *dg = gl;
                *dii = gl * gl;
                *dp = mf;
                *dip = gl * mf;
            });

        let mut tmp = crate::scratch::take::<f32>(n);
        let mut mean_i = crate::scratch::take::<f32>(n);
        let mut mean_ii = crate::scratch::take::<f32>(n);
        let mut mean_p = crate::scratch::take::<f32>(n);
        let mut mean_ip = crate::scratch::take::<f32>(n);
        box_blur_h(&g, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_i, h, w, r);
        box_blur_h(&ii, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_ii, h, w, r);
        box_blur_h(&p, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_p, h, w, r);
        box_blur_h(&ip, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_ip, h, w, r);

        let mut a = ii;
        let mut b = ip;
        a.par_iter_mut()
            .zip(b.par_iter_mut())
            .zip(mean_i.par_iter().zip(mean_ii.par_iter()))
            .zip(mean_p.par_iter().zip(mean_ip.par_iter()))
            .for_each(|(((oa, ob), (&mi, &mii)), (&mp, &mip))| {
                let var_i = mii - mi * mi;
                let a_val = (mip - mi * mp) / (var_i + epsilon);
                *oa = a_val;
                *ob = mp - a_val * mi;
            });

        let mut mean_a = mean_ii;
        let mut mean_b = mean_ip;
        box_blur_h(&a, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_a, h, w, r);
        box_blur_h(&b, &mut tmp, h, w, r);
        box_blur_v(&tmp, &mut mean_b, h, w, r);

        let mut out = vec![0.0f32; n];
        out.par_iter_mut()
            .zip(p.par_iter())
            .zip(g.par_iter())
            .zip(mean_a.par_iter().zip(mean_b.par_iter()))
            .for_each(|(((dst, &mf), &gl), (&ma, &mb))| {
                let q = (ma * gl + mb).clamp(0.0, 1.0);
                *dst = (mf + (q - mf) * blend_k).clamp(0.0, 1.0);
            });
        out
    });

    let out_arr = Array2::from_shape_vec((h, w), out_vec).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error construyendo Array2: {:?}", e))
    })?;
    Ok(out_arr.into_pyarray(py))
}

/// Genera una ventana separable 2D de Hann:
/// w(y, x) = sin²(pi * (y + 0.5) / H) * sin²(pi * (x + 0.5) / W)
/// Devuelve un array de forma (height, width, 1).
#[pyfunction]
pub fn compute_hann_2d_window_rs<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if height == 0 || width == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Las dimensiones deben ser mayores a 0",
        ));
    }

    let y_w: Vec<f32> = (0..height)
        .map(|y| {
            let s = ((std::f32::consts::PI * (y as f32 + 0.5)) / (height as f32)).sin();
            s * s
        })
        .collect();
    let x_w: Vec<f32> = (0..width)
        .map(|x| {
            let s = ((std::f32::consts::PI * (x as f32 + 0.5)) / (width as f32)).sin();
            s * s
        })
        .collect();

    let mut data = vec![0.0f32; height * width];
    data.par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let yw = y_w[y];
            for (x, val) in row.iter_mut().enumerate() {
                *val = yw * x_w[x];
            }
        });

    let arr = Array3::from_shape_vec((height, width, 1), data).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error construyendo Array3: {:?}", e))
    })?;
    Ok(arr.into_pyarray(py))
}

/// Genera coordenadas uniformes de partición en baldosas cubriendo toda la longitud.
#[pyfunction]
pub fn get_tile_coords_rs(length: usize, tile_size: usize, stride: usize) -> Vec<usize> {
    if length <= tile_size {
        return vec![0];
    }
    let s = stride.max(1);
    let mut coords = Vec::new();
    let mut pos = 0;
    while pos + tile_size < length {
        coords.push(pos);
        pos += s;
    }
    coords.push(length - tile_size);
    coords.sort_unstable();
    coords.dedup();
    coords
}

/// Acumula una baldosa ponderada con ventana Hann in-place directamente sobre los búferes de trabajo.
#[pyfunction]
pub fn accumulate_tile_hann_inplace_rs<'py>(
    _py: Python<'py>,
    acc_img: &Bound<'py, PyArray3<f32>>,
    acc_weights: &Bound<'py, PyArray3<f32>>,
    tile: PyReadonlyArray3<'py, f32>,
    hann_win: PyReadonlyArray3<'py, f32>,
    y: usize,
    x: usize,
) -> PyResult<()> {
    let tile_view = tile.as_array();
    let (th, tw, tc) = (tile_view.shape()[0], tile_view.shape()[1], tile_view.shape()[2]);
    let (ih, iw, ic) = (acc_img.shape()[0], acc_img.shape()[1], acc_img.shape()[2]);

    if y + th > ih || x + tw > iw {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "La baldosa en ({}, {}) de tamaño ({}, {}) desborda el acumulador ({}, {})",
            y, x, th, tw, ih, iw
        )));
    }
    if tc != ic {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "El número de canales de la baldosa debe coincidir con el acumulador",
        ));
    }

    let win_view = hann_win.as_array();
    let win_shape = win_view.shape();
    if win_shape[0] < th || win_shape[1] < tw || win_shape[2] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "hann_win {:?} es demasiado pequeño para baldosa ({}, {})",
            win_shape, th, tw
        )));
    }
    let w_acc_shape = acc_weights.shape();
    if w_acc_shape[0] != ih || w_acc_shape[1] != iw || w_acc_shape[2] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "acc_weights {:?} debe coincidir en (H, W) con acc_img ({}, {}) y tener >= 1 canal",
            w_acc_shape, ih, iw
        )));
    }

    let acc_img_slice = unsafe {
        acc_img.as_slice_mut().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("acc_img debe ser C-contiguo: {:?}", e))
        })?
    };
    let acc_weights_slice = unsafe {
        acc_weights.as_slice_mut().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "acc_weights debe ser C-contiguo: {:?}",
                e
            ))
        })?
    };

    let weight_channels = acc_weights.shape()[2];

    for ty in 0..th {
        let iy = y + ty;
        for tx in 0..tw {
            let ix = x + tx;
            let w = unsafe { *win_view.uget([ty, tx, 0]) };
            let img_idx = (iy * iw + ix) * ic;
            for c_idx in 0..ic {
                let t_val = unsafe { *tile_view.uget([ty, tx, c_idx]) };
                acc_img_slice[img_idx + c_idx] += t_val * w;
            }
            let weight_idx = (iy * iw + ix) * weight_channels;
            acc_weights_slice[weight_idx] += w;
        }
    }
    Ok(())
}

/// Normaliza el búfer acumulador por la suma de pesos Hann y recorta al tamaño original.
#[pyfunction]
pub fn reconstruct_hann_tiling_rs<'py>(
    py: Python<'py>,
    acc_img: PyReadonlyArray3<'py, f32>,
    acc_weights: PyReadonlyArray3<'py, f32>,
    orig_h: usize,
    orig_w: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = acc_img.as_array();
    let w_view = acc_weights.as_array();
    let img_shape = img_view.shape();
    let (ih, iw, ic) = (img_shape[0], img_shape[1], img_shape[2]);

    let target_h = orig_h.min(ih);
    let target_w = orig_w.min(iw);
    let w_shape = w_view.shape();
    if w_shape[0] < target_h || w_shape[1] < target_w || w_shape[2] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "acc_weights {:?} es demasiado pequeño para ({}, {})",
            w_shape, target_h, target_w
        )));
    }

    let mut out = vec![0.0f32; target_h * target_w * ic];
    if target_h == 0 || target_w == 0 || ic == 0 {
        let arr = Array3::from_shape_vec((target_h, target_w, ic), out).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Error creando Array3: {:?}", e))
        })?;
        return Ok(arr.into_pyarray(py));
    }

    py.allow_threads(|| {
        out.par_chunks_exact_mut(target_w * ic)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..target_w {
                    let weight = unsafe { *w_view.uget([y, x, 0]) };
                    let inv_w = if weight > 1e-12 { 1.0 / weight } else { 0.0 };
                    for c_idx in 0..ic {
                        let val = unsafe { *img_view.uget([y, x, c_idx]) };
                        row[x * ic + c_idx] = (val * inv_w).clamp(0.0, 1.0);
                    }
                }
            });
    });

    let arr = Array3::from_shape_vec((target_h, target_w, ic), out).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error creando Array3: {:?}", e))
    })?;
    Ok(arr.into_pyarray(py))
}

// ============================================================================
// FASE 16: TILING STARNET ONNX Y FACTOR MTF (core/starnet_onnx.py)
// Preparación paralela de baldosas con padding reflectivo y estirado MTF.
// Recomposición con Center-Crop o Hann y reversión analítica MTF con Rayon.
// ============================================================================



/// Calcula los parámetros de estirado analítico MTF (bp, m) para un canal.
fn calc_channel_mtf(sample: &mut [f32], target_bg: f32, shadows_factor: f32) -> (f32, f32) {
    if sample.is_empty() {
        return (0.0, 0.5);
    }
    let med = compute_median_slice(sample);
    let mut abs_diff: Vec<f32> = sample.iter().map(|&x| (x - med).abs()).collect();
    let mad = compute_median_slice(&mut abs_diff);

    let bp = (med + shadows_factor * 1.4826 * mad).clamp(0.0, 0.95);
    let norm_med = ((med - bp) / (1.0 - bp).max(1e-6)).max(1e-6);
    let denom = norm_med * (2.0 * target_bg - 1.0) - target_bg;
    let m = if denom.abs() > 1e-7 {
        (norm_med * (target_bg - 1.0)) / denom
    } else {
        0.5
    }
    .clamp(0.0050, 0.9999);

    (bp, m)
}

/// Función analítica de curva MTF: s(x) = (m - 1) * x / ((2m - 1) * x - m).
#[inline(always)]
fn mtf_curve(x: f32, m: f32) -> f32 {
    let num = (m - 1.0) * x;
    let den = (2.0 * m - 1.0) * x - m;
    if den.abs() > 1e-7 {
        num / den
    } else {
        0.0
    }
}

/// Aplica el estirado analítico MTF a un píxel.
#[inline(always)]
fn mtf_stretch_pixel(x: f32, bp: f32, m: f32) -> f32 {
    let c_norm = ((x - bp) / (1.0 - bp).max(1e-6)).clamp(0.0, 1.0);
    mtf_curve(c_norm, m).clamp(0.0, 1.0)
}

/// Revierte el estirado analítico MTF a espacio lineal restaurando sombras recortadas.
#[inline(always)]
fn mtf_inverse_pixel(val: f32, ch_orig: f32, bp: f32, m: f32) -> f32 {
    let m_inv = 1.0 - m;
    let s_norm = mtf_curve(val, m_inv);
    let s_unnorm = s_norm * (1.0 - bp) + bp;
    let s_restored = if ch_orig <= bp { ch_orig } else { s_unnorm };
    s_restored.clamp(0.0, 1.0)
}

/// Prepara las baldosas y parámetros MTF de una imagen para inferencia con StarNet v2.
/// Devuelve (tiles_4d, coords, bps, ms).
type StarnetCoords = Vec<(usize, usize, usize, usize)>;

fn compute_starnet_grid_and_mtf(
    img_view: numpy::ndarray::ArrayView3<'_, f32>,
    tile_size: usize,
    stride: usize,
    is_linear: bool,
    target_bg: f32,
    shadows_factor: f32,
) -> PyResult<(StarnetCoords, Vec<f32>, Vec<f32>, usize, usize)> {
    let shape = img_view.shape();
    if shape.len() != 3 || shape[2] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img debe tener forma (H, W, 3)",
        ));
    }
    let (h, w) = (shape[0], shape[1]);
    if h == 0 || w == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Las dimensiones de la imagen deben ser mayores que 0",
        ));
    }

    let actual_tile_size = tile_size.max(32);
    let actual_stride = stride.clamp(16, actual_tile_size.saturating_sub(16)).max(1);
    let border = (actual_tile_size - actual_stride) / 2;

    let mut y_steps = Vec::new();
    let mut y = 0;
    while y < h {
        y_steps.push(y);
        y += actual_stride;
    }
    let mut x_steps = Vec::new();
    let mut x = 0;
    while x < w {
        x_steps.push(x);
        x += actual_stride;
    }

    let mut coords = Vec::with_capacity(y_steps.len() * x_steps.len());
    for &cy in &y_steps {
        let h_chunk = actual_stride.min(h - cy);
        for &cx in &x_steps {
            let w_chunk = actual_stride.min(w - cx);
            coords.push((cy, cx, h_chunk, w_chunk));
        }
    }

    let mut bps = vec![0.0f32; 3];
    let mut ms = vec![0.5f32; 3];
    if is_linear {
        for c in 0..3 {
            let mut sample = Vec::with_capacity((h / 4 + 1) * (w / 4 + 1));
            for sy in (0..h).step_by(4) {
                for sx in (0..w).step_by(4) {
                    sample.push(unsafe { *img_view.uget([sy, sx, c]) });
                }
            }
            let (bp, m) = calc_channel_mtf(&mut sample, target_bg, shadows_factor);
            bps[c] = bp;
            ms[c] = m;
        }
    }

    Ok((coords, bps, ms, actual_tile_size, border))
}

fn extract_starnet_coords_batch(
    py: Python<'_>,
    img_view: numpy::ndarray::ArrayView3<'_, f32>,
    coords_slice: &[(usize, usize, usize, usize)],
    actual_tile_size: usize,
    border: usize,
    is_linear: bool,
    bps: &[f32],
    ms: &[f32],
) -> Vec<f32> {
    let shape = img_view.shape();
    let (h, w) = (shape[0], shape[1]);
    let mut tiles_data = vec![0.0f32; coords_slice.len() * actual_tile_size * actual_tile_size * 3];

    py.allow_threads(|| {
        tiles_data
            .par_chunks_exact_mut(actual_tile_size * actual_tile_size * 3)
            .enumerate()
            .for_each(|(t_idx, patch_buf)| {
                let (cy, cx, _, _) = coords_slice[t_idx];
                for ty in 0..actual_tile_size {
                    let py_pos = (cy as isize) - (border as isize) + (ty as isize);
                    let src_y = reflect_border(py_pos, h);
                    for tx in 0..actual_tile_size {
                        let px_pos = (cx as isize) - (border as isize) + (tx as isize);
                        let src_x = reflect_border(px_pos, w);
                        let patch_offset = (ty * actual_tile_size + tx) * 3;
                        for c in 0..3 {
                            let mut val = unsafe { *img_view.uget([src_y, src_x, c]) };
                            if is_linear {
                                val = mtf_stretch_pixel(val, bps[c], ms[c]);
                            }
                            patch_buf[patch_offset + c] = val;
                        }
                    }
                }
            });
    });

    tiles_data
}

#[pyfunction]
#[pyo3(signature = (img, tile_size=512, stride=384, is_linear=true, target_bg=0.25, shadows_factor=-2.80))]
pub fn prepare_starnet_tiles_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    tile_size: usize,
    stride: usize,
    is_linear: bool,
    target_bg: f32,
    shadows_factor: f32,
) -> PyResult<(
    Bound<'py, PyArray4<f32>>,
    Vec<(usize, usize, usize, usize)>,
    Vec<f32>,
    Vec<f32>,
)> {
    let img_view = img.as_array();
    let (coords, bps, ms, actual_tile_size, border) = compute_starnet_grid_and_mtf(
        img_view,
        tile_size,
        stride,
        is_linear,
        target_bg,
        shadows_factor,
    )?;

    let total_tiles = coords.len();
    let tiles_data = extract_starnet_coords_batch(
        py,
        img_view,
        &coords,
        actual_tile_size,
        border,
        is_linear,
        &bps,
        &ms,
    );

    let arr = Array4::from_shape_vec(
        (total_tiles, actual_tile_size, actual_tile_size, 3),
        tiles_data,
    )
    .map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error creando Array4: {:?}", e))
    })?;

    Ok((arr.into_pyarray(py), coords, bps, ms))
}

/// Calcula la rejilla de coordenadas y los parámetros MTF globales sin reservar el tensor 4D completo.
#[pyfunction]
#[pyo3(signature = (img, tile_size=512, stride=384, is_linear=true, target_bg=0.25, shadows_factor=-2.80))]
pub fn prepare_starnet_stream_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    tile_size: usize,
    stride: usize,
    is_linear: bool,
    target_bg: f32,
    shadows_factor: f32,
) -> PyResult<(StarnetCoords, Vec<f32>, Vec<f32>)> {
    let img_view = img.as_array();
    let (coords, bps, ms, _, _) = py.allow_threads(|| {
        compute_starnet_grid_and_mtf(
            img_view,
            tile_size,
            stride,
            is_linear,
            target_bg,
            shadows_factor,
        )
    })?;
    Ok((coords, bps, ms))
}

/// Extrae y aplica MTF únicamente al sub-lote de teselas indicado para streaming con baja RAM.
#[pyfunction]
#[pyo3(signature = (img, coords_batch, tile_size=512, stride=384, is_linear=true, bps=None, ms=None))]
pub fn extract_starnet_tile_batch_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    coords_batch: StarnetCoords,
    tile_size: usize,
    stride: usize,
    is_linear: bool,
    bps: Option<Vec<f32>>,
    ms: Option<Vec<f32>>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let img_view = img.as_array();
    let shape = img_view.shape();
    if shape.len() != 3 || shape[2] != 3 || shape[0] == 0 || shape[1] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "img debe tener forma no vacía (H, W, 3)",
        ));
    }
    let actual_tile_size = tile_size.max(32);
    let actual_stride = stride.clamp(16, actual_tile_size.saturating_sub(16)).max(1);
    let border = (actual_tile_size - actual_stride) / 2;
    let bps_vec = bps.unwrap_or_else(|| vec![0.0; 3]);
    let ms_vec = ms.unwrap_or_else(|| vec![0.5; 3]);
    if bps_vec.len() < 3 || ms_vec.len() < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "bps y ms deben tener al menos 3 elementos",
        ));
    }

    let tiles_data = extract_starnet_coords_batch(
        py,
        img_view,
        &coords_batch,
        actual_tile_size,
        border,
        is_linear,
        &bps_vec,
        &ms_vec,
    );

    let arr = Array4::from_shape_vec(
        (coords_batch.len(), actual_tile_size, actual_tile_size, 3),
        tiles_data,
    )
    .map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error creando Array4: {:?}", e))
    })?;
    Ok(arr.into_pyarray(py))
}

/// Escribe un lote de teselas inferidas directamente en out_img (H, W, 3) revirtiendo MTF sin copias globales.
#[pyfunction]
#[pyo3(signature = (out_img, tiles_batch, coords_batch, tile_size=512, stride=384, is_linear=true, bps=None, ms=None, orig_img=None))]
pub fn write_starnet_tile_batch_inplace_rs<'py>(
    py: Python<'py>,
    mut out_img: PyReadwriteArray3<'py, f32>,
    tiles_batch: PyReadonlyArray4<'py, f32>,
    coords_batch: StarnetCoords,
    tile_size: usize,
    stride: usize,
    is_linear: bool,
    bps: Option<Vec<f32>>,
    ms: Option<Vec<f32>>,
    orig_img: Option<PyReadonlyArray3<'py, f32>>,
) -> PyResult<()> {
    let mut out_view = out_img.as_array_mut();
    let tiles_view = tiles_batch.as_array();
    let orig_view = orig_img.as_ref().map(|o| o.as_array());

    let out_shape = out_view.shape();
    if out_shape.len() != 3 || out_shape[2] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "out_img debe tener forma (H, W, 3)",
        ));
    }
    let (orig_h, orig_w) = (out_shape[0], out_shape[1]);

    if tiles_view.shape()[0] != coords_batch.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Número de baldosas ({}) no coincide con coordenadas ({})",
            tiles_view.shape()[0],
            coords_batch.len()
        )));
    }

    let actual_tile_size = tile_size.max(32);
    let actual_stride = stride.max(1);
    let border = (actual_tile_size.saturating_sub(actual_stride)) / 2;

    let tiles_shape = tiles_view.shape();
    if tiles_shape[3] < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "tiles_batch debe tener 3 canales, recibido {:?}",
            tiles_shape
        )));
    }
    if let Some(ref ov) = orig_view {
        let os = ov.shape();
        if os[0] < orig_h || os[1] < orig_w || os[2] < 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "orig_img {:?} es demasiado pequeño para out_img ({}, {}, 3)",
                os, orig_h, orig_w
            )));
        }
    }
    for &(_y, _x, h_chunk, w_chunk) in &coords_batch {
        if border + h_chunk > tiles_shape[1] || border + w_chunk > tiles_shape[2] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Chunk ({}, {}) con border={} excede tiles_batch {:?}",
                h_chunk, w_chunk, border, tiles_shape
            )));
        }
    }

    let have_mtf = is_linear && bps.is_some() && ms.is_some();
    let bps_vec = bps.unwrap_or_else(|| vec![0.0; 3]);
    let ms_vec = ms.unwrap_or_else(|| vec![0.5; 3]);
    if have_mtf && (bps_vec.len() < 3 || ms_vec.len() < 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "bps y ms deben tener al menos 3 elementos",
        ));
    }

    py.allow_threads(|| {
        for (t_idx, &(y, x, h_chunk, w_chunk)) in coords_batch.iter().enumerate() {
            for dy in 0..h_chunk {
                let iy = y + dy;
                if iy >= orig_h {
                    continue;
                }
                let ty = border + dy;
                for dx in 0..w_chunk {
                    let ix = x + dx;
                    if ix >= orig_w {
                        continue;
                    }
                    let tx = border + dx;
                    for c in 0..3 {
                        let mut val = unsafe { *tiles_view.uget([t_idx, ty, tx, c]) };
                        if have_mtf {
                            let ch_orig = match orig_view {
                                Some(ref ov) => unsafe { *ov.uget([iy, ix, c]) },
                                None => f32::INFINITY,
                            };
                            val = mtf_inverse_pixel(val, ch_orig, bps_vec[c], ms_vec[c]);
                        } else {
                            val = val.clamp(0.0, 1.0);
                        }
                        unsafe {
                            *out_view.uget_mut([iy, ix, c]) = val;
                        }
                    }
                }
            }
        }
    });

    Ok(())
}

enum TileAccessor<'a> {
    Array4D(numpy::ndarray::ArrayView4<'a, f32>),
    List3D(Vec<numpy::ndarray::ArrayView3<'a, f32>>),
}

impl<'a> TileAccessor<'a> {
    #[inline(always)]
    fn get(&self, t_idx: usize, ty: usize, tx: usize, c: usize) -> f32 {
        match self {
            TileAccessor::Array4D(arr) => unsafe { *arr.uget([t_idx, ty, tx, c]) },
            TileAccessor::List3D(list) => unsafe { *list[t_idx].uget([ty, tx, c]) },
        }
    }

    fn len(&self) -> usize {
        match self {
            TileAccessor::Array4D(arr) => arr.shape()[0],
            TileAccessor::List3D(list) => list.len(),
        }
    }
}

/// Recompone la imagen a partir de las baldosas inferidas por StarNet, revirtiendo el estirado MTF si es lineal.
/// Admite tanto reconstrucción Center-Crop (use_hann=false) como mezcla suave Hann (use_hann=true).
#[pyfunction]
#[pyo3(signature = (tiles, coords, orig_h, orig_w, stride=384, tile_size=512, is_linear=true, bps=None, ms=None, orig_img=None, use_hann=false))]
pub fn assemble_starnet_tiles_rs<'py>(
    py: Python<'py>,
    tiles: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyAny>,
    orig_h: usize,
    orig_w: usize,
    stride: usize,
    tile_size: usize,
    is_linear: bool,
    bps: Option<Vec<f32>>,
    ms: Option<Vec<f32>>,
    orig_img: Option<PyReadonlyArray3<'py, f32>>,
    use_hann: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if orig_h == 0 || orig_w == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "orig_h y orig_w deben ser mayores que 0",
        ));
    }

    // Parsear coordenadas (soporta tuplas de 2 o 4 elementos)
    let mut parsed_coords = Vec::new();
    for item in coords.try_iter()? {
        let item = item?;
        if let Ok((y, x, hc, wc)) = item.extract::<(usize, usize, usize, usize)>() {
            parsed_coords.push((y, x, hc, wc));
        } else if let Ok((y, x)) = item.extract::<(usize, usize)>() {
            let hc = stride.min(orig_h.saturating_sub(y));
            let wc = stride.min(orig_w.saturating_sub(x));
            parsed_coords.push((y, x, hc, wc));
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cada coordenada debe ser una tupla de 2 o 4 elementos",
            ));
        }
    }

    // Extraer tiles (soporta 4D o lista de 3D)
    let maybe_arr4 = tiles.extract::<PyReadonlyArray4<'py, f32>>().ok();
    let maybe_list3 = if maybe_arr4.is_none() {
        tiles.extract::<Vec<PyReadonlyArray3<'py, f32>>>().ok()
    } else {
        None
    };

    let tiles_accessor = if let Some(ref arr4) = maybe_arr4 {
        TileAccessor::Array4D(arr4.as_array())
    } else if let Some(ref list3) = maybe_list3 {
        let views: Vec<_> = list3.iter().map(|t| t.as_array()).collect();
        TileAccessor::List3D(views)
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "tiles debe ser un ndarray 4D (N, H, W, 3) o una lista de ndarrays 3D (H, W, 3)",
        ));
    };

    if tiles_accessor.len() != parsed_coords.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Número de baldosas ({}) no coincide con el número de coordenadas ({})",
            tiles_accessor.len(),
            parsed_coords.len()
        )));
    }

    let actual_tile_size = tile_size.max(32);
    let actual_stride = stride.max(1);
    let border = (actual_tile_size.saturating_sub(actual_stride)) / 2;

    let have_mtf = is_linear && bps.is_some() && ms.is_some();
    let bps_vec = bps.unwrap_or_else(|| vec![0.0; 3]);
    let ms_vec = ms.unwrap_or_else(|| vec![0.5; 3]);

    let orig_vec: Option<Vec<f32>> = orig_img.as_ref().map(|o| {
        if let Ok(slice) = o.as_slice() {
            slice.to_vec()
        } else {
            o.as_array().iter().copied().collect()
        }
    });
    let orig_slice = orig_vec.as_deref();

    let mut out_img = vec![0.0f32; orig_h * orig_w * 3];

    if use_hann {
        // Modo Hann 2D: Acumulación con pesos suaves
        let y_w: Vec<f32> = (0..actual_tile_size)
            .map(|y| {
                let s = ((std::f32::consts::PI * (y as f32 + 0.5)) / (actual_tile_size as f32)).sin();
                s * s
            })
            .collect();
        let x_w: Vec<f32> = (0..actual_tile_size)
            .map(|x| {
                let s = ((std::f32::consts::PI * (x as f32 + 0.5)) / (actual_tile_size as f32)).sin();
                s * s
            })
            .collect();

        let mut acc_img = vec![0.0f32; orig_h * orig_w * 3];
        let mut acc_weights = vec![0.0f32; orig_h * orig_w];

        for (t_idx, &(y, x, _, _)) in parsed_coords.iter().enumerate() {
            for ty in 0..actual_tile_size {
                let iy = y as isize + ty as isize - border as isize;
                if iy < 0 || iy >= orig_h as isize {
                    continue;
                }
                let iy = iy as usize;
                let yw = y_w[ty];
                for tx in 0..actual_tile_size {
                    let ix = x as isize + tx as isize - border as isize;
                    if ix < 0 || ix >= orig_w as isize {
                        continue;
                    }
                    let ix = ix as usize;
                    let w = yw * x_w[tx];
                    let img_idx = (iy * orig_w + ix) * 3;
                    for c in 0..3 {
                        let val = tiles_accessor.get(t_idx, ty, tx, c);
                        acc_img[img_idx + c] += val * w;
                    }
                    acc_weights[iy * orig_w + ix] += w;
                }
            }
        }

        py.allow_threads(|| {
            out_img
                .par_chunks_exact_mut(orig_w * 3)
                .enumerate()
                .for_each(|(y, row)| {
                    for x in 0..orig_w {
                        let weight = acc_weights[y * orig_w + x];
                        let inv_w = if weight > 1e-12 { 1.0 / weight } else { 0.0 };
                        let px_offset = x * 3;
                        for c in 0..3 {
                            let mut val = acc_img[(y * orig_w + x) * 3 + c] * inv_w;
                            if have_mtf {
                                let ch_orig = if let Some(slice) = orig_slice {
                                    slice[(y * orig_w + x) * 3 + c]
                                } else {
                                    f32::INFINITY
                                };
                                val = mtf_inverse_pixel(val, ch_orig, bps_vec[c], ms_vec[c]);
                            } else {
                                val = val.clamp(0.0, 1.0);
                            }
                            row[px_offset + c] = val;
                        }
                    }
                });
        });
    } else {
        // Modo Center-Crop: Descarte de márgenes inestables
        for (t_idx, &(y, x, h_chunk, w_chunk)) in parsed_coords.iter().enumerate() {
            for dy in 0..h_chunk {
                let iy = y + dy;
                if iy >= orig_h {
                    continue;
                }
                let ty = border + dy;
                let row_offset = (iy * orig_w + x) * 3;
                for dx in 0..w_chunk {
                    let ix = x + dx;
                    if ix >= orig_w {
                        continue;
                    }
                    let tx = border + dx;
                    let px_offset = row_offset + dx * 3;
                    for c in 0..3 {
                        out_img[px_offset + c] = tiles_accessor.get(t_idx, ty, tx, c);
                    }
                }
            }
        }

        py.allow_threads(|| {
            out_img
                .par_chunks_exact_mut(orig_w * 3)
                .enumerate()
                .for_each(|(y, row)| {
                    for x in 0..orig_w {
                        let px_offset = x * 3;
                        for c in 0..3 {
                            let mut val = row[px_offset + c];
                            if have_mtf {
                                let ch_orig = if let Some(slice) = orig_slice {
                                    slice[(y * orig_w + x) * 3 + c]
                                } else {
                                    f32::INFINITY
                                };
                                val = mtf_inverse_pixel(val, ch_orig, bps_vec[c], ms_vec[c]);
                            } else {
                                val = val.clamp(0.0, 1.0);
                            }
                            row[px_offset + c] = val;
                        }
                    }
                });
        });
    }

    let arr = Array3::from_shape_vec((orig_h, orig_w, 3), out_img).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error creando Array3: {:?}", e))
    })?;
    Ok(arr.into_pyarray(py))
}

/// Aproximación gaussiana O(1) por píxel mediante 3 pasadas de filtro de caja sobre SAT.
#[pyfunction]
pub fn gaussian_approx_box3_rs<'py>(
    py: Python<'py>,
    input: numpy::PyReadonlyArray2<'py, f32>,
    sigma: f32,
) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    let view = input.as_array();
    let (h, w) = view.dim();
    if h == 0 || w == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("input cannot be empty"));
    }
    let in_slice = input
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("input must be C-contiguous"))?;

    let out_vec = py.allow_threads(|| {
        if sigma <= 0.5 {
            return in_slice.to_vec();
        }
        let w_ideal = (4.0 * sigma * sigma + 1.0).sqrt();
        let mut wl = w_ideal.floor() as usize;
        if wl % 2 == 0 {
            wl = wl.saturating_sub(1);
        }
        let r = ((wl.max(3)) - 1) / 2;
        let h_pad = h + 2 * r;
        let w_pad = w + 2 * r;
        let inv_area = 1.0f32 / (((2 * r + 1) * (2 * r + 1)) as f32);

        let mut buf_a = in_slice.to_vec();
        let mut buf_b = vec![0.0f32; h * w];
        let mut sat = vec![0.0f64; (h_pad + 1) * (w_pad + 1)];

        for _ in 0..3 {
            build_sat_reflected(&buf_a, h, w, r, h_pad, w_pad, &mut sat);
            query_box_filter(&sat, w_pad, h, w, r, inv_area, &mut buf_b);
            std::mem::swap(&mut buf_a, &mut buf_b);
        }
        buf_a
    });

    Ok(numpy::ndarray::Array2::from_shape_vec((h, w), out_vec).unwrap().into_pyarray(py))
}

#[inline(always)]
fn rgb_to_ycrcb_cv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cr = (r - y) * 0.713 + 0.5;
    let cb = (b - y) * 0.564 + 0.5;
    (y, cr, cb)
}

#[inline(always)]
fn ycrcb_to_rgb_cv(y: f32, cr: f32, cb: f32) -> (f32, f32, f32) {
    let cr_d = cr - 0.5;
    let cb_d = cb - 0.5;
    let r = y + 1.403 * cr_d;
    let g = y - 0.714 * cr_d - 0.344 * cb_d;
    let b = y + 1.773 * cb_d;
    (r, g, b)
}

#[inline(always)]
fn mtf_forward_scalar(x: f32, m: f32) -> f32 {
    if (m - 0.5).abs() < 1e-4 {
        return x;
    }
    let mut denom = (2.0 * m - 1.0) * x - m;
    if denom.abs() < 1e-7 {
        denom = if denom < 0.0 { -1e-7 } else { 1e-7 };
    }
    (((m - 1.0) * x) / denom).clamp(0.0, 1.0)
}

#[inline(always)]
fn mtf_inverse_scalar(y: f32, m: f32) -> f32 {
    if (m - 0.5).abs() < 1e-4 {
        return y;
    }
    let mut denom = (2.0 * m - 1.0) * y - (m - 1.0);
    if denom.abs() < 1e-7 {
        denom = if denom < 0.0 { -1e-7 } else { 1e-7 };
    }
    ((m * y) / denom).clamp(0.0, 1.0)
}

/// Pre-normalización + MTF directo en una única pasada paralela (sin buffers temporales intermedios).
#[pyfunction]
pub fn nafnet_pre_mtf_rs<'py>(
    py: Python<'py>,
    base: PyReadonlyArray3<'py, f32>,
    s_bp: f32,
    m_param: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let view = base.as_array();
    let (h, w, c) = view.dim();
    if h == 0 || w == 0 || c != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("base must be non-empty (H, W, 3)"));
    }
    let src = base
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("base must be C-contiguous"))?;

    let out_vec = py.allow_threads(|| {
        let denom = (1.0 - s_bp).max(1e-6);
        let inv_denom = 1.0 / denom;
        let mut out = vec![0.0f32; h * w * 3];
        out.par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &src[y * w * 3..(y + 1) * w * 3];
                for i in 0..(w * 3) {
                    let x = ((src_row[i] - s_bp) * inv_denom).clamp(0.0, 1.0);
                    dst_row[i] = mtf_forward_scalar(x, m_param);
                }
            });
        out
    });

    let arr = Array3::from_shape_vec((h, w, 3), out_vec).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Error creando Array3: {:?}", e))
    })?;
    Ok(arr.into_pyarray(py))
}

/// Fusión multiescala YCrCb in-place (Y de 1.0x + Cr/Cb bilineales de 0.5x), cero buffers full-res extra.
#[pyfunction]
pub fn nafnet_fuse_ycrcb_inplace_rs<'py>(
    py: Python<'py>,
    out_1x: Bound<'py, PyArray3<f32>>,
    out_05x_small: PyReadonlyArray3<'py, f32>,
    chroma_strength: f32,
) -> PyResult<()> {
    let mut rw_1x = out_1x.readwrite();
    let (h, w, c) = rw_1x.as_array().dim();
    let (hs, ws, cs) = out_05x_small.as_array().dim();
    if h == 0 || w == 0 || c != 3 || hs == 0 || ws == 0 || cs != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("inputs must be non-empty (H, W, 3)"));
    }
    let slice_1x = rw_1x
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("out_1x must be C-contiguous"))?;
    let slice_05x = out_05x_small
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("out_05x_small must be C-contiguous"))?;

    let blend_c = chroma_strength.clamp(0.0, 1.0);
    let inv_blend_c = 1.0 - blend_c;

    py.allow_threads(|| {
        let sy_scale = (hs as f32) / (h as f32);
        let sx_scale = (ws as f32) / (w as f32);
        let max_y = (hs - 1) as f32;
        let max_x = (ws - 1) as f32;

        slice_1x
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let fy = (((y as f32) + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(hs - 1);
                let wy = fy - (y0 as f32);
                let wy0 = 1.0 - wy;
                let row0 = y0 * ws * 3;
                let row1 = y1 * ws * 3;

                for x in 0..w {
                    let fx = (((x as f32) + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(ws - 1);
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

                    let r05 = slice_05x[i00] * w00 + slice_05x[i01] * w01 + slice_05x[i10] * w10 + slice_05x[i11] * w11;
                    let g05 = slice_05x[i00 + 1] * w00 + slice_05x[i01 + 1] * w01 + slice_05x[i10 + 1] * w10 + slice_05x[i11 + 1] * w11;
                    let b05 = slice_05x[i00 + 2] * w00 + slice_05x[i01 + 2] * w01 + slice_05x[i10 + 2] * w10 + slice_05x[i11 + 2] * w11;

                    let px = x * 3;
                    let (y1x, cr1x, cb1x) = rgb_to_ycrcb_cv(row[px], row[px + 1], row[px + 2]);
                    let (_, cr05, cb05) = rgb_to_ycrcb_cv(r05, g05, b05);

                    let cr = cr1x * inv_blend_c + cr05 * blend_c;
                    let cb = cb1x * inv_blend_c + cb05 * blend_c;
                    let (ro, go, bo) = ycrcb_to_rgb_cv(y1x, cr, cb);
                    row[px] = ro;
                    row[px + 1] = go;
                    row[px + 2] = bo;
                }
            });
    });

    Ok(())
}

/// Post-procesado fusionado in-place para NAFNet: mezcla residual + sky_mask + detail_recovery + inv-MTF + restauración de suelo.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (clean_stretched, base_stretched, base=None, sky_mask=None, strength=1.0, gf=0.45, is_mtf_applied=false, s_bp=0.0, m_param=0.5, d_hf_protected=None))]
pub fn nafnet_postprocess_inplace_rs<'py>(
    py: Python<'py>,
    clean_stretched: Bound<'py, PyArray3<f32>>,
    base_stretched: PyReadonlyArray3<'py, f32>,
    base: Option<PyReadonlyArray3<'py, f32>>,
    sky_mask: Option<numpy::PyReadonlyArray2<'py, f32>>,
    strength: f32,
    gf: f32,
    is_mtf_applied: bool,
    s_bp: f32,
    m_param: f32,
    d_hf_protected: Option<numpy::PyReadonlyArray2<'py, f32>>,
) -> PyResult<()> {
    let mut rw_clean = clean_stretched.readwrite();
    let (h, w, c) = rw_clean.as_array().dim();
    if h == 0 || w == 0 || c != 3 || base_stretched.as_array().dim() != (h, w, 3) {
        return Err(pyo3::exceptions::PyValueError::new_err("clean_stretched and base_stretched must match (H, W, 3)"));
    }
    let clean_slice = rw_clean
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("clean_stretched must be C-contiguous"))?;
    let base_s_slice = base_stretched
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("base_stretched must be C-contiguous"))?;

    let base_slice = match base {
        Some(ref b) => {
            if b.as_array().dim() != (h, w, 3) {
                return Err(pyo3::exceptions::PyValueError::new_err("base shape mismatch"));
            }
            Some(b.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("base must be C-contiguous"))?)
        }
        None => None,
    };
    let mask_slice = match sky_mask {
        Some(ref m) => {
            if m.as_array().dim() != (h, w) {
                return Err(pyo3::exceptions::PyValueError::new_err("sky_mask shape mismatch"));
            }
            Some(m.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("sky_mask must be C-contiguous"))?)
        }
        None => None,
    };
    let hf_slice = match d_hf_protected {
        Some(ref hf) => {
            if hf.as_array().dim() != (h, w) {
                return Err(pyo3::exceptions::PyValueError::new_err("d_hf_protected shape mismatch"));
            }
            Some(hf.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("d_hf_protected must be C-contiguous"))?)
        }
        None => None,
    };

    let restore_ground = mask_slice.is_some() && gf <= 1e-4 && base_slice.is_some();
    let one_minus_bp = 1.0 - s_bp;

    py.allow_threads(|| {
        clean_slice
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let row_px = y * w;
                let row_rgb = row_px * 3;
                for x in 0..w {
                    let px_idx = row_px + x;
                    let rgb_idx = x * 3;

                    if restore_ground {
                        let sm = mask_slice.unwrap()[px_idx];
                        if sm <= 1e-4 {
                            let b_sl = base_slice.unwrap();
                            row[rgb_idx] = b_sl[row_rgb + rgb_idx];
                            row[rgb_idx + 1] = b_sl[row_rgb + rgb_idx + 1];
                            row[rgb_idx + 2] = b_sl[row_rgb + rgb_idx + 2];
                            continue;
                        }
                    }

                    let eff = match mask_slice {
                        Some(ms) => strength * (gf + (1.0 - gf) * ms[px_idx]),
                        None => strength,
                    };

                    let br = base_s_slice[row_rgb + rgb_idx];
                    let bg = base_s_slice[row_rgb + rgb_idx + 1];
                    let bb = base_s_slice[row_rgb + rgb_idx + 2];

                    let mut r = (br - eff * (br - row[rgb_idx])).clamp(0.0, 1.0);
                    let mut g = (bg - eff * (bg - row[rgb_idx + 1])).clamp(0.0, 1.0);
                    let mut b = (bb - eff * (bb - row[rgb_idx + 2])).clamp(0.0, 1.0);

                    if let Some(hfs) = hf_slice {
                        let d_hf = hfs[px_idx];
                        if d_hf != 0.0 {
                            let (yv, cr, cb) = rgb_to_ycrcb_cv(r, g, b);
                            let (r2, g2, b2) = ycrcb_to_rgb_cv((yv + d_hf).clamp(0.0, 1.0), cr, cb);
                            r = r2;
                            g = g2;
                            b = b2;
                        }
                    }

                    if is_mtf_applied {
                        r = (mtf_inverse_scalar(r, m_param) * one_minus_bp + s_bp).clamp(0.0, 1.0);
                        g = (mtf_inverse_scalar(g, m_param) * one_minus_bp + s_bp).clamp(0.0, 1.0);
                        b = (mtf_inverse_scalar(b, m_param) * one_minus_bp + s_bp).clamp(0.0, 1.0);
                    }

                    row[rgb_idx] = r;
                    row[rgb_idx + 1] = g;
                    row[rgb_idx + 2] = b;
                }
            });
    });

    Ok(())
}
