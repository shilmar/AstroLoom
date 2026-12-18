use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray2, PyReadwriteArray3,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

// ============================================================================
// ÁRBOL K-D 4D NATIVO EN RUST (Búsqueda de Asterismos en Microsegundos)
// ============================================================================

struct KdNode4D {
    point: [f32; 4],
    index: usize,
    left: Option<Box<KdNode4D>>,
    right: Option<Box<KdNode4D>>,
}

struct KdTree4D {
    root: Option<Box<KdNode4D>>,
}

impl KdTree4D {
    fn new(points: &[[f32; 4]]) -> Self {
        let mut indices: Vec<usize> = (0..points.len()).collect();
        let root = Self::build(&mut indices, points, 0);
        Self { root }
    }

    fn build(indices: &mut [usize], points: &[[f32; 4]], depth: usize) -> Option<Box<KdNode4D>> {
        if indices.is_empty() {
            return None;
        }
        let axis = depth % 4;
        let mid = indices.len() / 2;
        indices.select_nth_unstable_by(mid, |&a, &b| {
            points[a][axis].total_cmp(&points[b][axis])
        });
        let idx = indices[mid];
        let (left_indices, right_with_mid) = indices.split_at_mut(mid);
        let right_indices = &mut right_with_mid[1..];

        Some(Box::new(KdNode4D {
            point: points[idx],
            index: idx,
            left: Self::build(left_indices, points, depth + 1),
            right: Self::build(right_indices, points, depth + 1),
        }))
    }

    fn query_ball(&self, target: &[f32; 4], r_sq: f32, depth: usize, results: &mut Vec<usize>) {
        Self::search_ball(&self.root, target, r_sq, depth, results);
    }

    fn search_ball(
        node: &Option<Box<KdNode4D>>,
        target: &[f32; 4],
        r_sq: f32,
        depth: usize,
        results: &mut Vec<usize>,
    ) {
        if let Some(n) = node {
            let axis = depth % 4;
            let mut d_sq = 0.0f32;
            for i in 0..4 {
                let diff = n.point[i] - target[i];
                d_sq += diff * diff;
            }
            if d_sq <= r_sq {
                results.push(n.index);
            }
            let diff_axis = target[axis] - n.point[axis];
            let (first, second) = if diff_axis < 0.0 {
                (&n.left, &n.right)
            } else {
                (&n.right, &n.left)
            };
            Self::search_ball(first, target, r_sq, depth + 1, results);
            if diff_axis * diff_axis <= r_sq {
                Self::search_ball(second, target, r_sq, depth + 1, results);
            }
        }
    }
}

// ============================================================================
// CONSTRUCCIÓN Y EMPAREJAMIENTO DE ASTERISMOS ESTELARES (core/panorama.py)
// ============================================================================

#[pyfunction]
#[pyo3(signature = (pts, k_neighbors=6))]
pub fn build_star_asterisms_rs<'py>(
    py: Python<'py>,
    pts: PyReadonlyArray2<'py, f32>,
    k_neighbors: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<i32>>)> {
    let pts_view = pts.as_array();
    let n = pts_view.nrows();

    if n < 4 {
        let empty_feats = Array2::<f32>::zeros((0, 4));
        let empty_quads = Array2::<i32>::zeros((0, 4));
        return Ok((empty_feats.into_pyarray(py), empty_quads.into_pyarray(py)));
    }

    let (feats_vec, quads_vec) = py.allow_threads(|| {
        let pts_coords: Vec<[f32; 2]> = (0..n).map(|i| [pts_view[[i, 0]], pts_view[[i, 1]]]).collect();

        // Para cada estrella i, encontrar sus k_neighbors vecinos más cercanos por distancia euclídea
        let mut all_nbrs: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut dist_buf: Vec<(f32, usize)> = Vec::with_capacity(n);

        for i in 0..n {
            dist_buf.clear();
            let pi = pts_coords[i];
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = pts_coords[j][0] - pi[0];
                let dy = pts_coords[j][1] - pi[1];
                dist_buf.push((dx * dx + dy * dy, j));
            }
            dist_buf.sort_by(|a, b| a.0.total_cmp(&b.0));
            let k_actual = k_neighbors.min(dist_buf.len());
            let nbrs: Vec<usize> = dist_buf[..k_actual].iter().map(|&(_, j)| j).collect();
            all_nbrs.push(nbrs);
        }

        let mut seen = HashSet::<[usize; 4]>::new();
        let mut feats = Vec::new();
        let mut quads = Vec::new();

        for i in 0..n {
            let nbrs = &all_nbrs[i];
            let len_nbrs = nbrs.len();
            for a in 0..len_nbrs {
                for b in (a + 1)..len_nbrs {
                    for c in (b + 1)..len_nbrs {
                        let mut q_indices = [i, nbrs[a], nbrs[b], nbrs[c]];
                        q_indices.sort_unstable();

                        if !seen.insert(q_indices) {
                            continue;
                        }

                        let q_pts = [
                            pts_coords[q_indices[0]],
                            pts_coords[q_indices[1]],
                            pts_coords[q_indices[2]],
                            pts_coords[q_indices[3]],
                        ];

                        let mut max_d = -1.0f32;
                        let mut best_pair = (0usize, 1usize);
                        for p_i in 0..4 {
                            for p_j in (p_i + 1)..4 {
                                let dx = q_pts[p_i][0] - q_pts[p_j][0];
                                let dy = q_pts[p_i][1] - q_pts[p_j][1];
                                let d = (dx * dx + dy * dy).sqrt();
                                if d > max_d {
                                    max_d = d;
                                    best_pair = (p_i, p_j);
                                }
                            }
                        }

                        let (mut i_a, mut i_b) = best_pair;
                        let other: Vec<usize> = (0..4).filter(|&idx| idx != i_a && idx != i_b).collect();
                        let (mut i_c, mut i_d) = (other[0], other[1]);

                        let mut v_a = q_pts[i_a];
                        let mut v_b = q_pts[i_b];
                        let v_c = q_pts[i_c];
                        let v_d = q_pts[i_d];

                        // Orientación positiva de C respecto a la línea AB
                        let cross = (v_b[0] - v_a[0]) * (v_c[1] - v_a[1]) - (v_b[1] - v_a[1]) * (v_c[0] - v_a[0]);
                        if cross < 0.0 {
                            std::mem::swap(&mut v_a, &mut v_b);
                            std::mem::swap(&mut i_a, &mut i_b);
                        }

                        let dx = v_b[0] - v_a[0];
                        let dy = v_b[1] - v_a[1];
                        let l = dx.hypot(dy);
                        if l < 5.0 {
                            continue;
                        }

                        let cos_th = dx / l;
                        let sin_th = dy / l;

                        let rx_c = (v_c[0] - v_a[0]) / l;
                        let ry_c = (v_c[1] - v_a[1]) / l;
                        let mut x_c = rx_c * cos_th + ry_c * sin_th;
                        let mut y_c = -rx_c * sin_th + ry_c * cos_th;

                        let rx_d = (v_d[0] - v_a[0]) / l;
                        let ry_d = (v_d[1] - v_a[1]) / l;
                        let mut x_d = rx_d * cos_th + ry_d * sin_th;
                        let mut y_d = -rx_d * sin_th + ry_d * cos_th;

                        if x_c > x_d || ((x_c - x_d).abs() < 1e-4 && y_c > y_d) {
                            std::mem::swap(&mut x_c, &mut x_d);
                            std::mem::swap(&mut y_c, &mut y_d);
                            std::mem::swap(&mut i_c, &mut i_d);
                        }

                        feats.push([x_c, y_c, x_d, y_d]);
                        quads.push([
                            q_indices[i_a] as i32,
                            q_indices[i_b] as i32,
                            q_indices[i_c] as i32,
                            q_indices[i_d] as i32,
                        ]);
                    }
                }
            }
        }

        (feats, quads)
    });

    let num_quads = feats_vec.len();
    let mut flat_feats = Vec::with_capacity(num_quads * 4);
    let mut flat_quads = Vec::with_capacity(num_quads * 4);

    for f in &feats_vec {
        flat_feats.extend_from_slice(f);
    }
    for q in &quads_vec {
        flat_quads.extend_from_slice(q);
    }

    let feats_arr = Array2::from_shape_vec((num_quads, 4), flat_feats).unwrap();
    let quads_arr = Array2::from_shape_vec((num_quads, 4), flat_quads).unwrap();

    Ok((feats_arr.into_pyarray(py), quads_arr.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (feats1, quads1, feats2, quads2, tolerance=0.020, min_votes=2))]
pub fn match_star_asterisms_rs<'py>(
    py: Python<'py>,
    feats1: PyReadonlyArray2<'py, f32>,
    quads1: PyReadonlyArray2<'py, i32>,
    feats2: PyReadonlyArray2<'py, f32>,
    quads2: PyReadonlyArray2<'py, i32>,
    tolerance: f32,
    min_votes: u32,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>)> {
    let f1_view = feats1.as_array();
    let q1_view = quads1.as_array();
    let f2_view = feats2.as_array();
    let q2_view = quads2.as_array();

    let m1 = f1_view.nrows();
    let m2 = f2_view.nrows();

    if m1 == 0 || m2 == 0 {
        let empty_m1 = Array1::<i32>::zeros(0);
        let empty_m2 = Array1::<i32>::zeros(0);
        return Ok((empty_m1.into_pyarray(py), empty_m2.into_pyarray(py)));
    }

    let (out_m1, out_m2) = py.allow_threads(|| {
        let pts_feats2: Vec<[f32; 4]> = (0..m2)
            .map(|i| [f2_view[[i, 0]], f2_view[[i, 1]], f2_view[[i, 2]], f2_view[[i, 3]]])
            .collect();

        let kdtree = KdTree4D::new(&pts_feats2);
        let tol_sq = tolerance * tolerance;

        let mut votes: HashMap<(i32, i32), u32> = HashMap::new();
        let mut search_buf = Vec::new();

        for i1 in 0..m1 {
            let f1 = [f1_view[[i1, 0]], f1_view[[i1, 1]], f1_view[[i1, 2]], f1_view[[i1, 3]]];
            search_buf.clear();
            kdtree.query_ball(&f1, tol_sq, 0, &mut search_buf);

            for &i2 in &search_buf {
                for k in 0..4 {
                    let pa = q1_view[[i1, k]];
                    let pb = q2_view[[i2, k]];
                    *votes.entry((pa, pb)).or_insert(0) += 1;
                }
            }
        }

        let mut best_1: HashMap<i32, (i32, u32)> = HashMap::new();
        let mut best_2: HashMap<i32, (i32, u32)> = HashMap::new();

        for (&(s1, s2), &c) in votes.iter() {
            if c >= min_votes {
                match best_1.get(&s1) {
                    Some(&(_, best_c)) if c <= best_c => {}
                    _ => { best_1.insert(s1, (s2, c)); }
                }
                match best_2.get(&s2) {
                    Some(&(_, best_c)) if c <= best_c => {}
                    _ => { best_2.insert(s2, (s1, c)); }
                }
            }
        }

        let mut pairs: Vec<(i32, i32)> = Vec::new();
        for (&s1, &(s2, _)) in best_1.iter() {
            if let Some(&(target_s1, _)) = best_2.get(&s2) {
                if target_s1 == s1 {
                    pairs.push((s1, s2));
                }
            }
        }

        pairs.sort_by_key(|p| (p.0, p.1));
        let (res_m1, res_m2): (Vec<i32>, Vec<i32>) = pairs.into_iter().unzip();
        (res_m1, res_m2)
    });

    let arr_m1 = Array1::from_vec(out_m1);
    let arr_m2 = Array1::from_vec(out_m2);

    Ok((arr_m1.into_pyarray(py), arr_m2.into_pyarray(py)))
}

// ============================================================================
// COMPENSACIÓN RADIAL DE VIÑETEO Y GANANCIA FOTOMÉTRICA (IN-PLACE)
// ============================================================================

#[pyfunction]
#[pyo3(signature = (img_rgb, vignette_amount=0.5, panel_gain=1.0))]
pub fn apply_vignette_and_gain_rs<'py>(
    py: Python<'py>,
    mut img_rgb: PyReadwriteArray3<'py, f32>,
    vignette_amount: f32,
    panel_gain: f32,
) -> PyResult<()> {
    let (h, w, c) = img_rgb.as_array().dim();
    if h == 0 || w == 0 || c == 0 {
        return Ok(());
    }

    if vignette_amount.abs() <= 0.01 && (panel_gain - 1.0).abs() <= 1e-4 {
        return Ok(());
    }

    let slice = img_rgb.as_slice_mut().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("img_rgb must be C-contiguous: {:?}", e))
    })?;

    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let r_max_sq = (cx * cx + cy * cy).max(1.0);
    let inv_r_max_sq = 1.0 / r_max_sq;
    let apply_vig = vignette_amount.abs() > 0.01;
    let vig_factor = vignette_amount;
    let gain = panel_gain;

    py.allow_threads(|| {
        slice
            .par_chunks_exact_mut(w * c)
            .enumerate()
            .for_each(|(y, row)| {
                let dy = y as f32 - cy;
                let dy_sq = dy * dy;

                for x in 0..w {
                    let factor = if apply_vig {
                        let dx = x as f32 - cx;
                        let r_sq = (dx * dx + dy_sq) * inv_r_max_sq;
                        let corr = 1.0 + vig_factor * r_sq + 0.05 * (r_sq * r_sq);
                        gain * corr
                    } else {
                        gain
                    };

                    let base = x * c;
                    for k in 0..c {
                        let val = row[base + k] * factor;
                        row[base + k] = val.clamp(0.0, 1.0);
                    }
                }
            });
    });

    Ok(())
}

// ============================================================================
// DEFORMACIÓN PARABÓLICA DE ARCO / HORIZONTE SIN MALLAS DE COORDENADAS
// ============================================================================

#[inline(always)]
fn cubic_keys_weights(t: f32) -> (f32, f32, f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let w0 = -0.5 * t3 + t2 - 0.5 * t;
    let w1 = 1.5 * t3 - 2.5 * t2 + 1.0;
    let w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
    let w3 = 0.5 * t3 - 0.5 * t2;
    (w0, w1, w2, w3)
}

#[pyfunction]
pub fn apply_arch_curvature_rgb_rs<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, f32>,
    curvature: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (h, w, c) = image.as_array().dim();
    if h == 0 || w == 0 || c == 0 {
        let empty = Array3::<f32>::zeros((0, 0, 0));
        return Ok(empty.into_pyarray(py));
    }

    let in_slice = image.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("image must be C-contiguous: {:?}", e))
    })?;

    if curvature.abs() < 1e-5 {
        let out_arr = Array3::from_shape_vec((h, w, c), in_slice.to_vec()).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {:?}", e))
        })?;
        return Ok(out_arr.into_pyarray(py));
    }

    // Precalcular el desplazamiento vertical dy por columna (vector 1D de tamaño W)
    let half_w = w as f32 / 2.0;
    let h_f32 = h as f32;
    let dy_cols: Vec<f32> = (0..w)
        .map(|x| {
            let nx = (x as f32 - half_w) / half_w;
            curvature * h_f32 * (1.0 - nx * nx)
        })
        .collect();

    let mut out_vec = vec![0.0f32; h * w * c];

    py.allow_threads(|| {
        out_vec
            .par_chunks_exact_mut(w * c)
            .enumerate()
            .for_each(|(y, row_out)| {
                let y_f = y as f32;

                for x in 0..w {
                    let y_src = y_f - dy_cols[x];
                    if y_src < -2.0 || y_src >= h_f32 + 1.0 {
                        continue;
                    }

                    let y0 = y_src.floor() as isize;
                    let t = y_src - y0 as f32;
                    let (w0, w1, w2, w3) = cubic_keys_weights(t);
                    let ys = [y0 - 1, y0, y0 + 1, y0 + 2];
                    let ws = [w0, w1, w2, w3];

                    let base_out = x * c;
                    for k in 0..c {
                        let mut sum = 0.0f32;
                        for i in 0..4 {
                            let yi = ys[i];
                            if yi >= 0 && yi < h as isize {
                                let idx = (yi as usize * w + x) * c + k;
                                sum += ws[i] * in_slice[idx];
                            }
                        }
                        row_out[base_out + k] = sum.clamp(0.0, 1.0);
                    }
                }
            });
    });

    let out_arr = Array3::from_shape_vec((h, w, c), out_vec).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {:?}", e))
    })?;
    Ok(out_arr.into_pyarray(py))
}

#[pyfunction]
pub fn apply_arch_curvature_mask_rs<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, u8>,
    curvature: f32,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let (h, w) = mask.as_array().dim();
    if h == 0 || w == 0 {
        let empty = Array2::<u8>::zeros((0, 0));
        return Ok(empty.into_pyarray(py));
    }

    let in_slice = mask.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("mask must be C-contiguous: {:?}", e))
    })?;

    if curvature.abs() < 1e-5 {
        let out_arr = Array2::from_shape_vec((h, w), in_slice.to_vec()).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {:?}", e))
        })?;
        return Ok(out_arr.into_pyarray(py));
    }

    let half_w = w as f32 / 2.0;
    let h_f32 = h as f32;
    let dy_cols: Vec<f32> = (0..w)
        .map(|x| {
            let nx = (x as f32 - half_w) / half_w;
            curvature * h_f32 * (1.0 - nx * nx)
        })
        .collect();

    let mut out_vec = vec![0u8; h * w];

    py.allow_threads(|| {
        out_vec
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, row_out)| {
                let y_f = y as f32;

                for x in 0..w {
                    let y_src = y_f - dy_cols[x];
                    if y_src < -2.0 || y_src >= h_f32 + 1.0 {
                        continue;
                    }

                    let y0 = y_src.floor() as isize;
                    let t = y_src - y0 as f32;
                    let (w0, w1, w2, w3) = cubic_keys_weights(t);
                    let ys = [y0 - 1, y0, y0 + 1, y0 + 2];
                    let ws = [w0, w1, w2, w3];

                    let mut sum = 0.0f32;
                    for i in 0..4 {
                        let yi = ys[i];
                        if yi >= 0 && yi < h as isize {
                            let idx = yi as usize * w + x;
                            sum += ws[i] * in_slice[idx] as f32;
                        }
                    }
                    row_out[x] = sum.round().clamp(0.0, 255.0) as u8;
                }
            });
    });

    let out_arr = Array2::from_shape_vec((h, w), out_vec).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {:?}", e))
    })?;
    Ok(out_arr.into_pyarray(py))
}

// ============================================================================
// DISPERSIÓN VORONOI Y MÁSCARA DE COSTURA DILATADA (core/panorama.py)
// ============================================================================

/// Genera la máscara binaria de costura dilatada 3x3 para un panel y, si se
/// proporcionan `ground_canvas` / `sky_mask_canvas`, dispersa en paralelo los
/// píxeles donde `best_idx == panel_id` sin crear máscaras booleanas ni copias.
/// Soporta `best_idx` tanto a escala 1:1 como a escala reducida (p. ej. 1/4).
#[pyfunction]
#[pyo3(signature = (best_idx, w_img, panel_id, offset_x, offset_y, canvas_w, canvas_h, w_mask_sky=None, ground_canvas=None, sky_mask_canvas=None))]
#[allow(clippy::too_many_arguments)]
pub fn scatter_voronoi_panel_rs<'py>(
    py: Python<'py>,
    best_idx: PyReadonlyArray2<'py, i16>,
    w_img: PyReadonlyArray3<'py, f32>,
    panel_id: i16,
    offset_x: isize,
    offset_y: isize,
    canvas_w: usize,
    canvas_h: usize,
    w_mask_sky: Option<PyReadonlyArray2<'py, f32>>,
    mut ground_canvas: Option<PyReadwriteArray3<'py, f32>>,
    mut sky_mask_canvas: Option<PyReadwriteArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let (bh, bw) = best_idx.as_array().dim();
    let (h_w, w_w, c_w) = w_img.as_array().dim();

    if h_w == 0 || w_w == 0 || c_w != 3 || bh == 0 || bw == 0 || canvas_w == 0 || canvas_h == 0 {
        return Ok(Array2::<u8>::zeros((h_w, w_w)).into_pyarray(py));
    }

    let best_slice = best_idx.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("best_idx must be C-contiguous: {:?}", e))
    })?;
    let w_img_slice = w_img.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("w_img must be C-contiguous: {:?}", e))
    })?;

    let w_mask_slice = match &w_mask_sky {
        Some(m) => {
            if m.as_array().dim() != (h_w, w_w) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "w_mask_sky shape mismatch",
                ));
            }
            Some(m.as_slice().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "w_mask_sky must be C-contiguous: {:?}",
                    e
                ))
            })?)
        }
        None => None,
    };

    let mut ground_slice = match ground_canvas.as_mut() {
        Some(g) => {
            if g.as_array().dim() != (canvas_h, canvas_w, 3) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "ground_canvas shape mismatch",
                ));
            }
            Some(g.as_slice_mut().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "ground_canvas must be C-contiguous: {:?}",
                    e
                ))
            })?)
        }
        None => None,
    };

    let mut sky_slice = match sky_mask_canvas.as_mut() {
        Some(s) => {
            if s.as_array().dim() != (canvas_h, canvas_w) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "sky_mask_canvas shape mismatch",
                ));
            }
            Some(s.as_slice_mut().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "sky_mask_canvas must be C-contiguous: {:?}",
                    e
                ))
            })?)
        }
        None => None,
    };

    let x1 = offset_x.max(0).min(canvas_w as isize) as usize;
    let x2 = (offset_x + w_w as isize).max(0).min(canvas_w as isize) as usize;
    let y1 = offset_y.max(0).min(canvas_h as isize) as usize;
    let y2 = (offset_y + h_w as isize).max(0).min(canvas_h as isize) as usize;

    if x2 <= x1 || y2 <= y1 {
        return Ok(Array2::<u8>::zeros((h_w, w_w)).into_pyarray(py));
    }

    let ix1 = (x1 as isize - offset_x) as usize;
    let roi_w = x2 - x1;

    let mut local_seam = vec![0u8; h_w * w_w];
    let mut seam_dilated = vec![0u8; h_w * w_w];

    py.allow_threads(|| {
        // Precalcular mapeo horizontal hacia best_idx para evitar divisiones por píxel
        let bx_lut: Vec<usize> = if bw == canvas_w {
            (x1..x2).collect()
        } else {
            (x1..x2).map(|cx| ((cx * bw) / canvas_w).min(bw - 1)).collect()
        };

        // Paso 1: construir local_seam en [y1..y2, x1..x2]
        local_seam
            .par_chunks_exact_mut(w_w)
            .enumerate()
            .for_each(|(iy, seam_row)| {
                let cy_isize = offset_y + iy as isize;
                if cy_isize < y1 as isize || cy_isize >= y2 as isize {
                    return;
                }
                let cy = cy_isize as usize;
                let by = if bh == canvas_h {
                    cy
                } else {
                    ((cy * bh) / canvas_h).min(bh - 1)
                };
                let best_row = &best_slice[by * bw..(by + 1) * bw];
                for (lx, &bx) in bx_lut.iter().enumerate() {
                    if best_row[bx] == panel_id {
                        seam_row[ix1 + lx] = 255;
                    }
                }
            });

        // Paso 2: dispersar ground_canvas y sky_mask_canvas en paralelo por filas del lienzo
        if let Some(g_slice) = ground_slice.as_deref_mut() {
            let g_roi = &mut g_slice[y1 * canvas_w * 3..y2 * canvas_w * 3];
            g_roi
                .par_chunks_exact_mut(canvas_w * 3)
                .enumerate()
                .for_each(|(ly, g_row)| {
                    let cy = y1 + ly;
                    let iy = (cy as isize - offset_y) as usize;
                    let seam_row = &local_seam[iy * w_w..(iy + 1) * w_w];
                    let img_row = &w_img_slice[iy * w_w * 3..(iy + 1) * w_w * 3];
                    for lx in 0..roi_w {
                        let ix = ix1 + lx;
                        if seam_row[ix] != 0 {
                            let dst_base = (x1 + lx) * 3;
                            let src_base = ix * 3;
                            g_row[dst_base] = img_row[src_base];
                            g_row[dst_base + 1] = img_row[src_base + 1];
                            g_row[dst_base + 2] = img_row[src_base + 2];
                        }
                    }
                });
        }

        if let (Some(s_slice), Some(m_slice)) = (sky_slice.as_deref_mut(), w_mask_slice) {
            let s_roi = &mut s_slice[y1 * canvas_w..y2 * canvas_w];
            s_roi
                .par_chunks_exact_mut(canvas_w)
                .enumerate()
                .for_each(|(ly, s_row)| {
                    let cy = y1 + ly;
                    let iy = (cy as isize - offset_y) as usize;
                    let seam_row = &local_seam[iy * w_w..(iy + 1) * w_w];
                    let m_row = &m_slice[iy * w_w..(iy + 1) * w_w];
                    for lx in 0..roi_w {
                        let ix = ix1 + lx;
                        if seam_row[ix] != 0 {
                            s_row[x1 + lx] = m_row[ix];
                        }
                    }
                });
        }

        // Paso 3: dilatación binaria 3x3 equivalente a cv2.dilate(local_seam, None)
        seam_dilated
            .par_chunks_exact_mut(w_w)
            .enumerate()
            .for_each(|(y, out_row)| {
                let y_min = y.saturating_sub(1);
                let y_max = (y + 1).min(h_w - 1);
                for x in 0..w_w {
                    let x_min = x.saturating_sub(1);
                    let x_max = (x + 1).min(w_w - 1);
                    let mut val = 0u8;
                    'outer: for yy in y_min..=y_max {
                        let row = &local_seam[yy * w_w..(yy + 1) * w_w];
                        for &px in &row[x_min..=x_max] {
                            if px != 0 {
                                val = 255;
                                break 'outer;
                            }
                        }
                    }
                    out_row[x] = val;
                }
            });
    });

    let out_arr = Array2::from_shape_vec((h_w, w_w), seam_dilated).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Shape error: {:?}", e))
    })?;
    Ok(out_arr.into_pyarray(py))
}

// ============================================================================
// MEZCLADOR PIRAMIDAL LAPLACIANO NATIVO EN FLOAT32 (MultiBandBlenderRs)
// ============================================================================

#[inline(always)]
fn clamp_idx(i: isize, len: usize) -> usize {
    i.max(0).min(len as isize - 1) as usize
}

/// Reduce una imagen `h x w x C` a `ceil(h/2) x ceil(w/2) x C` con filtro B3 separable `[1,4,6,4,1]/16`.
fn pyr_down_f32<const C: usize>(src: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let h_out = h.div_ceil(2);
    let w_out = w.div_ceil(2);
    let mut tmp = crate::scratch::take::<f32>(h * w_out * C);

    tmp.par_chunks_exact_mut(w_out * C)
        .enumerate()
        .for_each(|(y, tmp_row)| {
            let src_row = &src[y * w * C..(y + 1) * w * C];
            for dx in 0..w_out {
                let sx = (dx * 2) as isize;
                let x0 = clamp_idx(sx - 2, w) * C;
                let x1 = clamp_idx(sx - 1, w) * C;
                let x2 = clamp_idx(sx, w) * C;
                let x3 = clamp_idx(sx + 1, w) * C;
                let x4 = clamp_idx(sx + 2, w) * C;
                let out_base = dx * C;
                for c in 0..C {
                    tmp_row[out_base + c] = (src_row[x0 + c]
                        + 4.0 * src_row[x1 + c]
                        + 6.0 * src_row[x2 + c]
                        + 4.0 * src_row[x3 + c]
                        + src_row[x4 + c])
                        * (1.0 / 16.0);
                }
            }
        });

    let mut dst = vec![0.0f32; h_out * w_out * C];
    dst.par_chunks_exact_mut(w_out * C)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let sy = (dy * 2) as isize;
            let r0 = &tmp[clamp_idx(sy - 2, h) * w_out * C..][..w_out * C];
            let r1 = &tmp[clamp_idx(sy - 1, h) * w_out * C..][..w_out * C];
            let r2 = &tmp[clamp_idx(sy, h) * w_out * C..][..w_out * C];
            let r3 = &tmp[clamp_idx(sy + 1, h) * w_out * C..][..w_out * C];
            let r4 = &tmp[clamp_idx(sy + 2, h) * w_out * C..][..w_out * C];
            for i in 0..(w_out * C) {
                dst_row[i] =
                    (r0[i] + 4.0 * r1[i] + 6.0 * r2[i] + 4.0 * r3[i] + r4[i]) * (1.0 / 16.0);
            }
        });

    (dst, h_out, w_out)
}

/// Expande una imagen `h_low x w_low x C` a `h_hi x w_hi x C` con kernel B3 normalizado.
fn pyr_up_f32<const C: usize>(
    src: &[f32],
    h_low: usize,
    w_low: usize,
    h_hi: usize,
    w_hi: usize,
) -> Vec<f32> {
    let mut tmp = crate::scratch::take::<f32>(h_low * w_hi * C);

    tmp.par_chunks_exact_mut(w_hi * C)
        .enumerate()
        .for_each(|(y, tmp_row)| {
            let src_row = &src[y * w_low * C..(y + 1) * w_low * C];
            for dx in 0..w_hi {
                let k = (dx / 2) as isize;
                let out_base = dx * C;
                if dx % 2 == 0 {
                    let x0 = clamp_idx(k - 1, w_low) * C;
                    let x1 = clamp_idx(k, w_low) * C;
                    let x2 = clamp_idx(k + 1, w_low) * C;
                    for c in 0..C {
                        tmp_row[out_base + c] =
                            0.125 * src_row[x0 + c] + 0.75 * src_row[x1 + c] + 0.125 * src_row[x2 + c];
                    }
                } else {
                    let x0 = clamp_idx(k, w_low) * C;
                    let x1 = clamp_idx(k + 1, w_low) * C;
                    for c in 0..C {
                        tmp_row[out_base + c] = 0.5 * (src_row[x0 + c] + src_row[x1 + c]);
                    }
                }
            }
        });

    let mut dst = vec![0.0f32; h_hi * w_hi * C];
    dst.par_chunks_exact_mut(w_hi * C)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let k = (dy / 2) as isize;
            if dy % 2 == 0 {
                let r0 = &tmp[clamp_idx(k - 1, h_low) * w_hi * C..][..w_hi * C];
                let r1 = &tmp[clamp_idx(k, h_low) * w_hi * C..][..w_hi * C];
                let r2 = &tmp[clamp_idx(k + 1, h_low) * w_hi * C..][..w_hi * C];
                for i in 0..(w_hi * C) {
                    dst_row[i] = 0.125 * r0[i] + 0.75 * r1[i] + 0.125 * r2[i];
                }
            } else {
                let r0 = &tmp[clamp_idx(k, h_low) * w_hi * C..][..w_hi * C];
                let r1 = &tmp[clamp_idx(k + 1, h_low) * w_hi * C..][..w_hi * C];
                for i in 0..(w_hi * C) {
                    dst_row[i] = 0.5 * (r0[i] + r1[i]);
                }
            }
        });

    dst
}

#[pyclass]
pub struct MultiBandBlenderRs {
    num_bands: usize,
    canvas_w: usize,
    canvas_h: usize,
    level_dims: Vec<(usize, usize)>,
    pyr_rgb: Vec<Vec<f32>>,
    pyr_w: Vec<Vec<f32>>,
}

#[pymethods]
impl MultiBandBlenderRs {
    #[new]
    #[pyo3(signature = (num_bands=5))]
    pub fn new(num_bands: usize) -> Self {
        Self {
            num_bands: num_bands.clamp(1, 8),
            canvas_w: 0,
            canvas_h: 0,
            level_dims: Vec::new(),
            pyr_rgb: Vec::new(),
            pyr_w: Vec::new(),
        }
    }

    pub fn prepare(&mut self, canvas_w: usize, canvas_h: usize) -> PyResult<()> {
        if canvas_w == 0 || canvas_h == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "canvas_w and canvas_h must be > 0",
            ));
        }
        self.canvas_w = canvas_w;
        self.canvas_h = canvas_h;
        self.level_dims.clear();
        self.pyr_rgb.clear();
        self.pyr_w.clear();

        let mut w = canvas_w;
        let mut h = canvas_h;
        self.level_dims.push((h, w));
        self.pyr_rgb.push(vec![0.0f32; h * w * 3]);
        self.pyr_w.push(vec![0.0f32; h * w]);

        for _ in 0..self.num_bands {
            if w <= 2 || h <= 2 {
                break;
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
            self.level_dims.push((h, w));
            self.pyr_rgb.push(vec![0.0f32; h * w * 3]);
            self.pyr_w.push(vec![0.0f32; h * w]);
        }
        Ok(())
    }

    pub fn feed<'py>(
        &mut self,
        py: Python<'py>,
        w_img: PyReadonlyArray3<'py, f32>,
        seam_mask: PyReadonlyArray2<'py, u8>,
        offset_x: isize,
        offset_y: isize,
    ) -> PyResult<()> {
        if self.level_dims.is_empty() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "MultiBandBlenderRs.prepare() must be called before feed()",
            ));
        }

        let (h_w, w_w, c_w) = w_img.as_array().dim();
        let (h_m, w_m) = seam_mask.as_array().dim();
        if c_w != 3 || h_m != h_w || w_m != w_w {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "w_img must be (H, W, 3) and seam_mask must be (H, W)",
            ));
        }

        let x1 = offset_x.max(0).min(self.canvas_w as isize) as usize;
        let x2 = (offset_x + w_w as isize).max(0).min(self.canvas_w as isize) as usize;
        let y1 = offset_y.max(0).min(self.canvas_h as isize) as usize;
        let y2 = (offset_y + h_w as isize).max(0).min(self.canvas_h as isize) as usize;
        if x2 <= x1 || y2 <= y1 {
            return Ok(());
        }

        let img_slice = w_img.as_slice().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("w_img must be C-contiguous: {:?}", e))
        })?;
        let mask_slice = seam_mask.as_slice().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "seam_mask must be C-contiguous: {:?}",
                e
            ))
        })?;

        let eff_bands = self.level_dims.len() - 1;
        let align = 1usize << eff_bands;
        let ax0 = (x1 / align) * align;
        let ay0 = (y1 / align) * align;
        let pad_left = x1 - ax0;
        let pad_top = y1 - ay0;
        let roi_w = pad_left + (x2 - x1);
        let roi_h = pad_top + (y2 - y1);
        let ix1 = (x1 as isize - offset_x) as usize;
        let iy1 = (y1 as isize - offset_y) as usize;
        let copy_w = x2 - x1;

        let pyr_rgb = &mut self.pyr_rgb;
        let pyr_w = &mut self.pyr_w;
        let level_dims = &self.level_dims;

        py.allow_threads(|| {
            // Copiar ROI alineado a f32 (RGB y peso 0.0/1.0)
            let mut cur_rgb = vec![0.0f32; roi_h * roi_w * 3];
            let mut cur_mask = vec![0.0f32; roi_h * roi_w];

            cur_rgb[pad_top * roi_w * 3..]
                .par_chunks_exact_mut(roi_w * 3)
                .zip(cur_mask[pad_top * roi_w..].par_chunks_exact_mut(roi_w))
                .enumerate()
                .for_each(|(ly, (dst_rgb_row, dst_m_row))| {
                    let iy = iy1 + ly;
                    let src_rgb_row = &img_slice[(iy * w_w + ix1) * 3..][..copy_w * 3];
                    let src_m_row = &mask_slice[iy * w_w + ix1..][..copy_w];
                    dst_rgb_row[pad_left * 3..(pad_left + copy_w) * 3].copy_from_slice(src_rgb_row);
                    for lx in 0..copy_w {
                        dst_m_row[pad_left + lx] = if src_m_row[lx] != 0 { 1.0 } else { 0.0 };
                    }
                });

            let mut cur_h = roi_h;
            let mut cur_w = roi_w;

            for level in 0..eff_bands {
                let (next_rgb, next_h, next_w) = pyr_down_f32::<3>(&cur_rgb, cur_h, cur_w);
                let (next_mask, _, _) = pyr_down_f32::<1>(&cur_mask, cur_h, cur_w);
                let up_rgb = pyr_up_f32::<3>(&next_rgb, next_h, next_w, cur_h, cur_w);

                let (ch, cw) = level_dims[level];
                let ax_l = ax0 >> level;
                let ay_l = ay0 >> level;
                let valid_h = cur_h.min(ch.saturating_sub(ay_l));
                let valid_w = cur_w.min(cw.saturating_sub(ax_l));

                if valid_h > 0 && valid_w > 0 {
                    let dst_rgb_band = &mut pyr_rgb[level][ay_l * cw * 3..(ay_l + valid_h) * cw * 3];
                    let dst_w_band = &mut pyr_w[level][ay_l * cw..(ay_l + valid_h) * cw];

                    dst_rgb_band
                        .par_chunks_exact_mut(cw * 3)
                        .zip(dst_w_band.par_chunks_exact_mut(cw))
                        .enumerate()
                        .for_each(|(y, (d_rgb, d_w))| {
                            let s_rgb = &cur_rgb[y * cur_w * 3..][..valid_w * 3];
                            let u_rgb = &up_rgb[y * cur_w * 3..][..valid_w * 3];
                            let s_m = &cur_mask[y * cur_w..][..valid_w];
                            for x in 0..valid_w {
                                let w_val = s_m[x];
                                if w_val > 0.0 {
                                    d_w[ax_l + x] += w_val;
                                    let dst_base = (ax_l + x) * 3;
                                    let src_base = x * 3;
                                    d_rgb[dst_base] += (s_rgb[src_base] - u_rgb[src_base]) * w_val;
                                    d_rgb[dst_base + 1] +=
                                        (s_rgb[src_base + 1] - u_rgb[src_base + 1]) * w_val;
                                    d_rgb[dst_base + 2] +=
                                        (s_rgb[src_base + 2] - u_rgb[src_base + 2]) * w_val;
                                }
                            }
                        });
                }

                cur_rgb = next_rgb;
                cur_mask = next_mask;
                cur_h = next_h;
                cur_w = next_w;
            }

            // Banda base residual (nivel más grueso)
            let (ch, cw) = level_dims[eff_bands];
            let ax_l = ax0 >> eff_bands;
            let ay_l = ay0 >> eff_bands;
            let valid_h = cur_h.min(ch.saturating_sub(ay_l));
            let valid_w = cur_w.min(cw.saturating_sub(ax_l));

            if valid_h > 0 && valid_w > 0 {
                let dst_rgb_band =
                    &mut pyr_rgb[eff_bands][ay_l * cw * 3..(ay_l + valid_h) * cw * 3];
                let dst_w_band = &mut pyr_w[eff_bands][ay_l * cw..(ay_l + valid_h) * cw];

                dst_rgb_band
                    .par_chunks_exact_mut(cw * 3)
                    .zip(dst_w_band.par_chunks_exact_mut(cw))
                    .enumerate()
                    .for_each(|(y, (d_rgb, d_w))| {
                        let s_rgb = &cur_rgb[y * cur_w * 3..][..valid_w * 3];
                        let s_m = &cur_mask[y * cur_w..][..valid_w];
                        for x in 0..valid_w {
                            let w_val = s_m[x];
                            if w_val > 0.0 {
                                d_w[ax_l + x] += w_val;
                                let dst_base = (ax_l + x) * 3;
                                let src_base = x * 3;
                                d_rgb[dst_base] += s_rgb[src_base] * w_val;
                                d_rgb[dst_base + 1] += s_rgb[src_base + 1] * w_val;
                                d_rgb[dst_base + 2] += s_rgb[src_base + 2] * w_val;
                            }
                        }
                    });
            }
        });

        Ok(())
    }

    pub fn blend<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        if self.level_dims.is_empty() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "MultiBandBlenderRs.prepare() must be called before blend()",
            ));
        }

        let eff_bands = self.level_dims.len() - 1;
        let pyr_rgb = &mut self.pyr_rgb;
        let pyr_w = &mut self.pyr_w;
        let level_dims = &self.level_dims;

        let out_vec = py.allow_threads(|| {
            // Normalizar cada banda acumulada por su suma de pesos
            for level in 0..=eff_bands {
                let (h_l, w_l) = level_dims[level];
                let rgb_band = &mut pyr_rgb[level];
                let w_band = &pyr_w[level];

                rgb_band
                    .par_chunks_exact_mut(w_l * 3)
                    .zip(w_band.par_chunks_exact(w_l))
                    .for_each(|(rgb_row, w_row)| {
                        for x in 0..w_l {
                            let w_val = w_row[x];
                            let base = x * 3;
                            if w_val > 1e-6 {
                                let inv_w = 1.0 / w_val;
                                rgb_row[base] *= inv_w;
                                rgb_row[base + 1] *= inv_w;
                                rgb_row[base + 2] *= inv_w;
                            } else {
                                rgb_row[base] = 0.0;
                                rgb_row[base + 1] = 0.0;
                                rgb_row[base + 2] = 0.0;
                            }
                        }
                    });
                std::mem::take(&mut pyr_w[level]);
                let _ = h_l;
            }

            // Colapsar la pirámide de abajo arriba
            let mut acc = std::mem::take(&mut pyr_rgb[eff_bands]);
            let (mut low_h, mut low_w) = level_dims[eff_bands];

            for level in (0..eff_bands).rev() {
                let (hi_h, hi_w) = level_dims[level];
                let mut up = pyr_up_f32::<3>(&acc, low_h, low_w, hi_h, hi_w);
                let lap = std::mem::take(&mut pyr_rgb[level]);
                up.par_iter_mut()
                    .zip(lap.par_iter())
                    .for_each(|(u, &l)| *u += l);
                acc = up;
                low_h = hi_h;
                low_w = hi_w;
            }

            acc.par_iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            acc
        });

        let (ch, cw) = (self.canvas_h, self.canvas_w);
        self.level_dims.clear();
        self.pyr_rgb.clear();
        self.pyr_w.clear();

        let out_arr = Array3::from_shape_vec((ch, cw, 3), out_vec).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Shape error: {:?}", e))
        })?;
        Ok(out_arr.into_pyarray(py))
    }
}

#[inline]
fn unproject_radtan_ray(
    px: f64,
    py: f64,
    inv_f: f64,
    k1: f64,
    k2: f64,
    cx: f64,
    cy: f64,
) -> nalgebra::Vector3<f64> {
    let dx = (px - cx) * inv_f;
    let dy = (py - cy) * inv_f;
    let rd = dx.hypot(dy);
    let mut ru = rd;
    for _ in 0..4 {
        let r2 = ru * ru;
        let r4 = r2 * r2;
        let f_val = ru * (1.0 + k1 * r2 + k2 * r4) - rd;
        let df = (1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4).max(1e-6);
        ru -= f_val / df;
    }
    let scale = if rd > 1e-9 { ru / rd.max(1e-9) } else { 1.0 };
    let vx = dx * scale;
    let vy = dy * scale;
    let inv_norm = 1.0 / (vx * vx + vy * vy + 1.0).sqrt();
    nalgebra::Vector3::new(vx * inv_norm, vy * inv_norm, inv_norm)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn refine_astro_camera_rig_rs<'py>(
    py: Python<'py>,
    r_norm: PyReadonlyArray3<'py, f64>,
    p_i: numpy::PyReadonlyArray1<'py, i32>,
    p_j: numpy::PyReadonlyArray1<'py, i32>,
    xa: numpy::PyReadonlyArray1<'py, f64>,
    ya: numpy::PyReadonlyArray1<'py, f64>,
    xb: numpy::PyReadonlyArray1<'py, f64>,
    yb: numpy::PyReadonlyArray1<'py, f64>,
    sqrt_w: numpy::PyReadonlyArray1<'py, f64>,
    full_w: f64,
    full_h: f64,
    f_init: f64,
    k1_init: f64,
    anchor_idx: usize,
    lock_radial_distortion: bool,
) -> PyResult<(Bound<'py, PyArray3<f64>>, f64, f64, f64, f64, f64)> {
    let r_view = r_norm.as_array();
    let (n, r_rows, r_cols) = r_view.dim();
    if n == 0 || r_rows != 3 || r_cols != 3 || anchor_idx >= n {
        return Err(pyo3::exceptions::PyValueError::new_err("Invalid R_norm shape or anchor_idx"));
    }
    let pi_s = p_i.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("p_i must be contiguous"))?;
    let pj_s = p_j.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("p_j must be contiguous"))?;
    let xa_s = xa.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("xa must be contiguous"))?;
    let ya_s = ya.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("ya must be contiguous"))?;
    let xb_s = xb.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("xb must be contiguous"))?;
    let yb_s = yb.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("yb must be contiguous"))?;
    let sw_s = sqrt_w.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("sqrt_w must be contiguous"))?;

    let m = xa_s.len();
    if pi_s.len() != m || pj_s.len() != m || ya_s.len() != m || xb_s.len() != m || yb_s.len() != m || sw_s.len() != m {
        return Err(pyo3::exceptions::PyValueError::new_err("Observation array lengths mismatch"));
    }

    let r_init_mats: Vec<nalgebra::Matrix3<f64>> = (0..n)
        .map(|k| {
            nalgebra::Matrix3::new(
                r_view[[k, 0, 0]], r_view[[k, 0, 1]], r_view[[k, 0, 2]],
                r_view[[k, 1, 0]], r_view[[k, 1, 1]], r_view[[k, 1, 2]],
                r_view[[k, 2, 0]], r_view[[k, 2, 1]], r_view[[k, 2, 2]],
            )
        })
        .collect();

    let (r_out_mats, f_out, k1_out, k2_out, dcx_out, dcy_out) = py.allow_threads(|| {
        let rot_indices: Vec<usize> = (0..n).filter(|&idx| idx != anchor_idx).collect();
        let fit_intrinsics = m >= 18;
        let base_off = if fit_intrinsics { 5 } else { 0 };

        let mut x0 = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        if fit_intrinsics {
            if lock_radial_distortion {
                x0.extend_from_slice(&[f_init, 0.0, 0.0, 0.0, 0.0]);
                lo.extend_from_slice(&[f_init * 0.82, -1e-9, -1e-9, -full_w * 0.04, -full_h * 0.04]);
                hi.extend_from_slice(&[f_init * 1.18, 1e-9, 1e-9, full_w * 0.04, full_h * 0.04]);
            } else {
                x0.extend_from_slice(&[f_init, k1_init, 0.0, 0.0, 0.0]);
                lo.extend_from_slice(&[f_init * 0.82, -0.35, -0.25, -full_w * 0.04, -full_h * 0.04]);
                hi.extend_from_slice(&[f_init * 1.18, 0.25, 0.25, full_w * 0.04, full_h * 0.04]);
            }
        }
        for &idx in &rot_indices {
            let rv = nalgebra::Rotation3::from_matrix_unchecked(r_init_mats[idx]).scaled_axis();
            x0.extend_from_slice(&[rv.x, rv.y, rv.z]);
            lo.extend_from_slice(&[f64::NEG_INFINITY; 3]);
            hi.extend_from_slice(&[f64::INFINITY; 3]);
        }

        let n_p = x0.len();
        let n_res = m * 3;
        let cx_base = full_w * 0.5;
        let cy_base = full_h * 0.5;

        let eval_res = |params: &[f64], out_r: &mut [f64]| {
            let (f_v, k1_v, k2_v, dcx_v, dcy_v) = if fit_intrinsics {
                (params[0], params[1], params[2], params[3], params[4])
            } else {
                (f_init, k1_init, 0.0, 0.0, 0.0)
            };
            let inv_f = 1.0 / f_v;
            let cx = cx_base + dcx_v;
            let cy = cy_base + dcy_v;

            let mut rs = vec![nalgebra::Matrix3::<f64>::identity(); n];
            for (k_idx, &pan_idx) in rot_indices.iter().enumerate() {
                let off = base_off + 3 * k_idx;
                let axis = nalgebra::Vector3::new(params[off], params[off + 1], params[off + 2]);
                rs[pan_idx] = *nalgebra::Rotation3::new(axis).matrix();
            }

            for obs in 0..m {
                let ia = pi_s[obs] as usize;
                let ib = pj_s[obs] as usize;
                let va = unproject_radtan_ray(xa_s[obs], ya_s[obs], inv_f, k1_v, k2_v, cx, cy);
                let vb = unproject_radtan_ray(xb_s[obs], yb_s[obs], inv_f, k1_v, k2_v, cx, cy);
                let diff = (rs[ia] * va - rs[ib] * vb) * (f_v * sw_s[obs]);
                out_r[obs * 3] = diff.x;
                out_r[obs * 3 + 1] = diff.y;
                out_r[obs * 3 + 2] = diff.z;
            }
        };

        let f_scale = 1.5f64;
        let inv_fsq = 1.0 / (f_scale * f_scale);
        let soft_l1_cost = |rv: &[f64]| -> f64 {
            let sum: f64 = rv.iter().map(|&r| (1.0 + r * r * inv_fsq).sqrt() - 1.0).sum();
            (f_scale * f_scale) * sum
        };

        let mut x_cur: Vec<f64> = (0..n_p).map(|k| x0[k].clamp(lo[k], hi[k])).collect();
        let mut r_cur = vec![0.0f64; n_res];
        eval_res(&x_cur, &mut r_cur);
        let mut cost_cur = soft_l1_cost(&r_cur);
        let mut lam = 1e-3f64;
        let eps_jac = 1e-6f64;

        let mut jac = nalgebra::DMatrix::<f64>::zeros(n_res, n_p);
        let mut jw = nalgebra::DMatrix::<f64>::zeros(n_res, n_p);
        let mut r_tmp = vec![0.0f64; n_res];
        let mut x_tmp = x_cur.clone();

        for _ in 0..35 {
            for j_col in 0..n_p {
                let mut step = eps_jac * x_cur[j_col].abs().max(1.0);
                if x_cur[j_col] + step > hi[j_col] {
                    step = -step;
                }
                x_tmp.copy_from_slice(&x_cur);
                x_tmp[j_col] += step;
                eval_res(&x_tmp, &mut r_tmp);
                let inv_step = 1.0 / step;
                for row in 0..n_res {
                    let j_val = (r_tmp[row] - r_cur[row]) * inv_step;
                    let w_irls = 1.0 / (1.0 + r_cur[row] * r_cur[row] * inv_fsq).sqrt();
                    jac[(row, j_col)] = j_val;
                    jw[(row, j_col)] = j_val * w_irls;
                }
            }

            let h_mat = jw.transpose() * &jac;
            let r_vec = nalgebra::DVector::from_column_slice(&r_cur);
            let g_vec = jw.transpose() * r_vec;

            let mut accepted = false;
            for _ in 0..10 {
                let mut a_mat = h_mat.clone();
                for k in 0..n_p {
                    let d = h_mat[(k, k)].max(1e-6);
                    a_mat[(k, k)] += lam * d;
                }
                let dx_opt = a_mat.clone().lu().solve(&(-&g_vec)).or_else(|| {
                    a_mat.svd(true, true).solve(&(-&g_vec), 1e-12).ok()
                });
                if let Some(dx) = dx_opt {
                    for k in 0..n_p {
                        x_tmp[k] = (x_cur[k] + dx[k]).clamp(lo[k], hi[k]);
                    }
                    eval_res(&x_tmp, &mut r_tmp);
                    let cost_new = soft_l1_cost(&r_tmp);
                    if cost_new < cost_cur {
                        let improvement = cost_cur - cost_new;
                        x_cur.copy_from_slice(&x_tmp);
                        r_cur.copy_from_slice(&r_tmp);
                        cost_cur = cost_new;
                        lam = (lam * 0.3).max(1e-9);
                        accepted = true;
                        if improvement < 1e-9 * cost_cur.max(1.0) {
                            lam = 0.0;
                        }
                        break;
                    }
                }
                lam = (lam * 5.0).min(1e9);
            }
            if !accepted || lam == 0.0 {
                break;
            }
        }

        let (f_out, k1_out, k2_out, dcx_out, dcy_out) = if fit_intrinsics {
            (x_cur[0], x_cur[1], x_cur[2], x_cur[3], x_cur[4])
        } else {
            (f_init, k1_init, 0.0, 0.0, 0.0)
        };

        let mut r_out = vec![nalgebra::Matrix3::<f64>::identity(); n];
        for (k_idx, &pan_idx) in rot_indices.iter().enumerate() {
            let off = base_off + 3 * k_idx;
            let axis = nalgebra::Vector3::new(x_cur[off], x_cur[off + 1], x_cur[off + 2]);
            r_out[pan_idx] = *nalgebra::Rotation3::new(axis).matrix();
        }
        (r_out, f_out, k1_out, k2_out, dcx_out, dcy_out)
    });

    let mut out_flat = Vec::with_capacity(n * 9);
    for mat in &r_out_mats {
        for r in 0..3 {
            for c in 0..3 {
                out_flat.push(mat[(r, c)]);
            }
        }
    }
    let arr = Array3::from_shape_vec((n, 3, 3), out_flat).unwrap();
    Ok((arr.into_pyarray(py), f_out, k1_out, k2_out, dcx_out, dcy_out))
}
