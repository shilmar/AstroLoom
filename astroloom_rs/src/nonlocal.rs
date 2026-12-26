//! Non-local PatchMatch Inpainting (grain-preserving best-patch copy) +
//! Exact Poisson Membrane Seam Hiding (Red-Black SOR) in 32-bit float.
//! Designed for dust donuts, satellite/airplane trails, and cosmic rays in astrophotography.

use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Solves the discrete Poisson equation `Delta u = Delta g` inside `hole` with Dirichlet boundary
/// `u = target` outside `hole`, using Red-Black SOR (`omega = 1.75`) in 32-bit float.
fn solve_poisson_membrane_rgb(
    target: &[f32],
    guide: &[f32],
    hole: &[bool],
    h: usize,
    w: usize,
    iters: usize,
) -> Vec<f32> {
    let npix = h * w;
    let mut u = target.to_vec();

    // Precompute guide Laplacian (rhs) for interior hole pixels and initialize u = guide inside hole
    let mut hole_coords: Vec<(usize, usize)> = Vec::new();
    let mut rhs = crate::scratch::take_zeroed::<f32>(npix * 3);
    for y in 1..h.saturating_sub(1) {
        let row = y * w;
        for x in 1..w.saturating_sub(1) {
            let p = row + x;
            if hole[p] {
                hole_coords.push((y, x));
                let i = p * 3;
                let il = (p - 1) * 3;
                let ir = (p + 1) * 3;
                let iu = (p - w) * 3;
                let id = (p + w) * 3;
                for ch in 0..3 {
                    let g0 = guide[i + ch];
                    // Discrete -Delta g = 4*g0 - (gl + gr + gu + gd)
                    rhs[i + ch] = 4.0 * g0
                        - (guide[il + ch] + guide[ir + ch] + guide[iu + ch] + guide[id + ch]);
                    u[i + ch] = g0;
                }
            }
        }
    }

    if hole_coords.is_empty() {
        return u;
    }

    let omega = 1.75f32;
    let inv_omega = 1.0 - omega;
    let n_iters = iters.clamp(16, 400);

    for _ in 0..n_iters {
        for parity in 0..2usize {
            for &(y, x) in &hole_coords {
                if ((y + x) & 1) != parity {
                    continue;
                }
                let p = y * w + x;
                let i = p * 3;
                let il = (p - 1) * 3;
                let ir = (p + 1) * 3;
                let iu = (p - w) * 3;
                let id = (p + w) * 3;
                for ch in 0..3 {
                    let gs = 0.25
                        * (u[il + ch] + u[ir + ch] + u[iu + ch] + u[id + ch] + rhs[i + ch]);
                    u[i + ch] = inv_omega * u[i + ch] + omega * gs;
                }
            }
        }
    }

    let mut upper = 1.0f32;
    for &v in target {
        if v.is_finite() && v > upper {
            upper = v;
        }
    }
    for &(y, x) in &hole_coords {
        let i = (y * w + x) * 3;
        u[i] = u[i].clamp(0.0, upper);
        u[i + 1] = u[i + 1].clamp(0.0, upper);
        u[i + 2] = u[i + 2].clamp(0.0, upper);
    }
    u
}

/// Deterministic xorshift32 PRNG for reproducible PatchMatch random search.
#[inline]
fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Computes texture feature channels `(luma, |dx|, |dy|)` for gradient-aware PatchMatch.
fn build_texture_features(rgb: &[f32], h: usize, w: usize) -> Vec<[f32; 3]> {
    let npix = h * w;
    let mut luma = crate::scratch::take::<f32>(npix);
    for p in 0..npix {
        let i = p * 3;
        luma[p] = 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
    }
    let mut feat = vec![[0.0f32; 3]; npix];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let p = y * w + x;
            let dx = (luma[y * w + xp] - luma[y * w + xm]).abs();
            let dy = (luma[yp * w + x] - luma[ym * w + x]).abs();
            feat[p] = [luma[p], dx, dy];
        }
    }
    feat
}

/// Onion-peel initialization of hole pixels from outer boundary inward (8-neighbor average).
fn onion_peel_init(rgb: &mut [f32], hole: &[bool], h: usize, w: usize) {
    let npix = h * w;
    let mut filled = vec![false; npix];
    let mut remaining = 0usize;
    for p in 0..npix {
        filled[p] = !hole[p];
        if hole[p] {
            remaining += 1;
        }
    }

    let mut frontier: Vec<(usize, usize, [f32; 3])> = Vec::new();
    while remaining > 0 {
        frontier.clear();
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let p = y * w + x;
                if filled[p] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut acc = [0.0f32; 3];
                let mut cnt = 0usize;
                for ny in y0..=y1 {
                    let row = ny * w;
                    for nx in x0..=x1 {
                        let np = row + nx;
                        if filled[np] {
                            let ni = np * 3;
                            acc[0] += rgb[ni];
                            acc[1] += rgb[ni + 1];
                            acc[2] += rgb[ni + 2];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / (cnt as f32);
                    frontier.push((y, x, [acc[0] * inv, acc[1] * inv, acc[2] * inv]));
                }
            }
        }
        if frontier.is_empty() {
            break;
        }
        for &(y, x, col) in &frontier {
            let p = y * w + x;
            let i = p * 3;
            rgb[i] = col[0];
            rgb[i + 1] = col[1];
            rgb[i + 2] = col[2];
            filled[p] = true;
            remaining = remaining.saturating_sub(1);
        }
    }
}

/// Evaluates patch distance between `(ty, tx)` and donor `(sy, sx)` combining RGB + `(luma, |dx|, |dy|)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn patch_cost(
    rgb: &[f32],
    feat: &[[f32; 3]],
    hole: &[bool],
    h: usize,
    w: usize,
    ty: isize,
    tx: isize,
    sy: isize,
    sx: isize,
    pr: isize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut wsum = 0.0f32;
    for dy in -pr..=pr {
        let y_t = ty + dy;
        let y_s = sy + dy;
        if y_t < 0 || y_t >= h as isize || y_s < 0 || y_s >= h as isize {
            return f32::INFINITY;
        }
        let rt = (y_t as usize) * w;
        let rs = (y_s as usize) * w;
        for dx in -pr..=pr {
            let x_t = tx + dx;
            let x_s = sx + dx;
            if x_t < 0 || x_t >= w as isize || x_s < 0 || x_s >= w as isize {
                return f32::INFINITY;
            }
            let ps = rs + x_s as usize;
            // Donor patch must stay strictly outside the damaged hole
            if hole[ps] {
                return f32::INFINITY;
            }
            let pt = rt + x_t as usize;
            // Weight known boundary pixels 3x higher than onion-peeled interior estimates
            let wt = if hole[pt] { 0.35 } else { 1.0 };
            let it = pt * 3;
            let is = ps * 3;
            let dr = rgb[it] - rgb[is];
            let dg = rgb[it + 1] - rgb[is + 1];
            let db = rgb[it + 2] - rgb[is + 2];
            let f_t = feat[pt];
            let f_s = feat[ps];
            let gx = f_t[1] - f_s[1];
            let gy = f_t[2] - f_s[2];
            sum += wt * (dr * dr + dg * dg + db * db + 0.5 * (gx * gx + gy * gy));
            wsum += wt;
        }
    }
    if wsum > 0.0 {
        sum / wsum
    } else {
        f32::INFINITY
    }
}

/// Seamless 32-bit float Poisson donor healing for circular/arbitrary masks when a donor patch is known.
#[pyfunction]
#[pyo3(signature = (target_patch, source_patch, hole_mask, poisson_iters=120))]
pub fn poisson_heal_donor_rs<'py>(
    py: Python<'py>,
    target_patch: PyReadonlyArray3<'py, f32>,
    source_patch: PyReadonlyArray3<'py, f32>,
    hole_mask: PyReadonlyArray2<'py, f32>,
    poisson_iters: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let t_view = target_patch.as_array();
    let s_view = source_patch.as_array();
    let m_view = hole_mask.as_array();
    let (h, w, c) = t_view.dim();
    if c != 3 || s_view.dim() != (h, w, 3) || m_view.dim() != (h, w) {
        return Err(PyValueError::new_err(
            "Expected matching (H, W, 3) target/source and (H, W) hole_mask",
        ));
    }
    let t_slice = t_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("target_patch must be C-contiguous"))?;
    let s_slice = s_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("source_patch must be C-contiguous"))?;
    let m_slice = m_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("hole_mask must be C-contiguous"))?;

    let out_vec = py.allow_threads(|| {
        let hole: Vec<bool> = m_slice.iter().map(|&v| v > 0.05).collect();
        solve_poisson_membrane_rgb(t_slice, s_slice, &hole, h, w, poisson_iters)
    });

    Ok(Array3::from_shape_vec((h, w, 3), out_vec)
        .unwrap()
        .into_pyarray(py))
}

/// Computes padded bounding boxes for 8-connected components of `mask_slice > 0.05`
/// and merges boxes that overlap so distant strokes/spots heal in tiny independent ROIs.
fn compute_component_rois(
    mask_slice: &[f32],
    full_h: usize,
    full_w: usize,
    margin: usize,
) -> Vec<(usize, usize, usize, usize)> {
    let npix = full_h * full_w;
    let mut visited = vec![false; npix];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut boxes: Vec<(usize, usize, usize, usize)> = Vec::new();

    for y in 0..full_h {
        let row = y * full_w;
        for x in 0..full_w {
            let p = row + x;
            if visited[p] || mask_slice[p] <= 0.05 {
                continue;
            }
            visited[p] = true;
            stack.push((y, x));
            let (mut min_x, mut max_x) = (x, x);
            let (mut min_y, mut max_y) = (y, y);

            while let Some((cy, cx)) = stack.pop() {
                if cx < min_x { min_x = cx; }
                if cx > max_x { max_x = cx; }
                if cy < min_y { min_y = cy; }
                if cy > max_y { max_y = cy; }

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(full_h - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(full_w - 1);
                for ny in y0..=y1 {
                    let nrow = ny * full_w;
                    for nx in x0..=x1 {
                        let np = nrow + nx;
                        if !visited[np] && mask_slice[np] > 0.05 {
                            visited[np] = true;
                            stack.push((ny, nx));
                        }
                    }
                }
            }

            let rx0 = min_x.saturating_sub(margin);
            let ry0 = min_y.saturating_sub(margin);
            let rx1 = (max_x + 1 + margin).min(full_w);
            let ry1 = (max_y + 1 + margin).min(full_h);
            boxes.push((rx0, ry0, rx1, ry1));
        }
    }

    // Merge overlapping padded ROIs iteratively
    let mut merged = true;
    while merged && boxes.len() > 1 {
        merged = false;
        'outer: for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let (ax0, ay0, ax1, ay1) = boxes[i];
                let (bx0, by0, bx1, by1) = boxes[j];
                if ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1 {
                    boxes[i] = (ax0.min(bx0), ay0.min(by0), ax1.max(bx1), ay1.max(by1));
                    boxes.swap_remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    boxes
}

/// Runs non-local PatchMatch + Poisson seam hiding on a single `(rx0..rx1, ry0..ry1)` ROI.
#[allow(clippy::too_many_arguments)]
fn inpaint_roi_region(
    img_slice: &[f32],
    mask_slice: &[f32],
    out: &mut [f32],
    full_w: usize,
    rx0: usize,
    ry0: usize,
    rx1: usize,
    ry1: usize,
    pr: usize,
    sr: usize,
    poisson_iters: usize,
) {
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;

    let mut roi_orig = vec![0.0f32; rh * rw * 3];
    let mut roi_hole = vec![false; rh * rw];
    let mut hole_list: Vec<(usize, usize)> = Vec::new();
    for y in 0..rh {
        let sy = ry0 + y;
        let src_off = (sy * full_w + rx0) * 3;
        let dst_off = y * rw * 3;
        roi_orig[dst_off..dst_off + rw * 3]
            .copy_from_slice(&img_slice[src_off..src_off + rw * 3]);
        let m_src = sy * full_w + rx0;
        let m_dst = y * rw;
        for x in 0..rw {
            if mask_slice[m_src + x] > 0.05 {
                roi_hole[m_dst + x] = true;
                hole_list.push((y, x));
            }
        }
    }

    if hole_list.is_empty() {
        return;
    }

    // 1. Onion-peel initialization for boundary-aware patch matching
    let mut roi_guide = roi_orig.clone();
    onion_peel_init(&mut roi_guide, &roi_hole, rh, rw);

    if rw >= 2 * pr + 1 && rh >= 2 * pr + 1 {
        let feat = build_texture_features(&roi_guide, rh, rw);

        // 2. Initialize NNF (Nearest-Neighbor Field) strictly to valid donor coordinates
        let mut nnf_x = vec![0i32; rh * rw];
        let mut nnf_y = vec![0i32; rh * rw];
        let mut nnf_cost = vec![f32::INFINITY; rh * rw];
        let mut rng = 0x9e3779b9u32 ^ ((rh as u32) << 16) ^ (rw as u32) ^ ((rx0 as u32) << 8);
        let pri = pr as isize;
        let sri = sr as isize;

        for &(y, x) in &hole_list {
            let p = y * rw + x;
            let mut best_c = f32::INFINITY;
            let mut best_sx = x as i32;
            let mut best_sy = y as i32;

            for _ in 0..24 {
                let ox = (xorshift32(&mut rng) % (2 * sr as u32 + 1)) as isize - sri;
                let oy = (xorshift32(&mut rng) % (2 * sr as u32 + 1)) as isize - sri;
                let sx = (x as isize + ox).clamp(pri, (rw as isize) - 1 - pri);
                let sy = (y as isize + oy).clamp(pri, (rh as isize) - 1 - pri);
                let c = patch_cost(&roi_guide, &feat, &roi_hole, rh, rw, y as isize, x as isize, sy, sx, pri);
                if c < best_c {
                    best_c = c;
                    best_sx = sx as i32;
                    best_sy = sy as i32;
                }
            }
            nnf_x[p] = best_sx;
            nnf_y[p] = best_sy;
            nnf_cost[p] = best_c;
        }

        // 3. Multi-pass PatchMatch propagation + exponentially shrinking random search
        for pass in 0..4usize {
            let rev = (pass & 1) == 1;
            let iter_indices: Box<dyn Iterator<Item = usize>> = if rev {
                Box::new((0..hole_list.len()).rev())
            } else {
                Box::new(0..hole_list.len())
            };

            for idx in iter_indices {
                let (y, x) = hole_list[idx];
                let p = y * rw + x;
                let mut best_c = nnf_cost[p];
                let mut best_sx = nnf_x[p] as isize;
                let mut best_sy = nnf_y[p] as isize;

                let step: isize = if rev { 1 } else { -1 };
                for &(ny_off, nx_off) in &[(0isize, step), (step, 0isize)] {
                    let ny = y as isize + ny_off;
                    let nx = x as isize + nx_off;
                    if ny >= 0 && ny < rh as isize && nx >= 0 && nx < rw as isize {
                        let np = (ny as usize) * rw + (nx as usize);
                        if roi_hole[np] && nnf_cost[np].is_finite() {
                            let cand_sx = nnf_x[np] as isize - nx_off;
                            let cand_sy = nnf_y[np] as isize - ny_off;
                            let c = patch_cost(
                                &roi_guide, &feat, &roi_hole, rh, rw, y as isize, x as isize, cand_sy, cand_sx, pri,
                            );
                            if c < best_c {
                                best_c = c;
                                best_sx = cand_sx;
                                best_sy = cand_sy;
                            }
                        }
                    }
                }

                let mut rad = sri;
                while rad >= 2 {
                    let span = (2 * rad + 1) as u32;
                    let ox = (xorshift32(&mut rng) % span) as isize - rad;
                    let oy = (xorshift32(&mut rng) % span) as isize - rad;
                    let cand_sx = (best_sx + ox).clamp(pri, (rw as isize) - 1 - pri);
                    let cand_sy = (best_sy + oy).clamp(pri, (rh as isize) - 1 - pri);
                    let c = patch_cost(
                        &roi_guide, &feat, &roi_hole, rh, rw, y as isize, x as isize, cand_sy, cand_sx, pri,
                    );
                    if c < best_c {
                        best_c = c;
                        best_sx = cand_sx;
                        best_sy = cand_sy;
                    }
                    rad /= 2;
                }

                nnf_x[p] = best_sx as i32;
                nnf_y[p] = best_sy as i32;
                nnf_cost[p] = best_c;
            }
        }

        // 4. Grain-preserving best-patch copy (copies exact donor pixel, no averaging blur)
        for &(y, x) in &hole_list {
            let p = y * rw + x;
            if nnf_cost[p].is_finite() {
                let sp = (nnf_y[p] as usize) * rw + (nnf_x[p] as usize);
                let si = sp * 3;
                let di = p * 3;
                roi_guide[di] = roi_orig[si];
                roi_guide[di + 1] = roi_orig[si + 1];
                roi_guide[di + 2] = roi_orig[si + 2];
            }
        }
    }

    // 5. Exact Poisson membrane seam hiding in gradient domain
    let roi_healed = solve_poisson_membrane_rgb(
        &roi_orig,
        &roi_guide,
        &roi_hole,
        rh,
        rw,
        poisson_iters,
    );

    for &(y, x) in &hole_list {
        let fy = ry0 + y;
        let fx = rx0 + x;
        let di = (fy * full_w + fx) * 3;
        let si = (y * rw + x) * 3;
        out[di] = roi_healed[si];
        out[di + 1] = roi_healed[si + 1];
        out[di + 2] = roi_healed[si + 2];
    }
}

/// Non-local PatchMatch Inpainting (grain-preserving best-patch copy) + Poisson membrane seam hiding.
/// Segments `hole_mask` by connected component ROIs so distant trails/spots heal in milliseconds.
#[pyfunction]
#[pyo3(signature = (img_rgb, hole_mask, patch_radius=4, search_radius=48, poisson_iters=120))]
pub fn inpaint_nonlocal_poisson_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    hole_mask: PyReadonlyArray2<'py, f32>,
    patch_radius: usize,
    search_radius: usize,
    poisson_iters: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let img_view = img_rgb.as_array();
    let mask_view = hole_mask.as_array();
    let (full_h, full_w, c) = img_view.dim();
    if full_h == 0 || full_w == 0 || c != 3 || mask_view.dim() != (full_h, full_w) {
        return Err(PyValueError::new_err(
            "Expected non-empty (H, W, 3) img_rgb and (H, W) hole_mask",
        ));
    }
    let img_slice = img_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_rgb must be C-contiguous"))?;
    let mask_slice = mask_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("hole_mask must be C-contiguous"))?;

    let pr = patch_radius.clamp(2, 8);
    let sr = search_radius.clamp(12, 128);

    let out_vec = py.allow_threads(|| {
        let margin = sr + pr + 4;
        let rois = compute_component_rois(mask_slice, full_h, full_w, margin);
        let mut out = img_slice.to_vec();
        for (rx0, ry0, rx1, ry1) in rois {
            inpaint_roi_region(
                img_slice,
                mask_slice,
                &mut out,
                full_w,
                rx0,
                ry0,
                rx1,
                ry1,
                pr,
                sr,
                poisson_iters,
            );
        }
        out
    });

    Ok(Array3::from_shape_vec((full_h, full_w, 3), out_vec)
        .unwrap()
        .into_pyarray(py))
}

fn pick_donor_source_core(
    luma: &[f32],
    h: usize,
    w: usize,
    tx_norm: f32,
    ty_norm: f32,
    radius_norm: f32,
    existing_spots: &[(f32, f32, f32)],
    avoid_offset: Option<(f32, f32)>,
) -> Option<(f32, f32)> {
    if h == 0 || w == 0 {
        return None;
    }
    let wf = w as f32;
    let hf = h as f32;
    let long_edge = wf.max(hf);
    let tx = tx_norm * wf;
    let ty = ty_norm * hf;
    let r_px = (radius_norm * long_edge).max(1.0);
    let r_around = r_px * 1.3;
    let r_inner = r_px * 0.6;

    let mut spoke_cos = [0.0f32; 24];
    let mut spoke_sin = [0.0f32; 24];
    for k in 0..24 {
        let a = (k as f32) * (std::f32::consts::TAU / 24.0);
        spoke_cos[k] = a.cos();
        spoke_sin[k] = a.sin();
    }

    let mut valid_idx = Vec::with_capacity(24);
    let mut targ_vals = Vec::with_capacity(24);
    for k in 0..24 {
        let sx = (tx + spoke_cos[k] * r_around).round() as isize;
        let sy = (ty + spoke_sin[k] * r_around).round() as isize;
        if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
            valid_idx.push(k);
            targ_vals.push(luma[(sy as usize) * w + (sx as usize)]);
        }
    }
    if valid_idx.len() < 4 {
        return None;
    }

    let rings = [2.4f32, 3.2, 4.2];
    let mut best_offset: Option<(f32, f32)> = None;
    let mut best_score = f32::INFINITY;

    for &ring_mult in &rings {
        let dist = r_px * ring_mult;
        for i in 0..16 {
            let angle = (i as f32) * (std::f32::consts::TAU / 16.0);
            let dx = angle.cos() * dist;
            let dy = angle.sin() * dist;
            let cx = tx + dx;
            let cy = ty + dy;

            if cx - r_around < 0.0 || cx + r_around >= wf || cy - r_around < 0.0 || cy + r_around >= hf {
                continue;
            }

            if let Some((aox, aoy)) = avoid_offset {
                let adx = aox * wf;
                let ady = aoy * hf;
                if (dx - adx).hypot(dy - ady) < r_px {
                    continue;
                }
            }

            let norm_cx = cx / wf;
            let norm_cy = cy / hf;
            let mut collision = false;
            for &(ox, oy, orad) in existing_spots {
                if (norm_cx - ox).hypot(norm_cy - oy) < (radius_norm + orad) {
                    collision = true;
                    break;
                }
            }
            if collision {
                continue;
            }

            let mut diff_sum = 0.0f32;
            let mut diff_cnt = 0usize;
            for (&k, &t_val) in valid_idx.iter().zip(targ_vals.iter()) {
                let sx = (cx + spoke_cos[k] * r_around).round() as isize;
                let sy = (cy + spoke_sin[k] * r_around).round() as isize;
                if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                    let d = luma[(sy as usize) * w + (sx as usize)] - t_val;
                    diff_sum += d * d;
                    diff_cnt += 1;
                }
            }
            if diff_cnt < 4 {
                continue;
            }
            let diff_score = diff_sum / (diff_cnt as f32);

            let mut sum_in = 0.0f32;
            let mut sum_sq = 0.0f32;
            let mut in_cnt = 0usize;
            for k in 0..24 {
                let sx = (cx + spoke_cos[k] * r_inner).round() as isize;
                let sy = (cy + spoke_sin[k] * r_inner).round() as isize;
                if sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize {
                    let v = luma[(sy as usize) * w + (sx as usize)];
                    sum_in += v;
                    sum_sq += v * v;
                    in_cnt += 1;
                }
            }
            if in_cnt == 0 {
                continue;
            }
            let mean_in = sum_in / (in_cnt as f32);
            let var_score = ((sum_sq / (in_cnt as f32)) - mean_in * mean_in).max(0.0);
            let total_score = diff_score + 2.0 * var_score;

            if total_score < best_score {
                best_score = total_score;
                best_offset = Some((dx / wf, dy / hf));
            }
        }
    }

    best_offset
}

/// Fast Rust donor patch selector over 48 concentric ring candidates around `(tx_norm, ty_norm)`.
#[pyfunction]
#[pyo3(signature = (luma, tx_norm, ty_norm, radius_norm, existing_spots=None, avoid_offset=None))]
pub fn pick_donor_source_rs(
    py: Python<'_>,
    luma: PyReadonlyArray2<'_, f32>,
    tx_norm: f32,
    ty_norm: f32,
    radius_norm: f32,
    existing_spots: Option<Vec<(f32, f32, f32)>>,
    avoid_offset: Option<(f32, f32)>,
) -> PyResult<Option<(f32, f32)>> {
    let view = luma.as_array();
    let (h, w) = view.dim();
    let slice = view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("luma must be C-contiguous"))?;
    let spots = existing_spots.unwrap_or_default();
    let res = py.allow_threads(|| {
        pick_donor_source_core(slice, h, w, tx_norm, ty_norm, radius_norm, &spots, avoid_offset)
    });
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisson_membrane_preserves_constant_field_and_clamps() {
        let (h, w) = (7usize, 7usize);
        let target = vec![0.35f32; h * w * 3];
        let guide = vec![0.35f32; h * w * 3];
        let mut hole = vec![false; h * w];
        for y in 2..=4 {
            for x in 2..=4 {
                hole[y * w + x] = true;
            }
        }
        let healed = solve_poisson_membrane_rgb(&target, &guide, &hole, h, w, 64);
        assert_eq!(healed.len(), target.len());
        for &v in &healed {
            assert!((v - 0.35).abs() < 1e-4);
        }
    }

    #[test]
    fn poisson_membrane_preserves_hdr_highlights() {
        let (h, w) = (7usize, 7usize);
        let target = vec![2.4f32; h * w * 3];
        let guide = vec![2.4f32; h * w * 3];
        let mut hole = vec![false; h * w];
        hole[3 * w + 3] = true;
        let healed = solve_poisson_membrane_rgb(&target, &guide, &hole, h, w, 64);
        let center = (3 * w + 3) * 3;
        assert!((healed[center] - 2.4).abs() < 1e-3);
    }

    #[test]
    fn connected_component_rois_split_distant_holes_and_merge_nearby() {
        let (h, w) = (200usize, 200usize);
        let mut mask = vec![0.0f32; h * w];
        // Two distant spots
        mask[10 * w + 10] = 1.0;
        mask[185 * w + 185] = 1.0;
        let rois = compute_component_rois(&mask, h, w, 12);
        assert_eq!(rois.len(), 2);

        // Two nearby spots merge into 1 ROI
        let mut mask2 = vec![0.0f32; h * w];
        mask2[50 * w + 50] = 1.0;
        mask2[55 * w + 55] = 1.0;
        let rois2 = compute_component_rois(&mask2, h, w, 12);
        assert_eq!(rois2.len(), 1);
    }

    #[test]
    fn pick_donor_avoids_noisy_half() {
        let (h, w) = (128usize, 128usize);
        let mut luma = vec![0.2f32; h * w];
        // Make right half noisy/bright so donor should be picked on left half (dx < 0)
        for y in 0..h {
            for x in (w / 2 + 2)..w {
                luma[y * w + x] = if (x + y) % 2 == 0 { 0.9 } else { 0.1 };
            }
        }
        let off = pick_donor_source_core(&luma, h, w, 0.5, 0.5, 0.04, &[], None);
        assert!(off.is_some());
        let (ox, _oy) = off.unwrap();
        assert!(ox < 0.0, "expected donor in clean left half, got ox={}", ox);
    }

    #[test]
    fn build_texture_features_detects_horizontal_gradient() {
        let (h, w) = (3usize, 4usize);
        let mut rgb = vec![0.0f32; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                let v = x as f32 * 0.2;
                let i = (y * w + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v;
                rgb[i + 2] = v;
            }
        }
        let feat = build_texture_features(&rgb, h, w);
        assert_eq!(feat.len(), h * w);
        // En (1, 1): luma = 0.2, dx = |0.4 - 0.0| = 0.4, dy = 0.0
        assert!((feat[1 * w + 1][0] - 0.2).abs() < 1e-5);
        assert!((feat[1 * w + 1][1] - 0.4).abs() < 1e-5);
        assert!(feat[1 * w + 1][2].abs() < 1e-5);
    }
}
