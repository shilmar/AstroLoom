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

    for &(y, x) in &hole_coords {
        let i = (y * w + x) * 3;
        u[i] = u[i].clamp(0.0, 1.0);
        u[i + 1] = u[i + 1].clamp(0.0, 1.0);
        u[i + 2] = u[i + 2].clamp(0.0, 1.0);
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

/// Non-local PatchMatch Inpainting (grain-preserving best-patch copy) + Poisson membrane seam hiding.
/// Automatically crops to the tight ROI around `hole_mask`, so 24–60 MP images heal in milliseconds.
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
        let mut min_x = full_w;
        let mut min_y = full_h;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut any_hole = false;
        for y in 0..full_h {
            let row = y * full_w;
            for x in 0..full_w {
                if mask_slice[row + x] > 0.05 {
                    any_hole = true;
                    if x < min_x { min_x = x; }
                    if x > max_x { max_x = x; }
                    if y < min_y { min_y = y; }
                    if y > max_y { max_y = y; }
                }
            }
        }
        if !any_hole {
            return img_slice.to_vec();
        }

        // Crop local ROI around the damaged region
        let margin = sr + pr + 4;
        let rx0 = min_x.saturating_sub(margin);
        let ry0 = min_y.saturating_sub(margin);
        let rx1 = (max_x + 1 + margin).min(full_w);
        let ry1 = (max_y + 1 + margin).min(full_h);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;

        let mut roi_orig = vec![0.0f32; rh * rw * 3];
        let mut roi_hole = vec![false; rh * rw];
        for y in 0..rh {
            let sy = ry0 + y;
            let src_off = (sy * full_w + rx0) * 3;
            let dst_off = y * rw * 3;
            roi_orig[dst_off..dst_off + rw * 3]
                .copy_from_slice(&img_slice[src_off..src_off + rw * 3]);
            let m_src = sy * full_w + rx0;
            let m_dst = y * rw;
            for x in 0..rw {
                roi_hole[m_dst + x] = mask_slice[m_src + x] > 0.05;
            }
        }

        // 1. Onion-peel initialization for boundary-aware patch matching
        let mut roi_work = roi_orig.clone();
        onion_peel_init(&mut roi_work, &roi_hole, rh, rw);

        // Collect all hole coordinates inside ROI
        let mut hole_list: Vec<(usize, usize)> = Vec::new();
        for y in 0..rh {
            let row = y * rw;
            for x in 0..rw {
                if roi_hole[row + x] {
                    hole_list.push((y, x));
                }
            }
        }

        let mut roi_guide = roi_work;
        if rw >= 2 * pr + 1 && rh >= 2 * pr + 1 {
            let feat = build_texture_features(&roi_guide, rh, rw);

            // 2. Initialize NNF (Nearest-Neighbor Field) strictly to valid donor coordinates
            let mut nnf_x = vec![0i32; rh * rw];
            let mut nnf_y = vec![0i32; rh * rw];
            let mut nnf_cost = vec![f32::INFINITY; rh * rw];
            let mut rng = 0x9e3779b9u32 ^ ((rh as u32) << 16) ^ (rw as u32);
            let pri = pr as isize;
            let sri = sr as isize;

            for &(y, x) in &hole_list {
                let p = y * rw + x;
                let mut best_c = f32::INFINITY;
                let mut best_sx = x as i32;
                let mut best_sy = y as i32;

                // Sample valid ring/random candidates around (y, x)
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

                    // Spatial propagation from already-visited neighbors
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

                    // Random search around current best offset with shrinking radius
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

        // Write healed ROI back into full image
        let mut out = img_slice.to_vec();
        for &(y, x) in &hole_list {
            let fy = ry0 + y;
            let fx = rx0 + x;
            let di = (fy * full_w + fx) * 3;
            let si = (y * rw + x) * 3;
            out[di] = roi_healed[si];
            out[di + 1] = roi_healed[si + 1];
            out[di + 2] = roi_healed[si + 2];
        }
        out
    });

    Ok(Array3::from_shape_vec((full_h, full_w, 3), out_vec)
        .unwrap()
        .into_pyarray(py))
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
