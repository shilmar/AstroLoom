//! Bounded Order-Statistic Rank Filter using 4096-bin Fenwick Trees (Binary Indexed Trees).
//! Supports Disc, Square, and Diamond footprints up to radius 250 and any percentile in [0.0, 1.0]
//! (e.g., 5% morphological background floor, 15-30% star reduction, 50% exact median).
//! Sliding-window chord updates give O(r log B) per pixel regardless of neighborhood area r^2,
//! parallelized cleanly across image rows with Rayon.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const BINS: usize = 4096;

#[derive(Clone, Copy, Debug)]
enum FootprintShape {
    Disc,
    Square,
    Diamond,
}

impl FootprintShape {
    fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "square" | "box" => Self::Square,
            "diamond" => Self::Diamond,
            _ => Self::Disc,
        }
    }
}

struct Fenwick4096 {
    tree: [i32; BINS + 1],
    total: i32,
}

impl Fenwick4096 {
    #[inline]
    fn new() -> Self {
        Self {
            tree: [0; BINS + 1],
            total: 0,
        }
    }

    #[inline(always)]
    fn add(&mut self, bin: usize, delta: i32) {
        self.total += delta;
        let mut idx = bin + 1;
        while idx <= BINS {
            self.tree[idx] += delta;
            idx += idx & idx.wrapping_neg();
        }
    }

    /// Returns the smallest 0-based bin index whose cumulative count is strictly greater than `target_rank`.
    /// Uses O(log2(4096)) = 12 binary-lifting steps with zero divisions.
    #[inline(always)]
    fn find_kth(&self, target_rank: i32) -> usize {
        let mut pos = 0usize;
        let mut acc = 0i32;
        let mut bit = BINS >> 1; // 2048 (highest power of 2 < BINS, since BINS == 4096)
        // Check full 4096 via bit starting at 2048; max pos reached is 4095
        while bit > 0 {
            let next = pos + bit;
            if next <= BINS && acc + self.tree[next] <= target_rank {
                acc += self.tree[next];
                pos = next;
            }
            bit >>= 1;
        }
        pos.min(BINS - 1)
    }
}

/// Precomputed horizontal chord `(dy, half_width)` for each row offset of the footprint.
fn build_chords(radius: usize, shape: FootprintShape) -> Vec<(isize, isize)> {
    let r = radius as isize;
    let r2 = (radius * radius) as isize;
    let mut chords = Vec::with_capacity(2 * radius + 1);
    for dy in -r..=r {
        let hw = match shape {
            FootprintShape::Square => r,
            FootprintShape::Diamond => r - dy.abs(),
            FootprintShape::Disc => {
                let rem = (r2 - dy * dy).max(0) as f64;
                rem.sqrt().floor() as isize
            }
        };
        chords.push((dy, hw));
    }
    chords
}

#[inline(always)]
fn clamp_idx(v: isize, len: usize) -> usize {
    v.clamp(0, (len as isize) - 1) as usize
}

/// Core 2D Fenwick Rank filter over a contiguous `(h, w)` f32 plane.
fn rank_filter_plane(
    src: &[f32],
    h: usize,
    w: usize,
    radius: usize,
    percentile: f32,
    shape: FootprintShape,
) -> Vec<f32> {
    if radius == 0 || h == 0 || w == 0 {
        return src.to_vec();
    }
    let r = radius.min(250);
    let pct = percentile.clamp(0.0, 1.0);

    // Dynamic range mapping to preserve precision on both [0, 1] and HDR linear images
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in src {
        if v.is_finite() {
            if v < vmin { vmin = v; }
            if v > vmax { vmax = v; }
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() || (vmax - vmin) <= 1e-9 {
        return src.to_vec();
    }
    let scale_to_bin = ((BINS - 1) as f32) / (vmax - vmin);
    let scale_from_bin = (vmax - vmin) / ((BINS - 1) as f32);

    let mut q_img = vec![0u16; h * w];
    q_img
        .par_iter_mut()
        .zip(src.par_iter())
        .for_each(|(dst, &v)| {
            let b = ((v - vmin) * scale_to_bin).round().clamp(0.0, (BINS - 1) as f32) as u16;
            *dst = b;
        });

    let chords = build_chords(r, shape);
    let mut out = vec![0.0f32; h * w];

    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let mut ft = Fenwick4096::new();
            let yi = y as isize;

            // Initialize Fenwick tree for x = 0
            for &(dy, hw) in &chords {
                let ry = clamp_idx(yi + dy, h) * w;
                for dx in -hw..=hw {
                    let rx = clamp_idx(dx, w);
                    ft.add(q_img[ry + rx] as usize, 1);
                }
            }

            let target_rank = (((ft.total - 1).max(0) as f32) * pct).round() as i32;
            out_row[0] = vmin + (ft.find_kth(target_rank) as f32) * scale_from_bin;

            // Slide window horizontally across row: O(r log B) per pixel!
            for x in 1..w {
                let xi = x as isize;
                for &(dy, hw) in &chords {
                    let ry = clamp_idx(yi + dy, h) * w;
                    let old_x = clamp_idx(xi - 1 - hw, w);
                    let new_x = clamp_idx(xi + hw, w);
                    if old_x != new_x {
                        ft.add(q_img[ry + old_x] as usize, -1);
                        ft.add(q_img[ry + new_x] as usize, 1);
                    }
                }
                let bin = ft.find_kth(target_rank);
                out_row[x] = vmin + (bin as f32) * scale_from_bin;
            }
        });

    out
}

/// 2D Fenwick-Tree Order-Statistic Rank Filter (Disc/Square/Diamond, any percentile 0..1).
#[pyfunction]
#[pyo3(signature = (img_2d, radius=5, percentile=0.5, shape="disc"))]
pub fn rank_filter_fenwick_2d_rs<'py>(
    py: Python<'py>,
    img_2d: PyReadonlyArray2<'py, f32>,
    radius: usize,
    percentile: f32,
    shape: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let view = img_2d.as_array();
    let (h, w) = view.dim();
    if h == 0 || w == 0 {
        return Ok(Array2::zeros((h, w)).into_pyarray(py));
    }
    let slice = view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_2d must be C-contiguous float32"))?;
    let fp = FootprintShape::from_str(shape);
    let out_vec = py.allow_threads(|| rank_filter_plane(slice, h, w, radius, percentile, fp));
    Ok(Array2::from_shape_vec((h, w), out_vec)
        .unwrap()
        .into_pyarray(py))
}

/// 3-channel RGB Fenwick-Tree Order-Statistic Rank Filter (Disc/Square/Diamond, any percentile 0..1).
#[pyfunction]
#[pyo3(signature = (img_rgb, radius=5, percentile=0.5, shape="disc"))]
pub fn rank_filter_fenwick_rgb_rs<'py>(
    py: Python<'py>,
    img_rgb: PyReadonlyArray3<'py, f32>,
    radius: usize,
    percentile: f32,
    shape: &str,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let view = img_rgb.as_array();
    let (h, w, c) = view.dim();
    if c != 3 {
        return Err(PyValueError::new_err("Expected (H, W, 3) float32 array"));
    }
    if h == 0 || w == 0 {
        return Ok(Array3::zeros((h, w, 3)).into_pyarray(py));
    }
    let slice = view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_rgb must be C-contiguous float32"))?;
    let fp = FootprintShape::from_str(shape);

    let out_vec = py.allow_threads(|| {
        let npix = h * w;
        let mut ch_planes = [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]];
        for p in 0..npix {
            let i = p * 3;
            ch_planes[0][p] = slice[i];
            ch_planes[1][p] = slice[i + 1];
            ch_planes[2][p] = slice[i + 2];
        }
        let res_r = rank_filter_plane(&ch_planes[0], h, w, radius, percentile, fp);
        let res_g = rank_filter_plane(&ch_planes[1], h, w, radius, percentile, fp);
        let res_b = rank_filter_plane(&ch_planes[2], h, w, radius, percentile, fp);

        let mut out = vec![0.0f32; npix * 3];
        out.par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let off = y * w;
                for x in 0..w {
                    let p = off + x;
                    let o = x * 3;
                    row[o] = res_r[p];
                    row[o + 1] = res_g[p];
                    row[o + 2] = res_b[p];
                }
            });
        out
    });

    Ok(Array3::from_shape_vec((h, w, 3), out_vec)
        .unwrap()
        .into_pyarray(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_filter_square_median_matches_exact_middle_value() {
        let (h, w) = (5usize, 5usize);
        let src: Vec<f32> = (0..(h * w)).map(|i| i as f32 / 24.0).collect();
        let med = rank_filter_plane(&src, h, w, 1, 0.5, FootprintShape::Square);
        assert_eq!(med.len(), src.len());
        // Centro (2, 2) = índice 12; su vecindario 3x3 es simétrico respecto a 12/24 = 0.5
        assert!((med[2 * w + 2] - 0.5).abs() < 1e-3);

        // Radio 0 devuelve copia sin cambios
        let unchanged = rank_filter_plane(&src, h, w, 0, 0.5, FootprintShape::Disc);
        assert_eq!(unchanged, src);
    }
}
