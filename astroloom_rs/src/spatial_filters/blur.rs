use crate::scratch;
use rayon::prelude::*;

#[inline(always)]
pub(super) fn median_f32_slice(data: &mut [f32]) -> f32 {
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
// 2D Gaussian Blur (3x3)
// ----------------------------------------------------------------------------
pub(super) fn gaussian_blur_3x3(src: &[f32], h: usize, w: usize) -> Vec<f32> {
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


#[inline(always)]
pub(super) fn reflect_idx(pos: isize, len: usize) -> usize {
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
pub(super) fn box_blur_h(src: &[f32], dst: &mut [f32], _h: usize, w: usize, r: usize) {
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
pub(super) fn box_blur_v(src: &[f32], dst: &mut [f32], h: usize, w: usize, r: usize) {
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
pub(super) fn fast_gaussian_blur_2d(src: &[f32], h: usize, w: usize, sigma: f32) -> scratch::Buf<f32> {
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


/// 7-tap separable Gaussian blur with sigma=1.5 for Sobel pre-smoothing.
pub(super) fn gaussian_blur_7x7_sigma15(src: &[f32], h: usize, w: usize) -> scratch::Buf<f32> {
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
pub(super) fn downsample_area_2d(src: &[f32], h: usize, w: usize, factor: usize) -> (scratch::Buf<f32>, usize, usize) {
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
pub(super) fn upsample_bilinear_2d(src: &[f32], sh: usize, sw: usize, h: usize, w: usize) -> scratch::Buf<f32> {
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


#[inline]
pub(super) fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear single-channel resampler aligned with GPU pixel centers so CPU/GPU downsampling
/// and Guided Upsampling match within floating-point rounding.
pub(super) fn resample_1ch_bilinear(src: &[f32], sh: usize, sw: usize, dh: usize, dw: usize) -> scratch::Buf<f32> {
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

pub(super) fn gaussian_1ch_2d_exact(src: &[f32], h: usize, w: usize, sigma: f32) -> scratch::Buf<f32> {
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

pub(super) fn box_blur_2d_scratch(src: &[f32], h: usize, w: usize, r: usize) -> scratch::Buf<f32> {
    let mut tmp = scratch::take::<f32>(h * w);
    let mut dst = scratch::take::<f32>(h * w);
    box_blur_h(src, &mut tmp, h, w, r);
    box_blur_v(&tmp, &mut dst, h, w, r);
    dst
}
