//! Primitivas matemáticas compartidas en `astroloom_rs`:
//! - Medianas O(N) in-place (`median_f32`, `median_f64`)
//! - Reflejos de borde OpenCV (`reflect_101` / `BORDER_REFLECT_101` y `reflect_border` / `BORDER_REFLECT`)
//! - Interpolación Hermite (`smoothstep_f32`) con convención GLSL/WGSL `(edge0, edge1, x)`
//! - Desenfoque gaussiano 1D/2D separable (`gaussian_kernel_1d`, `gaussian_blur_1d_reflect`, `gaussian_blur_2d_separable`)
//! - Motor compartido FFT 2D real (`next_fast_len_235`, `transpose_complex_blocked`, `RealFft2dPlan`)

use std::sync::Arc;

use num_complex::Complex;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use rustfft::FftPlanner;

use crate::scratch;

/// Mediana O(N) in-place sobre un slice mutable `f32`. Devuelve `0.0` si está vacío.
#[inline(always)]
pub fn median_f32(data: &mut [f32]) -> f32 {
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
        let val0 = *data[..mid]
            .iter()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(&val1);
        0.5 * (val0 + val1)
    }
}

/// Mediana O(N) in-place sobre un slice mutable `f64`. Devuelve `0.0` si está vacío.
#[inline(always)]
pub fn median_f64(data: &mut [f64]) -> f64 {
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
        let val0 = *data[..mid]
            .iter()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(&val1);
        0.5 * (val0 + val1)
    }
}

/// Mapeo de coordenadas con reflejo simétrico sin repetir borde (`BORDER_REFLECT_101`: `dcb|abc`).
#[inline(always)]
pub fn reflect_101(pos: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let m = (len - 1) as isize;
    let mut v = pos.abs();
    let cycle = 2 * m;
    v %= cycle;
    if v > m {
        v = cycle - v;
    }
    v as usize
}

/// Mapeo de coordenadas con reflejo de borde repitiendo el extremo (`BORDER_REFLECT`: `cba|abc`).
#[inline(always)]
pub fn reflect_border(pos: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let m = len as isize;
    let cycle = 2 * m;
    let r = pos.rem_euclid(cycle);
    if r >= m {
        (cycle - 1 - r) as usize
    } else {
        r as usize
    }
}

/// Interpolación Hermite suave en `[0, 1]` con orden canónico GLSL/WGSL `(edge0, edge1, x)`.
#[inline(always)]
pub fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Kernel gaussiano 1D normalizado de longitud `ksize` centrado en `ksize / 2`.
pub fn gaussian_kernel_1d(ksize: usize, sigma: f32) -> Vec<f32> {
    if ksize <= 1 || sigma <= 0.0 {
        return vec![1.0; ksize.max(1)];
    }
    let radius = (ksize / 2) as isize;
    let inv2s2 = 0.5 / (sigma * sigma).max(1e-8);
    let mut kernel = Vec::with_capacity(ksize);
    let mut sum = 0.0f32;
    for i in 0..ksize {
        let d = (i as isize - radius) as f32;
        let w = (-d * d * inv2s2).exp();
        kernel.push(w);
        sum += w;
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    for w in &mut kernel {
        *w *= inv_sum;
    }
    kernel
}

/// Desenfoque gaussiano 1D con frontera `BORDER_REFLECT_101`.
pub fn gaussian_blur_1d_reflect(src: &[f32], dst: &mut [f32], ksize: usize, sigma: f32) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if n == 1 || ksize <= 1 || sigma <= 0.0 {
        dst.copy_from_slice(src);
        return;
    }
    let radius = (ksize / 2) as isize;
    let kernel = gaussian_kernel_1d(ksize, sigma);
    for (i, out_v) in dst.iter_mut().enumerate().take(n) {
        let mut sum = 0.0f32;
        for (k_idx, &w) in kernel.iter().enumerate() {
            let pos = reflect_101(i as isize + k_idx as isize - radius, n);
            sum += src[pos] * w;
        }
        *out_v = sum;
    }
}

/// Desenfoque gaussiano 2D separable (`h x w`) con frontera `BORDER_REFLECT_101`, Rayon y `ScratchPool`.
pub fn gaussian_blur_2d_separable(
    src: &[f32],
    h: usize,
    w: usize,
    ksize: usize,
    sigma: f32,
) -> scratch::Buf<f32> {
    if h == 0 || w == 0 {
        return scratch::take::<f32>(0);
    }
    if ksize <= 1 || sigma <= 0.0 {
        return scratch::take_slice(src);
    }
    let radius = (ksize / 2) as isize;
    let kernel = gaussian_kernel_1d(ksize, sigma);

    let mut tmp = scratch::take::<f32>(h * w);
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        for (x, out_v) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (k_idx, &kw) in kernel.iter().enumerate() {
                let sx = reflect_101(x as isize + k_idx as isize - radius, w);
                acc += in_row[sx] * kw;
            }
            *out_v = acc;
        }
    });

    let mut dst = scratch::take::<f32>(h * w);
    dst.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let row_offsets: Vec<usize> = (0..kernel.len())
            .map(|k_idx| reflect_101(y as isize + k_idx as isize - radius, h) * w)
            .collect();
        for (x, out_v) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (&ro, &kw) in row_offsets.iter().zip(kernel.iter()) {
                acc += tmp[ro + x] * kw;
            }
            *out_v = acc;
        }
    });
    dst
}

/// Menor entero `>= target` (y `>= 2`) compuesto solo por factores 2, 3 y 5.
pub fn next_fast_len_235(target: usize, require_even: bool) -> usize {
    let mut n = target.max(2);
    if require_even && !n.is_multiple_of(2) {
        n += 1;
    }
    loop {
        let mut x = n;
        for &p in &[2usize, 3, 5] {
            while x.is_multiple_of(p) {
                x /= p;
            }
        }
        if x == 1 {
            return n;
        }
        n += if require_even { 2 } else { 1 };
    }
}

/// Transposición por bloques cache-friendly de una matriz compleja `(rows, cols) -> (cols, rows)`.
pub fn transpose_complex_blocked(
    src: &[Complex<f32>],
    dst: &mut [Complex<f32>],
    rows: usize,
    cols: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    const BLK: usize = 32;
    dst.par_chunks_exact_mut(rows)
        .enumerate()
        .for_each(|(c, dst_col)| {
            let mut r = 0;
            while r < rows {
                let r_end = (r + BLK).min(rows);
                for rr in r..r_end {
                    dst_col[rr] = src[rr * cols + c];
                }
                r = r_end;
            }
        });
}

/// Plan compartido FFT 2D real (`realfft` + `rustfft`) reutilizado por `deconv` y `eclipse::nafe`.
pub struct RealFft2dPlan {
    pub ph: usize,
    pub pw: usize,
    pub spec_w: usize,
    pub r2c: Arc<dyn realfft::RealToComplex<f32>>,
    pub c2r: Arc<dyn realfft::ComplexToReal<f32>>,
    pub c2c_fwd: Arc<dyn rustfft::Fft<f32>>,
    pub c2c_inv: Arc<dyn rustfft::Fft<f32>>,
}

impl RealFft2dPlan {
    pub fn new(ph: usize, pw: usize) -> Self {
        let mut r_planner = RealFftPlanner::<f32>::new();
        let r2c = r_planner.plan_fft_forward(pw);
        let c2r = r_planner.plan_fft_inverse(pw);

        let mut c_planner = FftPlanner::<f32>::new();
        let c2c_fwd = c_planner.plan_fft_forward(ph);
        let c2c_inv = c_planner.plan_fft_inverse(ph);

        Self {
            ph,
            pw,
            spec_w: pw / 2 + 1,
            r2c,
            c2r,
            c2c_fwd,
            c2c_inv,
        }
    }

    pub fn forward_2d(&self, in_real: &[f32], out_spec: &mut [Complex<f32>]) {
        let (ph, pw, spec_w) = (self.ph, self.pw, self.spec_w);
        if ph == 0 || pw == 0 {
            return;
        }
        let mut row_spec = scratch::take_zeroed::<Complex<f32>>(ph * spec_w);
        row_spec
            .par_chunks_exact_mut(spec_w)
            .enumerate()
            .for_each_init(
                || (vec![0.0f32; pw], self.r2c.make_scratch_vec()),
                |(r_in, scratch), (y, r_spec)| {
                    r_in.copy_from_slice(&in_real[y * pw..(y + 1) * pw]);
                    let _ = self.r2c.process_with_scratch(r_in, r_spec, scratch);
                },
            );

        let mut spec_t = scratch::take_zeroed::<Complex<f32>>(spec_w * ph);
        transpose_complex_blocked(&row_spec, &mut spec_t, ph, spec_w);

        let col_scratch_len = self.c2c_fwd.get_inplace_scratch_len();
        spec_t.par_chunks_exact_mut(ph).for_each_init(
            || vec![Complex::new(0.0f32, 0.0f32); col_scratch_len],
            |scratch, col| {
                self.c2c_fwd.process_with_scratch(col, scratch);
            },
        );

        transpose_complex_blocked(&spec_t, out_spec, spec_w, ph);
    }

    pub fn inverse_2d(&self, in_spec: &[Complex<f32>], out_real: &mut [f32]) {
        let (ph, pw, spec_w) = (self.ph, self.pw, self.spec_w);
        if ph == 0 || pw == 0 {
            return;
        }
        let mut spec_t = scratch::take_zeroed::<Complex<f32>>(spec_w * ph);
        transpose_complex_blocked(in_spec, &mut spec_t, ph, spec_w);

        let col_scratch_len = self.c2c_inv.get_inplace_scratch_len();
        spec_t.par_chunks_exact_mut(ph).for_each_init(
            || vec![Complex::new(0.0f32, 0.0f32); col_scratch_len],
            |scratch, col| {
                self.c2c_inv.process_with_scratch(col, scratch);
            },
        );

        let mut row_spec = scratch::take_zeroed::<Complex<f32>>(ph * spec_w);
        transpose_complex_blocked(&spec_t, &mut row_spec, spec_w, ph);

        let inv_norm = 1.0f32 / ((ph * pw) as f32);
        let is_even_w = pw.is_multiple_of(2);
        out_real
            .par_chunks_exact_mut(pw)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![Complex::new(0.0f32, 0.0f32); spec_w],
                        self.c2r.make_scratch_vec(),
                    )
                },
                |(s_in, scratch), (y, r_real)| {
                    s_in.copy_from_slice(&row_spec[y * spec_w..(y + 1) * spec_w]);
                    // realfft C2R requiere parte imaginaria 0 en DC (y Nyquist si pw es par)
                    s_in[0].im = 0.0;
                    if is_even_w {
                        s_in[spec_w - 1].im = 0.0;
                    }
                    if self.c2r.process_with_scratch(s_in, r_real, scratch).is_err() {
                        r_real.fill(0.0);
                        return;
                    }
                    for v in r_real.iter_mut() {
                        *v *= inv_norm;
                    }
                },
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_handles_empty_odd_and_even() {
        let mut empty: [f32; 0] = [];
        assert_eq!(median_f32(&mut empty), 0.0);

        let mut odd = [9.0f32, 1.0, 5.0, 3.0, 7.0];
        assert_eq!(median_f32(&mut odd), 5.0);

        let mut even = [4.0f64, 1.0, 3.0, 2.0];
        assert_eq!(median_f64(&mut even), 2.5);
    }

    #[test]
    fn reflect_101_and_reflect_border_match_opencv_semantics() {
        // len = 4 -> indices [0, 1, 2, 3]
        // BORDER_REFLECT_101: -2->2, -1->1, 0->0, 3->3, 4->2, 5->1
        assert_eq!(reflect_101(-2, 4), 2);
        assert_eq!(reflect_101(-1, 4), 1);
        assert_eq!(reflect_101(0, 4), 0);
        assert_eq!(reflect_101(3, 4), 3);
        assert_eq!(reflect_101(4, 4), 2);
        assert_eq!(reflect_101(5, 4), 1);
        assert_eq!(reflect_101(-5, 1), 0);

        // BORDER_REFLECT: -2->1, -1->0, 0->0, 3->3, 4->3, 5->2
        assert_eq!(reflect_border(-2, 4), 1);
        assert_eq!(reflect_border(-1, 4), 0);
        assert_eq!(reflect_border(0, 4), 0);
        assert_eq!(reflect_border(3, 4), 3);
        assert_eq!(reflect_border(4, 4), 3);
        assert_eq!(reflect_border(5, 4), 2);
        assert_eq!(reflect_border(-5, 1), 0);
    }

    #[test]
    fn smoothstep_canonical_order_and_clamping() {
        assert_eq!(smoothstep_f32(2.0, 4.0, 1.0), 0.0);
        assert_eq!(smoothstep_f32(2.0, 4.0, 2.0), 0.0);
        assert!((smoothstep_f32(2.0, 4.0, 3.0) - 0.5).abs() < 1e-6);
        assert_eq!(smoothstep_f32(2.0, 4.0, 4.0), 1.0);
        assert_eq!(smoothstep_f32(2.0, 4.0, 6.0), 1.0);
    }

    #[test]
    fn gaussian_blur_preserves_constant_and_symmetry() {
        let src = vec![0.42f32; 16 * 12];
        let out = gaussian_blur_2d_separable(&src, 16, 12, 7, 1.5);
        assert!(out.iter().all(|&v| (v - 0.42).abs() < 1e-5));

        let mut line = [0.0f32; 9];
        line[4] = 1.0;
        let mut blurred = [0.0f32; 9];
        gaussian_blur_1d_reflect(&line, &mut blurred, 5, 1.0);
        assert!((blurred.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((blurred[3] - blurred[5]).abs() < 1e-6);
        assert!(blurred[4] > blurred[3]);
    }

    #[test]
    fn real_fft_2d_plan_roundtrip_even_and_odd() {
        assert_eq!(next_fast_len_235(17, false), 18);
        assert_eq!(next_fast_len_235(15, true), 16);
        for &(ph, pw) in &[(16usize, 16usize), (15usize, 15usize)] {
            let plan = RealFft2dPlan::new(ph, pw);
            let mut spatial = vec![0.0f32; ph * pw];
            for y in 0..ph {
                for x in 0..pw {
                    spatial[y * pw + x] = ((x * 3 + y * 5) as f32) * 0.01 - 0.3;
                }
            }
            let mut spec = vec![Complex::new(0.0f32, 0.0f32); ph * plan.spec_w];
            plan.forward_2d(&spatial, &mut spec);
            let mut rec = vec![0.0f32; ph * pw];
            plan.inverse_2d(&spec, &mut rec);
            let max_err = spatial
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "max_err={} for {}x{}", max_err, ph, pw);
        }
    }
}
