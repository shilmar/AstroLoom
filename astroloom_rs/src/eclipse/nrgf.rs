use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use super::{gaussian_blur_1d, median_f32};

/// Monotone piecewise cubic Hermite spline (Fritsch-Carlson / PCHIP) in f64.
/// Eliminates Gaussian-blur curvature bias and linear-interpolation ripples on steep r^-3 coronas.
struct PchipSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ds: Vec<f64>,
}

impl PchipSpline {
    fn new(xs: Vec<f64>, ys: Vec<f64>) -> Self {
        let n = xs.len().min(ys.len());
        if n == 0 {
            return Self { xs: Vec::new(), ys: Vec::new(), ds: Vec::new() };
        }
        if n == 1 {
            return Self { xs: vec![xs[0]], ys: vec![ys[0]], ds: vec![0.0] };
        }
        let xs = xs[..n].to_vec();
        let ys = ys[..n].to_vec();
        if n == 2 {
            let h = (xs[1] - xs[0]).max(1e-12);
            let s = (ys[1] - ys[0]) / h;
            return Self { xs, ys, ds: vec![s, s] };
        }

        let mut h = vec![0.0f64; n - 1];
        let mut delta = vec![0.0f64; n - 1];
        for k in 0..(n - 1) {
            let hk = (xs[k + 1] - xs[k]).max(1e-12);
            h[k] = hk;
            delta[k] = (ys[k + 1] - ys[k]) / hk;
        }

        let mut ds = vec![0.0f64; n];
        for k in 1..(n - 1) {
            let d0 = delta[k - 1];
            let d1 = delta[k];
            if d0 * d1 > 0.0 {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                ds[k] = (w1 + w2) / (w1 / d0 + w2 / d1);
            } else {
                ds[k] = 0.0;
            }
        }

        // Endpoint slopes (Fritsch-Carlson non-centered 3-point formula clamped for monotonicity)
        let endpoint_slope = |h0: f64, h1: f64, del0: f64, del1: f64| -> f64 {
            let mut d = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1);
            if d * del0 <= 0.0 {
                d = 0.0;
            } else if del0 * del1 <= 0.0 && d.abs() > 3.0 * del0.abs() {
                d = 3.0 * del0;
            }
            d
        };
        ds[0] = endpoint_slope(h[0], h[1], delta[0], delta[1]);
        ds[n - 1] = endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        Self { xs, ys, ds }
    }

    #[inline]
    fn eval(&self, x: f64, max_extrap: f64) -> f64 {
        let n = self.xs.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return self.ys[0];
        }
        if x <= self.xs[0] {
            let dx = (x - self.xs[0]).max(-max_extrap);
            return self.ys[0] + self.ds[0] * dx;
        }
        if x >= self.xs[n - 1] {
            let dx = (x - self.xs[n - 1]).min(max_extrap);
            return self.ys[n - 1] + self.ds[n - 1] * dx;
        }
        // Binary search interval xs[i] <= x < xs[i + 1]
        let hi = self.xs.partition_point(|&v| v <= x);
        let i = hi.saturating_sub(1).min(n - 2);
        let h = (self.xs[i + 1] - self.xs[i]).max(1e-12);
        let t = (x - self.xs[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.ys[i] + h10 * h * self.ds[i] + h01 * self.ys[i + 1] + h11 * h * self.ds[i + 1]
    }
}

/// Core pure-Rust NRGF with unbiased 2-px exact-mean-radius Hermite/PCHIP profile
/// and profile-centered dispersion in log(sigma).
#[allow(clippy::too_many_arguments)]
fn compute_nrgf_profiles_and_detail_core(
    lum_slice: &[f32],
    mask_slice: Option<&[bool]>,
    h: usize,
    w: usize,
    center_x: f32,
    center_y: f32,
    radius_min: f32,
    radius_max_factor: f32,
    robust: bool,
    use_chain: bool,
) -> (Vec<f32>, Vec<f32>, f32) {
    let r_start = radius_min.max(0.0);
    let r_max = radius_min * (1.2f32).max(radius_max_factor);

    let corners = [
        (0.0f32, 0.0f32),
        (0.0f32, (h.saturating_sub(1)) as f32),
        ((w.saturating_sub(1)) as f32, 0.0f32),
        ((w.saturating_sub(1)) as f32, (h.saturating_sub(1)) as f32),
    ];
    let max_r = corners
        .iter()
        .map(|&(x, y)| (x - center_x).hypot(y - center_y))
        .fold(0.0f32, f32::max);

    let max_bin = (max_r as usize) + 2;
    let ring_w = 2.0f32;
    let num_rings = (((max_r - r_start).max(0.0) / ring_w).floor() as usize) + 2;

    // 1. Histograma radial en anillos de 2 px (excluyendo disco lunar r < r_start)
    let counts = (0..h)
        .into_par_iter()
        .fold(
            || vec![0usize; num_rings],
            |mut acc, y| {
                let dy = y as f32 - center_y;
                let dy2 = dy * dy;
                let m_row = mask_slice.map(|m| &m[y * w..(y + 1) * w]);
                for x in 0..w {
                    if let Some(mr) = m_row {
                        if !mr[x] {
                            continue;
                        }
                    }
                    let dx = x as f32 - center_x;
                    let r = (dx * dx + dy2).sqrt();
                    if r >= r_start {
                        let k = (((r - r_start) / ring_w) as usize).min(num_rings - 1);
                        acc[k] += 1;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0usize; num_rings],
            |mut acc, th| {
                for (a, t) in acc.iter_mut().zip(th.iter()) {
                    *a += *t;
                }
                acc
            },
        );

    let mut starts = vec![0usize; num_rings + 1];
    for k in 0..num_rings {
        starts[k + 1] = starts[k] + counts[k];
    }
    let total_pixels = starts[num_rings];

    let mut samples_val = vec![0.0f32; total_pixels];
    let mut samples_r = vec![0.0f32; total_pixels];
    let mut sectors = if use_chain {
        vec![0u16; total_pixels]
    } else {
        Vec::new()
    };
    let mut write_pos = starts[..num_rings].to_vec();
    let mut sky_samples = Vec::new();

    for y in 0..h {
        let dy = y as f32 - center_y;
        let dy2 = dy * dy;
        let row = &lum_slice[y * w..(y + 1) * w];
        let m_row = mask_slice.map(|m| &m[y * w..(y + 1) * w]);
        for x in 0..w {
            if let Some(mr) = m_row {
                if !mr[x] {
                    continue;
                }
            }
            let dx = x as f32 - center_x;
            let r = (dx * dx + dy2).sqrt();
            if r < r_start {
                continue;
            }
            let k = (((r - r_start) / ring_w) as usize).min(num_rings - 1);
            let val = row[x];
            let pos = write_pos[k];
            samples_val[pos] = val;
            samples_r[pos] = r;
            if use_chain {
                let theta = dy.atan2(dx);
                let sec = (((theta + std::f32::consts::PI)
                    / (2.0 * std::f32::consts::PI)
                    * 360.0)
                    .floor() as i32)
                    .rem_euclid(360) as u16;
                sectors[pos] = sec;
            }
            write_pos[k] += 1;

            if r >= r_max {
                sky_samples.push(val);
            }
        }
    }

    // 2. Estimación robusta de ruido de cielo exterior
    let sky_noise = if sky_samples.len() > 100 {
        let med = median_f32(&mut sky_samples);
        for v in sky_samples.iter_mut() {
            *v = (*v - med).abs();
        }
        (1.4826 * median_f32(&mut sky_samples)).max(1e-4)
    } else {
        let far_ring = ((num_rings as f32) * 0.85) as usize;
        let mut far_samples = Vec::new();
        for k in far_ring..num_rings {
            far_samples.extend_from_slice(&samples_val[starts[k]..starts[k] + counts[k]]);
        }
        if far_samples.len() > 20 {
            let med = median_f32(&mut far_samples);
            for v in far_samples.iter_mut() {
                *v = (*v - med).abs();
            }
            (1.4826 * median_f32(&mut far_samples)).max(1e-4)
        } else {
            1e-4
        }
    };

    let min_sigma = (sky_noise * 2.0).max(0.0025);
    let min_ring_pixels = 20usize;

    // 3. Nodos radiales exactos (r_mean_k, mu_k) en anillos de 2 px
    let valid_rings: Vec<usize> = (0..num_rings)
        .filter(|&k| counts[k] >= min_ring_pixels)
        .collect();

    let mut r_nodes: Vec<f64> = Vec::with_capacity(valid_rings.len());
    let mut mu_nodes: Vec<f64> = Vec::with_capacity(valid_rings.len());

    let ring_mu_stats: Vec<(f64, f64)> = valid_rings
        .par_iter()
        .map(|&k| {
            let s0 = starts[k];
            let s1 = s0 + counts[k];
            let r_seg = &samples_r[s0..s1];
            let v_seg = &samples_val[s0..s1];
            let r_mean: f64 = r_seg.iter().map(|&r| r as f64).sum::<f64>() / (counts[k] as f64);
            let mu = if robust {
                let mut buf = v_seg.to_vec();
                median_f32(&mut buf) as f64
            } else {
                v_seg.iter().map(|&v| v as f64).sum::<f64>() / (counts[k] as f64)
            };
            (r_mean, mu)
        })
        .collect();

    for &(rm, mu) in &ring_mu_stats {
        r_nodes.push(rm);
        mu_nodes.push(mu);
    }

    // Encadenamiento angular anti-halos para anillos truncados (partial_annuli='chain')
    let mut cov_all: Vec<[bool; 360]> = Vec::new();
    let mut anchor_idx: usize = 0;
    if use_chain && valid_rings.len() >= 2 {
        let mut sec_counts = Vec::with_capacity(valid_rings.len());
        cov_all.reserve(valid_rings.len());
        for &k in &valid_rings {
            let mut cov = [false; 360];
            let mut n_sec = 0usize;
            for &s in &sectors[starts[k]..starts[k] + counts[k]] {
                let idx = s as usize;
                if !cov[idx] {
                    cov[idx] = true;
                    n_sec += 1;
                }
            }
            cov_all.push(cov);
            sec_counts.push(n_sec);
        }
        anchor_idx = sec_counts
            .iter()
            .position(|&c| c >= 324)
            .unwrap_or_else(|| {
                sec_counts
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &c)| c)
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            });

        let chain_mu = |idx_prev: usize, idx_curr: usize, mu_p: &mut [f64]| {
            let k_prev = valid_rings[idx_prev];
            let k_curr = valid_rings[idx_curr];
            if k_prev.abs_diff(k_curr) != 1 || cov_all[idx_prev] == cov_all[idx_curr] {
                return;
            }
            let mut common = [false; 360];
            let mut any_common = false;
            for s in 0..360 {
                if cov_all[idx_prev][s] && cov_all[idx_curr][s] {
                    common[s] = true;
                    any_common = true;
                }
            }
            if !any_common {
                return;
            }
            let sec_p = &sectors[starts[k_prev]..starts[k_prev] + counts[k_prev]];
            let sec_c = &sectors[starts[k_curr]..starts[k_curr] + counts[k_curr]];
            let lum_p = &samples_val[starts[k_prev]..starts[k_prev] + counts[k_prev]];
            let lum_c = &samples_val[starts[k_curr]..starts[k_curr] + counts[k_curr]];
            let mut vals_p: Vec<f32> = sec_p
                .iter()
                .zip(lum_p.iter())
                .filter_map(|(&s, &v)| if common[s as usize] { Some(v) } else { None })
                .collect();
            let mut vals_c: Vec<f32> = sec_c
                .iter()
                .zip(lum_c.iter())
                .filter_map(|(&s, &v)| if common[s as usize] { Some(v) } else { None })
                .collect();
            if vals_p.len() >= 10 && vals_c.len() >= 10 {
                let med_c = median_f32(&mut vals_c) as f64;
                let med_p = median_f32(&mut vals_p) as f64;
                mu_p[idx_curr] = mu_p[idx_prev] + (med_c - med_p);
            }
        };

        for i in (1..=anchor_idx).rev() {
            chain_mu(i, i - 1, &mut mu_nodes);
        }
        for i in anchor_idx..(valid_rings.len() - 1) {
            chain_mu(i, i + 1, &mut mu_nodes);
        }
    }

    // 4. Ajuste de perfil continuo mu(r) mediante spline cúbico de Hermite (PCHIP)
    //    con una pasada de desesgo de pendiente y curvatura interna en cada anillo de 2 px
    //    (elimina el sesgo de Jensen/mediana en coronas empinadas r^-3).
    let mu_spline_init = PchipSpline::new(r_nodes.clone(), mu_nodes);
    let mu_spline = if !use_chain && valid_rings.len() >= 3 {
        let mu_debiased: Vec<f64> = valid_rings
            .par_iter()
            .enumerate()
            .map(|(idx, &k)| {
                let s0 = starts[k];
                let s1 = s0 + counts[k];
                let r_seg = &samples_r[s0..s1];
                let v_seg = &samples_val[s0..s1];
                let rm = r_nodes[idx];
                let base_mu = mu_spline_init.eval(rm, 2.5);
                let delta = if robust {
                    let mut res: Vec<f32> = v_seg
                        .iter()
                        .zip(r_seg.iter())
                        .map(|(&v, &r)| v - mu_spline_init.eval(r as f64, 2.5) as f32)
                        .collect();
                    median_f32(&mut res) as f64
                } else {
                    let sum: f64 = v_seg
                        .iter()
                        .zip(r_seg.iter())
                        .map(|(&v, &r)| (v as f64) - mu_spline_init.eval(r as f64, 2.5))
                        .sum();
                    sum / (counts[k] as f64)
                };
                base_mu + delta
            })
            .collect();
        PchipSpline::new(r_nodes.clone(), mu_debiased)
    } else {
        mu_spline_init
    };

    // 5. Dispersión centrada en el perfil continuo (spread_about='profile') eliminando pendiente radial
    let mut sigma_nodes: Vec<f64> = valid_rings
        .par_iter()
        .map(|&k| {
            let s0 = starts[k];
            let s1 = s0 + counts[k];
            let r_seg = &samples_r[s0..s1];
            let v_seg = &samples_val[s0..s1];
            if robust {
                let mut abs_res: Vec<f32> = v_seg
                    .iter()
                    .zip(r_seg.iter())
                    .map(|(&v, &r)| (v - mu_spline.eval(r as f64, 2.5) as f32).abs())
                    .collect();
                (1.4826 * median_f32(&mut abs_res) as f64).max(min_sigma as f64)
            } else {
                let sum_sq: f64 = v_seg
                    .iter()
                    .zip(r_seg.iter())
                    .map(|(&v, &r)| {
                        let d = (v as f64) - mu_spline.eval(r as f64, 2.5);
                        d * d
                    })
                    .sum();
                (sum_sq / (counts[k] as f64)).sqrt().max(min_sigma as f64)
            }
        })
        .collect();

    if use_chain && valid_rings.len() >= 2 && !cov_all.is_empty() {
        let chain_sig = |idx_prev: usize, idx_curr: usize, sig_p: &mut [f64]| {
            let k_prev = valid_rings[idx_prev];
            let k_curr = valid_rings[idx_curr];
            if k_prev.abs_diff(k_curr) != 1 || cov_all[idx_prev] == cov_all[idx_curr] {
                return;
            }
            let mut common = [false; 360];
            let mut any_common = false;
            for s in 0..360 {
                if cov_all[idx_prev][s] && cov_all[idx_curr][s] {
                    common[s] = true;
                    any_common = true;
                }
            }
            if !any_common {
                return;
            }
            let sec_p = &sectors[starts[k_prev]..starts[k_prev] + counts[k_prev]];
            let sec_c = &sectors[starts[k_curr]..starts[k_curr] + counts[k_curr]];
            let lum_p = &samples_val[starts[k_prev]..starts[k_prev] + counts[k_prev]];
            let lum_c = &samples_val[starts[k_curr]..starts[k_curr] + counts[k_curr]];
            let r_p = &samples_r[starts[k_prev]..starts[k_prev] + counts[k_prev]];
            let r_c = &samples_r[starts[k_curr]..starts[k_curr] + counts[k_curr]];
            let mut res_p: Vec<f32> = sec_p
                .iter()
                .zip(lum_p.iter().zip(r_p.iter()))
                .filter_map(|(&s, (&v, &r))| {
                    if common[s as usize] {
                        Some((v - mu_spline.eval(r as f64, 2.5) as f32).abs())
                    } else {
                        None
                    }
                })
                .collect();
            let mut res_c: Vec<f32> = sec_c
                .iter()
                .zip(lum_c.iter().zip(r_c.iter()))
                .filter_map(|(&s, (&v, &r))| {
                    if common[s as usize] {
                        Some((v - mu_spline.eval(r as f64, 2.5) as f32).abs())
                    } else {
                        None
                    }
                })
                .collect();
            if res_p.len() >= 10 && res_c.len() >= 10 {
                let mad_c = 1.4826 * median_f32(&mut res_c) as f64;
                let mad_p = 1.4826 * median_f32(&mut res_p) as f64;
                sig_p[idx_curr] = (sig_p[idx_prev] + (mad_c - mad_p)).max(min_sigma as f64);
            }
        };

        for i in (1..=anchor_idx).rev() {
            chain_sig(i, i - 1, &mut sigma_nodes);
        }
        for i in anchor_idx..(valid_rings.len() - 1) {
            chain_sig(i, i + 1, &mut sigma_nodes);
        }
    }

    // 6. PCHIP sobre log(sigma(r)) para positividad estricta y suavidad en leyes de potencias
    let log_sigma_nodes: Vec<f64> = sigma_nodes
        .iter()
        .map(|&s| s.max(min_sigma as f64).ln())
        .collect();
    let log_sigma_spline = PchipSpline::new(r_nodes, log_sigma_nodes);

    let has_profile = !valid_rings.is_empty();
    let eval_sigma = |r: f64| -> f32 {
        if !has_profile {
            return min_sigma;
        }
        (log_sigma_spline.eval(r, 2.5).exp() as f32).max(min_sigma)
    };

    // Tabla 1D de sigma_prof (1 px) para compatibilidad con apply_nrgf_continuous_rs
    let mut sigma_prof = vec![min_sigma; max_bin];
    for b in 0..max_bin {
        let rf = b as f64;
        if rf >= r_start as f64 {
            sigma_prof[b] = eval_sigma(rf);
        }
    }

    // 7. Evaluación continua de raw_detail = (I - mu(r)) / sigma(r) en paralelo con Rayon
    let mut raw_detail = vec![0.0f32; h * w];
    raw_detail
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row_detail)| {
            let dy = y as f32 - center_y;
            let dy2 = dy * dy;
            let row_lum = &lum_slice[y * w..(y + 1) * w];
            let m_row = mask_slice.map(|m| &m[y * w..(y + 1) * w]);
            for x in 0..w {
                if let Some(mr) = m_row {
                    if !mr[x] {
                        row_detail[x] = 0.0;
                        continue;
                    }
                }
                let dx = x as f32 - center_x;
                let r = (dx * dx + dy2).sqrt();
                if r < radius_min || !has_profile {
                    row_detail[x] = 0.0;
                } else {
                    let rf = r as f64;
                    let mu = mu_spline.eval(rf, 2.5) as f32;
                    let sigma = eval_sigma(rf);
                    row_detail[x] = (row_lum[x] - mu) / sigma;
                }
            }
        });

    (raw_detail, sigma_prof, sky_noise)
}

/// 1. compute_nrgf_profiles_and_detail_rs:
/// Cálculo en paralelo con Rayon de perfiles radiales sin sesgo (anillos de 2 px en radio medio
/// exacto, Hermite/PCHIP en mu(r) y PCHIP en log(sigma(r)) centrado en el perfil continuo),
/// estimación de sky_noise y raw_detail = (lum - mu(r)) / sigma(r).
#[pyfunction]
#[pyo3(signature = (lum, center_x, center_y, radius_min=10.0, radius_max_factor=3.5, robust=true, partial_annuli="observed", valid_mask=None))]
pub fn compute_nrgf_profiles_and_detail_rs<'py>(
    py: Python<'py>,
    lum: PyReadonlyArray2<'py, f32>,
    center_x: f32,
    center_y: f32,
    radius_min: f32,
    radius_max_factor: f32,
    robust: bool,
    partial_annuli: &str,
    valid_mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>, f32)> {
    if partial_annuli != "observed" && partial_annuli != "chain" {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "partial_annuli debe ser 'observed' o 'chain'",
        ));
    }
    let use_chain = partial_annuli == "chain" && robust;

    let lum_view = lum.as_array();
    let (h, w) = lum_view.dim();
    let lum_slice = lum.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("Array must be C-contiguous"))?;
    let mask_slice = match valid_mask {
        Some(ref vm) => {
            if vm.as_array().dim() != (h, w) {
                return Err(pyo3::exceptions::PyValueError::new_err("valid_mask no coincide con dimensiones de lum"));
            }
            Some(vm.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("valid_mask must be C-contiguous"))?)
        }
        None => None,
    };

    let (raw_detail_vec, sigma_prof_vec, sky_noise) = py.allow_threads(|| {
        compute_nrgf_profiles_and_detail_core(
            lum_slice,
            mask_slice,
            h,
            w,
            center_x,
            center_y,
            radius_min,
            radius_max_factor,
            robust,
            use_chain,
        )
    });

    let raw_arr = Array2::from_shape_vec((h, w), raw_detail_vec).unwrap();
    let sig_arr = Array1::from_shape_vec(sigma_prof_vec.len(), sigma_prof_vec).unwrap();

    Ok((raw_arr.into_pyarray(py), sig_arr.into_pyarray(py), sky_noise))
}

/// 2. apply_nrgf_continuous_rs:
/// Evaluación paralela por filas de la distancia al centro solar (cx, cy),
/// compuerta radial suave Hermite (smoothstep), modulación continua de SNR y
/// recomposición fotométrica RGB sin asignar matrices intermedias de coordenadas ni máscaras.
#[pyfunction]
#[pyo3(signature = (image, clean_detail, sigma_prof, sky_noise, center_x, center_y, radius_min=10.0, radius_max_factor=3.5, blend_ratio=0.55))]
pub fn apply_nrgf_continuous_rs<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    clean_detail: PyReadonlyArray2<'py, f32>,
    sigma_prof: PyReadonlyArray1<'py, f32>,
    sky_noise: f32,
    center_x: f32,
    center_y: f32,
    radius_min: f32,
    radius_max_factor: f32,
    blend_ratio: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let clean_slice = clean_detail.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("Array must be C-contiguous"))?;
    let (h, w) = clean_detail.as_array().dim();
    let sig_slice = sigma_prof.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("Array must be C-contiguous"))?;
    let sig_len = sig_slice.len();

    let r_max = radius_min * (1.2f32).max(radius_max_factor);
    let gate_start = radius_min * (1.0 + (radius_max_factor - 1.0) * 0.75);
    let gate_span = (r_max - gate_start).max(1.0);
    let blend = blend_ratio.clamp(0.0, 1.0);

    let is_3d = if let Ok(arr3) = image.extract::<PyReadonlyArray3<f32>>() {
        let (ih, iw, c) = arr3.as_array().dim();
        if ih != h || iw != w || c != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Dimensiones de imagen 3D no coinciden con clean_detail",
            ));
        }
        true
    } else if let Ok(arr2) = image.extract::<PyReadonlyArray2<f32>>() {
        let (ih, iw) = arr2.as_array().dim();
        if ih != h || iw != w {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Dimensiones de imagen 2D no coinciden con clean_detail",
            ));
        }
        false
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "image debe ser un ndarray float32 de 2 o 3 dimensiones",
        ));
    };

    if is_3d {
        let img_arr = image.extract::<PyReadonlyArray3<f32>>()?;
        let img_slice = img_arr.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("Array must be C-contiguous"))?;

        let out_vec = py.allow_threads(|| {
            let row_stride = w * 3;
            let mut buf = vec![0.0f32; h * row_stride];

            buf.par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(|(y, row_out)| {
                    let dy = y as f32 - center_y;
                    let dy2 = dy * dy;
                    let clean_row = &clean_slice[y * w..(y + 1) * w];
                    let img_row = &img_slice[y * row_stride..(y + 1) * row_stride];

                    for x in 0..w {
                        let dx = x as f32 - center_x;
                        let r = (dx * dx + dy2).sqrt();
                        let base_idx = x * 3;

                        if r < radius_min {
                            row_out[base_idx] = 0.0;
                            row_out[base_idx + 1] = 0.0;
                            row_out[base_idx + 2] = 0.0;
                            continue;
                        }

                        let r0 = img_row[base_idx];
                        let g0 = img_row[base_idx + 1];
                        let b0 = img_row[base_idx + 2];
                        let lum = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;

                        let i = (r.floor() as usize).min(sig_len - 2);
                        let frac = (r - i as f32).clamp(0.0, 1.0);
                        let sig = sig_slice[i] * (1.0 - frac) + sig_slice[i + 1] * frac;

                        let t = ((r - gate_start) / gate_span).clamp(0.0, 1.0);
                        let radial_gate = if r > r_max {
                            0.0
                        } else {
                            1.0 - (t * t * (3.0 - 2.0 * t))
                        };

                        let snr_factor =
                            ((sig - 1.2 * sky_noise) / (sig + 1e-6)).clamp(0.0, 1.0);
                        let clipped_detail = (clean_row[x].clamp(-2.5, 2.5)) / 2.5;

                        let streamer_mod = clipped_detail * radial_gate * snr_factor * blend;
                        let final_mod = if streamer_mod > 0.0 {
                            let upper = (1.0 - lum).max(0.0);
                            streamer_mod * (0.4 + 0.6 * upper.sqrt())
                        } else {
                            let lower = lum.max(0.0);
                            streamer_mod * lower * (0.3 + 0.7 * lower.sqrt())
                        };
                        let new_lum = (lum + final_mod).clamp(0.0, 1.0);

                        let ratio = if lum > 1e-6 {
                            (new_lum / lum.max(1e-4)).clamp(0.0, 4.0)
                        } else {
                            0.0
                        };

                        row_out[base_idx] = (r0 * ratio).clamp(0.0, 1.0);
                        row_out[base_idx + 1] = (g0 * ratio).clamp(0.0, 1.0);
                        row_out[base_idx + 2] = (b0 * ratio).clamp(0.0, 1.0);
                    }
                });

            buf
        });

        let out_arr = Array3::from_shape_vec((h, w, 3), out_vec).unwrap();
        Ok(out_arr.into_pyarray(py).as_any().clone())
    } else {
        let img_arr = image.extract::<PyReadonlyArray2<f32>>()?;
        let img_slice = img_arr.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("Array must be C-contiguous"))?;

        let out_vec = py.allow_threads(|| {
            let mut buf = vec![0.0f32; h * w];

            buf.par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, row_out)| {
                    let dy = y as f32 - center_y;
                    let dy2 = dy * dy;
                    let clean_row = &clean_slice[y * w..(y + 1) * w];
                    let img_row = &img_slice[y * w..(y + 1) * w];

                    for x in 0..w {
                        let dx = x as f32 - center_x;
                        let r = (dx * dx + dy2).sqrt();

                        if r < radius_min {
                            row_out[x] = 0.0;
                            continue;
                        }

                        let lum = img_row[x];
                        let i = (r.floor() as usize).min(sig_len - 2);
                        let frac = (r - i as f32).clamp(0.0, 1.0);
                        let sig = sig_slice[i] * (1.0 - frac) + sig_slice[i + 1] * frac;

                        let t = ((r - gate_start) / gate_span).clamp(0.0, 1.0);
                        let radial_gate = if r > r_max {
                            0.0
                        } else {
                            1.0 - (t * t * (3.0 - 2.0 * t))
                        };

                        let snr_factor =
                            ((sig - 1.2 * sky_noise) / (sig + 1e-6)).clamp(0.0, 1.0);
                        let clipped_detail = (clean_row[x].clamp(-2.5, 2.5)) / 2.5;

                        let streamer_mod = clipped_detail * radial_gate * snr_factor * blend;
                        let final_mod = if streamer_mod > 0.0 {
                            let upper = (1.0 - lum).max(0.0);
                            streamer_mod * (0.4 + 0.6 * upper.sqrt())
                        } else {
                            let lower = lum.max(0.0);
                            streamer_mod * lower * (0.3 + 0.7 * lower.sqrt())
                        };
                        row_out[x] = (lum + final_mod).clamp(0.0, 1.0);
                    }
                });

            buf
        });

        let out_arr = Array2::from_shape_vec((h, w), out_vec).unwrap();
        Ok(out_arr.into_pyarray(py).as_any().clone())
    }
}

/// 3. compute_fnrgf_detail_rs:
/// Núcleo polar + descomposición espectral angular ortogonal (FNRGF) + perfil sigma(r)
/// en Rust paralelo sin matrices 2D de coordenadas ni bincounts Python.
#[pyfunction]
#[pyo3(signature = (lum, center_x, center_y, fourier_order=4, bin_px=1.0, radius_min=10.0, radius_max_factor=3.5, valid_mask=None))]
pub fn compute_fnrgf_detail_rs<'py>(
    py: Python<'py>,
    lum: PyReadonlyArray2<'py, f32>,
    center_x: f32,
    center_y: f32,
    fourier_order: usize,
    bin_px: f32,
    radius_min: f32,
    radius_max_factor: f32,
    valid_mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>, f32)> {
    let lum_view = lum.as_array();
    let (h, w) = lum_view.dim();
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("lum cannot be empty"));
    }
    let lum_slice = lum
        .as_slice()
        .map_err(|_| PyValueError::new_err("lum must be C-contiguous"))?;
    let mask_slice = match valid_mask {
        Some(ref vm) => {
            if vm.as_array().dim() != (h, w) {
                return Err(PyValueError::new_err("valid_mask shape mismatch"));
            }
            Some(
                vm.as_slice()
                    .map_err(|_| PyValueError::new_err("valid_mask must be C-contiguous"))?,
            )
        }
        None => None,
    };

    let (raw_vec, sig_vec, sky_noise) = py.allow_threads(|| {
        const M: usize = 180;
        let r_min = radius_min.max(1.0);
        let r_max = r_min * radius_max_factor.max(1.2);
        let bin_size = bin_px.max(0.5);
        let order_n = fourier_order.clamp(1, 8);

        let corners = [
            (0.0f32, 0.0f32),
            (0.0f32, (h - 1) as f32),
            ((w - 1) as f32, 0.0f32),
            ((w - 1) as f32, (h - 1) as f32),
        ];
        let max_r = corners
            .iter()
            .map(|&(x, y)| ((x - center_x).powi(2) + (y - center_y).powi(2)).sqrt())
            .fold(0.0f32, f32::max);
        let max_bin = ((max_r / bin_size).floor() as usize) + 1;
        let total_cells = max_bin * M;

        let mut cell_counts = vec![0u32; total_cells];
        let mut cell_sums = vec![0.0f64; total_cells];
        let mut sky_samples = Vec::new();
        let mut all_r_samples = Vec::new();

        for y in 0..h {
            let dy = y as f32 - center_y;
            let row_off = y * w;
            for x in 0..w {
                let dx = x as f32 - center_x;
                let r = (dx * dx + dy * dy).sqrt();
                let idx = row_off + x;
                let val = lum_slice[idx];
                if r >= r_max {
                    sky_samples.push(val);
                }
                all_r_samples.push(r);

                let valid = r >= r_min && mask_slice.map_or(true, |ms| ms[idx]);
                if valid {
                    let rb = ((r / bin_size) as usize).min(max_bin - 1);
                    let mut th = dy.atan2(dx) + std::f32::consts::TAU;
                    if th >= std::f32::consts::TAU {
                        th -= std::f32::consts::TAU;
                    }
                    let tb = ((th / std::f32::consts::TAU) * (M as f32)) as usize;
                    let tb = tb.min(M - 1);
                    let cidx = rb * M + tb;
                    cell_counts[cidx] += 1;
                    cell_sums[cidx] += val as f64;
                }
            }
        }

        let sky_noise = if sky_samples.len() > 100 {
            let bg = median_f32(&mut sky_samples);
            let mut devs: Vec<f32> = sky_samples.iter().map(|&v| (v - bg).abs()).collect();
            (1.4826 * median_f32(&mut devs)).max(1e-4)
        } else {
            let mut r_sorted = all_r_samples;
            let k = ((r_sorted.len() as f64) * 0.85) as usize;
            let k = k.min(r_sorted.len().saturating_sub(1));
            let (_, &mut far_r, _) =
                r_sorted.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut far_vals: Vec<f32> = (0..h * w)
                .filter_map(|idx| {
                    let y = idx / w;
                    let x = idx % w;
                    let dx = x as f32 - center_x;
                    let dy = y as f32 - center_y;
                    if (dx * dx + dy * dy).sqrt() >= far_r {
                        Some(lum_slice[idx])
                    } else {
                        None
                    }
                })
                .collect();
            if far_vals.is_empty() {
                1e-4
            } else {
                let bg = median_f32(&mut far_vals);
                let mut devs: Vec<f32> = far_vals.iter().map(|&v| (v - bg).abs()).collect();
                (1.4826 * median_f32(&mut devs)).max(1e-4)
            }
        };

        // Media por celda + interpolación circular en sectores vacíos
        let mut sec_grid = vec![0.0f32; total_cells];
        for b in 0..max_bin {
            let row_off = b * M;
            let mut valid_idx = Vec::with_capacity(M);
            for m in 0..M {
                let c = cell_counts[row_off + m];
                if c >= 1 {
                    sec_grid[row_off + m] = (cell_sums[row_off + m] / (c as f64)) as f32;
                    valid_idx.push(m);
                }
            }
            if !valid_idx.is_empty() && valid_idx.len() < M {
                for m in 0..M {
                    if cell_counts[row_off + m] == 0 {
                        // Buscar vecinos válidos circularmente
                        let pos = valid_idx.binary_search(&m).unwrap_err();
                        let (m0, m1, dist) = if pos == 0 {
                            let prev = *valid_idx.last().unwrap();
                            let next = valid_idx[0];
                            let span = (M - prev + next) as f32;
                            let d = (M - prev + m) as f32;
                            (prev, next, d / span)
                        } else if pos == valid_idx.len() {
                            let prev = *valid_idx.last().unwrap();
                            let next = valid_idx[0];
                            let span = (M - prev + next) as f32;
                            let d = (m - prev) as f32;
                            (prev, next, d / span)
                        } else {
                            let prev = valid_idx[pos - 1];
                            let next = valid_idx[pos];
                            (prev, next, ((m - prev) as f32) / ((next - prev) as f32))
                        };
                        let v0 = sec_grid[row_off + m0];
                        let v1 = sec_grid[row_off + m1];
                        sec_grid[row_off + m] = v0 + (v1 - v0) * dist;
                    }
                }
            }
        }

        // Proyección ortogonal de Fourier (armónicos 0..=order_n)
        let mut cos_tbl = vec![0.0f64; order_n * M];
        let mut sin_tbl = vec![0.0f64; order_n * M];
        for k in 1..=order_n {
            for m in 0..M {
                let ang = (k as f64) * std::f64::consts::TAU * (m as f64) / (M as f64);
                cos_tbl[(k - 1) * M + m] = ang.cos();
                sin_tbl[(k - 1) * M + m] = ang.sin();
            }
        }

        let mut smooth_grid = vec![0.0f32; total_cells];
        smooth_grid
            .par_chunks_mut(M)
            .enumerate()
            .for_each(|(b, out_row)| {
                let in_row = &sec_grid[b * M..(b + 1) * M];
                let mut a0 = 0.0f64;
                for &v in in_row {
                    a0 += v as f64;
                }
                a0 /= M as f64;
                for m in 0..M {
                    out_row[m] = a0 as f32;
                }
                for k in 1..=order_n {
                    let c_row = &cos_tbl[(k - 1) * M..k * M];
                    let s_row = &sin_tbl[(k - 1) * M..k * M];
                    let mut ak = 0.0f64;
                    let mut bk = 0.0f64;
                    for m in 0..M {
                        let v = in_row[m] as f64;
                        ak += v * c_row[m];
                        bk += v * s_row[m];
                    }
                    ak *= 2.0 / (M as f64);
                    bk *= 2.0 / (M as f64);
                    for m in 0..M {
                        out_row[m] += (ak * c_row[m] + bk * s_row[m]) as f32;
                    }
                }
            });

        // Suavizado radial gaussiano (1, 25), sigma=6.0
        if max_bin > 15 {
            let mut col_in = vec![0.0f32; max_bin];
            let mut col_out = vec![0.0f32; max_bin];
            for m in 0..M {
                for b in 0..max_bin {
                    col_in[b] = smooth_grid[b * M + m];
                }
                gaussian_blur_1d(&col_in, &mut col_out, 25, 6.0);
                for b in 0..max_bin {
                    smooth_grid[b * M + m] = col_out[b];
                }
            }
        }

        // Diff y perfil sigma(r) por anillos
        let mut diff_vec = vec![0.0f32; h * w];
        let mut counts_r = vec![0u32; max_bin];
        let mut sum_diff_sq = vec![0.0f64; max_bin];

        for y in 0..h {
            let dy = y as f32 - center_y;
            let row_off = y * w;
            for x in 0..w {
                let dx = x as f32 - center_x;
                let r = (dx * dx + dy * dy).sqrt();
                let idx = row_off + x;
                let rb = ((r / bin_size) as usize).min(max_bin - 1);
                counts_r[rb] += 1;

                let valid = r >= r_min && mask_slice.map_or(true, |ms| ms[idx]);
                if valid {
                    let mut th = dy.atan2(dx) + std::f32::consts::TAU;
                    if th >= std::f32::consts::TAU {
                        th -= std::f32::consts::TAU;
                    }
                    let tb = (((th / std::f32::consts::TAU) * (M as f32)) as usize).min(M - 1);
                    let d = lum_slice[idx] - smooth_grid[rb * M + tb];
                    diff_vec[idx] = d;
                    sum_diff_sq[rb] += (d as f64) * (d as f64);
                }
            }
        }

        let mut sigma_prof = vec![0.0f32; max_bin];
        for b in 0..max_bin {
            let v = if counts_r[b] >= 30 {
                sum_diff_sq[b] / (counts_r[b] as f64)
            } else {
                0.0
            };
            sigma_prof[b] = (v.max(1e-8).sqrt()) as f32;
        }
        if max_bin > 15 {
            let mut blurred = vec![0.0f32; max_bin];
            gaussian_blur_1d(&sigma_prof, &mut blurred, 25, 6.0);
            sigma_prof = blurred;
        }
        let min_sigma = (sky_noise * 1.5).max(0.002);
        for s in sigma_prof.iter_mut() {
            if *s < min_sigma {
                *s = min_sigma;
            }
        }

        let mut raw_vec = vec![0.0f32; h * w];
        let mut sig_vec = vec![0.0f32; h * w];
        raw_vec
            .par_chunks_mut(w)
            .zip(sig_vec.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (raw_row, sig_row))| {
                let dy = y as f32 - center_y;
                let row_off = y * w;
                for x in 0..w {
                    let dx = x as f32 - center_x;
                    let r = (dx * dx + dy * dy).sqrt();
                    let idx = row_off + x;
                    let rb = ((r / bin_size) as usize).min(max_bin - 1);
                    let sig = sigma_prof[rb];
                    sig_row[x] = sig;
                    let valid = r >= r_min && mask_slice.map_or(true, |ms| ms[idx]);
                    if valid {
                        raw_row[x] = diff_vec[idx] / sig.max(1e-5);
                    }
                }
            });

        (raw_vec, sig_vec, sky_noise)
    });

    Ok((
        Array2::from_shape_vec((h, w), raw_vec).unwrap().into_pyarray(py),
        Array2::from_shape_vec((h, w), sig_vec).unwrap().into_pyarray(py),
        sky_noise,
    ))
}

fn polyfit_deg1_or_2(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    if xs.len() < 8 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        let det = n * sxx - sx * sx;
        if det.abs() < 1e-12 {
            return (0.0, 0.0, sy / n);
        }
        let b = (n * sxy - sx * sy) / det;
        let c = (sy - b * sx) / n;
        return (0.0, b, c);
    }

    // Ecuaciones normales 3x3 para a*x^2 + b*x + c
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut sy = 0.0;
    let mut sxy = 0.0;
    let mut sx2y = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let x2 = x * x;
        s1 += x;
        s2 += x2;
        s3 += x2 * x;
        s4 += x2 * x2;
        sy += y;
        sxy += x * y;
        sx2y += x2 * y;
    }
    let mut m = [
        [s4, s3, s2, sx2y],
        [s3, s2, s1, sxy],
        [s2, s1, n, sy],
    ];
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        m.swap(col, piv);
        if m[col][col].abs() < 1e-12 {
            return (0.0, 0.0, sy / n);
        }
        let inv = 1.0 / m[col][col];
        for c in col..4 {
            m[col][c] *= inv;
        }
        for r in 0..3 {
            if r != col {
                let f = m[r][col];
                for c in col..4 {
                    m[r][c] -= f * m[col][c];
                }
            }
        }
    }
    (m[0][3], m[1][3], m[2][3])
}

/// 4. compute_rim_and_bead_medians_rs:
/// Reemplaza los 180 polyfits del borde blanco y las 3600 medianas de perlas de Baily en compute_inner_limit_map.
#[pyfunction]
#[pyo3(signature = (lum_roi, d_roi, theta_deg, domain_roi, d_fit_lo, d_fit_hi, d_beads_max, rim_thresh))]
#[allow(clippy::too_many_arguments)]
pub fn compute_rim_and_bead_medians_rs<'py>(
    py: Python<'py>,
    lum_roi: PyReadonlyArray2<'py, f32>,
    d_roi: PyReadonlyArray2<'py, f32>,
    theta_deg: PyReadonlyArray2<'py, f32>,
    domain_roi: PyReadonlyArray2<'py, bool>,
    d_fit_lo: f32,
    d_fit_hi: f32,
    d_beads_max: f32,
    rim_thresh: f32,
) -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<f32>>)> {
    let (rh, rw) = lum_roi.as_array().dim();
    if d_roi.as_array().dim() != (rh, rw)
        || theta_deg.as_array().dim() != (rh, rw)
        || domain_roi.as_array().dim() != (rh, rw)
    {
        return Err(PyValueError::new_err("ROI array dimensions mismatch"));
    }
    let lum_s = lum_roi.as_slice().map_err(|_| PyValueError::new_err("lum_roi must be C-contiguous"))?;
    let d_s = d_roi.as_slice().map_err(|_| PyValueError::new_err("d_roi must be C-contiguous"))?;
    let th_s = theta_deg.as_slice().map_err(|_| PyValueError::new_err("theta_deg must be C-contiguous"))?;
    let dom_s = domain_roi.as_slice().map_err(|_| PyValueError::new_err("domain_roi must be C-contiguous"))?;

    let (white_rim_vec, arc_med_vec) = py.allow_threads(|| {
        // 1. White rim (180 sectores)
        let mut fit_d: Vec<Vec<f64>> = vec![Vec::new(); 180];
        let mut fit_l: Vec<Vec<f64>> = vec![Vec::new(); 180];
        let mut in_pts: Vec<Vec<(usize, f32, f32)>> = vec![Vec::new(); 180];

        let ring_w = 2.0f32;
        let max_rb = ((d_beads_max / ring_w).ceil() as usize) + 1;
        let mut bead_cells: Vec<Vec<(usize, f32)>> = vec![Vec::new(); max_rb * 180];

        for idx in 0..(rh * rw) {
            if !dom_s[idx] {
                continue;
            }
            let d = d_s[idx];
            let lum = lum_s[idx];
            let sec2 = ((th_s[idx] * 0.5) as usize).min(179);
            if lum > 1e-6 {
                let ln_l = lum.max(1e-7).ln();
                if d >= d_fit_lo && d <= d_fit_hi {
                    fit_d[sec2].push(d as f64);
                    fit_l[sec2].push(ln_l as f64);
                } else if d >= 0.0 && d < d_fit_lo {
                    in_pts[sec2].push((idx, d, ln_l));
                }
            }
            if d <= d_beads_max {
                let rb = ((d / ring_w) as usize).min(max_rb - 1);
                bead_cells[rb * 180 + sec2].push((idx, lum));
            }
        }

        let mut white_rim = vec![false; rh * rw];
        let d_start_max = (d_fit_lo * 0.25).max(2.5);
        for s in 0..180 {
            if fit_d[s].len() < 4 || in_pts[s].is_empty() {
                continue;
            }
            let (a, b, c) = polyfit_deg1_or_2(&fit_d[s], &fit_l[s]);
            in_pts[s].sort_by(|u, v| u.1.partial_cmp(&v.1).unwrap_or(std::cmp::Ordering::Equal));
            if in_pts[s][0].1 > d_start_max {
                continue;
            }
            for &(idx, d, ln_l) in &in_pts[s] {
                let dd = d as f64;
                let pred = (a * dd * dd + b * dd + c) as f32;
                if ln_l - pred >= rim_thresh {
                    white_rim[idx] = true;
                } else if d > 1.5 {
                    break;
                }
            }
        }

        // 2. Perlas de Baily: medianas por anillo y ventana circular +-4 sectores
        let mut arc_med = vec![0.0f32; rh * rw];
        for rb in 0..max_rb {
            let mut ring_vals: Vec<f32> = Vec::new();
            for ab in 0..180 {
                for &(_, lum) in &bead_cells[rb * 180 + ab] {
                    ring_vals.push(lum);
                }
            }
            if ring_vals.is_empty() {
                continue;
            }
            let ring_med = median_f32(&mut ring_vals);
            let mut win_buf: Vec<f32> = Vec::new();
            for ab in 0..180 {
                if bead_cells[rb * 180 + ab].is_empty() {
                    continue;
                }
                win_buf.clear();
                for off in -4isize..=4 {
                    let s_ab = ((ab as isize + off).rem_euclid(180)) as usize;
                    for &(_, lum) in &bead_cells[rb * 180 + s_ab] {
                        win_buf.push(lum);
                    }
                }
                let sec_med = if win_buf.len() >= 5 {
                    median_f32(&mut win_buf)
                } else {
                    ring_med
                };
                for &(idx, _) in &bead_cells[rb * 180 + ab] {
                    arc_med[idx] = sec_med;
                }
            }
        }

        (white_rim, arc_med)
    });

    Ok((
        Array2::from_shape_vec((rh, rw), white_rim_vec).unwrap().into_pyarray(py),
        Array2::from_shape_vec((rh, rw), arc_med_vec).unwrap().into_pyarray(py),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pchip_spline_is_monotone_and_accurate_on_steep_r3() {
        let xs: Vec<f64> = (0..30).map(|k| 20.0 + (k as f64) * 2.0).collect();
        let ys: Vec<f64> = xs.iter().map(|&r| (20.0 / r).powi(3)).collect();
        let sp = PchipSpline::new(xs.clone(), ys.clone());

        let mut prev = sp.eval(20.0, 2.0);
        for i in 1..200 {
            let r = 20.0 + (i as f64) * 0.25;
            let val = sp.eval(r, 2.0);
            assert!(val <= prev + 1e-9, "PCHIP debe ser monotona decreciente en r={}", r);
            let exact = (20.0 / r).powi(3);
            assert!((val - exact).abs() < 2e-3, "Error excesivo en r={}: {} vs {}", r, val, exact);
            prev = val;
        }
    }

    #[test]
    fn nrgf_unbiased_profile_eliminates_concentric_ripple_on_r3_corona() {
        let (h, w) = (160usize, 160usize);
        let (cx, cy, r_min) = (80.0f32, 80.0f32, 20.0f32);
        let mut lum = vec![0.0f32; h * w];
        for y in 0..h {
            for x in 0..w {
                let r = (x as f32 - cx).hypot(y as f32 - cy);
                if r >= r_min {
                    lum[y * w + x] = (r_min / r).powi(3);
                }
            }
        }
        let (raw_detail, sigma_prof, _sky) = compute_nrgf_profiles_and_detail_core(
            &lum, None, h, w, cx, cy, r_min, 3.5, true, false,
        );
        // En una corona isotropica pura r^-3, el sesgo radial residual debe ser practicamente cero
        let mut max_abs_detail = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let r = (x as f32 - cx).hypot(y as f32 - cy);
                if r >= r_min + 2.0 && r <= 70.0 {
                    let v = raw_detail[y * w + x];
                    assert!(v.is_finite());
                    max_abs_detail = max_abs_detail.max(v.abs());
                }
            }
        }
        assert!(
            max_abs_detail < 0.25,
            "Rizado radial residual excesivo en corona r^-3: max_abs={}",
            max_abs_detail
        );
        assert!(sigma_prof.iter().all(|&s| s.is_finite() && s > 0.0));
    }
}
