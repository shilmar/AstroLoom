use numpy::ndarray::{Array2, Array3, ArrayView2, ArrayView3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::f32::consts::PI;

#[inline(always)]
fn lanczos3_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-6 {
        return 1.0;
    }
    if ax >= 3.0 {
        return 0.0;
    }
    let pix = PI * ax;
    let pix3 = pix / 3.0;
    (pix.sin() / pix) * (pix3.sin() / pix3)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DistortionModel {
    Perspective,
    Ptlens,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TcaModel {
    Brown,
    Poly3,
}

#[derive(Clone, Copy)]
struct DistortionParams {
    cx: f64,
    cy: f64,
    fx: f64,
    fy: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
    model: DistortionModel,
    tca_model: TcaModel,
}

impl DistortionParams {
    #[inline(always)]
    fn radial_factor(&self, r2: f64) -> f64 {
        match self.model {
            DistortionModel::Perspective => {
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6
            }
            // Lensfun ptlens tras reescalado por d: k1=a_, k2=b_, k3=c_
            DistortionModel::Ptlens => {
                let r = r2.sqrt();
                1.0 + self.k1 * r2 * r + self.k2 * r2 + self.k3 * r
            }
        }
    }

    #[inline(always)]
    fn map_point(&self, dst_x: f64, dst_y: f64, crop_scale: f64) -> (f64, f64, f64) {
        let eff_x = self.cx + (dst_x - self.cx) / crop_scale;
        let eff_y = self.cy + (dst_y - self.cy) / crop_scale;
        let xn = (eff_x - self.cx) / self.fx;
        let yn = (eff_y - self.cy) / self.fy;
        let r2 = xn * xn + yn * yn;
        let f_rad = self.radial_factor(r2);
        let xd = xn * f_rad + 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn);
        let yd = yn * f_rad + self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn;
        (self.cx + self.fx * xd, self.cy + self.fy * yd, r2)
    }

    #[inline(always)]
    fn map_point_tca(
        &self,
        dst_x: f64,
        dst_y: f64,
        crop_scale: f64,
        tca: (f64, f64, f64, f64),
    ) -> (f32, f32) {
        let eff_x = self.cx + (dst_x - self.cx) / crop_scale;
        let eff_y = self.cy + (dst_y - self.cy) / crop_scale;
        let xn = (eff_x - self.cx) / self.fx;
        let yn = (eff_y - self.cy) / self.fy;
        let r2 = xn * xn + yn * yn;
        let tca_scale = match self.tca_model {
            TcaModel::Brown => {
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                tca.0 + tca.1 * r2 + tca.2 * r4 + tca.3 * r6
            }
            // Lensfun TCA poly3: tca = (v, c, b, 0) -> b*r^2 + c*r + v
            TcaModel::Poly3 => tca.0 + tca.1 * r2.sqrt() + tca.2 * r2,
        };
        let xt = xn * tca_scale;
        let yt = yn * tca_scale;
        let rt2 = xt * xt + yt * yt;
        let f_rad = self.radial_factor(rt2);
        let xd = xt * f_rad + 2.0 * self.p1 * xt * yt + self.p2 * (rt2 + 2.0 * xt * xt);
        let yd = yt * f_rad + self.p1 * (rt2 + 2.0 * yt * yt) + 2.0 * self.p2 * xt * yt;
        ((self.cx + self.fx * xd) as f32, (self.cy + self.fy * yd) as f32)
    }
}

fn perimeter_in_bounds(p: &DistortionParams, w: usize, h: usize, crop_scale: f64) -> bool {
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    let steps_x = w.min(256).max(2);
    let steps_y = h.min(256).max(2);

    for i in 0..=steps_x {
        let x = max_x * (i as f64) / (steps_x as f64);
        for &y in &[0.0, max_y] {
            let (sx, sy, _) = p.map_point(x, y, crop_scale);
            if sx < 0.0 || sx > max_x || sy < 0.0 || sy > max_y {
                return false;
            }
        }
    }
    for j in 0..=steps_y {
        let y = max_y * (j as f64) / (steps_y as f64);
        for &x in &[0.0, max_x] {
            let (sx, sy, _) = p.map_point(x, y, crop_scale);
            if sx < 0.0 || sx > max_x || sy < 0.0 || sy > max_y {
                return false;
            }
        }
    }
    true
}

fn compute_auto_crop_scale(p: &DistortionParams, w: usize, h: usize) -> f64 {
    if w < 2 || h < 2 {
        return 1.0;
    }
    if perimeter_in_bounds(p, w, h, 1.0) {
        return 1.0;
    }
    let mut lo = 1.0f64;
    let mut hi = 2.5f64;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if perimeter_in_bounds(p, w, h, mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

#[inline(always)]
fn sample_lanczos3_channel(
    img: &ArrayView3<f32>,
    w: usize,
    h: usize,
    sx: f32,
    sy: f32,
    ch: usize,
) -> f32 {
    if sx < 0.0 || sx > (w - 1) as f32 || sy < 0.0 || sy > (h - 1) as f32 {
        return -1.0;
    }
    let ix = sx.floor() as isize;
    let iy = sy.floor() as isize;
    let fx = sx - (ix as f32);
    let fy = sy - (iy as f32);

    let mut wx = [0.0f32; 6];
    let mut wy = [0.0f32; 6];
    let mut sum_wx = 0.0f32;
    let mut sum_wy = 0.0f32;
    for k in 0..6 {
        let d = (k as isize - 2) as f32;
        let vx = lanczos3_weight(fx - d);
        let vy = lanczos3_weight(fy - d);
        wx[k] = vx;
        wy[k] = vy;
        sum_wx += vx;
        sum_wy += vy;
    }

    let mut acc = 0.0f32;
    let w_max = (w - 1) as isize;
    let h_max = (h - 1) as isize;

    for ky in 0..6 {
        let yy = (iy + (ky as isize - 2)).clamp(0, h_max) as usize;
        let w_y = wy[ky];
        if w_y == 0.0 {
            continue;
        }
        let mut row_acc = 0.0f32;
        for kx in 0..6 {
            let xx = (ix + (kx as isize - 2)).clamp(0, w_max) as usize;
            let val = unsafe { *img.uget((yy, xx, ch)) };
            // Si algún vecino es centinela (-1.0), evitar contaminar la interpolación
            let safe_val = if val <= -0.5 { 0.0 } else { val };
            row_acc += safe_val * wx[kx];
        }
        acc += row_acc * w_y;
    }

    let norm = sum_wx * sum_wy;
    if norm > 1e-6 {
        (acc / norm).max(0.0)
    } else {
        0.0
    }
}

#[inline(always)]
fn sample_bilinear_mask(mask: &ArrayView2<f32>, w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    if sx < 0.0 || sx > (w - 1) as f32 || sy < 0.0 || sy > (h - 1) as f32 {
        return 0.0;
    }
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let v00 = unsafe { *mask.uget((y0, x0)) };
    let v10 = unsafe { *mask.uget((y0, x1)) };
    let v01 = unsafe { *mask.uget((y1, x0)) };
    let v11 = unsafe { *mask.uget((y1, x1)) };

    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    (top + (bot - top) * fy).clamp(0.0, 1.0)
}

#[pyclass]
pub struct LensRemapGrid {
    width: usize,
    height: usize,
    crop_scale: f32,
    grid_g: Vec<(f32, f32)>,
    grid_r: Option<Vec<(f32, f32)>>,
    grid_b: Option<Vec<(f32, f32)>>,
    vig_gain: Option<Vec<f32>>,
}

fn parse_tca_tuple(vals: Option<Vec<f64>>) -> PyResult<Option<(f64, f64, f64, f64)>> {
    match vals {
        None => Ok(None),
        Some(v) if v.len() == 3 => Ok(Some((1.0, v[0], v[1], v[2]))),
        Some(v) if v.len() == 4 => Ok(Some((v[0], v[1], v[2], v[3]))),
        Some(v) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "TCA debe tener 3 o 4 coeficientes, recibió {}",
            v.len()
        ))),
    }
}

#[pymethods]
impl LensRemapGrid {
    #[new]
    #[pyo3(signature = (
        width,
        height,
        optical_center_x=0.5,
        optical_center_y=0.5,
        focal_length_norm_x=1.0,
        focal_length_norm_y=1.0,
        k1=0.0,
        k2=0.0,
        k3=0.0,
        p1=0.0,
        p2=0.0,
        tca_red=None,
        tca_blue=None,
        vignette_coeffs=None,
        auto_crop=true,
        apply_vignette=false,
        distortion_model="perspective",
        tca_model="brown",
        vignette_norm_scale=1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: usize,
        height: usize,
        optical_center_x: f64,
        optical_center_y: f64,
        focal_length_norm_x: f64,
        focal_length_norm_y: f64,
        k1: f64,
        k2: f64,
        k3: f64,
        p1: f64,
        p2: f64,
        tca_red: Option<Vec<f64>>,
        tca_blue: Option<Vec<f64>>,
        vignette_coeffs: Option<(f64, f64, f64)>,
        auto_crop: bool,
        apply_vignette: bool,
        distortion_model: &str,
        tca_model: &str,
        vignette_norm_scale: f64,
    ) -> PyResult<Self> {
        let tca_red_parsed = parse_tca_tuple(tca_red)?;
        let tca_blue_parsed = parse_tca_tuple(tca_blue)?;
        if width == 0 || height == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "width y height deben ser > 0",
            ));
        }

        let model = match distortion_model {
            "perspective" => DistortionModel::Perspective,
            "ptlens" => DistortionModel::Ptlens,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "distortion_model no soportado: {}",
                    other
                )))
            }
        };
        let tca_m = match tca_model {
            "brown" => TcaModel::Brown,
            "poly3" => TcaModel::Poly3,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "tca_model no soportado: {}",
                    other
                )))
            }
        };

        let max_dim = width.max(height) as f64;
        let params = DistortionParams {
            cx: optical_center_x * (width as f64),
            cy: optical_center_y * (height as f64),
            fx: focal_length_norm_x.max(1e-4) * max_dim,
            fy: focal_length_norm_y.max(1e-4) * max_dim,
            k1,
            k2,
            k3,
            p1,
            p2,
            model,
            tca_model: tca_m,
        };

        let crop_scale = if auto_crop {
            compute_auto_crop_scale(&params, width, height)
        } else {
            1.0
        };

        let total = width * height;
        let mut grid_g = vec![(0.0f32, 0.0f32); total];
        let mut vig_gain = if apply_vignette && vignette_coeffs.is_some() {
            Some(vec![1.0f32; total])
        } else {
            None
        };

        if let Some(ref mut vg) = vig_gain {
            let vc = vignette_coeffs.unwrap();
            let vig_scale2 = vignette_norm_scale * vignette_norm_scale;
            grid_g
                .par_chunks_mut(width)
                .zip(vg.par_chunks_mut(width))
                .enumerate()
                .for_each(|(y, (row_g, row_v))| {
                    let yf = y as f64;
                    for x in 0..width {
                        let (sx, sy, r2) = params.map_point(x as f64, yf, crop_scale);
                        row_g[x] = (sx as f32, sy as f32);
                        let rv2 = r2 * vig_scale2;
                        let rv4 = rv2 * rv2;
                        let rv6 = rv4 * rv2;
                        let atten = (1.0 + vc.0 * rv2 + vc.1 * rv4 + vc.2 * rv6).max(0.1);
                        row_v[x] = (1.0 / atten) as f32;
                    }
                });
        } else {
            grid_g
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(y, row_g)| {
                    let yf = y as f64;
                    for x in 0..width {
                        let (sx, sy, _) = params.map_point(x as f64, yf, crop_scale);
                        row_g[x] = (sx as f32, sy as f32);
                    }
                });
        }

        let grid_r = tca_red_parsed.map(|tr| {
            let mut buf = vec![(0.0f32, 0.0f32); total];
            buf.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
                let yf = y as f64;
                for x in 0..width {
                    row[x] = params.map_point_tca(x as f64, yf, crop_scale, tr);
                }
            });
            buf
        });

        let grid_b = tca_blue_parsed.map(|tb| {
            let mut buf = vec![(0.0f32, 0.0f32); total];
            buf.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
                let yf = y as f64;
                for x in 0..width {
                    row[x] = params.map_point_tca(x as f64, yf, crop_scale, tb);
                }
            });
            buf
        });

        Ok(Self {
            width,
            height,
            crop_scale: crop_scale as f32,
            grid_g,
            grid_r,
            grid_b,
            vig_gain,
        })
    }

    #[getter]
    pub fn crop_scale(&self) -> f32 {
        self.crop_scale
    }

    #[getter]
    pub fn width(&self) -> usize {
        self.width
    }

    #[getter]
    pub fn height(&self) -> usize {
        self.height
    }

    pub fn remap_image_f32<'py>(
        &self,
        py: Python<'py>,
        img: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let view = img.as_array();
        let (h, w, c) = view.dim();
        if h != self.height || w != self.width || c != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Se esperaba imagen ({}, {}, 3), se recibió ({}, {}, {})",
                self.height, self.width, h, w, c
            )));
        }

        let out_vec: Vec<f32> = py.allow_threads(|| {
            let mut out = vec![0.0f32; h * w * 3];
            let grid_r = self.grid_r.as_deref().unwrap_or(&self.grid_g);
            let grid_g = &self.grid_g;
            let grid_b = self.grid_b.as_deref().unwrap_or(&self.grid_g);
            let vig = self.vig_gain.as_deref();

            out.par_chunks_mut(w * 3)
                .enumerate()
                .for_each(|(y, out_row)| {
                    let row_off = y * w;
                    for x in 0..w {
                        let idx = row_off + x;
                        let (rx, ry) = grid_r[idx];
                        let (gx, gy) = grid_g[idx];
                        let (bx, by) = grid_b[idx];

                        let vr = sample_lanczos3_channel(&view, w, h, rx, ry, 0);
                        let vg = sample_lanczos3_channel(&view, w, h, gx, gy, 1);
                        let vb = sample_lanczos3_channel(&view, w, h, bx, by, 2);

                        let base = x * 3;
                        if vr <= -0.5 || vg <= -0.5 || vb <= -0.5 {
                            out_row[base] = -1.0;
                            out_row[base + 1] = -1.0;
                            out_row[base + 2] = -1.0;
                        } else if let Some(v_arr) = vig {
                            let gain = v_arr[idx];
                            out_row[base] = vr * gain;
                            out_row[base + 1] = vg * gain;
                            out_row[base + 2] = vb * gain;
                        } else {
                            out_row[base] = vr;
                            out_row[base + 1] = vg;
                            out_row[base + 2] = vb;
                        }
                    }
                });
            out
        });

        let arr = Array3::from_shape_vec((h, w, 3), out_vec)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    pub fn remap_mask_f32<'py>(
        &self,
        py: Python<'py>,
        mask: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let view = mask.as_array();
        let (h, w) = view.dim();
        if h != self.height || w != self.width {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Se esperaba máscara ({}, {}), se recibió ({}, {})",
                self.height, self.width, h, w
            )));
        }

        let out_vec: Vec<f32> = py.allow_threads(|| {
            let mut out = vec![0.0f32; h * w];
            out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
                let row_off = y * w;
                for x in 0..w {
                    let (gx, gy) = self.grid_g[row_off + x];
                    out_row[x] = sample_bilinear_mask(&view, w, h, gx, gy);
                }
            });
            out
        });

        let arr = Array2::from_shape_vec((h, w), out_vec)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanczos3_weight_properties_hold() {
        assert!((lanczos3_weight(0.0) - 1.0).abs() < 1e-6);
        assert!((lanczos3_weight(1.25) - lanczos3_weight(-1.25)).abs() < 1e-6);
        assert_eq!(lanczos3_weight(3.0), 0.0);
        assert_eq!(lanczos3_weight(-4.5), 0.0);
    }

    #[test]
    fn zero_distortion_maps_to_identity() {
        let p = DistortionParams {
            cx: 500.0,
            cy: 400.0,
            fx: 1000.0,
            fy: 1000.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            model: DistortionModel::Perspective,
            tca_model: TcaModel::Brown,
        };
        let (x, y, _) = p.map_point(625.0, 275.0, 1.0);
        assert!((x - 625.0).abs() < 1e-9);
        assert!((y - 275.0).abs() < 1e-9);

        let p_pt = DistortionParams {
            model: DistortionModel::Ptlens,
            ..p
        };
        assert!((p_pt.radial_factor(0.25) - 1.0).abs() < 1e-9);
    }
}
