use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;

pub const TILE_SIZE: usize = 256;

#[derive(Clone)]
enum TileSlot {
    Uniform(f32),
    Dense(Arc<Vec<f32>>),
}

impl TileSlot {
    #[inline]
    fn sample(&self, ly: usize, lx: usize, tw: usize) -> f32 {
        match self {
            TileSlot::Uniform(v) => *v,
            TileSlot::Dense(buf) => buf[ly * tw + lx],
        }
    }
}

#[inline]
fn tile_dims(height: usize, width: usize, ty: usize, tx: usize) -> (usize, usize, usize, usize) {
    let y0 = ty * TILE_SIZE;
    let x0 = tx * TILE_SIZE;
    let th = (height - y0).min(TILE_SIZE);
    let tw = (width - x0).min(TILE_SIZE);
    (y0, x0, th, tw)
}

fn collapse_if_uniform(buf: Vec<f32>, tol: f32) -> TileSlot {
    if buf.is_empty() {
        return TileSlot::Uniform(0.0);
    }
    let first = buf[0];
    let mut vmin = first;
    let mut vmax = first;
    for &v in &buf[1..] {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
        if (vmax - vmin) > tol {
            return TileSlot::Dense(Arc::new(buf));
        }
    }
    TileSlot::Uniform(0.5 * (vmin + vmax))
}

/// Máscara 2D float32 dividida en tiles 256x256 Copy-on-Write con internado de tiles uniformes.
#[pyclass]
#[derive(Clone)]
pub struct TiledMask256Rs {
    height: usize,
    width: usize,
    nx: usize,
    ny: usize,
    tiles: Vec<TileSlot>,
}

impl TiledMask256Rs {
    #[inline]
    fn get_pixel(&self, y: usize, x: usize) -> f32 {
        let ty = y / TILE_SIZE;
        let tx = x / TILE_SIZE;
        let ly = y - ty * TILE_SIZE;
        let lx = x - tx * TILE_SIZE;
        let (_, _, _, tw) = tile_dims(self.height, self.width, ty, tx);
        self.tiles[ty * self.nx + tx].sample(ly, lx, tw)
    }

    fn make_tile_mut(&mut self, idx: usize, th: usize, tw: usize) -> &mut Vec<f32> {
        let slot = &mut self.tiles[idx];
        match slot {
            TileSlot::Uniform(v) => {
                let buf = vec![*v; th * tw];
                *slot = TileSlot::Dense(Arc::new(buf));
                match slot {
                    TileSlot::Dense(arc) => Arc::make_mut(arc),
                    _ => unreachable!(),
                }
            }
            TileSlot::Dense(arc) => Arc::make_mut(arc),
        }
    }
}

#[pymethods]
impl TiledMask256Rs {
    #[new]
    #[pyo3(signature = (height, width, default_val=0.0))]
    pub fn new(height: usize, width: usize, default_val: f32) -> PyResult<Self> {
        if height == 0 || width == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "height and width must be > 0",
            ));
        }
        let ny = height.div_ceil(TILE_SIZE);
        let nx = width.div_ceil(TILE_SIZE);
        let v = default_val.clamp(0.0, 1.0);
        Ok(Self {
            height,
            width,
            nx,
            ny,
            tiles: vec![TileSlot::Uniform(v); nx * ny],
        })
    }

    #[staticmethod]
    #[pyo3(signature = (arr, tol=1e-6))]
    pub fn from_dense<'py>(
        py: Python<'py>,
        arr: PyReadonlyArray2<'py, f32>,
        tol: f32,
    ) -> PyResult<Self> {
        let view = arr.as_array();
        let (h, w) = view.dim();
        if h == 0 || w == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "array must be non-empty",
            ));
        }
        let slice = arr.as_slice().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("arr must be C-contiguous: {:?}", e))
        })?;

        let ny = h.div_ceil(TILE_SIZE);
        let nx = w.div_ceil(TILE_SIZE);
        let n_tiles = nx * ny;

        let tiles = py.allow_threads(|| {
            (0..n_tiles)
                .into_par_iter()
                .map(|idx| {
                    let ty = idx / nx;
                    let tx = idx % nx;
                    let (y0, x0, th, tw) = tile_dims(h, w, ty, tx);

                    let first = slice[y0 * w + x0];
                    let mut vmin = first;
                    let mut vmax = first;
                    let mut is_uniform = true;

                    'scan: for ly in 0..th {
                        let row = &slice[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + tw];
                        for &v in row {
                            if v < vmin {
                                vmin = v;
                            }
                            if v > vmax {
                                vmax = v;
                            }
                            if (vmax - vmin) > tol {
                                is_uniform = false;
                                break 'scan;
                            }
                        }
                    }

                    if is_uniform {
                        TileSlot::Uniform(0.5 * (vmin + vmax))
                    } else {
                        let mut buf = Vec::with_capacity(th * tw);
                        for ly in 0..th {
                            let row = &slice[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + tw];
                            buf.extend_from_slice(row);
                        }
                        TileSlot::Dense(Arc::new(buf))
                    }
                })
                .collect()
        });

        Ok(Self {
            height: h,
            width: w,
            nx,
            ny,
            tiles,
        })
    }

    pub fn to_dense<'py>(&self, py: Python<'py>) -> Py<PyArray2<f32>> {
        let h = self.height;
        let w = self.width;
        let nx = self.nx;
        let ny = self.ny;
        let tiles = &self.tiles;

        let out_vec = py.allow_threads(|| {
            let mut dst = vec![0.0f32; h * w];
            // Procesar bandas horizontales de tiles en paralelo sin contención de escritura
            dst.par_chunks_mut(TILE_SIZE * w)
                .enumerate()
                .for_each(|(ty, band)| {
                    if ty >= ny {
                        return;
                    }
                    let th = (h - ty * TILE_SIZE).min(TILE_SIZE);
                    for tx in 0..nx {
                        let x0 = tx * TILE_SIZE;
                        let tw = (w - x0).min(TILE_SIZE);
                        let slot = &tiles[ty * nx + tx];
                        match slot {
                            TileSlot::Uniform(val) => {
                                let v = *val;
                                for ly in 0..th {
                                    band[ly * w + x0..ly * w + x0 + tw].fill(v);
                                }
                            }
                            TileSlot::Dense(buf) => {
                                for ly in 0..th {
                                    band[ly * w + x0..ly * w + x0 + tw]
                                        .copy_from_slice(&buf[ly * tw..(ly + 1) * tw]);
                                }
                            }
                        }
                    }
                });
            dst
        });

        let arr = Array2::from_shape_vec((h, w), out_vec).expect("shape matches");
        arr.into_pyarray(py).unbind()
    }

    /// Extrae un sub-rectángulo [y0..y1, x0..x1] reescalado a (out_h, out_w) directamente desde los tiles.
    #[pyo3(signature = (y0, x0, y1, x1, out_h, out_w))]
    pub fn extract_region<'py>(
        &self,
        py: Python<'py>,
        y0: usize,
        x0: usize,
        y1: usize,
        x1: usize,
        out_h: usize,
        out_w: usize,
    ) -> PyResult<Py<PyArray2<f32>>> {
        if out_h == 0 || out_w == 0 || y1 <= y0 || x1 <= x0 || y1 > self.height || x1 > self.width {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid region or output size",
            ));
        }
        let src_h = y1 - y0;
        let src_w = x1 - x0;

        let out_vec = py.allow_threads(|| {
            let mut dst = vec![0.0f32; out_h * out_w];
            if src_h == out_h && src_w == out_w {
                dst.par_chunks_mut(out_w)
                    .enumerate()
                    .for_each(|(oy, row)| {
                        let sy = y0 + oy;
                        let ty = sy / TILE_SIZE;
                        let ly = sy - ty * TILE_SIZE;
                        let mut ox = 0;
                        while ox < out_w {
                            let sx = x0 + ox;
                            let tx = sx / TILE_SIZE;
                            let lx = sx - tx * TILE_SIZE;
                            let (_, _, _, tw) = tile_dims(self.height, self.width, ty, tx);
                            let run = (tw - lx).min(out_w - ox);
                            match &self.tiles[ty * self.nx + tx] {
                                TileSlot::Uniform(v) => row[ox..ox + run].fill(*v),
                                TileSlot::Dense(buf) => {
                                    let off = ly * tw + lx;
                                    row[ox..ox + run].copy_from_slice(&buf[off..off + run]);
                                }
                            }
                            ox += run;
                        }
                    });
            } else {
                // Reescalado bilineal compatible con cv2.INTER_LINEAR
                let scale_y = src_h as f32 / out_h as f32;
                let scale_x = src_w as f32 / out_w as f32;
                let max_sy = (self.height - 1) as f32;
                let max_sx = (self.width - 1) as f32;

                dst.par_chunks_mut(out_w)
                    .enumerate()
                    .for_each(|(oy, row)| {
                        let fy = ((oy as f32 + 0.5) * scale_y - 0.5 + y0 as f32).clamp(0.0, max_sy);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(self.height - 1);
                        let wy = fy - iy0 as f32;

                        for (ox, slot_out) in row.iter_mut().enumerate() {
                            let fx =
                                ((ox as f32 + 0.5) * scale_x - 0.5 + x0 as f32).clamp(0.0, max_sx);
                            let ix0 = fx.floor() as usize;
                            let ix1 = (ix0 + 1).min(self.width - 1);
                            let wx = fx - ix0 as f32;

                            let v00 = self.get_pixel(iy0, ix0);
                            let v01 = self.get_pixel(iy0, ix1);
                            let v10 = self.get_pixel(iy1, ix0);
                            let v11 = self.get_pixel(iy1, ix1);

                            let top = v00 + (v01 - v00) * wx;
                            let bot = v10 + (v11 - v10) * wx;
                            *slot_out = top + (bot - top) * wy;
                        }
                    });
            }
            dst
        });

        let arr = Array2::from_shape_vec((out_h, out_w), out_vec).expect("shape matches");
        Ok(arr.into_pyarray(py).unbind())
    }

    pub fn clone_cow(&self) -> Self {
        self.clone()
    }

    pub fn invert(&mut self, py: Python<'_>) {
        py.allow_threads(|| {
            self.tiles.par_iter_mut().for_each(|slot| match slot {
                TileSlot::Uniform(v) => {
                    *v = (1.0 - *v).clamp(0.0, 1.0);
                }
                TileSlot::Dense(arc) => {
                    let inv: Vec<f32> = arc.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect();
                    *arc = Arc::new(inv);
                }
            });
        });
    }

    /// Estampa un segmento de pincel usando Copy-on-Write solo sobre los tiles afectados.
    #[pyo3(signature = (p0, p1, radius, hardness, flow, erase=false, stroke_buf=None, stroke_orig=None))]
    pub fn stamp_brush_stroke(
        &mut self,
        py: Python<'_>,
        p0: (f32, f32),
        p1: (f32, f32),
        radius: f32,
        hardness: f32,
        flow: f32,
        erase: bool,
        mut stroke_buf: Option<PyRefMut<'_, TiledMask256Rs>>,
        stroke_orig: Option<PyRef<'_, TiledMask256Rs>>,
    ) -> PyResult<Option<(usize, usize, usize, usize)>> {
        let r = radius.max(1.0);
        let bx0 = ((p0.0.min(p1.0) - r).floor() as isize).clamp(0, self.width as isize) as usize;
        let bx1 = ((p0.0.max(p1.0) + r + 1.0).ceil() as isize).clamp(0, self.width as isize) as usize;
        let by0 = ((p0.1.min(p1.1) - r).floor() as isize).clamp(0, self.height as isize) as usize;
        let by1 = ((p0.1.max(p1.1) + r + 1.0).ceil() as isize).clamp(0, self.height as isize) as usize;

        if bx0 >= bx1 || by0 >= by1 {
            return Ok(None);
        }

        let ty0 = by0 / TILE_SIZE;
        let ty1 = (by1 - 1) / TILE_SIZE;
        let tx0 = bx0 / TILE_SIZE;
        let tx1 = (bx1 - 1) / TILE_SIZE;

        let vx = p1.0 - p0.0;
        let vy = p1.1 - p0.1;
        let v_sq = vx * vx + vy * vy;
        let h_val = hardness.clamp(0.0, 0.999);
        let r_sq = r * r;
        let inv_r = 1.0 / r;
        let inv_feather = 1.0 / (1.0 - h_val).max(1e-4);
        let f = flow.clamp(0.01, 1.0);

        // Comprobar dimensiones si se usan stroke_buf / stroke_orig
        if let Some(ref sb) = stroke_buf {
            if sb.height != self.height || sb.width != self.width {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "stroke_buf shape mismatch",
                ));
            }
        }
        if let Some(ref so) = stroke_orig {
            if so.height != self.height || so.width != self.width {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "stroke_orig shape mismatch",
                ));
            }
        }

        let h = self.height;
        let w = self.width;
        let nx = self.nx;

        let _ = py;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let idx = ty * nx + tx;
                let (y0, x0, th, tw) = tile_dims(h, w, ty, tx);
                let ly_start = by0.saturating_sub(y0);
                let ly_end = (by1 - y0).min(th);
                let lx_start = bx0.saturating_sub(x0);
                let lx_end = (bx1 - x0).min(tw);

                // Optimización rápida: si el tile ya es uniforme en el valor objetivo sin stroke_buf
                if stroke_buf.is_none() {
                    if let TileSlot::Uniform(cur_v) = self.tiles[idx] {
                        if (!erase && cur_v >= 1.0 - 1e-6) || (erase && cur_v <= 1e-6) {
                            continue;
                        }
                    }
                }

                let dst_buf = self.make_tile_mut(idx, th, tw);
                if let (Some(sb), Some(so)) = (stroke_buf.as_deref_mut(), stroke_orig.as_deref()) {
                    let s_buf = sb.make_tile_mut(idx, th, tw);
                    let orig_slot = &so.tiles[idx];
                    for ly in ly_start..ly_end {
                        let y = y0 + ly;
                        let py_val = y as f32 - p0.1;
                        let row_off = ly * tw;
                        for lx in lx_start..lx_end {
                            let x = x0 + lx;
                            let px = x as f32 - p0.0;
                            let t = if v_sq > 1e-6 {
                                ((px * vx + py_val * vy) / v_sq).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let dx = px - t * vx;
                            let dy = py_val - t * vy;
                            let dist_sq = dx * dx + dy * dy;
                            if dist_sq <= r_sq {
                                let dist_norm = dist_sq.sqrt() * inv_r;
                                let weight = if dist_norm <= h_val {
                                    1.0
                                } else {
                                    let t_f = (dist_norm - h_val) * inv_feather;
                                    1.0 - (3.0 * t_f * t_f - 2.0 * t_f * t_f * t_f)
                                };
                                let p_idx = row_off + lx;
                                if weight > s_buf[p_idx] {
                                    s_buf[p_idx] = weight;
                                }
                                let eff = s_buf[p_idx] * f;
                                let orig = orig_slot.sample(ly, lx, tw);
                                dst_buf[p_idx] = if erase {
                                    (orig - eff).clamp(0.0, 1.0)
                                } else {
                                    (orig + eff * (1.0 - orig)).clamp(0.0, 1.0)
                                };
                            }
                        }
                    }
                } else {
                    for ly in ly_start..ly_end {
                        let y = y0 + ly;
                        let py_val = y as f32 - p0.1;
                        let row_off = ly * tw;
                        for lx in lx_start..lx_end {
                            let x = x0 + lx;
                            let px = x as f32 - p0.0;
                            let t = if v_sq > 1e-6 {
                                ((px * vx + py_val * vy) / v_sq).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let dx = px - t * vx;
                            let dy = py_val - t * vy;
                            let dist_sq = dx * dx + dy * dy;
                            if dist_sq <= r_sq {
                                let dist_norm = dist_sq.sqrt() * inv_r;
                                let weight = if dist_norm <= h_val {
                                    1.0
                                } else {
                                    let t_f = (dist_norm - h_val) * inv_feather;
                                    1.0 - (3.0 * t_f * t_f - 2.0 * t_f * t_f * t_f)
                                };
                                let eff = weight * f;
                                let p_idx = row_off + lx;
                                let cur = dst_buf[p_idx];
                                dst_buf[p_idx] = if erase {
                                    (cur * (1.0 - eff)).clamp(0.0, 1.0)
                                } else {
                                    (cur + eff * (1.0 - cur)).clamp(0.0, 1.0)
                                };
                            }
                        }
                    }
                }

                // Si tras pintar/borrar el tile quedó completamente uniforme, colapsar a 0 bytes
                let collapsed = collapse_if_uniform(
                    std::mem::take(match &mut self.tiles[idx] {
                        TileSlot::Dense(arc) => Arc::make_mut(arc),
                        _ => unreachable!(),
                    }),
                    1e-6,
                );
                self.tiles[idx] = collapsed;
            }
        }

        Ok(Some((bx0, by0, bx1, by1)))
    }

    /// Mezcla in-place `dst = dst * (1 - m) + layer * m` saltándose tiles 0.0 y copiando directo tiles 1.0.
    pub fn apply_blend_inplace<'py>(
        &self,
        py: Python<'py>,
        mut dst: PyReadwriteArray3<'py, f32>,
        layer: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<()> {
        let (dh, dw, dc) = dst.as_array().dim();
        let (lh, lw, lc) = layer.as_array().dim();
        if dh != self.height || dw != self.width || lh != self.height || lw != self.width || dc != 3 || lc != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "dst and layer must match mask (H, W) with 3 channels",
            ));
        }
        let dst_slice = dst.as_slice_mut().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("dst must be C-contiguous: {:?}", e))
        })?;
        let layer_slice = layer.as_slice().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("layer must be C-contiguous: {:?}", e))
        })?;

        let h = self.height;
        let w = self.width;
        let nx = self.nx;
        let ny = self.ny;
        let tiles = &self.tiles;

        py.allow_threads(|| {
            dst_slice
                .par_chunks_mut(TILE_SIZE * w * 3)
                .enumerate()
                .for_each(|(ty, dst_band)| {
                    if ty >= ny {
                        return;
                    }
                    let y0 = ty * TILE_SIZE;
                    let th = (h - y0).min(TILE_SIZE);
                    let layer_band = &layer_slice[y0 * w * 3..(y0 + th) * w * 3];

                    for tx in 0..nx {
                        let x0 = tx * TILE_SIZE;
                        let tw = (w - x0).min(TILE_SIZE);
                        match &tiles[ty * nx + tx] {
                            TileSlot::Uniform(v) if *v <= 1e-6 => continue,
                            TileSlot::Uniform(v) if *v >= 1.0 - 1e-6 => {
                                for ly in 0..th {
                                    let off = (ly * w + x0) * 3;
                                    let len = tw * 3;
                                    dst_band[off..off + len].copy_from_slice(&layer_band[off..off + len]);
                                }
                            }
                            TileSlot::Uniform(v) => {
                                let m = *v;
                                let inv_m = 1.0 - m;
                                for ly in 0..th {
                                    let off = (ly * w + x0) * 3;
                                    let d_row = &mut dst_band[off..off + tw * 3];
                                    let l_row = &layer_band[off..off + tw * 3];
                                    for i in 0..tw * 3 {
                                        d_row[i] = d_row[i] * inv_m + l_row[i] * m;
                                    }
                                }
                            }
                            TileSlot::Dense(buf) => {
                                for ly in 0..th {
                                    let off = (ly * w + x0) * 3;
                                    let d_row = &mut dst_band[off..off + tw * 3];
                                    let l_row = &layer_band[off..off + tw * 3];
                                    let m_row = &buf[ly * tw..(ly + 1) * tw];
                                    for lx in 0..tw {
                                        let m = m_row[lx];
                                        if m <= 1e-6 {
                                            continue;
                                        }
                                        let p = lx * 3;
                                        if m >= 1.0 - 1e-6 {
                                            d_row[p] = l_row[p];
                                            d_row[p + 1] = l_row[p + 1];
                                            d_row[p + 2] = l_row[p + 2];
                                        } else {
                                            let inv_m = 1.0 - m;
                                            d_row[p] = d_row[p] * inv_m + l_row[p] * m;
                                            d_row[p + 1] = d_row[p + 1] * inv_m + l_row[p + 1] * m;
                                            d_row[p + 2] = d_row[p + 2] * inv_m + l_row[p + 2] * m;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
        });

        Ok(())
    }

    #[getter]
    pub fn shape(&self) -> (usize, usize) {
        (self.height, self.width)
    }

    pub fn memory_bytes(&self) -> usize {
        let mut seen: HashSet<*const Vec<f32>> = HashSet::new();
        let mut total = self.tiles.len() * std::mem::size_of::<TileSlot>();
        for t in &self.tiles {
            if let TileSlot::Dense(arc) = t {
                let ptr = Arc::as_ptr(arc);
                if seen.insert(ptr) {
                    total += arc.len() * std::mem::size_of::<f32>();
                }
            }
        }
        total
    }

    /// Bytes de tiles densos únicos considerando otros snapshots CoW ya contabilizados.
    pub fn unique_dense_tile_ids_and_bytes(&self) -> Vec<(usize, usize)> {
        self.tiles
            .iter()
            .filter_map(|t| match t {
                TileSlot::Dense(arc) => {
                    Some((Arc::as_ptr(arc) as usize, arc.len() * std::mem::size_of::<f32>()))
                }
                TileSlot::Uniform(_) => None,
            })
            .collect()
    }

    pub fn uniform_tile_count(&self) -> usize {
        self.tiles
            .iter()
            .filter(|t| matches!(t, TileSlot::Uniform(_)))
            .count()
    }

    pub fn total_tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn max_val(&self) -> f32 {
        let mut m = 0.0f32;
        for t in &self.tiles {
            match t {
                TileSlot::Uniform(v) => {
                    if *v > m {
                        m = *v;
                    }
                }
                TileSlot::Dense(arc) => {
                    for &v in arc.iter() {
                        if v > m {
                            m = v;
                        }
                    }
                }
            }
        }
        m
    }
}
