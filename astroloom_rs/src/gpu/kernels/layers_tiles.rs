use std::sync::Arc;

use wgpu::{BindGroupDescriptor, BindGroupEntry, BufferUsages, ComputePassDescriptor};

use super::super::vram_pool::PooledBuffer;
use super::BatchSubmitter;
use super::{ComputeEngine, GpuError, LayerComposeParams, LayerComposeSpec, ResidentChainParams};

impl ComputeEngine {
    pub fn layer_vram_get(&self, key: u64, expected_elems: usize) -> Option<Arc<PooledBuffer>> {
        self.layer_vram_cache.lock().unwrap().get(key, expected_elems)
    }

    /// 6C: Executes a sequence of GPU-eligible adjustment / image / luma / Blend-If layers in VRAM
    /// with ping-pong buffers, cached static masks/top images, a single command submission, and one readback.
    pub fn compose_layers_gpu(
        &self,
        base_rgb: Option<&[f32]>,
        base_key: Option<u64>,
        h: usize,
        w: usize,
        layers: &[LayerComposeSpec],
    ) -> Result<Vec<f32>, GpuError> {
        // Only retry after clear_pool() when every input is available inline; otherwise clear VRAM for next call.
        let can_retry = base_rgb.is_some()
            && layers.iter().all(|l| {
                (l.top_key.is_none() || l.top_rgb.is_some())
                    && (l.mask_key.is_none() || l.mask_2d.is_some())
            });
        if can_retry {
            self.with_oom_retry(|| self.compose_layers_gpu_inner(base_rgb, base_key, h, w, layers))
        } else {
            let res = self.with_error_scopes(|| self.compose_layers_gpu_inner(base_rgb, base_key, h, w, layers));
            if res.as_ref().is_err_and(GpuError::is_oom) {
                self.clear_pool();
            }
            res
        }
    }

    fn compose_layers_gpu_inner(
        &self,
        base_rgb: Option<&[f32]>,
        base_key: Option<u64>,
        h: usize,
        w: usize,
        layers: &[LayerComposeSpec],
    ) -> Result<Vec<f32>, String> {
        let n_pix = h * w;
        let n_rgb = n_pix * 3;
        let full_bytes = (n_rgb * std::mem::size_of::<f32>()) as u64;
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let cached_base = base_key.and_then(|k| self.layer_vram_get(k, n_rgb));
        let mut owned_base: Option<PooledBuffer> = None;
        let mut keep_arc: Vec<Arc<PooledBuffer>> = Vec::new();
        let initial_base_arc: Option<Arc<PooledBuffer>> = if let Some(b) = cached_base {
            keep_arc.push(Arc::clone(&b));
            Some(b)
        } else if let Some(rgb) = base_rgb {
            let up = self.upload_f32(rgb, BufferUsages::COPY_SRC, "comp_base")?;
            if let Some(k) = base_key {
                let arc = Arc::new(up);
                self.layer_vram_cache.lock().unwrap().put(k, n_rgb, Arc::clone(&arc));
                keep_arc.push(Arc::clone(&arc));
                Some(arc)
            } else {
                owned_base = Some(up);
                None
            }
        } else {
            return Err("compose_layers_gpu: missing base_rgb on cache miss".to_string());
        };

        if layers.is_empty() {
            if let Some(rgb) = base_rgb {
                return Ok(rgb.to_vec());
            }
            if let Some(ref b) = initial_base_arc {
                return self.readback_f32(b.buffer(), n_rgb);
            }
            return self.readback_f32(owned_base.as_ref().unwrap().buffer(), n_rgb);
        }

        let mut ping_buf = self.alloc_storage(full_bytes, rw_rgb, "comp_ping");
        let mut pong_buf = self.alloc_storage(full_bytes, rw_rgb, "comp_pong");
        let mut keep_alive: Vec<PooledBuffer> = Vec::new();
        let mut batch = BatchSubmitter::new(self, "compose_layers", 64);

        let initial_raw: &wgpu::Buffer = if let Some(ref b) = initial_base_arc {
            b.buffer()
        } else {
            owned_base.as_ref().unwrap().buffer()
        };

        for (li, layer) in layers.iter().enumerate() {
            let (mut g_r, mut g_g, mut g_b) = if layer.zero_gain {
                (0.0, 0.0, 0.0)
            } else if layer.temp.abs() > 1e-4 || layer.tint.abs() > 1e-4 {
                let rg = 1.0 + (layer.temp * 0.5) + (layer.tint * 0.25);
                let gg = 1.0 - (layer.tint * 0.5);
                let bg = 1.0 - (layer.temp * 0.5) + (layer.tint * 0.25);
                let mean = (rg + gg + bg) / 3.0;
                (rg / mean, gg / mean, bg / mean)
            } else {
                (1.0, 1.0, 1.0)
            };
            if !layer.zero_gain && layer.exposure.abs() > 1e-3 {
                let ev = 2.0f32.powf(layer.exposure);
                g_r *= ev;
                g_g *= ev;
                g_b *= ev;
            }

            let top_arc: Option<Arc<PooledBuffer>> = if let Some(tk) = layer.top_key {
                if let Some(cached) = self.layer_vram_get(tk, n_rgb) {
                    Some(cached)
                } else if let Some(t) = layer.top_rgb.as_deref() {
                    let up = Arc::new(self.upload_f32(t, BufferUsages::empty(), "comp_top")?);
                    self.layer_vram_cache.lock().unwrap().put(tk, n_rgb, Arc::clone(&up));
                    Some(up)
                } else {
                    return Err("compose_layers_gpu: missing top_rgb on VRAM cache miss".to_string());
                }
            } else {
                None
            };
            let top_owned = if top_arc.is_none() {
                match layer.top_rgb.as_deref() {
                    Some(t) => Some(self.upload_f32(t, BufferUsages::empty(), "comp_top")?),
                    None => None,
                }
            } else {
                None
            };

            let mask_arc: Option<Arc<PooledBuffer>> = if let Some(mk) = layer.mask_key {
                if let Some(cached) = self.layer_vram_get(mk, n_pix) {
                    Some(cached)
                } else if let Some(m) = layer.mask_2d.as_deref() {
                    let up = Arc::new(self.upload_f32(m, BufferUsages::empty(), "comp_mask")?);
                    self.layer_vram_cache.lock().unwrap().put(mk, n_pix, Arc::clone(&up));
                    Some(up)
                } else {
                    return Err("compose_layers_gpu: missing mask_2d on VRAM cache miss".to_string());
                }
            } else {
                None
            };
            let mask_owned = if mask_arc.is_none() {
                match layer.mask_2d.as_deref() {
                    Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "comp_mask")?),
                    None => None,
                }
            } else {
                None
            };

            let lut_buf = match layer.curve_lut.as_deref() {
                Some(l) if l.len() >= 2 => Some(self.upload_f32(l, BufferUsages::empty(), "comp_lut")?),
                _ => None,
            };

            let (has_bif, bif_ch, u_sh_lo, u_sh_f, u_hi_hi, u_hi_f, t_sh_lo, t_sh_f, t_hi_hi, t_hi_f) =
                match layer.blend_if {
                    Some(a) => (
                        1u32,
                        (a[0].round() as i32).clamp(0, 3) as u32,
                        a[1].clamp(0.0, 1.0),
                        a[2].max(0.0),
                        a[3].clamp(0.0, 1.0),
                        a[4].max(0.0),
                        a[5].clamp(0.0, 1.0),
                        a[6].max(0.0),
                        a[7].clamp(0.0, 1.0),
                        a[8].max(0.0),
                    ),
                    None => (0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                };

            let has_top = u32::from(top_arc.is_some() || top_owned.is_some());
            let has_mask = u32::from(mask_arc.is_some() || mask_owned.is_some());

            let params = LayerComposeParams {
                w: w as u32,
                h: h as u32,
                has_mask,
                has_top,
                blend_mode: layer.blend_mode,
                lut_len: layer.curve_lut.as_ref().map_or(0, |l| l.len() as u32),
                has_bif,
                bif_ch,
                opacity: layer.opacity.clamp(0.0, 1.0),
                g_r,
                g_g,
                g_b,
                shadows: layer.shadows,
                highlights: layer.highlights,
                saturation: layer.saturation,
                vibrance: layer.vibrance,
                u_sh_lo,
                u_sh_f,
                u_hi_hi,
                u_hi_f,
                t_sh_lo,
                t_sh_f,
                t_hi_hi,
                t_hi_f,
                luma_flags: layer.luma_flags,
                luma_min: layer.luma_min,
                luma_max: layer.luma_max,
                luma_feather: layer.luma_feather,
            };

            let cur_res = if li == 0 { initial_raw } else { ping_buf.buffer() };
            let top_res = if let Some(ref b) = top_arc {
                b.buffer()
            } else if let Some(ref b) = top_owned {
                b.buffer()
            } else {
                &self.dummy_ro_a
            };
            let mask_res = if let Some(ref b) = mask_arc {
                b.buffer()
            } else if let Some(ref b) = mask_owned {
                b.buffer()
            } else {
                &self.dummy_ro_a
            };

            let u = self.make_uniform(&params, "comp_u");
            let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("compose_bg"),
                layout: &self.compose_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: cur_res.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: top_res.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: mask_res.as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: lut_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()).as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: pong_buf.buffer().as_entire_binding() },
                ],
            });
            let spec_key = super::wgsl_spec::compose_variant_key(
                has_mask != 0,
                (layer.luma_flags & 1) != 0,
                has_top != 0,
                params.lut_len >= 2,
                has_bif != 0,
            );
            let pipe = self.compose_spec.get_or_schedule(spec_key);
            {
                let mut pass = batch.encoder_mut().begin_compute_pass(&ComputePassDescriptor {
                    label: Some("compose_layer_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(Self::wg_dim(w), Self::wg_dim(h), 1);
            }
            keep_alive.push(u);
            if let Some(b) = top_arc { keep_arc.push(b); }
            if let Some(b) = top_owned { keep_alive.push(b); }
            if let Some(b) = mask_arc { keep_arc.push(b); }
            if let Some(b) = mask_owned { keep_alive.push(b); }
            if let Some(b) = lut_buf { keep_alive.push(b); }
            std::mem::swap(&mut ping_buf, &mut pong_buf);
            batch.submit_batch(1);
        }

        batch.finish();
        self.readback_f32(ping_buf.buffer(), n_rgb)
    }

    /// 6D: Renders a single padded Zoom 1:1 tile directly in GPU using precomputed global stats
    /// (`global_sky_median`, `global_ond_pedestal`, `global_edge_p99`) and returns cropped uint8 RGB.
    #[allow(clippy::too_many_arguments)]
    pub fn render_tile_u8(
        &self,
        padded_rgb: &[f32],
        padded_mask: Option<&[f32]>,
        pad_h: usize,
        pad_w: usize,
        ox1: usize,
        oy1: usize,
        out_h: usize,
        out_w: usize,
        p: &ResidentChainParams<'_>,
        global_sky_median: Option<f32>,
        global_ond_pedestal: Option<f32>,
        global_edge_p99: Option<f32>,
    ) -> Result<Vec<u8>, GpuError> {
        self.with_oom_retry(|| {
            let full_bytes = (pad_h * pad_w * 3 * std::mem::size_of::<f32>()) as u64;
            let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
            let src_buf = self.upload_f32(padded_rgb, BufferUsages::COPY_SRC, "tile_src")?;
            let mask_buf = match padded_mask {
                Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "tile_mask")?),
                None => None,
            };
            let q_sky = global_sky_median.map(|v| self.upload_fixed_quantile(v, "tile_q_sky"));
            let q_edge = global_edge_p99.map(|v| self.upload_fixed_quantile(v, "tile_q_edge"));

            let mut cur_buf = self.alloc_storage(full_bytes, rw_rgb, "tile_ping");
            let mut next_buf = self.alloc_storage(full_bytes, rw_rgb, "tile_pong");
            let mut keep_alive: Vec<PooledBuffer> = Vec::new();
            let mut batch = BatchSubmitter::new(self, "tile_gpu", 8);

            let need_pcc = (p.pcc_kr - 1.0).abs() > 1e-4 || (p.pcc_kb - 1.0).abs() > 1e-4;
            let tile_pcc_bg = if need_pcc {
                p.pcc_bg.unwrap_or_else(|| crate::photometry::compute_pcc_bg_rgb(padded_rgb))
            } else {
                [0.0, 0.0, 0.0]
            };

            let mut tile_ckpts = Vec::new();
            self.encode_chain_stages(
                &mut batch,
                src_buf.buffer(),
                mask_buf.as_ref().map(|b| b.buffer()),
                &mut cur_buf,
                &mut next_buf,
                pad_h,
                pad_w,
                full_bytes,
                p,
                0,
                None,
                q_sky.as_ref().map(|b| b.buffer()),
                q_edge.as_ref().map(|b| b.buffer()),
                global_ond_pedestal,
                tile_pcc_bg,
                &mut keep_alive,
                &mut tile_ckpts,
            )?;
            batch.finish();

            let padded_out = self.readback_f32(cur_buf.buffer(), pad_h * pad_w * 3)?;
            let mut out_u8 = vec![0u8; out_h * out_w * 3];
            for row in 0..out_h {
                let src_off = ((oy1 + row) * pad_w + ox1) * 3;
                let dst_off = row * out_w * 3;
                for i in 0..(out_w * 3) {
                    out_u8[dst_off + i] = (padded_out[src_off + i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
            Ok(out_u8)
        })
    }
}
