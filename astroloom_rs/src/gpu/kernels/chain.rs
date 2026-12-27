use std::sync::Arc;

use wgpu::{Buffer, BufferUsages};

use super::super::paging::{
    compute_chunk_pad_margin, downsample_for_global_proxy, extract_padded_chunk,
    write_chunk_interior,
};
use super::super::prefix_cache::compute_prefix_sigs;
use super::super::vram_pool::PooledBuffer;
use super::{BatchSubmitter, ChainTiming, ComputeEngine, GpuError, ResidentChainParams, ToneParams};

impl ComputeEngine {
    pub fn run_resident_chain(
        &self,
        image_id: u64,
        p: &ResidentChainParams<'_>,
    ) -> Result<(Vec<f32>, usize, usize, usize), GpuError> {
        self.with_oom_retry(|| self.run_resident_chain_inner(image_id, p))
    }

    pub fn run_resident_chain_u8(
        &self,
        image_id: u64,
        p: &ResidentChainParams<'_>,
    ) -> Result<(Vec<u8>, usize, usize, usize), GpuError> {
        self.with_oom_retry(|| self.run_resident_chain_u8_inner(image_id, p))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_curves_and_contrast(
        &self,
        batch: &mut BatchSubmitter<'_>,
        mask_ref: Option<&Buffer>,
        cur_buf: &mut PooledBuffer,
        next_buf: &mut PooledBuffer,
        h: usize,
        w: usize,
        p: &ResidentChainParams<'_>,
        global_q_sky: Option<&Buffer>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) -> Result<(), String> {
        let has_mask_u32 = u32::from(mask_ref.is_some());
        let has_rgb_curve = p.curve_rgb_lut.map_or(false, |l| l.len() >= 2);
        let has_hue_curve = p.curve_hue_lut.map_or(false, |l| l.len() == 256);
        let has_luma_curve = p.curve_luma_lut.map_or(false, |l| l.len() == 256);
        let has_any_curve = has_rgb_curve || has_hue_curve || has_luma_curve;
        let has_c_starless = p.contrast_starless.abs() > 1e-4;
        let has_c_global = p.contrast_global.abs() > 1e-4;
        if !(has_any_curve || has_c_starless || has_c_global) {
            return Ok(());
        }

        let rgb_buf = match p.curve_rgb_lut {
            Some(l) if l.len() >= 2 => Some(self.upload_f32(l, BufferUsages::empty(), "curve_rgb")?),
            _ => None,
        };
        let hue_buf = match p.curve_hue_lut {
            Some(l) if l.len() == 256 => Some(self.upload_f32(l, BufferUsages::empty(), "curve_hue")?),
            _ => None,
        };
        let lum_buf = match p.curve_luma_lut {
            Some(l) if l.len() == 256 => Some(self.upload_f32(l, BufferUsages::empty(), "curve_lum")?),
            _ => None,
        };
        let curve_flags = u32::from(has_rgb_curve) | ((p.curve_scope & 3) << 1);
        let curve_len = p.curve_rgb_lut.map_or(0, |l| l.len() as u32);
        let rgb_ref = rgb_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer());
        let hue_ref = hue_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer());
        let lum_ref = lum_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer());

        // Match CPU pipeline order: measure sky median on post-curve pixels when both are active.
        if has_any_curve && has_c_starless {
            let tp_curves_only = ToneParams {
                w: w as u32,
                h: h as u32,
                has_mask: has_mask_u32,
                flags: curve_flags,
                lut_a_len: curve_len,
                ghs_luma_mode: 0,
                has_hue_lut: u32::from(has_hue_curve),
                has_luma_lut: u32::from(has_luma_curve),
                gnd_ev_mul: 1.0,
                gnd_sh: 0.0,
                gnd_bp: 0.0,
                contrast_starless: 0.0,
                contrast_global: 0.0,
                use_q_pivot: 0,
                _pad0: 0.0,
                _pad1: 0.0,
            };
            self.dispatch_tone(
                batch.encoder_mut(),
                &self.tone_curves_pipe,
                &tp_curves_only,
                cur_buf.buffer(),
                mask_ref,
                rgb_ref,
                hue_ref,
                lum_ref,
                &self.dummy_ro_b,
                next_buf.buffer(),
                w,
                h,
                "curves_only",
                keep_alive,
            );
            std::mem::swap(cur_buf, next_buf);

            let q_sky_local = if global_q_sky.is_none() {
                Some(self.encode_quantile_hist_scaled(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    mask_ref,
                    h,
                    w,
                    4,
                    0.5,
                    true,
                    1.0,
                    0.20,
                    keep_alive,
                ))
            } else {
                None
            };
            let q_sky_ref = global_q_sky.or_else(|| q_sky_local.as_ref().map(|b| b.buffer()));
            let tp_contrast = ToneParams {
                w: w as u32,
                h: h as u32,
                has_mask: has_mask_u32,
                flags: 0,
                lut_a_len: 0,
                ghs_luma_mode: 0,
                has_hue_lut: 0,
                has_luma_lut: 0,
                gnd_ev_mul: 1.0,
                gnd_sh: 0.0,
                gnd_bp: 0.0,
                contrast_starless: p.contrast_starless,
                contrast_global: p.contrast_global,
                use_q_pivot: u32::from(q_sky_ref.is_some()),
                _pad0: 0.0,
                _pad1: 0.0,
            };
            self.dispatch_tone(
                batch.encoder_mut(),
                &self.tone_curves_pipe,
                &tp_contrast,
                cur_buf.buffer(),
                mask_ref,
                &self.dummy_ro_a,
                &self.dummy_ro_a,
                &self.dummy_ro_a,
                q_sky_ref.unwrap_or(&self.dummy_ro_b),
                next_buf.buffer(),
                w,
                h,
                "contrast_post_curve",
                keep_alive,
            );
            if let Some(b) = rgb_buf { keep_alive.push(b); }
            if let Some(b) = hue_buf { keep_alive.push(b); }
            if let Some(b) = lum_buf { keep_alive.push(b); }
            if let Some(b) = q_sky_local { keep_alive.push(b); }
            std::mem::swap(cur_buf, next_buf);
            batch.submit_batch(3);
            return Ok(());
        }

        let q_sky_local = if has_c_starless && global_q_sky.is_none() {
            Some(self.encode_quantile_hist_scaled(
                batch.encoder_mut(),
                cur_buf.buffer(),
                mask_ref,
                h,
                w,
                4,
                0.5,
                true,
                1.0,
                0.20,
                keep_alive,
            ))
        } else {
            None
        };
        let q_sky_ref = global_q_sky.or_else(|| q_sky_local.as_ref().map(|b| b.buffer()));
        let tp_curves = ToneParams {
            w: w as u32,
            h: h as u32,
            has_mask: has_mask_u32,
            flags: curve_flags,
            lut_a_len: curve_len,
            ghs_luma_mode: 0,
            has_hue_lut: u32::from(has_hue_curve),
            has_luma_lut: u32::from(has_luma_curve),
            gnd_ev_mul: 1.0,
            gnd_sh: 0.0,
            gnd_bp: 0.0,
            contrast_starless: p.contrast_starless,
            contrast_global: p.contrast_global,
            use_q_pivot: u32::from(q_sky_ref.is_some()),
            _pad0: 0.0,
            _pad1: 0.0,
        };
        self.dispatch_tone(
            batch.encoder_mut(),
            &self.tone_curves_pipe,
            &tp_curves,
            cur_buf.buffer(),
            mask_ref,
            rgb_ref,
            hue_ref,
            lum_ref,
            q_sky_ref.unwrap_or(&self.dummy_ro_b),
            next_buf.buffer(),
            w,
            h,
            "curves_and_contrast",
            keep_alive,
        );
        if let Some(b) = rgb_buf { keep_alive.push(b); }
        if let Some(b) = hue_buf { keep_alive.push(b); }
        if let Some(b) = lum_buf { keep_alive.push(b); }
        if let Some(b) = q_sky_local { keep_alive.push(b); }
        std::mem::swap(cur_buf, next_buf);
        batch.submit_batch(2);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_chain_stages(
        &self,
        batch: &mut BatchSubmitter<'_>,
        src_buf: &Buffer,
        mask_ref: Option<&Buffer>,
        cur_buf: &mut PooledBuffer,
        next_buf: &mut PooledBuffer,
        h: usize,
        w: usize,
        full_bytes: u64,
        p: &ResidentChainParams<'_>,
        start_stage: u8,
        prefix_save: Option<(u64, (u64, u64, u64))>,
        global_q_sky: Option<&Buffer>,
        global_q_edge: Option<&Buffer>,
        global_ond_pedestal: Option<f32>,
        pcc_bg: [f32; 3],
        keep_alive: &mut Vec<PooledBuffer>,
        pending_ckpts: &mut Vec<(u8, u64, Arc<PooledBuffer>)>,
    ) -> Result<(), String> {
        let has_mask_u32 = u32::from(mask_ref.is_some());
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let can_cache_prefix = prefix_save.is_some() && full_bytes <= 96 * 1024 * 1024;

        let mut save_ckpt = |batch: &mut BatchSubmitter<'_>, cur: &PooledBuffer, stage: u8| {
            if can_cache_prefix {
                if let Some((_, sigs)) = prefix_save {
                    let sig = match stage {
                        0 => sigs.0,
                        1 => sigs.1,
                        _ => sigs.2,
                    };
                    let ckpt = Arc::new(self.alloc_storage(full_bytes, rw_rgb, "prefix_ckpt"));
                    batch
                        .encoder_mut()
                        .copy_buffer_to_buffer(cur.buffer(), 0, ckpt.buffer(), 0, full_bytes);
                    pending_ckpts.push((stage, sig, ckpt));
                }
            }
        };

        // Stage 0: Linear / Proxy PCC + WB + SCNR + Unpurple + Saturation + Vibrance
        if start_stage == 0 {
            self.encode_proxy_fused(
                batch.encoder_mut(),
                src_buf,
                mask_ref,
                cur_buf.buffer(),
                h,
                w,
                p.pcc_kr,
                p.pcc_kb,
                p.pcc_bg.unwrap_or(pcc_bg),
                p.temp_val,
                p.tint_val,
                p.scnr_amount,
                p.unpurple_amount,
                p.sat_sky,
                p.sat_gnd,
                p.vibrance,
                0.0,
                0.20,
                None,
                0.0,
                keep_alive,
            );
            save_ckpt(batch, cur_buf, 0);
            batch.submit_batch(1);
        }

        // Stage 1: Ground Tone + GHS/MTF Stretch + Tone Curves + Contrast
        if start_stage <= 1 {
            if mask_ref.is_some()
                && (p.gnd_ev.abs() > 1e-4 || p.gnd_sh > 1e-4 || p.gnd_bp.abs() > 1e-4)
            {
                let tp_gnd = ToneParams {
                    w: w as u32,
                    h: h as u32,
                    has_mask: 1,
                    flags: 0,
                    lut_a_len: 0,
                    ghs_luma_mode: 0,
                    has_hue_lut: 0,
                    has_luma_lut: 0,
                    gnd_ev_mul: 2.0f32.powf(p.gnd_ev),
                    gnd_sh: p.gnd_sh,
                    gnd_bp: p.gnd_bp,
                    contrast_starless: 0.0,
                    contrast_global: 0.0,
                    use_q_pivot: 0,
                    _pad0: 0.0,
                    _pad1: 0.0,
                };
                self.dispatch_tone(
                    batch.encoder_mut(),
                    &self.tone_gnd_pipe,
                    &tp_gnd,
                    cur_buf.buffer(),
                    mask_ref,
                    &self.dummy_ro_a,
                    &self.dummy_ro_a,
                    &self.dummy_ro_a,
                    &self.dummy_ro_b,
                    next_buf.buffer(),
                    w,
                    h,
                    "ground_tone",
                    keep_alive,
                );
                std::mem::swap(cur_buf, next_buf);
                batch.submit_batch(1);
            }

            if p.use_ghs {
                if let Some(ghs) = p.ghs_lut {
                    if ghs.len() < 2 {
                        return Err("ghs_lut must have at least 2 entries".to_string());
                    }
                    let ghs_buf = self.upload_f32(ghs, BufferUsages::empty(), "ghs_lut")?;
                    let tp_ghs = ToneParams {
                        w: w as u32,
                        h: h as u32,
                        has_mask: has_mask_u32,
                        flags: 0,
                        lut_a_len: ghs.len() as u32,
                        ghs_luma_mode: u32::from(p.ghs_luma_mode),
                        has_hue_lut: 0,
                        has_luma_lut: 0,
                        gnd_ev_mul: 1.0,
                        gnd_sh: 0.0,
                        gnd_bp: 0.0,
                        contrast_starless: 0.0,
                        contrast_global: 0.0,
                        use_q_pivot: 0,
                        _pad0: 0.0,
                        _pad1: 0.0,
                    };
                    self.dispatch_tone(
                        batch.encoder_mut(),
                        &self.tone_ghs_pipe,
                        &tp_ghs,
                        cur_buf.buffer(),
                        mask_ref,
                        ghs_buf.buffer(),
                        &self.dummy_ro_a,
                        &self.dummy_ro_a,
                        &self.dummy_ro_b,
                        next_buf.buffer(),
                        w,
                        h,
                        "ghs_stretch",
                        keep_alive,
                    );
                    keep_alive.push(ghs_buf);
                    std::mem::swap(cur_buf, next_buf);
                    batch.submit_batch(1);
                }
            } else {
                self.encode_manual_stretch(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    next_buf.buffer(),
                    h,
                    w,
                    p.black_point,
                    p.midtone,
                    p.highlight_protection,
                    keep_alive,
                );
                std::mem::swap(cur_buf, next_buf);
                batch.submit_batch(1);
            }

            self.encode_curves_and_contrast(
                batch,
                mask_ref,
                cur_buf,
                next_buf,
                h,
                w,
                p,
                global_q_sky,
                keep_alive,
            )?;
            save_ckpt(batch, cur_buf, 1);
        }

        // Stage 2: Legacy Clarity + Orton + Star Diffusion
        if start_stage <= 2 {
            if p.clarity_strength.abs() > 1e-4 {
                self.encode_clarity(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    next_buf.buffer(),
                    h,
                    w,
                    p.clarity_strength,
                    p.ref_min_dim,
                    keep_alive,
                );
                std::mem::swap(cur_buf, next_buf);
                batch.submit_batch(8);
            }

            if p.orton_strength > 1e-4 {
                self.encode_orton(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    mask_ref,
                    next_buf.buffer(),
                    h,
                    w,
                    p,
                    keep_alive,
                );
                std::mem::swap(cur_buf, next_buf);
                batch.submit_batch(8);
            }

            if p.star_diff_strength > 1e-4 {
                self.encode_star_diffusion(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    mask_ref,
                    next_buf.buffer(),
                    h,
                    w,
                    p,
                    keep_alive,
                );
                std::mem::swap(cur_buf, next_buf);
                batch.submit_batch(10);
            }
            save_ckpt(batch, cur_buf, 2);
        }

        // Stage 3: Final Detail (USM + Atrous Wavelets + Multi-scale log2Y Guided Clarity/Texture)
        if p.sharp_amount > 1e-4 || p.sharp_mask_preview {
            self.encode_usm(
                batch.encoder_mut(),
                cur_buf.buffer(),
                mask_ref,
                next_buf.buffer(),
                h,
                w,
                p.sharp_amount,
                p.sharp_radius,
                p.sharp_masking,
                p.sharp_detail,
                p.sharp_scope,
                p.sharp_mask_preview,
                p.fit_scale,
                global_q_edge,
                keep_alive,
            );
            std::mem::swap(cur_buf, next_buf);
            batch.submit_batch(8);
        }

        if !p.sharp_mask_preview && (p.atrous_structure.abs() > 1e-4 || p.atrous_bg > 1e-4) {
            self.encode_atrous_wavelets(
                batch.encoder_mut(),
                cur_buf.buffer(),
                mask_ref,
                next_buf.buffer(),
                h,
                w,
                p.atrous_structure,
                p.atrous_bg,
                global_ond_pedestal,
                p.atrous_step_scale,
                p.atrous_scope,
                keep_alive,
            );
            std::mem::swap(cur_buf, next_buf);
            batch.submit_batch(8);
        }

        if !p.sharp_mask_preview && (p.clarity_log.abs() >= 1e-4 || p.texture_log.abs() >= 1e-4) {
            self.encode_guided_log_clarity_texture(
                batch,
                cur_buf.buffer(),
                mask_ref,
                next_buf.buffer(),
                h,
                w,
                p.clarity_log,
                p.texture_log,
                p.clarity_log_scope,
                p.fit_scale,
                keep_alive,
            );
            std::mem::swap(cur_buf, next_buf);
            batch.submit_batch(8);
        }
        Ok(())
    }

    fn run_resident_chain_inner(
        &self,
        image_id: u64,
        p: &ResidentChainParams<'_>,
    ) -> Result<(Vec<f32>, usize, usize, usize), String> {
        let res = self
            .resident_images
            .lock()
            .unwrap()
            .get(&image_id)
            .cloned()
            .ok_or_else(|| format!("Unknown resident image id {image_id}"))?;

        let (h, w, c) = (res.h, res.w, res.c);
        let full_bytes = (h * w * c * std::mem::size_of::<f32>()) as u64;
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let mut cur_buf = self.alloc_storage(full_bytes, rw_rgb, "chain_ping");
        let mut next_buf = self.alloc_storage(full_bytes, rw_rgb, "chain_pong");
        let mut keep_alive: Vec<PooledBuffer> = Vec::new();
        let mask_ref = res.mask_buffer.as_ref().map(|b| b.buffer());

        let t_start = std::time::Instant::now();
        let sigs = compute_prefix_sigs(image_id, p);
        let hit = self.prefix_cache.lock().unwrap().lookup_deepest(image_id, sigs);
        let t_q = std::time::Instant::now();
        let mut batch = BatchSubmitter::new(self, "resident_chain", 8);

        let (_hit_guard, start_stage) = if let Some((hit_stage, ckpt_buf)) = hit {
            batch
                .encoder_mut()
                .copy_buffer_to_buffer(ckpt_buf.buffer(), 0, cur_buf.buffer(), 0, full_bytes);
            (Some(ckpt_buf), hit_stage + 1)
        } else {
            (None, 0u8)
        };

        let mut pending_ckpts: Vec<(u8, u64, Arc<PooledBuffer>)> = Vec::new();
        self.encode_chain_stages(
            &mut batch,
            res.buffer.buffer(),
            mask_ref,
            &mut cur_buf,
            &mut next_buf,
            h,
            w,
            full_bytes,
            p,
            start_stage,
            Some((image_id, sigs)),
            None,
            None,
            None,
            res.pcc_bg,
            &mut keep_alive,
            &mut pending_ckpts,
        )?;

        let (out_h, out_w, preview_holder) = if let Some(max_d) = p.preview_max_dim {
            if h.max(w) > max_d && max_d >= 32 {
                let scale = (max_d as f32) / (h.max(w) as f32);
                let dh = ((h as f32) * scale).round().max(16.0) as usize;
                let dw = ((w as f32) * scale).round().max(16.0) as usize;
                let pbytes = (dh * dw * c * std::mem::size_of::<f32>()) as u64;
                let pbuf = self.alloc_storage(pbytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC, "preview_out");
                self.encode_resample_bilinear(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    pbuf.buffer(),
                    h,
                    w,
                    dh,
                    dw,
                    &mut keep_alive,
                );
                (dh, dw, Some(pbuf))
            } else {
                (h, w, None)
            }
        } else {
            (h, w, None)
        };

        batch.finish();
        let queued_ms = t_q.elapsed().as_secs_f64() * 1000.0;

        if !pending_ckpts.is_empty() {
            let mut pc = self.prefix_cache.lock().unwrap();
            for (stage, sig, ckpt) in pending_ckpts {
                pc.insert(image_id, stage, sig, ckpt, full_bytes);
            }
        }

        let final_buf = match preview_holder {
            Some(ref ph) => ph.buffer(),
            None => cur_buf.buffer(),
        };
        let t_rb = std::time::Instant::now();
        let out_vec = self.readback_f32(final_buf, out_h * out_w * c)?;
        let readback_ms = t_rb.elapsed().as_secs_f64() * 1000.0;
        *self.last_chain_timing.lock().unwrap() = Some(ChainTiming {
            mode: "resident",
            start_stage,
            chunks: 1,
            queued_ms,
            readback_ms,
            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        });
        Ok((out_vec, out_h, out_w, c))
    }

    fn run_resident_chain_u8_inner(
        &self,
        image_id: u64,
        p: &ResidentChainParams<'_>,
    ) -> Result<(Vec<u8>, usize, usize, usize), String> {
        let res = self
            .resident_images
            .lock()
            .unwrap()
            .get(&image_id)
            .cloned()
            .ok_or_else(|| format!("Unknown resident image id {image_id}"))?;

        let (h, w, c) = (res.h, res.w, res.c);
        let full_bytes = (h * w * c * std::mem::size_of::<f32>()) as u64;
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let mut cur_buf = self.alloc_storage(full_bytes, rw_rgb, "chain_ping");
        let mut next_buf = self.alloc_storage(full_bytes, rw_rgb, "chain_pong");
        let mut keep_alive: Vec<PooledBuffer> = Vec::new();
        let mask_ref = res.mask_buffer.as_ref().map(|b| b.buffer());

        let t_start = std::time::Instant::now();
        let sigs = compute_prefix_sigs(image_id, p);
        let hit = self.prefix_cache.lock().unwrap().lookup_deepest(image_id, sigs);
        let t_q = std::time::Instant::now();
        let mut batch = BatchSubmitter::new(self, "resident_chain_u8", 8);

        let (_hit_guard, start_stage) = if let Some((hit_stage, ckpt_buf)) = hit {
            batch
                .encoder_mut()
                .copy_buffer_to_buffer(ckpt_buf.buffer(), 0, cur_buf.buffer(), 0, full_bytes);
            (Some(ckpt_buf), hit_stage + 1)
        } else {
            (None, 0u8)
        };

        let mut pending_ckpts: Vec<(u8, u64, Arc<PooledBuffer>)> = Vec::new();
        self.encode_chain_stages(
            &mut batch,
            res.buffer.buffer(),
            mask_ref,
            &mut cur_buf,
            &mut next_buf,
            h,
            w,
            full_bytes,
            p,
            start_stage,
            Some((image_id, sigs)),
            None,
            None,
            None,
            res.pcc_bg,
            &mut keep_alive,
            &mut pending_ckpts,
        )?;

        let (out_h, out_w, preview_holder) = if let Some(max_d) = p.preview_max_dim {
            if h.max(w) > max_d && max_d >= 32 {
                let scale = (max_d as f32) / (h.max(w) as f32);
                let dh = ((h as f32) * scale).round().max(16.0) as usize;
                let dw = ((w as f32) * scale).round().max(16.0) as usize;
                let pbytes = (dh * dw * c * std::mem::size_of::<f32>()) as u64;
                let pbuf = self.alloc_storage(pbytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC, "preview_out");
                self.encode_resample_bilinear(
                    batch.encoder_mut(),
                    cur_buf.buffer(),
                    pbuf.buffer(),
                    h,
                    w,
                    dh,
                    dw,
                    &mut keep_alive,
                );
                (dh, dw, Some(pbuf))
            } else {
                (h, w, None)
            }
        } else {
            (h, w, None)
        };

        let out_elems = out_h * out_w * c;
        let packed_bytes = (out_elems.div_ceil(4) * 4) as u64;
        let packed_buf = self.alloc_storage(
            packed_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            "preview_packed_u8",
        );
        let src_for_pack = match preview_holder {
            Some(ref ph) => ph.buffer(),
            None => cur_buf.buffer(),
        };
        self.encode_pack_rgb_u8(batch.encoder_mut(), src_for_pack, packed_buf.buffer(), out_elems, &mut keep_alive);
        batch.finish();
        let queued_ms = t_q.elapsed().as_secs_f64() * 1000.0;

        if !pending_ckpts.is_empty() {
            let mut pc = self.prefix_cache.lock().unwrap();
            for (stage, sig, ckpt) in pending_ckpts {
                pc.insert(image_id, stage, sig, ckpt, full_bytes);
            }
        }

        let t_rb = std::time::Instant::now();
        let out_vec = self.readback_u8_packed(packed_buf.buffer(), out_elems)?;
        let readback_ms = t_rb.elapsed().as_secs_f64() * 1000.0;
        *self.last_chain_timing.lock().unwrap() = Some(ChainTiming {
            mode: "resident_u8",
            start_stage,
            chunks: 1,
            queued_ms,
            readback_ms,
            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        });
        Ok((out_vec, out_h, out_w, c))
    }

    /// Executes the full GPU developer chain over arbitrarily large (60–120+ MP) images
    /// using padded chunks (<=1024 px) and global proxy quantiles,
    /// avoiding `max_storage_buffer_binding_size` limits and Windows TDR timeouts.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chunked_chain(
        &self,
        src_rgb: &[f32],
        sky_mask: Option<&[f32]>,
        h: usize,
        w: usize,
        p: &ResidentChainParams<'_>,
        chunk_size: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.with_oom_retry(|| self.run_chunked_chain_inner(src_rgb, sky_mask, h, w, p, chunk_size))
    }

    fn run_chunked_chain_inner(
        &self,
        src_rgb: &[f32],
        sky_mask: Option<&[f32]>,
        h: usize,
        w: usize,
        p: &ResidentChainParams<'_>,
        chunk_size: usize,
    ) -> Result<Vec<f32>, String> {
        let t_start = std::time::Instant::now();
        let mut queued_ms = 0.0_f64;
        let mut readback_ms = 0.0_f64;
        let max_bind = self.ctx.limits.max_storage_buffer_binding_size as u64;
        let max_chunk_by_bind = if max_bind < 64 * 1024 * 1024 { 512 } else { 1024 };
        let eff_chunk = chunk_size.clamp(512, max_chunk_by_bind);
        let pad = compute_chunk_pad_margin(p);
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let need_pcc = (p.pcc_kr - 1.0).abs() > 1e-4 || (p.pcc_kb - 1.0).abs() > 1e-4;
        let global_pcc_bg = if need_pcc {
            p.pcc_bg.unwrap_or_else(|| crate::photometry::compute_pcc_bg_rgb(src_rgb))
        } else {
            [0.0, 0.0, 0.0]
        };

        // 1. Global statistics pass on <=1600px proxy so chunk borders share identical quantiles
        let need_q_sky = p.contrast_starless.abs() > 1e-4;
        let need_q_edge = (p.sharp_amount > 1e-4 || p.sharp_mask_preview) && p.sharp_masking > 1e-4;
        let need_ond_ped = !p.sharp_mask_preview && p.atrous_bg > 1e-4;

        let mut global_keep: Vec<PooledBuffer> = Vec::new();
        let mut global_q_sky: Option<PooledBuffer> = None;
        let mut global_q_edge: Option<PooledBuffer> = None;
        let mut global_ond_pedestal: Option<f32> = None;

        if need_q_sky || need_q_edge || need_ond_ped {
            let (prgb, pmask, ph, pw) = downsample_for_global_proxy(src_rgb, sky_mask, h, w, 1600);
            let p_bytes = (ph * pw * 3 * std::mem::size_of::<f32>()) as u64;
            let p_src = self.upload_f32(&prgb, BufferUsages::COPY_SRC, "chunk_proxy_src")?;
            let p_mask_buf = match pmask.as_deref() {
                Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "chunk_proxy_mask")?),
                None => None,
            };
            let p_mask_ref = p_mask_buf.as_ref().map(|b| b.buffer());
            let mut p_cur = self.alloc_storage(p_bytes, rw_rgb, "chunk_proxy_ping");
            let mut p_next = self.alloc_storage(p_bytes, rw_rgb, "chunk_proxy_pong");
            let t_pq = std::time::Instant::now();
            let mut p_batch = BatchSubmitter::new(self, "chunk_global_stats", 8);

            // Run Stage 0 + stretch to measure global sky median if needed
            let mut p_proxy = ResidentChainParams {
                pcc_kr: p.pcc_kr,
                pcc_kb: p.pcc_kb,
                pcc_bg: Some(global_pcc_bg),
                temp_val: p.temp_val,
                tint_val: p.tint_val,
                scnr_amount: p.scnr_amount,
                unpurple_amount: p.unpurple_amount,
                sat_sky: p.sat_sky,
                sat_gnd: p.sat_gnd,
                vibrance: p.vibrance,
                gnd_ev: p.gnd_ev,
                gnd_sh: p.gnd_sh,
                gnd_bp: p.gnd_bp,
                use_ghs: p.use_ghs,
                ghs_luma_mode: p.ghs_luma_mode,
                ghs_lut: p.ghs_lut,
                ghs_sig: p.ghs_sig,
                black_point: p.black_point,
                midtone: p.midtone,
                highlight_protection: p.highlight_protection,
                curve_rgb_lut: None,
                curve_hue_lut: None,
                curve_luma_lut: None,
                curve_scope: p.curve_scope,
                contrast_starless: 0.0,
                contrast_global: 0.0,
                clarity_strength: 0.0,
                orton_strength: 0.0,
                orton_radius: p.orton_radius,
                orton_threshold: p.orton_threshold,
                orton_tint: p.orton_tint,
                orton_blend_mode: p.orton_blend_mode,
                star_diff_strength: 0.0,
                star_diff_radius: p.star_diff_radius,
                star_diff_threshold: p.star_diff_threshold,
                star_diff_color: p.star_diff_color,
                star_diff_mode: p.star_diff_mode,
                sharp_amount: 0.0,
                sharp_radius: p.sharp_radius,
                sharp_masking: 0.0,
                sharp_detail: p.sharp_detail,
                sharp_scope: p.sharp_scope,
                sharp_mask_preview: false,
                atrous_structure: 0.0,
                atrous_bg: 0.0,
                atrous_step_scale: 1,
                atrous_scope: p.atrous_scope,
                clarity_log: 0.0,
                texture_log: 0.0,
                clarity_log_scope: p.clarity_log_scope,
                fit_scale: 1.0,
                ref_min_dim: Some(ph.min(pw)),
                preview_max_dim: None,
            };

            let mut unused_ckpts = Vec::new();
            self.encode_chain_stages(
                &mut p_batch,
                p_src.buffer(),
                p_mask_ref,
                &mut p_cur,
                &mut p_next,
                ph,
                pw,
                p_bytes,
                &p_proxy,
                0,
                None,
                None,
                None,
                None,
                global_pcc_bg,
                &mut global_keep,
                &mut unused_ckpts,
            )?;

            let has_any_curve = p.curve_rgb_lut.map_or(false, |l| l.len() >= 2)
                || p.curve_hue_lut.map_or(false, |l| l.len() == 256)
                || p.curve_luma_lut.map_or(false, |l| l.len() == 256);

            if need_q_sky && has_any_curve {
                // Run curves before measuring global sky median so chunks match CPU/resident pivot.
                p_proxy.curve_rgb_lut = p.curve_rgb_lut;
                p_proxy.curve_hue_lut = p.curve_hue_lut;
                p_proxy.curve_luma_lut = p.curve_luma_lut;
                self.encode_curves_and_contrast(
                    &mut p_batch,
                    p_mask_ref,
                    &mut p_cur,
                    &mut p_next,
                    ph,
                    pw,
                    &p_proxy,
                    None,
                    &mut global_keep,
                )?;
                global_q_sky = Some(self.encode_quantile_hist_scaled(
                    p_batch.encoder_mut(),
                    p_cur.buffer(),
                    p_mask_ref,
                    ph,
                    pw,
                    4,
                    0.5,
                    true,
                    1.0,
                    0.20,
                    &mut global_keep,
                ));
                p_proxy.curve_rgb_lut = None;
                p_proxy.curve_hue_lut = None;
                p_proxy.curve_luma_lut = None;
            } else if need_q_sky {
                global_q_sky = Some(self.encode_quantile_hist_scaled(
                    p_batch.encoder_mut(),
                    p_cur.buffer(),
                    p_mask_ref,
                    ph,
                    pw,
                    4,
                    0.5,
                    true,
                    1.0,
                    0.20,
                    &mut global_keep,
                ));
            }

            // Finish curves/contrast + Orton/StarDiff on proxy if needed for edge_p99 or ond_pedestal
            let mut ond_ped_q_buf: Option<PooledBuffer> = None;
            if need_q_edge || need_ond_ped {
                if !(need_q_sky && has_any_curve) {
                    p_proxy.curve_rgb_lut = p.curve_rgb_lut;
                    p_proxy.curve_hue_lut = p.curve_hue_lut;
                    p_proxy.curve_luma_lut = p.curve_luma_lut;
                }
                p_proxy.contrast_starless = p.contrast_starless;
                p_proxy.contrast_global = p.contrast_global;
                p_proxy.clarity_strength = p.clarity_strength;
                p_proxy.orton_strength = p.orton_strength;
                p_proxy.star_diff_strength = p.star_diff_strength;
                // Continuar directamente desde p_cur (ya contiene Stage 0 + suelo + estirado)
                // evitando ejecutar el proxy de 1600 px dos veces.
                self.encode_curves_and_contrast(
                    &mut p_batch,
                    p_mask_ref,
                    &mut p_cur,
                    &mut p_next,
                    ph,
                    pw,
                    &p_proxy,
                    global_q_sky.as_ref().map(|b| b.buffer()),
                    &mut global_keep,
                )?;
                self.encode_chain_stages(
                    &mut p_batch,
                    p_src.buffer(),
                    p_mask_ref,
                    &mut p_cur,
                    &mut p_next,
                    ph,
                    pw,
                    p_bytes,
                    &p_proxy,
                    2,
                    None,
                    global_q_sky.as_ref().map(|b| b.buffer()),
                    None,
                    None,
                    global_pcc_bg,
                    &mut global_keep,
                    &mut unused_ckpts,
                )?;

                if need_q_edge {
                    let rw1 = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
                    let luma = self.alloc_storage((ph * pw * 4) as u64, rw1, "gstat_luma");
                    let p_ext = Self::fx_params_base(pw, ph);
                    self.dispatch_fx(
                        p_batch.encoder_mut(),
                        &self.fx_luma299_pipe,
                        &p_ext,
                        p_cur.buffer(),
                        &self.dummy_ro_a,
                        &self.dummy_ro_b,
                        &self.dummy_ro_a,
                        luma.buffer(),
                        &self.dummy_rw,
                        &self.dummy_rw,
                        pw,
                        ph,
                        "gstat_luma299",
                        &mut global_keep,
                    );
                    let mag_raw = self.alloc_storage((ph * pw * 4) as u64, rw1, "gstat_mag");
                    let mut p_sob = Self::fx_params_base(pw, ph);
                    p_sob.param0 = 1.0;
                    self.dispatch_fx(
                        p_batch.encoder_mut(),
                        &self.fx_sobel_pipe,
                        &p_sob,
                        luma.buffer(),
                        &self.dummy_ro_a,
                        &self.dummy_ro_b,
                        &self.dummy_ro_a,
                        mag_raw.buffer(),
                        &self.dummy_rw,
                        &self.dummy_rw,
                        pw,
                        ph,
                        "gstat_sobel",
                        &mut global_keep,
                    );
                    let mag_s = self.alloc_storage((ph * pw * 4) as u64, rw1, "gstat_mags");
                    self.encode_gauss_1ch(p_batch.encoder_mut(), mag_raw.buffer(), mag_s.buffer(), ph, pw, 0.8, None, &mut global_keep);
                    global_q_edge = Some(self.encode_quantile_hist_scaled(
                        p_batch.encoder_mut(),
                        mag_s.buffer(),
                        None,
                        ph,
                        pw,
                        4,
                        0.995,
                        false,
                        16.0,
                        0.0,
                        &mut global_keep,
                    ));
                    global_keep.push(luma);
                    global_keep.push(mag_raw);
                    global_keep.push(mag_s);
                }

                if need_ond_ped {
                    let (a_cur, a_lum, a_delta, a_ped) = self.encode_atrous_lowpass_and_pedestal(
                        p_batch.encoder_mut(),
                        p_cur.buffer(),
                        ph,
                        pw,
                        p.atrous_structure,
                        p.atrous_step_scale,
                        0,
                        true,
                        &mut global_keep,
                    );
                    global_keep.push(a_cur);
                    global_keep.push(a_lum);
                    global_keep.push(a_delta);
                    ond_ped_q_buf = a_ped;
                }
            }

            p_batch.finish();
            queued_ms += t_pq.elapsed().as_secs_f64() * 1000.0;

            if let Some(pb) = ond_ped_q_buf {
                let t_rb = std::time::Instant::now();
                let ped_vec = self.readback_f32(pb.buffer(), 4098)?;
                readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
                if let Some(&v) = ped_vec.get(4097) {
                    global_ond_pedestal = Some(v);
                }
                global_keep.push(pb);
            }

            global_keep.push(p_src);
            if let Some(m) = p_mask_buf {
                global_keep.push(m);
            }
            global_keep.push(p_cur);
            global_keep.push(p_next);
        }

        // 2. Chunked GPU dispatch
        let mut out_rgb = vec![0.0f32; h * w * 3];

        let ny = h.div_ceil(eff_chunk);
        let nx = w.div_ceil(eff_chunk);

        for cy in 0..ny {
            let iy1 = cy * eff_chunk;
            let iy2 = (iy1 + eff_chunk).min(h);
            let py1 = iy1.saturating_sub(pad);
            let py2 = (iy2 + pad).min(h);
            let ch = py2 - py1;
            let oy1 = iy1 - py1;

            for cx in 0..nx {
                let ix1 = cx * eff_chunk;
                let ix2 = (ix1 + eff_chunk).min(w);
                let px1 = ix1.saturating_sub(pad);
                let px2 = (ix2 + pad).min(w);
                let cw = px2 - px1;
                let ox1 = ix1 - px1;

                let (c_rgb, c_mask) = extract_padded_chunk(src_rgb, sky_mask, h, w, px1, py1, px2, py2);
                let c_bytes = (ch * cw * 3 * std::mem::size_of::<f32>()) as u64;
                let c_src = self.upload_f32(&c_rgb, BufferUsages::COPY_SRC, "chunk_src")?;
                let c_mask_buf = match c_mask.as_deref() {
                    Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "chunk_mask")?),
                    None => None,
                };
                let mut cur_buf = self.alloc_storage(c_bytes, rw_rgb, "chunk_ping");
                let mut next_buf = self.alloc_storage(c_bytes, rw_rgb, "chunk_pong");
                let mut keep_alive: Vec<PooledBuffer> = Vec::new();
                let mut chunk_ckpts = Vec::new();

                let t_q = std::time::Instant::now();
                let mut batch = BatchSubmitter::new(self, "chunked_chain", 8);
                self.encode_chain_stages(
                    &mut batch,
                    c_src.buffer(),
                    c_mask_buf.as_ref().map(|b| b.buffer()),
                    &mut cur_buf,
                    &mut next_buf,
                    ch,
                    cw,
                    c_bytes,
                    p,
                    0,
                    None,
                    global_q_sky.as_ref().map(|b| b.buffer()),
                    global_q_edge.as_ref().map(|b| b.buffer()),
                    global_ond_pedestal,
                    global_pcc_bg,
                    &mut keep_alive,
                    &mut chunk_ckpts,
                )?;
                batch.finish();
                queued_ms += t_q.elapsed().as_secs_f64() * 1000.0;

                let t_rb = std::time::Instant::now();
                let chunk_out = self.readback_f32(cur_buf.buffer(), ch * cw * 3)?;
                readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
                write_chunk_interior(&mut out_rgb, &chunk_out, w, cw, ix1, iy1, ix2, iy2, ox1, oy1);
                let _ = self.ctx.device.poll(wgpu::PollType::Poll);
            }
        }

        *self.last_chain_timing.lock().unwrap() = Some(ChainTiming {
            mode: "chunked",
            start_stage: 0,
            chunks: nx * ny,
            queued_ms,
            readback_ms,
            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        });
        Ok(out_rgb)
    }

    pub(super) fn upload_fixed_quantile(&self, val: f32, label: &str) -> PooledBuffer {
        let mut data = vec![0u32; 4098];
        data[4097] = val.to_bits();
        let buf = self.alloc_storage(
            (4098 * std::mem::size_of::<u32>()) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
            label,
        );
        self.ctx
            .queue
            .write_buffer(buf.buffer(), 0, bytemuck::cast_slice(&data));
        buf
    }

}
