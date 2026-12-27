use wgpu::{
    BindGroupDescriptor, BindGroupEntry, Buffer, BufferUsages, CommandEncoder,
    ComputePassDescriptor, ComputePipeline,
};

use super::super::vram_pool::PooledBuffer;

use super::{BatchSubmitter, ComputeEngine, FxParams, QuantileParams, ResidentChainParams, ToneParams};

impl ComputeEngine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_quantile_hist_scaled(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        mask_buf: Option<&Buffer>,
        h: usize,
        w: usize,
        stride: usize,
        quantile: f32,
        is_rgb: bool,
        scale_max: f32,
        empty_fallback: f32,
        keep_alive: &mut Vec<PooledBuffer>,
    ) -> PooledBuffer {
        let hist_bytes = (4098 * std::mem::size_of::<u32>()) as u64;
        let hist_buf = self.alloc_storage(
            hist_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            "quantile_hist",
        );
        encoder.clear_buffer(hist_buf.buffer(), 0, Some(hist_bytes));
        let st = stride.max(1);
        let q_params = QuantileParams {
            w: w as u32,
            h: h as u32,
            stride: st as u32,
            quantile,
            has_mask: u32::from(mask_buf.is_some()),
            scale_max,
            empty_fallback,
            _p2: 0,
        };
        let u_q = self.make_uniform(&q_params, "quantile_u");
        let bg_q = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("quantile_bg"),
            layout: &self.quantile_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_q.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: hist_buf.buffer().as_entire_binding() },
                BindGroupEntry {
                    binding: 3,
                    resource: mask_buf.unwrap_or(&self.dummy_ro_a).as_entire_binding(),
                },
            ],
        });
        let sw = w.div_ceil(st);
        let sh = h.div_ceil(st);
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("quantile_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(if is_rgb {
                &self.quantile_rgb_hist_pipe
            } else {
                &self.quantile_hist_pipe
            });
            pass.set_bind_group(0, &bg_q, &[]);
            pass.dispatch_workgroups(Self::wg_dim(sw), Self::wg_dim(sh), 1);

            pass.set_pipeline(&self.quantile_resolve_pipe);
            pass.set_bind_group(0, &bg_q, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        keep_alive.push(u_q);
        hist_buf
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_fx_wg(
        &self,
        encoder: &mut CommandEncoder,
        pipe: &ComputePipeline,
        params: &FxParams,
        buf_a: &Buffer,
        buf_b: &Buffer,
        buf_c: &Buffer,
        q_u32: &Buffer,
        dst_a: &Buffer,
        dst_b: &Buffer,
        dst_c: &Buffer,
        wg_x: u32,
        wg_y: u32,
        label: &str,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let u = self.make_uniform(params, label);
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some(label),
            layout: &self.fx_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: buf_c.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: q_u32.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: dst_a.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: dst_b.as_entire_binding() },
                BindGroupEntry { binding: 7, resource: dst_c.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        keep_alive.push(u);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_fx(
        &self,
        encoder: &mut CommandEncoder,
        pipe: &ComputePipeline,
        params: &FxParams,
        buf_a: &Buffer,
        buf_b: &Buffer,
        buf_c: &Buffer,
        q_u32: &Buffer,
        dst_a: &Buffer,
        dst_b: &Buffer,
        dst_c: &Buffer,
        w: usize,
        h: usize,
        label: &str,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        self.dispatch_fx_wg(
            encoder,
            pipe,
            params,
            buf_a,
            buf_b,
            buf_c,
            q_u32,
            dst_a,
            dst_b,
            dst_c,
            Self::wg_dim(w),
            Self::wg_dim(h),
            label,
            keep_alive,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_fx_banded(
        &self,
        encoder: &mut CommandEncoder,
        pipe: &ComputePipeline,
        params: &FxParams,
        buf_a: &Buffer,
        buf_b: &Buffer,
        buf_c: &Buffer,
        q_u32: &Buffer,
        dst_a: &Buffer,
        dst_b: &Buffer,
        dst_c: &Buffer,
        w: usize,
        h: usize,
        op: &'static str,
        label: &str,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let band_rows = self.paced_band_rows(op, w, h, w.max(1) as f64);
        let wg_x = Self::wg_dim(w);
        let mut y0 = 0usize;
        while y0 < h {
            let y1 = (y0 + band_rows).min(h);
            let pb = FxParams {
                row_offset: y0 as u32,
                row_end: y1 as u32,
                ..*params
            };
            self.dispatch_fx_wg(
                encoder,
                pipe,
                &pb,
                buf_a,
                buf_b,
                buf_c,
                q_u32,
                dst_a,
                dst_b,
                dst_c,
                wg_x,
                Self::wg_dim(y1 - y0),
                label,
                keep_alive,
            );
            y0 = y1;
        }
    }

    pub(super) fn fx_params_base(w: usize, h: usize) -> FxParams {
        FxParams {
            w: w as u32,
            h: h as u32,
            has_mask: 0,
            scope: 0,
            radius: 0,
            blend_mode: 0,
            preview_mask: 0,
            flags: 0,
            sigma: 1.0,
            param0: 0.0,
            param1: 0.0,
            param2: 0.0,
            tint_r: 1.0,
            tint_g: 1.0,
            tint_b: 1.0,
            strength: 1.0,
            row_offset: 0,
            row_end: h as u32,
            _pad0: 0,
            _pad1: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_box_blur_1ch(
        &self,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        dst: &Buffer,
        h: usize,
        w: usize,
        radius: i32,
        square_input: bool,
        scratch_tmp: Option<&Buffer>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let owned_tmp = if scratch_tmp.is_none() {
            Some(self.alloc_storage(
                (h * w * std::mem::size_of::<f32>()) as u64,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                "box1_tmp",
            ))
        } else {
            None
        };
        let tmp_ref = scratch_tmp.unwrap_or_else(|| owned_tmp.as_ref().unwrap().buffer());
        let mut ph = Self::fx_params_base(w, h);
        ph.radius = radius.max(0);
        ph.flags = if square_input { 1 } else { 0 };
        self.dispatch_fx_wg(
            encoder,
            &self.fx_box1_h_pipe,
            &ph,
            src,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            tmp_ref,
            &self.dummy_rw,
            &self.dummy_rw,
            w.div_ceil(256).max(1) as u32,
            h.max(1) as u32,
            "box1_h",
            keep_alive,
        );
        let mut pv = Self::fx_params_base(w, h);
        pv.radius = radius.max(0);
        self.dispatch_fx(
            encoder,
            &self.fx_box1_v_pipe,
            &pv,
            tmp_ref,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            dst,
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "box1_v",
            keep_alive,
        );
        if let Some(t) = owned_tmp {
            keep_alive.push(t);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_guided_log_clarity_texture(
        &self,
        batch: &mut BatchSubmitter<'_>,
        src: &Buffer,
        mask_opt: Option<&Buffer>,
        dst: &Buffer,
        h: usize,
        w: usize,
        clarity: f32,
        texture: f32,
        scope: u32,
        fit_scale: f32,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let (wh, ww, rad_scale) = crate::spatial_filters::guided_log_work_dims(h, w, fit_scale);
        let full_1ch_bytes = (h * w * std::mem::size_of::<f32>()) as u64;
        let work_1ch_bytes = (wh * ww * std::mem::size_of::<f32>()) as u64;
        let rw_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC;

        let l_full = self.alloc_storage(full_1ch_bytes, rw_usage, "glc_lfull");
        let p_ext = Self::fx_params_base(w, h);
        self.dispatch_fx(
            batch.encoder_mut(),
            &self.fx_extract_log2_pipe,
            &p_ext,
            src,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            l_full.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "glc_log2",
            keep_alive,
        );

        let l_work = if wh == h && ww == w {
            None
        } else {
            let lw = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_lwork");
            let mut p_ds = Self::fx_params_base(ww, wh);
            p_ds.param0 = w as f32;
            p_ds.param1 = h as f32;
            self.dispatch_fx(
                batch.encoder_mut(),
                &self.fx_bilinear1_pipe,
                &p_ds,
                l_full.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                lw.buffer(),
                &self.dummy_rw,
                &self.dummy_rw,
                ww,
                wh,
                "glc_down",
                keep_alive,
            );
            Some(lw)
        };
        let l_work_ref = l_work.as_ref().map(|b| b.buffer()).unwrap_or_else(|| l_full.buffer());
        batch.submit_batch(8);

        let has_clar = clarity.abs() >= 1e-4;
        let has_tex = texture.abs() >= 1e-4;
        // Único buffer temporal reutilizado en las 16 pasadas box1 + 6 gauss1 secuenciales
        let blur_tmp = if has_clar || has_tex {
            Some(self.alloc_storage(work_1ch_bytes, rw_usage, "glc_blur_tmp"))
        } else {
            None
        };
        let blur_tmp_ref = blur_tmp.as_ref().map(|b| b.buffer());

        let (a_up_buf, b_up_buf) = if has_clar {
            const CLARITY_RADII: [f32; 4] = [2.0, 8.0, 32.0, 128.0];
            const CLARITY_WEIGHTS: [f32; 4] = [0.16, 0.28, 0.32, 0.24];
            let r_cap = (wh.min(ww) / 2).max(1) as i32;

            let mean_i = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_mi");
            let mean_ii = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_mii");
            let a_cur = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_a");
            let b_cur = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_b");
            let a_sum = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_asum");
            let b_sum = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_bsum");

            for idx in 0..4usize {
                let r = ((CLARITY_RADII[idx] * rad_scale).round() as i32).clamp(1, r_cap);
                let wt = CLARITY_WEIGHTS[idx];
                self.encode_box_blur_1ch(batch.encoder_mut(), l_work_ref, mean_i.buffer(), wh, ww, r, false, blur_tmp_ref, keep_alive);
                self.encode_box_blur_1ch(batch.encoder_mut(), l_work_ref, mean_ii.buffer(), wh, ww, r, true, blur_tmp_ref, keep_alive);

                let mut pab = Self::fx_params_base(ww, wh);
                pab.param0 = 1.0; // eps = 1.0 stop^2
                self.dispatch_fx(
                    batch.encoder_mut(),
                    &self.fx_guided_ab_pipe,
                    &pab,
                    mean_i.buffer(),
                    mean_ii.buffer(),
                    &self.dummy_ro_b,
                    &self.dummy_ro_a,
                    a_cur.buffer(),
                    b_cur.buffer(),
                    &self.dummy_rw,
                    ww,
                    wh,
                    "glc_ab",
                    keep_alive,
                );
                // Reutilizar mean_i/mean_ii como salida de ma/mb (ya consumidos en glc_ab)
                self.encode_box_blur_1ch(batch.encoder_mut(), a_cur.buffer(), mean_i.buffer(), wh, ww, r, false, blur_tmp_ref, keep_alive);
                self.encode_box_blur_1ch(batch.encoder_mut(), b_cur.buffer(), mean_ii.buffer(), wh, ww, r, false, blur_tmp_ref, keep_alive);

                let mut pacc = Self::fx_params_base(ww, wh);
                pacc.strength = wt;
                pacc.flags = if idx > 0 { 1 } else { 0 };
                self.dispatch_fx(
                    batch.encoder_mut(),
                    &self.fx_accum2_pipe,
                    &pacc,
                    mean_i.buffer(),
                    mean_ii.buffer(),
                    &self.dummy_ro_b,
                    &self.dummy_ro_a,
                    a_sum.buffer(),
                    b_sum.buffer(),
                    &self.dummy_rw,
                    ww,
                    wh,
                    "glc_acc2",
                    keep_alive,
                );
                batch.submit_batch(8);
            }

            let a_up = self.alloc_storage(full_1ch_bytes, rw_usage, "glc_aup");
            let b_up = self.alloc_storage(full_1ch_bytes, rw_usage, "glc_bup");
            let mut pup = Self::fx_params_base(w, h);
            pup.param0 = ww as f32;
            pup.param1 = wh as f32;
            self.dispatch_fx(
                batch.encoder_mut(),
                &self.fx_bilinear1_pipe,
                &pup,
                a_sum.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                a_up.buffer(),
                &self.dummy_rw,
                &self.dummy_rw,
                w,
                h,
                "glc_upa",
                keep_alive,
            );
            self.dispatch_fx(
                batch.encoder_mut(),
                &self.fx_bilinear1_pipe,
                &pup,
                b_sum.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                b_up.buffer(),
                &self.dummy_rw,
                &self.dummy_rw,
                w,
                h,
                "glc_upb",
                keep_alive,
            );
            keep_alive.push(mean_i);
            keep_alive.push(mean_ii);
            keep_alive.push(a_cur);
            keep_alive.push(b_cur);
            keep_alive.push(a_sum);
            keep_alive.push(b_sum);
            (Some(a_up), Some(b_up))
        } else {
            (None, None)
        };

        let tex_up_buf = if has_tex {
            const TEX_SIGMAS: [f32; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
            const TEX_WEIGHTS: [f32; 6] = [0.10, 0.16, 0.22, 0.22, 0.18, 0.12];
            let sig_cap = ((wh.min(ww) as f32) * 0.25).max(0.5);

            let tex_cur = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_tcur");
            let tex_sum = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_tsum");
            for idx in 0..6usize {
                let sig = (TEX_SIGMAS[idx] * rad_scale).clamp(0.35, sig_cap);
                let wt = TEX_WEIGHTS[idx];
                self.encode_gauss_1ch_with_tmp(
                    batch.encoder_mut(),
                    l_work_ref,
                    tex_cur.buffer(),
                    wh,
                    ww,
                    sig,
                    None,
                    blur_tmp_ref,
                    keep_alive,
                );
                let mut pacc = Self::fx_params_base(ww, wh);
                pacc.strength = wt;
                pacc.flags = if idx > 0 { 1 } else { 0 };
                self.dispatch_fx(
                    batch.encoder_mut(),
                    &self.fx_accum1_pipe,
                    &pacc,
                    tex_cur.buffer(),
                    &self.dummy_ro_a,
                    &self.dummy_ro_b,
                    &self.dummy_ro_a,
                    tex_sum.buffer(),
                    &self.dummy_rw,
                    &self.dummy_rw,
                    ww,
                    wh,
                    "glc_acc1",
                    keep_alive,
                );
                batch.submit_batch(8);
            }
            let tex_up = self.alloc_storage(full_1ch_bytes, rw_usage, "glc_tup");
            let mut pup = Self::fx_params_base(w, h);
            pup.param0 = ww as f32;
            pup.param1 = wh as f32;
            self.dispatch_fx(
                batch.encoder_mut(),
                &self.fx_bilinear1_pipe,
                &pup,
                tex_sum.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                tex_up.buffer(),
                &self.dummy_rw,
                &self.dummy_rw,
                w,
                h,
                "glc_upt",
                keep_alive,
            );
            keep_alive.push(tex_cur);
            keep_alive.push(tex_sum);
            Some(tex_up)
        } else {
            None
        };

        let mut pre = Self::fx_params_base(w, h);
        pre.flags = (if has_clar { 1 } else { 0 }) | (if has_tex { 2 } else { 0 });
        pre.param0 = clarity * 0.65;
        pre.param1 = texture * 0.55;
        pre.scope = scope;
        pre.has_mask = if mask_opt.is_some() { 1 } else { 0 };
        self.dispatch_fx(
            batch.encoder_mut(),
            &self.fx_guided_recon_pipe,
            &pre,
            src,
            a_up_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_ro_a),
            mask_opt.unwrap_or(&self.dummy_ro_b),
            &self.dummy_ro_a,
            dst,
            b_up_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_rw),
            tex_up_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_rw),
            w,
            h,
            "glc_recon",
            keep_alive,
        );

        keep_alive.push(l_full);
        if let Some(bt) = blur_tmp {
            keep_alive.push(bt);
        }
        if let Some(lw) = l_work {
            keep_alive.push(lw);
        }
        if let Some(b) = a_up_buf {
            keep_alive.push(b);
        }
        if let Some(b) = b_up_buf {
            keep_alive.push(b);
        }
        if let Some(b) = tex_up_buf {
            keep_alive.push(b);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_gauss_1ch_with_tmp(
        &self,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        dst: &Buffer,
        h: usize,
        w: usize,
        sigma: f32,
        fixed_radius: Option<i32>,
        scratch_tmp: Option<&Buffer>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let sig = sigma.max(0.05);
        let r = fixed_radius.unwrap_or_else(|| ((sig * 2.8).ceil() as i32).clamp(1, 48));
        let owned_tmp = if scratch_tmp.is_none() {
            Some(self.alloc_storage(
                (h * w * std::mem::size_of::<f32>()) as u64,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                "gauss1_tmp",
            ))
        } else {
            None
        };
        let tmp_ref = scratch_tmp.unwrap_or_else(|| owned_tmp.as_ref().unwrap().buffer());
        let mut p = Self::fx_params_base(w, h);
        p.radius = r;
        p.sigma = sig;
        self.dispatch_fx_banded(
            encoder,
            &self.fx_gauss1_h_pipe,
            &p,
            src,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            tmp_ref,
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "fx_gauss",
            "gauss1_h",
            keep_alive,
        );
        self.dispatch_fx_banded(
            encoder,
            &self.fx_gauss1_v_pipe,
            &p,
            tmp_ref,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            dst,
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "fx_gauss",
            "gauss1_v",
            keep_alive,
        );
        if let Some(t) = owned_tmp {
            keep_alive.push(t);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_gauss_1ch(
        &self,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        dst: &Buffer,
        h: usize,
        w: usize,
        sigma: f32,
        fixed_radius: Option<i32>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        self.encode_gauss_1ch_with_tmp(encoder, src, dst, h, w, sigma, fixed_radius, None, keep_alive);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gauss_rgb(
        &self,
        encoder: &mut CommandEncoder,
        src: &Buffer,
        dst: &Buffer,
        h: usize,
        w: usize,
        sigma: f32,
        fixed_radius: Option<i32>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let sig = sigma.max(0.05);
        let r = fixed_radius.unwrap_or_else(|| ((sig * 2.8).ceil() as i32).clamp(1, 48));
        let tmp = self.alloc_storage(
            (h * w * 3 * std::mem::size_of::<f32>()) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            "gaussrgb_tmp",
        );
        let mut p = Self::fx_params_base(w, h);
        p.radius = r;
        p.sigma = sig;
        self.dispatch_fx_banded(
            encoder,
            &self.fx_gauss_rgb_h_pipe,
            &p,
            src,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            tmp.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "fx_gauss",
            "gaussrgb_h",
            keep_alive,
        );
        self.dispatch_fx_banded(
            encoder,
            &self.fx_gauss_rgb_v_pipe,
            &p,
            tmp.buffer(),
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            dst,
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "fx_gauss",
            "gaussrgb_v",
            keep_alive,
        );
        keep_alive.push(tmp);
    }

    fn encode_morph_open_luma(
        &self,
        encoder: &mut CommandEncoder,
        src_rgb: &Buffer,
        h: usize,
        w: usize,
        k_size: usize,
        keep_alive: &mut Vec<PooledBuffer>,
    ) -> PooledBuffer {
        let rw = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let out_luma = self.alloc_storage((h * w * 4) as u64, rw, "morph_open_out");

        let (mw, mh, ks, luma_src) = if k_size >= 7 && h.min(w) >= 256 {
            let sw = (w / 2).max(32);
            let sh = (h / 2).max(32);
            let small_rgb = self.alloc_storage((sh * sw * 3 * 4) as u64, rw, "morph_rgb_half");
            self.encode_resample_bilinear(encoder, src_rgb, small_rgb.buffer(), h, w, sh, sw, keep_alive);
            let small_lum = self.alloc_storage((sh * sw * 4) as u64, rw, "morph_lum_half");
            let p_lum = Self::fx_params_base(sw, sh);
            self.dispatch_fx(
                encoder,
                &self.fx_luma2126_pipe,
                &p_lum,
                small_rgb.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                small_lum.buffer(),
                &self.dummy_rw,
                &self.dummy_rw,
                sw,
                sh,
                "morph_lum2126",
                keep_alive,
            );
            keep_alive.push(small_rgb);
            (sw, sh, ((k_size / 2) | 1).max(3), small_lum)
        } else {
            let full_lum = self.alloc_storage((h * w * 4) as u64, rw, "morph_lum_full");
            let p_lum = Self::fx_params_base(w, h);
            self.dispatch_fx(
                encoder,
                &self.fx_luma2126_pipe,
                &p_lum,
                src_rgb,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                full_lum.buffer(),
                &self.dummy_rw,
                &self.dummy_rw,
                w,
                h,
                "morph_lum2126_full",
                keep_alive,
            );
            (w, h, k_size, full_lum)
        };

        let rad = ((ks - 1) / 2) as i32;
        let eroded = self.alloc_storage((mh * mw * 4) as u64, rw, "morph_eroded");
        let mut p_er = Self::fx_params_base(mw, mh);
        p_er.radius = rad;
        p_er.flags = 0;
        self.dispatch_fx_banded(
            encoder,
            &self.fx_morph1_pipe,
            &p_er,
            luma_src.buffer(),
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            eroded.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            mw,
            mh,
            "fx_morph",
            "morph_erode",
            keep_alive,
        );

        let opened = if mw == w && mh == h {
            None
        } else {
            Some(self.alloc_storage((mh * mw * 4) as u64, rw, "morph_opened_half"))
        };
        let dil_dst = opened.as_ref().map_or_else(|| out_luma.buffer(), |b| b.buffer());
        let mut p_dl = Self::fx_params_base(mw, mh);
        p_dl.radius = rad;
        p_dl.flags = 1;
        self.dispatch_fx_banded(
            encoder,
            &self.fx_morph1_pipe,
            &p_dl,
            eroded.buffer(),
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            dil_dst,
            &self.dummy_rw,
            &self.dummy_rw,
            mw,
            mh,
            "fx_morph",
            "morph_dilate",
            keep_alive,
        );
        if let Some(op) = opened {
            self.encode_resample_1ch_bilinear(encoder, op.buffer(), out_luma.buffer(), mh, mw, h, w, keep_alive);
            keep_alive.push(op);
        }
        keep_alive.push(luma_src);
        keep_alive.push(eroded);
        out_luma
    }

    #[allow(clippy::too_many_arguments)]
    fn blur_rgb_downscaled(
        &self,
        encoder: &mut CommandEncoder,
        src_rgb: &Buffer,
        h: usize,
        w: usize,
        scale: f32,
        sigma: f32,
        keep_alive: &mut Vec<PooledBuffer>,
    ) -> PooledBuffer {
        let rw = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let out_full = self.alloc_storage((h * w * 3 * 4) as u64, rw, "blur_up_full");
        if scale < 0.999 {
            let sw = ((w as f32) * scale).round().max(32.0) as usize;
            let sh = ((h as f32) * scale).round().max(32.0) as usize;
            let src_s = self.alloc_storage((sh * sw * 3 * 4) as u64, rw, "blur_down");
            let blur_s = self.alloc_storage((sh * sw * 3 * 4) as u64, rw, "blur_down_out");
            self.encode_resample_bilinear(encoder, src_rgb, src_s.buffer(), h, w, sh, sw, keep_alive);
            self.encode_gauss_rgb(encoder, src_s.buffer(), blur_s.buffer(), sh, sw, sigma * scale, None, keep_alive);
            self.encode_resample_bilinear(encoder, blur_s.buffer(), out_full.buffer(), sh, sw, h, w, keep_alive);
            keep_alive.push(src_s);
            keep_alive.push(blur_s);
        } else {
            self.encode_gauss_rgb(encoder, src_rgb, out_full.buffer(), h, w, sigma, None, keep_alive);
        }
        out_full
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_tone(
        &self,
        encoder: &mut CommandEncoder,
        pipe: &ComputePipeline,
        params: &ToneParams,
        src_rgb: &Buffer,
        mask_buf: Option<&Buffer>,
        lut_a: &Buffer,
        lut_b: &Buffer,
        lut_c: &Buffer,
        q_u32: &Buffer,
        dst_rgb: &Buffer,
        w: usize,
        h: usize,
        label: &str,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let u = self.make_uniform(params, label);
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some(label),
            layout: &self.tone_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_rgb.as_entire_binding() },
                BindGroupEntry {
                    binding: 2,
                    resource: mask_buf.unwrap_or(&self.dummy_ro_a).as_entire_binding(),
                },
                BindGroupEntry { binding: 3, resource: lut_a.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: lut_b.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: lut_c.as_entire_binding() },
                BindGroupEntry { binding: 6, resource: q_u32.as_entire_binding() },
                BindGroupEntry { binding: 7, resource: dst_rgb.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(Self::wg_dim(w), Self::wg_dim(h), 1);
        }
        keep_alive.push(u);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_usm(
        &self,
        encoder: &mut CommandEncoder,
        src_rgb: &Buffer,
        mask_buf: Option<&Buffer>,
        dst_rgb: &Buffer,
        h: usize,
        w: usize,
        amount: f32,
        radius: f32,
        masking: f32,
        detail: f32,
        scope: u32,
        preview_mask: bool,
        fit_scale: f32,
        global_edge_q: Option<&Buffer>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let rw = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let luma = self.alloc_storage((h * w * 4) as u64, rw, "usm_luma");
        let p_lum = Self::fx_params_base(w, h);
        self.dispatch_fx(
            encoder,
            &self.fx_luma299_pipe,
            &p_lum,
            src_rgb,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            luma.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "usm_luma299",
            keep_alive,
        );

        let s_fit = fit_scale.max(0.25);
        let gauss_tmp = self.alloc_storage((h * w * 4) as u64, rw, "usm_gauss_tmp");
        let luma_grad = if s_fit > 1.05 {
            let lg = self.alloc_storage((h * w * 4) as u64, rw, "usm_luma_grad");
            self.encode_gauss_1ch_with_tmp(
                encoder,
                luma.buffer(),
                lg.buffer(),
                h,
                w,
                0.55 * s_fit,
                None,
                Some(gauss_tmp.buffer()),
                keep_alive,
            );
            Some(lg)
        } else {
            None
        };
        let mag_raw = self.alloc_storage((h * w * 4) as u64, rw, "usm_mag_raw");
        let mut p_sob = Self::fx_params_base(w, h);
        p_sob.param0 = if s_fit > 1.05 { s_fit } else { 1.0 };
        self.dispatch_fx(
            encoder,
            &self.fx_sobel_pipe,
            &p_sob,
            luma_grad.as_ref().map_or(luma.buffer(), |b| b.buffer()),
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            mag_raw.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "usm_sobel",
            keep_alive,
        );
        let mag_smooth = self.alloc_storage((h * w * 4) as u64, rw, "usm_mag_smooth");
        let blur_sig = if s_fit > 1.05 { 0.8 * s_fit } else { 0.8 };
        self.encode_gauss_1ch_with_tmp(
            encoder,
            mag_raw.buffer(),
            mag_smooth.buffer(),
            h,
            w,
            blur_sig,
            None,
            Some(gauss_tmp.buffer()),
            keep_alive,
        );

        let p99_buf = if masking > 1e-4 && global_edge_q.is_none() {
            let stride = if h * w >= 16384 { 4 } else { 1 };
            Some(self.encode_quantile_hist_scaled(
                encoder,
                mag_smooth.buffer(),
                None,
                h,
                w,
                stride,
                0.995,
                false,
                16.0,
                0.0,
                keep_alive,
            ))
        } else {
            None
        };
        let p99_ref = global_edge_q
            .or_else(|| p99_buf.as_ref().map(|b| b.buffer()))
            .unwrap_or(&self.dummy_ro_b);

        let luma_blur = self.alloc_storage((h * w * 4) as u64, rw, "usm_luma_blur");
        if !preview_mask {
            let sig_usm = (radius * s_fit).clamp(0.1, 12.0);
            self.encode_gauss_1ch_with_tmp(
                encoder,
                luma.buffer(),
                luma_blur.buffer(),
                h,
                w,
                sig_usm,
                None,
                Some(gauss_tmp.buffer()),
                keep_alive,
            );
        }
        keep_alive.push(gauss_tmp);

        let mut p_usm = Self::fx_params_base(w, h);
        p_usm.has_mask = u32::from(mask_buf.is_some());
        p_usm.scope = scope;
        p_usm.preview_mask = u32::from(preview_mask);
        p_usm.param0 = masking;
        p_usm.param1 = (100.0 - detail) / 100.0 * 0.015;
        p_usm.strength = amount / 50.0;
        self.dispatch_fx(
            encoder,
            &self.fx_usm_pipe,
            &p_usm,
            src_rgb,
            mag_smooth.buffer(),
            mask_buf.unwrap_or(&self.dummy_ro_a),
            p99_ref,
            dst_rgb,
            &self.dummy_rw,
            luma_blur.buffer(),
            w,
            h,
            "usm_apply",
            keep_alive,
        );

        if let Some(lg) = luma_grad {
            keep_alive.push(lg);
        }
        if let Some(pb) = p99_buf {
            keep_alive.push(pb);
        }
        keep_alive.push(luma);
        keep_alive.push(mag_raw);
        keep_alive.push(mag_smooth);
        keep_alive.push(luma_blur);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_orton(
        &self,
        encoder: &mut CommandEncoder,
        src_rgb: &Buffer,
        mask_buf: Option<&Buffer>,
        dst_rgb: &Buffer,
        h: usize,
        w: usize,
        p: &ResidentChainParams<'_>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let base_dim = p.ref_min_dim.unwrap_or_else(|| h.min(w));
        let k_size = (((base_dim as f32 * 0.005).round() as usize) | 1).clamp(3, 21);
        let diffuse_luma = self.encode_morph_open_luma(encoder, src_rgb, h, w, k_size, keep_alive);

        let rw = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let glow_source = self.alloc_storage((h * w * 3 * 4) as u64, rw, "orton_glow_src");
        let mut po = Self::fx_params_base(w, h);
        po.param0 = p.orton_threshold.max(0.0);
        self.dispatch_fx(
            encoder,
            &self.fx_orton_src_pipe,
            &po,
            src_rgb,
            diffuse_luma.buffer(),
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            glow_source.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "orton_src",
            keep_alive,
        );

        let sigma1 = p.orton_radius.max(1.0);
        let sigma2 = (p.orton_radius * 2.5).max(2.5);
        let min_dim = h.min(w);
        let scale1 = if min_dim > 400 && sigma1 > 12.0 {
            0.25
        } else if min_dim > 250 && sigma1 > 3.0 {
            0.5
        } else {
            1.0
        };
        let scale2 = if min_dim > 512 && sigma2 > 32.0 {
            0.125
        } else if min_dim > 400 && sigma2 > 12.0 {
            0.25
        } else {
            scale1
        };
        let b1 = self.blur_rgb_downscaled(encoder, glow_source.buffer(), h, w, scale1, sigma1, keep_alive);
        let b2 = self.blur_rgb_downscaled(encoder, glow_source.buffer(), h, w, scale2, sigma2, keep_alive);

        let mut pb = Self::fx_params_base(w, h);
        pb.has_mask = u32::from(mask_buf.is_some());
        pb.blend_mode = p.orton_blend_mode;
        pb.param0 = 0.65;
        pb.param1 = 0.35;
        pb.param2 = 1.0;
        pb.tint_r = p.orton_tint[0];
        pb.tint_g = p.orton_tint[1];
        pb.tint_b = p.orton_tint[2];
        pb.strength = p.orton_strength;
        self.dispatch_fx(
            encoder,
            &self.fx_blend_bloom_pipe,
            &pb,
            src_rgb,
            b1.buffer(),
            mask_buf.unwrap_or(&self.dummy_ro_a),
            &self.dummy_ro_b,
            dst_rgb,
            &self.dummy_rw,
            b2.buffer(),
            w,
            h,
            "orton_blend",
            keep_alive,
        );

        keep_alive.push(diffuse_luma);
        keep_alive.push(glow_source);
        keep_alive.push(b1);
        keep_alive.push(b2);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_star_diffusion(
        &self,
        encoder: &mut CommandEncoder,
        src_rgb: &Buffer,
        mask_buf: Option<&Buffer>,
        dst_rgb: &Buffer,
        h: usize,
        w: usize,
        p: &ResidentChainParams<'_>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let base_dim = p.ref_min_dim.unwrap_or_else(|| h.min(w));
        let k_size = (((base_dim as f32 * 0.007).round() as usize) | 1).clamp(5, 19);
        let diffuse_luma = self.encode_morph_open_luma(encoder, src_rgb, h, w, k_size, keep_alive);

        let rw = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let full_rgb_bytes = (h * w * 3 * 4) as u64;
        let plane_bytes = (h * w * 4) as u64;
        let luma = self.alloc_storage(plane_bytes, rw, "sd_luma");
        let p_lum = Self::fx_params_base(w, h);
        self.dispatch_fx(
            encoder,
            &self.fx_luma2126_pipe,
            &p_lum,
            src_rgb,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            luma.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "sd_luma2126",
            keep_alive,
        );

        let weights = self.alloc_storage(plane_bytes, rw, "sd_weights");
        let peaks = self.alloc_storage(plane_bytes, rw, "sd_peaks");
        let uv_buf = self.alloc_storage(full_rgb_bytes, rw, "sd_uv");
        encoder.copy_buffer_to_buffer(src_rgb, 0, uv_buf.buffer(), 0, full_rgb_bytes);

        let mut p_uv = Self::fx_params_base(w, h);
        p_uv.has_mask = u32::from(mask_buf.is_some());
        p_uv.param0 = p.star_diff_threshold;
        p_uv.param1 = p.star_diff_color;
        self.dispatch_fx(
            encoder,
            &self.fx_sd_uv_pipe,
            &p_uv,
            luma.buffer(),
            diffuse_luma.buffer(),
            mask_buf.unwrap_or(&self.dummy_ro_a),
            &self.dummy_ro_b,
            weights.buffer(),
            peaks.buffer(),
            uv_buf.buffer(),
            w,
            h,
            "sd_build_uv",
            keep_alive,
        );

        let uv_blurred = if p.star_diff_color > 1e-4 {
            let ub = self.alloc_storage(full_rgb_bytes, rw, "sd_uv_blur");
            self.encode_gauss_rgb(encoder, uv_buf.buffer(), ub.buffer(), h, w, 1.5, Some(3), keep_alive);
            Some(ub)
        } else {
            None
        };

        let seed_pre = self.alloc_storage(full_rgb_bytes, rw, "sd_seed_pre");
        self.dispatch_fx(
            encoder,
            &self.fx_sd_seed_pipe,
            &p_uv,
            src_rgb,
            weights.buffer(),
            uv_blurred.as_ref().map_or(&self.dummy_ro_b, |b| b.buffer()),
            &self.dummy_ro_a,
            seed_pre.buffer(),
            &self.dummy_rw,
            peaks.buffer(),
            w,
            h,
            "sd_seed_color",
            keep_alive,
        );

        let seed_dil = self.alloc_storage(full_rgb_bytes, rw, "sd_seed_dil");
        self.dispatch_fx(
            encoder,
            &self.fx_sd_dilate_pipe,
            &p_uv,
            seed_pre.buffer(),
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            seed_dil.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "sd_dilate",
            keep_alive,
        );

        let sigma1 = (p.star_diff_radius * 0.55).max(1.0);
        let sigma2 = (p.star_diff_radius * 1.75).max(2.5);
        let min_dim = h.min(w);
        let scale1 = if min_dim > 400 && sigma1 > 10.0 {
            0.25
        } else if min_dim > 250 && sigma1 > 3.0 {
            0.5
        } else {
            1.0
        };
        let scale2 = if min_dim > 512 && sigma2 > 28.0 {
            0.125
        } else if min_dim > 400 && sigma2 > 10.0 {
            0.25
        } else {
            scale1
        };
        let b1 = self.blur_rgb_downscaled(encoder, seed_dil.buffer(), h, w, scale1, sigma1, keep_alive);
        let b2 = self.blur_rgb_downscaled(encoder, seed_dil.buffer(), h, w, scale2, sigma2, keep_alive);

        let mut pb = Self::fx_params_base(w, h);
        pb.has_mask = u32::from(mask_buf.is_some());
        pb.blend_mode = p.star_diff_mode;
        pb.param0 = 0.60;
        pb.param1 = 0.40;
        pb.param2 = 3.8;
        pb.tint_r = 1.0;
        pb.tint_g = 1.0;
        pb.tint_b = 1.0;
        pb.strength = p.star_diff_strength;
        self.dispatch_fx(
            encoder,
            &self.fx_blend_bloom_pipe,
            &pb,
            src_rgb,
            b1.buffer(),
            mask_buf.unwrap_or(&self.dummy_ro_a),
            &self.dummy_ro_b,
            dst_rgb,
            &self.dummy_rw,
            b2.buffer(),
            w,
            h,
            "sd_blend",
            keep_alive,
        );

        if let Some(ub) = uv_blurred {
            keep_alive.push(ub);
        }
        keep_alive.push(diffuse_luma);
        keep_alive.push(luma);
        keep_alive.push(weights);
        keep_alive.push(peaks);
        keep_alive.push(uv_buf);
        keep_alive.push(seed_pre);
        keep_alive.push(seed_dil);
        keep_alive.push(b1);
        keep_alive.push(b2);
    }
}
