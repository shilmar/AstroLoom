use pyo3::prelude::*;
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, Buffer, BufferUsages, CommandEncoder,
    ComputePassDescriptor, ComputePipeline,
};

use super::super::vram_pool::PooledBuffer;

use super::{
    AtrousParams, ClarityParams, ComputeEngine, DenoiseParams, GpuError, ProxyParams, ResampleParams,
    RlParams, StretchParams,
};

impl ComputeEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn run_rl_deconv_wgpu(
        &self,
        work: &[f32],
        psf: &[f32],
        h: usize,
        w: usize,
        ksize: usize,
        iterations: usize,
        noise_threshold_sq: f32,
        star_mask: Option<&[f32]>,
        deringing_floor: Option<&[f32]>,
        est_initial: Option<&[f32]>,
        step_callback: Option<&PyObject>,
        callback_interval: usize,
        ch_idx: Option<usize>,
    ) -> PyResult<Vec<f32>> {
        if let Err(e) = self.ensure_healthy() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(e));
        }
        let plane_bytes = (h * w * std::mem::size_of::<f32>()) as u64;
        let rw_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let to_py_err = |e: String| pyo3::exceptions::PyRuntimeError::new_err(e);
        let gpu_to_py_err = |e: GpuError| match e {
            GpuError::OutOfMemory(m) => pyo3::exceptions::PyMemoryError::new_err(m),
            GpuError::Other(m) => pyo3::exceptions::PyRuntimeError::new_err(m),
        };

        let work_buf = self.upload_f32(work, BufferUsages::COPY_SRC, "rl_work").map_err(to_py_err)?;
        let sep_factors = crate::deconv::try_factor_separable(psf, ksize);
        let (psf_buf, psf_flip_buf, sep_bufs) = if let Some((ky, kx)) = sep_factors {
            let mut ky_flip = ky.clone();
            ky_flip.reverse();
            let mut kx_flip = kx.clone();
            kx_flip.reverse();
            let ky_b = self.upload_f32(&ky, BufferUsages::empty(), "rl_ky").map_err(to_py_err)?;
            let kx_b = self.upload_f32(&kx, BufferUsages::empty(), "rl_kx").map_err(to_py_err)?;
            let kyf_b = self.upload_f32(&ky_flip, BufferUsages::empty(), "rl_ky_flip").map_err(to_py_err)?;
            let kxf_b = self.upload_f32(&kx_flip, BufferUsages::empty(), "rl_kx_flip").map_err(to_py_err)?;
            let tmp_b = self.alloc_storage(plane_bytes, rw_usage, "rl_tmp");
            (None, None, Some((kx_b, ky_b, kxf_b, kyf_b, tmp_b)))
        } else {
            let mut psf_flipped = psf.to_vec();
            psf_flipped.reverse();
            let pf = self.upload_f32(psf, BufferUsages::empty(), "rl_psf").map_err(to_py_err)?;
            let pff = self.upload_f32(&psf_flipped, BufferUsages::empty(), "rl_psf_flip").map_err(to_py_err)?;
            (Some(pf), Some(pff), None)
        };

        let has_deringing = star_mask.is_some() && deringing_floor.is_some();
        let sm_buf = match star_mask {
            Some(sm) if has_deringing => Some(self.upload_f32(sm, BufferUsages::empty(), "rl_sm").map_err(to_py_err)?),
            _ => None,
        };
        let df_buf = match deringing_floor {
            Some(df) if has_deringing => Some(self.upload_f32(df, BufferUsages::empty(), "rl_df").map_err(to_py_err)?),
            _ => None,
        };

        let mut est_a = self.alloc_storage(plane_bytes, rw_usage, "rl_est_a");
        let mut est_b = self.alloc_storage(plane_bytes, rw_usage, "rl_est_b");
        let ratio_buf = self.alloc_storage(plane_bytes, rw_usage, "rl_ratio");

        let mut need_init_copy = false;
        if let Some(init_data) = est_initial {
            self.ctx
                .queue
                .write_buffer(est_a.buffer(), 0, bytemuck::cast_slice(init_data));
        } else {
            need_init_copy = true;
        }

        let params = RlParams {
            w: w as u32,
            h: h as u32,
            ksize: ksize as u32,
            rad: (ksize / 2) as i32,
            noise_threshold_sq,
            has_deringing: u32::from(has_deringing),
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let u_buf = self.make_uniform(&params, "rl_params");

        let wg_x = Self::wg_dim(w);
        let wg_y = Self::wg_dim(h);

        // Adapt submission chunk size to measured adapter rate to stay under Windows 2s TDR.
        // Scope each chunk independently so scope_lock is never held across Python::with_gil callbacks.
        let iv = callback_interval.max(1);
        let hard_chunk_max = if step_callback.is_some() { iv.min(8) } else { 12 };
        let px_per_iter = (h * w).max(1) as f64;
        let sm_res = sm_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_ro_a);
        let df_res = df_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_ro_b);

        let mut it = 0usize;
        while it < iterations {
            let remaining = iterations - it;
            let paced_iters = self
                .pacer
                .lock()
                .unwrap()
                .recommended_batch("rl_deconv", px_per_iter, remaining, hard_chunk_max, super::pace::SUBMIT_BUDGET_S);
            let mut chunk_end = (it + paced_iters).min(iterations);
            if step_callback.is_some() {
                let next_cb = ((it / iv) + 1) * iv;
                chunk_end = chunk_end.min(next_cb).min(iterations);
            }
            let chunk_iters = chunk_end - it;

            let t0 = std::time::Instant::now();
            self.with_error_scopes(|| {
                let mut encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_deconv_chunk"),
                });
                if need_init_copy {
                    encoder.copy_buffer_to_buffer(work_buf.buffer(), 0, est_a.buffer(), 0, plane_bytes);
                }
                for _ in 0..chunk_iters {
                    if let Some((ref kx_b, ref ky_b, ref kxf_b, ref kyf_b, ref tmp_b)) = sep_bufs {
                        let bg_h1 = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("rl_bg_h1"),
                            layout: &self.rl_bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: est_a.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: work_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: kx_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: tmp_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 5, resource: self.dummy_ro_a.as_entire_binding() },
                                BindGroupEntry { binding: 6, resource: self.dummy_ro_b.as_entire_binding() },
                            ],
                        });
                        let bg_v1 = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("rl_bg_v1"),
                            layout: &self.rl_bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: tmp_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: work_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: ky_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: ratio_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 5, resource: self.dummy_ro_a.as_entire_binding() },
                                BindGroupEntry { binding: 6, resource: self.dummy_ro_b.as_entire_binding() },
                            ],
                        });
                        let bg_h2 = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("rl_bg_h2"),
                            layout: &self.rl_bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: ratio_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: est_a.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: kxf_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: tmp_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 5, resource: self.dummy_ro_a.as_entire_binding() },
                                BindGroupEntry { binding: 6, resource: self.dummy_ro_b.as_entire_binding() },
                            ],
                        });
                        let bg_v2 = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("rl_bg_v2"),
                            layout: &self.rl_bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: tmp_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: est_a.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: kyf_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: est_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 5, resource: sm_res.as_entire_binding() },
                                BindGroupEntry { binding: 6, resource: df_res.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                                label: Some("rl_sep_iter"),
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&self.rl_sep_h_pipe);
                            pass.set_bind_group(0, &bg_h1, &[]);
                            pass.dispatch_workgroups(wg_x, wg_y, 1);

                            pass.set_pipeline(&self.rl_sep_v_ratio_pipe);
                            pass.set_bind_group(0, &bg_v1, &[]);
                            pass.dispatch_workgroups(wg_x, wg_y, 1);

                            pass.set_pipeline(&self.rl_sep_h_pipe);
                            pass.set_bind_group(0, &bg_h2, &[]);
                            pass.dispatch_workgroups(wg_x, wg_y, 1);

                            pass.set_pipeline(&self.rl_sep_v_update_pipe);
                            pass.set_bind_group(0, &bg_v2, &[]);
                            pass.dispatch_workgroups(wg_x, wg_y, 1);
                        }
                    } else {
                        let pf = psf_buf.as_ref().unwrap();
                        let pff = psf_flip_buf.as_ref().unwrap();
                        let bg_fwd = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("rl_bg_fwd"),
                            layout: &self.rl_bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: est_a.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: work_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: pf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: ratio_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 5, resource: self.dummy_ro_a.as_entire_binding() },
                                BindGroupEntry { binding: 6, resource: self.dummy_ro_b.as_entire_binding() },
                            ],
                        });
                        let bg_bwd = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                            label: Some("rl_bg_bwd"),
                            layout: &self.rl_bgl,
                            entries: &[
                                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 1, resource: ratio_buf.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 2, resource: est_a.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 3, resource: pff.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 4, resource: est_b.buffer().as_entire_binding() },
                                BindGroupEntry { binding: 5, resource: sm_res.as_entire_binding() },
                                BindGroupEntry { binding: 6, resource: df_res.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                                label: Some("rl_iter"),
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&self.rl_fwd_pipe);
                            pass.set_bind_group(0, &bg_fwd, &[]);
                            pass.dispatch_workgroups(wg_x, wg_y, 1);

                            pass.set_pipeline(&self.rl_bwd_pipe);
                            pass.set_bind_group(0, &bg_bwd, &[]);
                            pass.dispatch_workgroups(wg_x, wg_y, 1);
                        }
                    }
                    std::mem::swap(&mut est_a, &mut est_b);
                }
                self.ctx.queue.submit(Some(encoder.finish()));
                Ok(())
            })
            .map_err(gpu_to_py_err)?;
            need_init_copy = false;
            self.pacer.lock().unwrap().record(
                "rl_deconv",
                px_per_iter * (chunk_iters as f64),
                t0.elapsed().as_secs_f64(),
            );

            it = chunk_end;
            let need_cb = step_callback.is_some() && (it % iv == 0 || it == iterations);
            if need_cb {
                if let Some(cb) = step_callback {
                    Python::with_gil(|py_cb| -> PyResult<()> {
                        match ch_idx {
                            Some(ch) => cb.call1(py_cb, (ch, it, iterations))?,
                            None => cb.call1(py_cb, (it, iterations))?,
                        };
                        Ok(())
                    })?;
                }
            }
        }

        self.readback_f32(est_a.buffer(), h * w).map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_proxy_fused(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        mask_buf: Option<&Buffer>,
        dst_buf: &Buffer,
        h: usize,
        w: usize,
        temp_val: f32,
        tint_val: f32,
        scnr_amount: f32,
        unpurple_amount: f32,
        sat_sky: f32,
        sat_gnd: f32,
        vibrance: f32,
        contrast: f32,
        contrast_pivot: f32,
        mtf_mid: Option<f32>,
        mtf_bp: f32,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let params = ProxyParams {
            w: w as u32,
            h: h as u32,
            has_mask: u32::from(mask_buf.is_some()),
            has_mtf: u32::from(mtf_mid.is_some()),
            temp_val,
            tint_val,
            r_gain: 1.0 + (temp_val * 0.5) + (tint_val * 0.25),
            g_gain: 1.0 - (tint_val * 0.5),
            b_gain: 1.0 - (temp_val * 0.5) + (tint_val * 0.25),
            amt_scnr: scnr_amount.clamp(0.0, 1.0),
            amt_unpurple: unpurple_amount.clamp(0.0, 1.0),
            sat_sky,
            sat_gnd,
            vibrance,
            contrast,
            contrast_pivot,
            mtf_mid: mtf_mid.unwrap_or(0.5),
            mtf_bp,
            _pad0: 0.0,
            _pad1: 0.0,
        };
        let u_buf = self.make_uniform(&params, "proxy_params");
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("proxy_bg"),
            layout: &self.proxy_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry {
                    binding: 2,
                    resource: mask_buf.unwrap_or(&self.dummy_ro_a).as_entire_binding(),
                },
                BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("proxy_fused_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.proxy_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(Self::wg_dim(w), Self::wg_dim(h), 1);
        }
        keep_alive.push(u_buf);
    }

    pub fn encode_manual_stretch(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        dst_buf: &Buffer,
        h: usize,
        w: usize,
        black_point: f32,
        midtone: f32,
        highlight_protection: f32,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let inv_span = 1.0f32 / (1.0f32 - black_point).max(1e-6);
        let m = midtone.clamp(1e-5, 0.9999);
        let hp = highlight_protection.clamp(0.0, 1.0);
        let use_hp = hp > 1e-4;
        let knee = 1.0f32 - 0.35f32 * hp;
        let scale = 1.0f32 - knee;
        let inv_scale = if use_hp { 1.0f32 / scale } else { 0.0f32 };
        let params = StretchParams {
            w: w as u32,
            h: h as u32,
            use_hp: u32::from(use_hp),
            _pad0: 0,
            bp: black_point,
            inv_span,
            m,
            m_minus_1: m - 1.0,
            two_m_minus_1: 2.0 * m - 1.0,
            knee,
            scale,
            inv_scale,
            c_hp: 0.40 * hp,
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
        };
        let u_buf = self.make_uniform(&params, "stretch_params");
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("stretch_bg"),
            layout: &self.sr_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("manual_stretch_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.stretch_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(Self::wg_dim(w), Self::wg_dim(h), 1);
        }
        keep_alive.push(u_buf);
    }

    pub(super) fn encode_atrous_lowpass_and_pedestal(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        h: usize,
        w: usize,
        fuerza_estructura: f32,
        step_scale: usize,
        recon_mask_mode: u32,
        need_pedestal: bool,
        keep_alive: &mut Vec<PooledBuffer>,
    ) -> (PooledBuffer, PooledBuffer, PooledBuffer, Option<PooledBuffer>) {
        let plane_bytes = (h * w * std::mem::size_of::<f32>()) as u64;
        let rw_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let lum = self.alloc_storage(plane_bytes, rw_usage, "atrous_lum");
        let mut cur = self.alloc_storage(plane_bytes, rw_usage, "atrous_cur");
        let tmp = self.alloc_storage(plane_bytes, rw_usage, "atrous_tmp");
        let mut next = self.alloc_storage(plane_bytes, rw_usage, "atrous_next");
        let delta = self.alloc_storage(plane_bytes, rw_usage, "atrous_delta");

        let wg_x = Self::wg_dim(w);
        let wg_y = Self::wg_dim(h);

        let p0 = AtrousParams {
            w: w as u32,
            h: h as u32,
            step_s: 1,
            has_mask: recon_mask_mode,
            w_delta: 0.0,
            bg_scale: 0.0,
            pedestal: 0.0,
            apply_bg: 0,
        };
        let u0 = self.make_uniform(&p0, "atrous_u0");
        let bg0 = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("atrous_bg0"),
            layout: &self.atrous_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u0.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: self.dummy_ro_b.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: lum.buffer().as_entire_binding() },
                BindGroupEntry { binding: 5, resource: delta.buffer().as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("atrous_extract"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.atrous_extract_pipe);
            pass.set_bind_group(0, &bg0, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_buffer_to_buffer(lum.buffer(), 0, cur.buffer(), 0, plane_bytes);
        keep_alive.push(u0);

        let pesos = [
            0.0f32,
            0.0f32,
            fuerza_estructura * 0.4,
            fuerza_estructura * 0.8,
            fuerza_estructura * 0.6,
        ];

        let step_mul = step_scale.max(1);
        for (nivel, &w_delta) in pesos.iter().enumerate() {
            let s = ((1usize << nivel) * step_mul) as i32;
            let p_lvl = AtrousParams {
                w: w as u32,
                h: h as u32,
                step_s: s,
                has_mask: 0,
                w_delta,
                bg_scale: 0.0,
                pedestal: 0.0,
                apply_bg: 0,
            };
            let u_lvl = self.make_uniform(&p_lvl, "atrous_ulvl");

            let bg_h = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("atrous_bg_h"),
                layout: &self.atrous_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u_lvl.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: cur.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: self.dummy_ro_b.as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: tmp.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: self.dummy_rw.as_entire_binding() },
                ],
            });
            let bg_v = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("atrous_bg_v"),
                layout: &self.atrous_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u_lvl.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: tmp.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: cur.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: self.dummy_ro_b.as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: next.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: delta.buffer().as_entire_binding() },
                ],
            });

            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("atrous_scale"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.atrous_h_pipe);
                pass.set_bind_group(0, &bg_h, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);

                pass.set_pipeline(&self.atrous_v_pipe);
                pass.set_bind_group(0, &bg_v, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            keep_alive.push(u_lvl);
            std::mem::swap(&mut cur, &mut next);
        }

        let ped_buf_opt = if need_pedestal {
            Some(self.encode_quantile_hist_scaled(
                encoder,
                cur.buffer(),
                None,
                h,
                w,
                4,
                0.05,
                false,
                1.0,
                0.0,
                keep_alive,
            ))
        } else {
            None
        };

        keep_alive.push(tmp);
        keep_alive.push(next);
        (cur, lum, delta, ped_buf_opt)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_atrous_wavelets(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        mask_buf: Option<&Buffer>,
        dst_buf: &Buffer,
        h: usize,
        w: usize,
        fuerza_estructura: f32,
        reduccion_fondo: f32,
        global_pedestal: Option<f32>,
        step_scale: usize,
        scope_mode: u32,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let wg_x = Self::wg_dim(w);
        let wg_y = Self::wg_dim(h);

        let recon_mask_mode = if mask_buf.is_none() || scope_mode == 2 {
            0u32
        } else if scope_mode == 0 {
            2u32
        } else {
            1u32
        };

        let need_local_ped = reduccion_fondo > 1e-4 && global_pedestal.is_none();
        let (cur, lum, delta, ped_buf_opt) = self.encode_atrous_lowpass_and_pedestal(
            encoder,
            src_buf,
            h,
            w,
            fuerza_estructura,
            step_scale,
            recon_mask_mode,
            need_local_ped,
            keep_alive,
        );

        if reduccion_fondo > 1e-4 {
            let (pedestal, apply_bg_mode) = if let Some(gp) = global_pedestal {
                (gp, 1u32)
            } else {
                (0.0f32, 2u32)
            };

            let p_bg = AtrousParams {
                w: w as u32,
                h: h as u32,
                step_s: 1,
                has_mask: 0,
                w_delta: 0.0,
                bg_scale: reduccion_fondo * 0.5,
                pedestal,
                apply_bg: apply_bg_mode,
            };
            let u_bg = self.make_uniform(&p_bg, "atrous_ubg");
            let bg_red = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("atrous_bg_red"),
                layout: &self.atrous_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u_bg.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: cur.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                    BindGroupEntry {
                        binding: 3,
                        resource: ped_buf_opt
                            .as_ref()
                            .map(|b| b.buffer())
                            .unwrap_or(&self.dummy_ro_b)
                            .as_entire_binding(),
                    },
                    BindGroupEntry { binding: 4, resource: self.dummy_rw.as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: delta.buffer().as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("atrous_bg_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.atrous_bg_pipe);
            pass.set_bind_group(0, &bg_red, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            keep_alive.push(u_bg);
            if let Some(pb) = ped_buf_opt {
                keep_alive.push(pb);
            }
        }

        let p_rec = AtrousParams {
            w: w as u32,
            h: h as u32,
            step_s: 1,
            has_mask: recon_mask_mode,
            w_delta: 0.0,
            bg_scale: 0.0,
            pedestal: 0.0,
            apply_bg: 0,
        };
        let u_rec = self.make_uniform(&p_rec, "atrous_urec");
        let bg_rec = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("atrous_bg_rec"),
            layout: &self.atrous_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_rec.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: lum.buffer().as_entire_binding() },
                BindGroupEntry {
                    binding: 3,
                    resource: mask_buf.unwrap_or(&self.dummy_ro_b).as_entire_binding(),
                },
                BindGroupEntry { binding: 4, resource: dst_buf.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: delta.buffer().as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("atrous_recon"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.atrous_recon_pipe);
            pass.set_bind_group(0, &bg_rec, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        keep_alive.push(u_rec);
        keep_alive.push(lum);
        keep_alive.push(cur);
        keep_alive.push(delta);
    }

    pub fn encode_clarity(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        dst_buf: &Buffer,
        h: usize,
        w: usize,
        strength: f32,
        ref_min_dim: Option<usize>,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let base_dim = ref_min_dim.unwrap_or_else(|| h.min(w));
        let mut r = ((base_dim / 35) | 1).max(9);
        if r % 2 == 0 {
            r += 1;
        }
        let sigma = (r as f32) / 3.0;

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

        let plane_bytes = (h * w * std::mem::size_of::<f32>()) as u64;
        let rw_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let cur = self.alloc_storage(plane_bytes, rw_usage, "clarity_cur");
        let tmp = self.alloc_storage(plane_bytes, rw_usage, "clarity_tmp");

        let wg_x = Self::wg_dim(w);
        let wg_y = Self::wg_dim(h);

        let p0 = ClarityParams {
            w: w as u32,
            h: h as u32,
            radius: 0,
            _pad0: 0,
            factor: strength * 0.85,
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
        };
        let u0 = self.make_uniform(&p0, "clarity_u0");
        let bg_ext = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("clarity_ext"),
            layout: &self.clarity_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u0.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: cur.buffer().as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("clarity_extract"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clarity_extract_pipe);
            pass.set_bind_group(0, &bg_ext, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        keep_alive.push(u0);

        for pass_idx in 0..3 {
            let box_w = if pass_idx < m { wl } else { wu };
            let rad = (box_w / 2) as i32;
            if rad > 0 {
                let p_blur = ClarityParams {
                    w: w as u32,
                    h: h as u32,
                    radius: rad,
                    _pad0: 0,
                    factor: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                    _pad3: 0.0,
                };
                let u_blur = self.make_uniform(&p_blur, "clarity_ublur");
                let bg_h = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("clarity_bh"),
                    layout: &self.clarity_bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: u_blur.buffer().as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: cur.buffer().as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                        BindGroupEntry { binding: 3, resource: tmp.buffer().as_entire_binding() },
                    ],
                });
                let bg_v = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                    label: Some("clarity_bv"),
                    layout: &self.clarity_bgl,
                    entries: &[
                        BindGroupEntry { binding: 0, resource: u_blur.buffer().as_entire_binding() },
                        BindGroupEntry { binding: 1, resource: tmp.buffer().as_entire_binding() },
                        BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                        BindGroupEntry { binding: 3, resource: cur.buffer().as_entire_binding() },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("clarity_blur_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.clarity_h_pipe);
                cpass.set_bind_group(0, &bg_h, &[]);
                cpass.dispatch_workgroups((w as u32).div_ceil(256), h as u32, 1);
                cpass.set_pipeline(&self.clarity_v_pipe);
                cpass.set_bind_group(0, &bg_v, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
                keep_alive.push(u_blur);
            }
        }

        let u_fuse = self.make_uniform(&p0, "clarity_ufuse");
        let bg_fuse = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("clarity_fuse"),
            layout: &self.clarity_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_fuse.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: cur.buffer().as_entire_binding() },
                BindGroupEntry { binding: 3, resource: dst_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("clarity_fuse_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clarity_fuse_pipe);
            pass.set_bind_group(0, &bg_fuse, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        keep_alive.push(u_fuse);
        keep_alive.push(cur);
        keep_alive.push(tmp);
    }

    pub fn encode_resample_bilinear(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        dst_buf: &Buffer,
        src_h: usize,
        src_w: usize,
        dst_h: usize,
        dst_w: usize,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let params = ResampleParams {
            src_w: src_w as u32,
            src_h: src_h as u32,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
        };
        let u_buf = self.make_uniform(&params, "resample_params");
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("resample_bg"),
            layout: &self.sr_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("resample_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resample_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(Self::wg_dim(dst_w), Self::wg_dim(dst_h), 1);
        }
        keep_alive.push(u_buf);
    }

    pub fn encode_pack_rgb_u8(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        dst_buf: &Buffer,
        num_elems: usize,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let num_words = num_elems.div_ceil(4);
        let params = ResampleParams {
            src_w: num_elems as u32,
            src_h: num_words as u32,
            dst_w: 0,
            dst_h: 0,
        };
        let u_buf = self.make_uniform(&params, "pack_u8_params");
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("pack_u8_bg"),
            layout: &self.sr_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("pack_u8_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pack_u8_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(num_words.div_ceil(256).max(1) as u32, 1, 1);
        }
        keep_alive.push(u_buf);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_atrous_oneshot(
        &self,
        img_rgb: &[f32],
        h: usize,
        w: usize,
        c: usize,
        fuerza_estructura: f32,
        reduccion_fondo: f32,
        mask: Option<&[f32]>,
        global_pedestal: Option<f32>,
        step_scale: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.with_oom_retry(|| {
            let src_buf = self.upload_f32(img_rgb, BufferUsages::empty(), "atrous_src")?;
            let mask_buf = match mask {
                Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "atrous_mask")?),
                None => None,
            };
            let out_bytes = (h * w * c * std::mem::size_of::<f32>()) as u64;
            let dst_buf = self.alloc_storage(out_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC, "atrous_dst");

            let mut keep_alive = Vec::new();
            let mut encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("atrous_oneshot"),
            });
            self.encode_atrous_wavelets(
                &mut encoder,
                src_buf.buffer(),
                mask_buf.as_ref().map(|b| b.buffer()),
                dst_buf.buffer(),
                h,
                w,
                fuerza_estructura,
                reduccion_fondo,
                global_pedestal,
                step_scale,
                1,
                &mut keep_alive,
            );
            self.ctx.queue.submit(Some(encoder.finish()));
            self.readback_f32(dst_buf.buffer(), h * w * c)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_astro_denoise(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        mask_buf: Option<&Buffer>,
        dst_buf: &Buffer,
        h: usize,
        w: usize,
        strength: f32,
        color_strength: f32,
        masking: f32,
        is_draft: bool,
        is_full_res: bool,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let rw_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let plane_bytes = (h * w * std::mem::size_of::<f32>()) as u64;
        let chroma_bytes = plane_bytes * 2;
        let y_buf = self.alloc_storage(plane_bytes, rw_usage, "dn_y");
        let cr_cb_buf = self.alloc_storage(chroma_bytes, rw_usage, "dn_crcb");
        let cr_cb_final = self.alloc_storage(chroma_bytes, rw_usage, "dn_crcb_fin");

        let do_chroma = color_strength > 1e-4;
        let do_luma = strength > 1e-4;
        let lum_exp = 1.0 + masking * 1.5;
        let edge_sens = 2.0 + 18.0 * masking;
        let sigma_color = 0.03 + 0.12 * strength;
        let eps_gf = (sigma_color * sigma_color).max(1e-8);

        let wg_x = Self::wg_dim(w);
        let wg_y = Self::wg_dim(h);

        let base_p = DenoiseParams {
            w: w as u32,
            h: h as u32,
            dst_w: w as u32,
            dst_h: h as u32,
            radius: 0,
            factor: 1,
            has_mask: u32::from(mask_buf.is_some()),
            do_luma: u32::from(do_luma),
            strength,
            blend_c: color_strength.clamp(0.0, 1.0),
            eps_gf,
            lum_exp,
            edge_sens,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let run_dn = |enc: &mut CommandEncoder,
                      pipe: &ComputePipeline,
                      p: &DenoiseParams,
                      in_a: &Buffer,
                      in_b: &Buffer,
                      in_c: &Buffer,
                      in_d: &Buffer,
                      in_e: &Buffer,
                      out_a: &Buffer,
                      out_b: &Buffer,
                      dx: u32,
                      dy: u32,
                      ka: &mut Vec<PooledBuffer>| {
            let ub = self.make_uniform(p, "dn_p");
            let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("dn_bg"),
                layout: &self.denoise_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: ub.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: in_a.as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: in_b.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: in_c.as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: in_d.as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: in_e.as_entire_binding() },
                    BindGroupEntry { binding: 6, resource: out_a.as_entire_binding() },
                    BindGroupEntry { binding: 7, resource: out_b.as_entire_binding() },
                ],
            });
            {
                let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("dn_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(dx, dy, 1);
            }
            ka.push(ub);
        };

        // 1. RGB -> Y, CrCb
        run_dn(
            encoder,
            &self.denoise_split_pipe,
            &base_p,
            src_buf,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            y_buf.buffer(),
            cr_cb_buf.buffer(),
            wg_x,
            wg_y,
            keep_alive,
        );

        // 2. Chroma multiscale box-blur smoothing
        let chroma_out_ref: &Buffer = if do_chroma {
            let direct_full = is_draft || h.min(w) < 64;
            let factor = if direct_full { 1 } else if is_full_res && h.min(w) >= 128 { 4 } else { 2 };
            let (sw, sh, sigma) = if factor == 1 {
                (w, h, (1.0 + 3.5 * color_strength).min(3.0))
            } else {
                ((w / factor).max(16).min(w), (h / factor).max(16).min(h), 1.2 + 2.8 * color_strength)
            };
            let sub_bytes = (sw * sh * 2 * std::mem::size_of::<f32>()) as u64;
            let sub_a = self.alloc_storage(sub_bytes, rw_usage, "dn_sub_a");
            let sub_b = self.alloc_storage(sub_bytes, rw_usage, "dn_sub_b");
            let swg_x = Self::wg_dim(sw);
            let swg_y = Self::wg_dim(sh);

            let mut p_sub = base_p;
            p_sub.dst_w = sw as u32;
            p_sub.dst_h = sh as u32;

            if factor > 1 {
                run_dn(
                    encoder,
                    &self.denoise_cdown_pipe,
                    &p_sub,
                    cr_cb_buf.buffer(),
                    &self.dummy_ro_a,
                    &self.dummy_ro_b,
                    &self.dummy_ro_a,
                    &self.dummy_ro_b,
                    sub_a.buffer(),
                    &self.dummy_rw,
                    swg_x,
                    swg_y,
                    keep_alive,
                );
            } else {
                encoder.copy_buffer_to_buffer(cr_cb_buf.buffer(), 0, sub_a.buffer(), 0, sub_bytes);
            }

            if sigma >= 0.5 && sh > 1 && sw > 1 {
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
                for pass_i in 0..3 {
                    let box_w = if pass_i < m { wl } else { wu };
                    let r = box_w / 2;
                    if r > 0 {
                        p_sub.radius = r as i32;
                        run_dn(
                            encoder,
                            &self.denoise_bhv2_pipe,
                            &p_sub,
                            sub_a.buffer(),
                            &self.dummy_ro_a,
                            &self.dummy_ro_b,
                            &self.dummy_ro_a,
                            &self.dummy_ro_b,
                            sub_b.buffer(),
                            &self.dummy_rw,
                            swg_x,
                            swg_y,
                            keep_alive,
                        );
                        run_dn(
                            encoder,
                            &self.denoise_bvv2_pipe,
                            &p_sub,
                            sub_b.buffer(),
                            &self.dummy_ro_a,
                            &self.dummy_ro_b,
                            &self.dummy_ro_a,
                            &self.dummy_ro_b,
                            sub_a.buffer(),
                            &self.dummy_rw,
                            swg_x,
                            swg_y,
                            keep_alive,
                        );
                    }
                }
            }

            run_dn(
                encoder,
                &self.denoise_cup_pipe,
                &p_sub,
                sub_a.buffer(),
                cr_cb_buf.buffer(),
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                cr_cb_final.buffer(),
                &self.dummy_rw,
                wg_x,
                wg_y,
                keep_alive,
            );
            keep_alive.push(sub_a);
            keep_alive.push(sub_b);
            cr_cb_final.buffer()
        } else {
            cr_cb_buf.buffer()
        };

        // 3. Luma Self-Guided + 7x7 Gaussian + Sobel + RGB Reconstruction
        if do_luma {
            let r_gf = if is_draft { 2 } else if is_full_res { 4 } else { 3 };
            let tmp_a = self.alloc_storage(plane_bytes, rw_usage, "dn_tmp_a");
            let tmp_b = self.alloc_storage(plane_bytes, rw_usage, "dn_tmp_b");
            let tmp_c = self.alloc_storage(plane_bytes, rw_usage, "dn_tmp_c");
            let tmp_d = self.alloc_storage(plane_bytes, rw_usage, "dn_tmp_d");
            let y_smooth = self.alloc_storage(plane_bytes, rw_usage, "dn_ysmooth");
            let y_filt = self.alloc_storage(plane_bytes, rw_usage, "dn_yfilt");

            let mut p_luma = base_p;
            p_luma.radius = r_gf as i32;

            // 7x7 Sobel pre-blur
            run_dn(
                encoder,
                &self.denoise_g7h_pipe,
                &p_luma,
                y_buf.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                tmp_a.buffer(),
                &self.dummy_rw,
                wg_x,
                wg_y,
                keep_alive,
            );
            run_dn(
                encoder,
                &self.denoise_g7v_pipe,
                &p_luma,
                tmp_a.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                y_smooth.buffer(),
                &self.dummy_rw,
                wg_x,
                wg_y,
                keep_alive,
            );

            // Self-Guided Filter 4-pass
            run_dn(
                encoder,
                &self.denoise_gfh_m_pipe,
                &p_luma,
                y_buf.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                tmp_a.buffer(),
                tmp_b.buffer(),
                wg_x,
                wg_y,
                keep_alive,
            );
            run_dn(
                encoder,
                &self.denoise_gfv_ab_pipe,
                &p_luma,
                tmp_a.buffer(),
                tmp_b.buffer(),
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                tmp_c.buffer(),
                tmp_d.buffer(),
                wg_x,
                wg_y,
                keep_alive,
            );
            run_dn(
                encoder,
                &self.denoise_gfh_ab_pipe,
                &p_luma,
                tmp_c.buffer(),
                tmp_d.buffer(),
                &self.dummy_ro_b,
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                tmp_a.buffer(),
                tmp_b.buffer(),
                wg_x,
                wg_y,
                keep_alive,
            );
            run_dn(
                encoder,
                &self.denoise_gfq_pipe,
                &p_luma,
                tmp_a.buffer(),
                tmp_b.buffer(),
                y_buf.buffer(),
                &self.dummy_ro_a,
                &self.dummy_ro_b,
                y_filt.buffer(),
                &self.dummy_rw,
                wg_x,
                wg_y,
                keep_alive,
            );

            run_dn(
                encoder,
                &self.denoise_recon_pipe,
                &p_luma,
                y_buf.buffer(),
                y_filt.buffer(),
                y_smooth.buffer(),
                chroma_out_ref,
                mask_buf.unwrap_or(&self.dummy_ro_b),
                dst_buf,
                &self.dummy_rw,
                wg_x,
                wg_y,
                keep_alive,
            );

            keep_alive.push(tmp_a);
            keep_alive.push(tmp_b);
            keep_alive.push(tmp_c);
            keep_alive.push(tmp_d);
            keep_alive.push(y_smooth);
            keep_alive.push(y_filt);
        } else {
            run_dn(
                encoder,
                &self.denoise_recon_pipe,
                &base_p,
                y_buf.buffer(),
                y_buf.buffer(),
                y_buf.buffer(),
                chroma_out_ref,
                mask_buf.unwrap_or(&self.dummy_ro_b),
                dst_buf,
                &self.dummy_rw,
                wg_x,
                wg_y,
                keep_alive,
            );
        }

        keep_alive.push(y_buf);
        keep_alive.push(cr_cb_buf);
        keep_alive.push(cr_cb_final);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_astro_denoise_oneshot(
        &self,
        img_rgb: &[f32],
        h: usize,
        w: usize,
        c: usize,
        strength: f32,
        color_strength: f32,
        masking: f32,
        mask: Option<&[f32]>,
        is_draft: bool,
        is_full_res: bool,
    ) -> Result<Vec<f32>, GpuError> {
        self.with_oom_retry(|| {
            let src_buf = self.upload_f32(img_rgb, BufferUsages::empty(), "dn_src")?;
            let mask_buf = match mask {
                Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "dn_mask")?),
                None => None,
            };
            let out_bytes = (h * w * c * std::mem::size_of::<f32>()) as u64;
            let dst_buf = self.alloc_storage(out_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC, "dn_dst");

            let mut keep_alive = Vec::new();
            let mut encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("astro_denoise_oneshot"),
            });
            self.encode_astro_denoise(
                &mut encoder,
                src_buf.buffer(),
                mask_buf.as_ref().map(|b| b.buffer()),
                dst_buf.buffer(),
                h,
                w,
                strength,
                color_strength,
                masking,
                is_draft,
                is_full_res,
                &mut keep_alive,
            );
            self.ctx.queue.submit(Some(encoder.finish()));
            self.readback_f32(dst_buf.buffer(), h * w * c)
        })
    }

    pub fn encode_resample_1ch_bilinear(
        &self,
        encoder: &mut CommandEncoder,
        src_buf: &Buffer,
        dst_buf: &Buffer,
        src_h: usize,
        src_w: usize,
        dst_h: usize,
        dst_w: usize,
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let params = ResampleParams {
            src_w: src_w as u32,
            src_h: src_h as u32,
            dst_w: dst_w as u32,
            dst_h: dst_h as u32,
        };
        let u_buf = self.make_uniform(&params, "resample1_params");
        let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
            label: Some("resample1_bg"),
            layout: &self.sr_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("resample_1ch_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resample_1ch_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(Self::wg_dim(dst_w), Self::wg_dim(dst_h), 1);
        }
        keep_alive.push(u_buf);
    }

}
