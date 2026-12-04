use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use pyo3::prelude::*;
use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoder, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    PipelineLayoutDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

use super::gpu_context::GpuContext;
use super::vram_pool::{PoolStats, PooledBuffer, VramBufferPool};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ProxyParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub has_mtf: u32,
    pub temp_val: f32,
    pub tint_val: f32,
    pub r_gain: f32,
    pub g_gain: f32,
    pub b_gain: f32,
    pub amt_scnr: f32,
    pub amt_unpurple: f32,
    pub sat_sky: f32,
    pub sat_gnd: f32,
    pub vibrance: f32,
    pub contrast: f32,
    pub contrast_pivot: f32,
    pub mtf_mid: f32,
    pub mtf_bp: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct AtrousParams {
    pub w: u32,
    pub h: u32,
    pub step_s: i32,
    pub has_mask: u32,
    pub w_delta: f32,
    pub bg_scale: f32,
    pub pedestal: f32,
    pub apply_bg: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ClarityParams {
    pub w: u32,
    pub h: u32,
    pub radius: i32,
    pub _pad0: u32,
    pub factor: f32,
    pub _pad1: f32,
    pub _pad2: f32,
    pub _pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct StretchParams {
    pub w: u32,
    pub h: u32,
    pub use_hp: u32,
    pub _pad0: u32,
    pub bp: f32,
    pub inv_span: f32,
    pub m: f32,
    pub m_minus_1: f32,
    pub two_m_minus_1: f32,
    pub knee: f32,
    pub scale: f32,
    pub inv_scale: f32,
    pub c_hp: f32,
    pub _pad1: f32,
    pub _pad2: f32,
    pub _pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ResampleParams {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RlParams {
    pub w: u32,
    pub h: u32,
    pub ksize: u32,
    pub rad: i32,
    pub noise_threshold_sq: f32,
    pub has_deringing: u32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[derive(Clone)]
pub struct ResidentImage {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub buffer: Arc<PooledBuffer>,
}

pub struct ComputeEngine {
    pub ctx: Arc<GpuContext>,
    pub pool: Arc<VramBufferPool>,

    dummy_ro_a: Buffer,
    dummy_ro_b: Buffer,
    dummy_rw: Buffer,

    proxy_bgl: BindGroupLayout,
    proxy_pipe: ComputePipeline,

    atrous_bgl: BindGroupLayout,
    atrous_extract_pipe: ComputePipeline,
    atrous_h_pipe: ComputePipeline,
    atrous_v_pipe: ComputePipeline,
    atrous_bg_pipe: ComputePipeline,
    atrous_recon_pipe: ComputePipeline,

    clarity_bgl: BindGroupLayout,
    clarity_extract_pipe: ComputePipeline,
    clarity_h_pipe: ComputePipeline,
    clarity_v_pipe: ComputePipeline,
    clarity_fuse_pipe: ComputePipeline,

    sr_bgl: BindGroupLayout,
    stretch_pipe: ComputePipeline,
    resample_pipe: ComputePipeline,

    rl_bgl: BindGroupLayout,
    rl_fwd_pipe: ComputePipeline,
    rl_bwd_pipe: ComputePipeline,

    resident_images: Mutex<HashMap<u64, ResidentImage>>,
    next_image_id: Mutex<u64>,
}

fn storage_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl ComputeEngine {
    pub fn new(backend_pref: Option<&str>, vram_budget_bytes: u64) -> Result<Self, String> {
        let ctx = Arc::new(GpuContext::new(backend_pref)?);
        let device = Arc::clone(&ctx.device);
        let pool = Arc::new(VramBufferPool::new(device, vram_budget_bytes));

        let dummy_ro_a = ctx.device.create_buffer(&BufferDescriptor {
            label: Some("dummy_ro_a"),
            size: 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_ro_b = ctx.device.create_buffer(&BufferDescriptor {
            label: Some("dummy_ro_b"),
            size: 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_rw = ctx.device.create_buffer(&BufferDescriptor {
            label: Some("dummy_rw"),
            size: 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // 1. Proxy fused
        let proxy_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("proxy_fused.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/proxy_fused.wgsl").into()),
        });
        let proxy_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("proxy_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let proxy_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("proxy_pl"),
            bind_group_layouts: &[&proxy_bgl],
            push_constant_ranges: &[],
        });
        let proxy_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("proxy_pipe"),
            layout: Some(&proxy_pl),
            module: &proxy_shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        // 2. Atrous wavelets
        let atrous_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("atrous_wavelets.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/atrous_wavelets.wgsl").into()),
        });
        let atrous_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("atrous_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let atrous_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("atrous_pl"),
            bind_group_layouts: &[&atrous_bgl],
            push_constant_ranges: &[],
        });
        let mk_atrous = |entry: &str| {
            ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&atrous_pl),
                module: &atrous_shader,
                entry_point: entry,
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let atrous_extract_pipe = mk_atrous("extract_luma");
        let atrous_h_pipe = mk_atrous("atrous_horiz");
        let atrous_v_pipe = mk_atrous("atrous_vert_accum");
        let atrous_bg_pipe = mk_atrous("atrous_bg_reduce");
        let atrous_recon_pipe = mk_atrous("atrous_reconstruct");

        // 3. Clarity
        let clarity_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("clarity.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/clarity.wgsl").into()),
        });
        let clarity_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("clarity_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let clarity_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("clarity_pl"),
            bind_group_layouts: &[&clarity_bgl],
            push_constant_ranges: &[],
        });
        let mk_clarity = |entry: &str| {
            ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&clarity_pl),
                module: &clarity_shader,
                entry_point: entry,
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let clarity_extract_pipe = mk_clarity("extract_luma");
        let clarity_h_pipe = mk_clarity("box_blur_h");
        let clarity_v_pipe = mk_clarity("box_blur_v");
        let clarity_fuse_pipe = mk_clarity("clarity_fuse");

        // 4. Stretch & Resample
        let sr_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("stretch_and_resample.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/stretch_and_resample.wgsl").into()),
        });
        let sr_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("sr_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let sr_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("sr_pl"),
            bind_group_layouts: &[&sr_bgl],
            push_constant_ranges: &[],
        });
        let stretch_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("manual_stretch"),
            layout: Some(&sr_pl),
            module: &sr_shader,
            entry_point: "manual_stretch",
            compilation_options: Default::default(),
            cache: None,
        });
        let resample_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("resample_bilinear"),
            layout: Some(&sr_pl),
            module: &sr_shader,
            entry_point: "resample_bilinear",
            compilation_options: Default::default(),
            cache: None,
        });

        // 5. Richardson-Lucy Deconvolution
        let rl_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("deconv_rl.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/deconv_rl.wgsl").into()),
        });
        let rl_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("rl_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, true),
                storage_entry(6, true),
            ],
        });
        let rl_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("rl_pl"),
            bind_group_layouts: &[&rl_bgl],
            push_constant_ranges: &[],
        });
        let rl_fwd_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rl_forward_ratio"),
            layout: Some(&rl_pl),
            module: &rl_shader,
            entry_point: "rl_forward_ratio",
            compilation_options: Default::default(),
            cache: None,
        });
        let rl_bwd_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rl_backproj_update"),
            layout: Some(&rl_pl),
            module: &rl_shader,
            entry_point: "rl_backproj_update",
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            ctx,
            pool,
            dummy_ro_a,
            dummy_ro_b,
            dummy_rw,
            proxy_bgl,
            proxy_pipe,
            atrous_bgl,
            atrous_extract_pipe,
            atrous_h_pipe,
            atrous_v_pipe,
            atrous_bg_pipe,
            atrous_recon_pipe,
            clarity_bgl,
            clarity_extract_pipe,
            clarity_h_pipe,
            clarity_v_pipe,
            clarity_fuse_pipe,
            sr_bgl,
            stretch_pipe,
            resample_pipe,
            rl_bgl,
            rl_fwd_pipe,
            rl_bwd_pipe,
            resident_images: Mutex::new(HashMap::new()),
            next_image_id: Mutex::new(1),
        })
    }

    pub fn ensure_healthy(&self) -> Result<(), String> {
        if self.ctx.device_faulted.load(Ordering::Acquire) {
            Err("wgpu device reported uncaptured fault/loss".to_string())
        } else {
            Ok(())
        }
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    pub fn clear_pool(&self) {
        self.pool.clear();
    }

    pub fn set_vram_budget(&self, budget_bytes: u64) {
        self.pool.set_budget(budget_bytes);
    }

    fn alloc_storage(&self, bytes: u64, usage: BufferUsages, label: &str) -> PooledBuffer {
        self.pool.acquire(bytes, usage, Some(label))
    }

    fn make_uniform<T: Pod>(&self, val: &T, label: &str) -> PooledBuffer {
        let bytes = std::mem::size_of::<T>() as u64;
        let buf = self.pool.acquire(
            bytes.max(16),
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            Some(label),
        );
        self.ctx.queue.write_buffer(buf.buffer(), 0, bytemuck::bytes_of(val));
        buf
    }

    fn upload_f32(&self, data: &[f32], extra_usage: BufferUsages, label: &str) -> Result<PooledBuffer, String> {
        self.ensure_healthy()?;
        let byte_len = std::mem::size_of_val(data) as u64;
        let max_bind = self.ctx.limits.max_storage_buffer_binding_size as u64;
        if byte_len > max_bind {
            return Err(format!(
                "Buffer {label} ({byte_len} bytes) exceeds adapter max_storage_buffer_binding_size ({max_bind} bytes)"
            ));
        }
        let buf = self.alloc_storage(
            byte_len,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | extra_usage,
            label,
        );
        self.ctx
            .queue
            .write_buffer(buf.buffer(), 0, bytemuck::cast_slice(data));
        Ok(buf)
    }

    fn readback_f32(&self, src_buf: &Buffer, num_floats: usize) -> Result<Vec<f32>, String> {
        self.ensure_healthy()?;
        let byte_len = (num_floats * std::mem::size_of::<f32>()) as u64;
        let staging = self.pool.acquire(
            byte_len,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            Some("readback_staging"),
        );

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_enc"),
            });
        encoder.copy_buffer_to_buffer(src_buf, 0, staging.buffer(), 0, byte_len);
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = staging.buffer().slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.ctx.device.poll(wgpu::Maintain::Wait);
        self.ensure_healthy()?;
        rx.recv()
            .map_err(|e| format!("Map channel recv error: {e}"))?
            .map_err(|e| format!("Buffer map failed: {e:?}"))?;

        let view = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.buffer().unmap();
        Ok(out)
    }

    pub fn upload_resident_rgb(&self, data: &[f32], h: usize, w: usize, c: usize) -> Result<u64, String> {
        let buf = Arc::new(self.upload_f32(data, BufferUsages::COPY_SRC, "resident_rgb")?);
        let mut id_guard = self.next_image_id.lock().unwrap();
        let id = *id_guard;
        *id_guard += 1;
        drop(id_guard);

        self.resident_images.lock().unwrap().insert(
            id,
            ResidentImage {
                w,
                h,
                c,
                buffer: buf,
            },
        );
        Ok(id)
    }

    pub fn release_resident_image(&self, id: u64) -> bool {
        self.resident_images.lock().unwrap().remove(&id).is_some()
    }

    #[inline]
    fn wg_dim(n: usize) -> u32 {
        ((n as u32) + 15) / 16
    }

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
        let mut psf_flipped = psf.to_vec();
        psf_flipped.reverse();

        let plane_bytes = (h * w * std::mem::size_of::<f32>()) as u64;
        let rw_usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let to_py_err = |e: String| pyo3::exceptions::PyRuntimeError::new_err(e);

        let work_buf = self.upload_f32(work, BufferUsages::COPY_SRC, "rl_work").map_err(to_py_err)?;
        let psf_buf = self.upload_f32(psf, BufferUsages::empty(), "rl_psf").map_err(to_py_err)?;
        let psf_flip_buf = self.upload_f32(&psf_flipped, BufferUsages::empty(), "rl_psf_flip").map_err(to_py_err)?;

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

        if let Some(init_data) = est_initial {
            self.ctx
                .queue
                .write_buffer(est_a.buffer(), 0, bytemuck::cast_slice(init_data));
        } else {
            let mut init_enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rl_init_copy"),
            });
            init_enc.copy_buffer_to_buffer(work_buf.buffer(), 0, est_a.buffer(), 0, plane_bytes);
            self.ctx.queue.submit(Some(init_enc.finish()));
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

        // Chunk submissions to keep each GPU submit well below Windows 2s TDR and enable mid-run cancel/progress.
        let iv = callback_interval.max(1);
        let chunk_max = if step_callback.is_some() { iv.min(4) } else { 6 };

        let mut encoder_opt: Option<CommandEncoder> = None;
        let mut in_chunk = 0usize;

        for it in 0..iterations {
            let encoder = encoder_opt.get_or_insert_with(|| {
                self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rl_deconv_chunk"),
                })
            });
            let bg_fwd = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("rl_bg_fwd"),
                layout: &self.rl_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u_buf.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: est_a.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: work_buf.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: psf_buf.buffer().as_entire_binding() },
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
                    BindGroupEntry { binding: 3, resource: psf_flip_buf.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: est_b.buffer().as_entire_binding() },
                    BindGroupEntry {
                        binding: 5,
                        resource: sm_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_ro_a).as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 6,
                        resource: df_buf.as_ref().map(|b| b.buffer()).unwrap_or(&self.dummy_ro_b).as_entire_binding(),
                    },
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
            std::mem::swap(&mut est_a, &mut est_b);
            in_chunk += 1;

            let done = it + 1;
            let need_cb = step_callback.is_some() && (done % iv == 0 || done == iterations);
            let flush_now = done == iterations || need_cb || in_chunk >= chunk_max;

            if flush_now {
                if let Some(enc) = encoder_opt.take() {
                    self.ctx.queue.submit(Some(enc.finish()));
                }
                in_chunk = 0;
                if done < iterations {
                    self.ctx.device.poll(wgpu::Maintain::Wait);
                    self.ensure_healthy().map_err(to_py_err)?;
                }
            }

            if need_cb {
                if let Some(cb) = step_callback {
                    Python::with_gil(|py_cb| -> PyResult<()> {
                        match ch_idx {
                            Some(ch) => cb.call1(py_cb, (ch, done, iterations))?,
                            None => cb.call1(py_cb, (done, iterations))?,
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
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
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
            has_mask: u32::from(mask_buf.is_some()),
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

        for (nivel, &w_delta) in pesos.iter().enumerate() {
            let s = (1usize << nivel) as i32;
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

        if reduccion_fondo > 1e-4 {
            let pedestal = global_pedestal.unwrap_or(0.05);
            let p_bg = AtrousParams {
                w: w as u32,
                h: h as u32,
                step_s: 1,
                has_mask: 0,
                w_delta: 0.0,
                bg_scale: reduccion_fondo * 0.5,
                pedestal,
                apply_bg: 1,
            };
            let u_bg = self.make_uniform(&p_bg, "atrous_ubg");
            let bg_red = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("atrous_bg_red"),
                layout: &self.atrous_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u_bg.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: cur.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: self.dummy_ro_a.as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: self.dummy_ro_b.as_entire_binding() },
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
        }

        let u_rec = self.make_uniform(&p0, "atrous_urec");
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
        keep_alive.push(tmp);
        keep_alive.push(next);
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
                cpass.dispatch_workgroups(((w as u32) + 255) / 256, h as u32, 1);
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
    ) -> Result<Vec<f32>, String> {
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
            &mut keep_alive,
        );
        self.ctx.queue.submit(Some(encoder.finish()));
        self.readback_f32(dst_buf.buffer(), h * w * c)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_resident_chain(
        &self,
        image_id: u64,
        temp_val: f32,
        tint_val: f32,
        scnr_amount: f32,
        unpurple_amount: f32,
        sat_sky: f32,
        sat_gnd: f32,
        vibrance: f32,
        black_point: f32,
        midtone: f32,
        highlight_protection: f32,
        clarity_strength: f32,
        atrous_structure: f32,
        preview_max_dim: Option<usize>,
    ) -> Result<(Vec<f32>, usize, usize, usize), String> {
        self.ensure_healthy()?;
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
        let mut keep_alive = Vec::new();

        let mut encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resident_chain"),
        });

        self.encode_proxy_fused(
            &mut encoder,
            res.buffer.buffer(),
            None,
            cur_buf.buffer(),
            h,
            w,
            temp_val,
            tint_val,
            scnr_amount,
            unpurple_amount,
            sat_sky,
            sat_gnd,
            vibrance,
            0.0,
            0.20,
            None,
            0.0,
            &mut keep_alive,
        );

        self.encode_manual_stretch(
            &mut encoder,
            cur_buf.buffer(),
            next_buf.buffer(),
            h,
            w,
            black_point,
            midtone,
            highlight_protection,
            &mut keep_alive,
        );
        std::mem::swap(&mut cur_buf, &mut next_buf);

        if clarity_strength.abs() > 1e-4 {
            self.encode_clarity(
                &mut encoder,
                cur_buf.buffer(),
                next_buf.buffer(),
                h,
                w,
                clarity_strength,
                None,
                &mut keep_alive,
            );
            std::mem::swap(&mut cur_buf, &mut next_buf);
        }

        if atrous_structure.abs() > 1e-4 {
            self.encode_atrous_wavelets(
                &mut encoder,
                cur_buf.buffer(),
                None,
                next_buf.buffer(),
                h,
                w,
                atrous_structure,
                0.0,
                None,
                &mut keep_alive,
            );
            std::mem::swap(&mut cur_buf, &mut next_buf);
        }

        let (out_h, out_w, preview_holder) = if let Some(max_d) = preview_max_dim {
            if h.max(w) > max_d && max_d >= 32 {
                let scale = (max_d as f32) / (h.max(w) as f32);
                let dh = ((h as f32) * scale).round().max(16.0) as usize;
                let dw = ((w as f32) * scale).round().max(16.0) as usize;
                let pbytes = (dh * dw * c * std::mem::size_of::<f32>()) as u64;
                let pbuf = self.alloc_storage(pbytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC, "preview_out");
                self.encode_resample_bilinear(
                    &mut encoder,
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

        self.ctx.queue.submit(Some(encoder.finish()));

        let final_buf = match preview_holder {
            Some(ref p) => p.buffer(),
            None => cur_buf.buffer(),
        };
        let out_vec = self.readback_f32(final_buf, out_h * out_w * c)?;
        Ok((out_vec, out_h, out_w, c))
    }
}
