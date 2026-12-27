use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use bytemuck::Pod;
use wgpu::{
    BindGroupLayoutDescriptor, Buffer, BufferDescriptor, BufferUsages,
    ComputePipelineDescriptor, PipelineLayoutDescriptor, ShaderModuleDescriptor, ShaderSource,
};

use super::super::gpu_context::{self, GpuContext};
use super::super::prefix_cache::{PrefixCache, PrefixCacheStats};
use super::super::vram_pool::{PoolStats, PooledBuffer, VramBufferPool};
use super::{storage_entry, uniform_entry, ChainTiming, ComputeEngine, GpuError, LayerVramCache, ResidentImage};

impl ComputeEngine {
    pub fn new(backend_pref: Option<&str>, vram_budget_bytes: u64) -> Result<Self, String> {
        let ctx = Arc::new(GpuContext::new(backend_pref)?);
        let device = Arc::clone(&ctx.device);
        let pool = Arc::new(VramBufferPool::new(device, vram_budget_bytes));
        // Skip Naga workgroup zero-init: avoids multi-minute FXC hangs on DX12; all workgroup arrays are initialized in-shader before barrier.
        let no_wg_zero = wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        };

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
            source: ShaderSource::Wgsl(include_str!("../shaders/proxy_fused.wgsl").into()),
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
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // 2. Atrous wavelets
        let atrous_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("atrous_wavelets.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/atrous_wavelets.wgsl").into()),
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
                entry_point: Some(entry),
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
            source: ShaderSource::Wgsl(include_str!("../shaders/clarity.wgsl").into()),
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
                entry_point: Some(entry),
                compilation_options: no_wg_zero.clone(),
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
            source: ShaderSource::Wgsl(include_str!("../shaders/stretch_and_resample.wgsl").into()),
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
            entry_point: Some("manual_stretch"),
            compilation_options: Default::default(),
            cache: None,
        });
        let resample_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("resample_bilinear"),
            layout: Some(&sr_pl),
            module: &sr_shader,
            entry_point: Some("resample_bilinear"),
            compilation_options: Default::default(),
            cache: None,
        });
        let resample_1ch_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("resample_1ch_bilinear"),
            layout: Some(&sr_pl),
            module: &sr_shader,
            entry_point: Some("resample_1ch_bilinear"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pack_u8_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("pack_rgb_u8"),
            layout: Some(&sr_pl),
            module: &sr_shader,
            entry_point: Some("pack_rgb_u8"),
            compilation_options: Default::default(),
            cache: None,
        });

        // 5. Richardson-Lucy Deconvolution
        let rl_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("deconv_rl.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/deconv_rl.wgsl").into()),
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
            entry_point: Some("rl_forward_ratio"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let rl_bwd_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rl_backproj_update"),
            layout: Some(&rl_pl),
            module: &rl_shader,
            entry_point: Some("rl_backproj_update"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let rl_sep_h_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rl_sep_h"),
            layout: Some(&rl_pl),
            module: &rl_shader,
            entry_point: Some("rl_sep_h"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let rl_sep_v_ratio_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rl_sep_v_ratio"),
            layout: Some(&rl_pl),
            module: &rl_shader,
            entry_point: Some("rl_sep_v_ratio"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let rl_sep_v_update_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("rl_sep_v_update"),
            layout: Some(&rl_pl),
            module: &rl_shader,
            entry_point: Some("rl_sep_v_update"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });

        // 6. Astro Denoise (YCrCb + multiscale chroma + Self-Guided + Sobel)
        let denoise_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("astro_denoise.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/astro_denoise.wgsl").into()),
        });
        let denoise_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("denoise_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let denoise_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("denoise_pl"),
            bind_group_layouts: &[&denoise_bgl],
            push_constant_ranges: &[],
        });
        let mk_dn = |entry: &str| {
            ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&denoise_pl),
                module: &denoise_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let denoise_split_pipe = mk_dn("split_ycbcr");
        let denoise_cdown_pipe = mk_dn("chroma_downsample_area");
        let denoise_bhv2_pipe = mk_dn("box_blur_h_vec2");
        let denoise_bvv2_pipe = mk_dn("box_blur_v_vec2");
        let denoise_cup_pipe = mk_dn("chroma_upsample_blend");
        let denoise_g7h_pipe = mk_dn("gauss7_h");
        let denoise_g7v_pipe = mk_dn("gauss7_v");
        let denoise_gfh_m_pipe = mk_dn("gf_h_moments");
        let denoise_gfv_ab_pipe = mk_dn("gf_v_ab");
        let denoise_gfh_ab_pipe = mk_dn("gf_h_ab");
        let denoise_gfq_pipe = mk_dn("gf_v_q");
        let denoise_recon_pipe = mk_dn("reconstruct_rgb");

        // 7. GPU Quantile (4096-bin histogram + prefix select without CPU readback)
        let quantile_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("quantile.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/quantile.wgsl").into()),
        });
        let quantile_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("quantile_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
            ],
        });
        let quantile_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("quantile_pl"),
            bind_group_layouts: &[&quantile_bgl],
            push_constant_ranges: &[],
        });
        let quantile_hist_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("hist_sample_2d"),
            layout: Some(&quantile_pl),
            module: &quantile_shader,
            entry_point: Some("hist_sample_2d"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let quantile_rgb_hist_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("hist_sample_rgb_masked"),
            layout: Some(&quantile_pl),
            module: &quantile_shader,
            entry_point: Some("hist_sample_rgb_masked"),
            compilation_options: no_wg_zero.clone(),
            cache: None,
        });
        let quantile_resolve_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("resolve_quantile"),
            layout: Some(&quantile_pl),
            module: &quantile_shader,
            entry_point: Some("resolve_quantile"),
            compilation_options: Default::default(),
            cache: None,
        });

        // 8. Tone, Ground, GHS & Curves
        let tone_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("tone_curves.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/tone_curves.wgsl").into()),
        });
        let tone_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("tone_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, false),
            ],
        });
        let tone_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("tone_pl"),
            bind_group_layouts: &[&tone_bgl],
            push_constant_ranges: &[],
        });
        let mk_tone = |entry: &str| {
            ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&tone_pl),
                module: &tone_shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let tone_gnd_pipe = mk_tone("ground_tone");
        let tone_ghs_pipe = mk_tone("ghs_stretch");
        let tone_curves_pipe = mk_tone("curves_and_contrast");

        // 9. Sharpen, Orton & Star Diffusion
        let fx_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("sharpen_and_fx.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/sharpen_and_fx.wgsl").into()),
        });
        let fx_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("fx_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let fx_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("fx_pl"),
            bind_group_layouts: &[&fx_bgl],
            push_constant_ranges: &[],
        });
        let mk_fx = |entry: &str| {
            ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&fx_pl),
                module: &fx_shader,
                entry_point: Some(entry),
                compilation_options: no_wg_zero.clone(),
                cache: None,
            })
        };
        let fx_luma299_pipe = mk_fx("extract_luma_299");
        let fx_luma2126_pipe = mk_fx("extract_luma_2126");
        let fx_gauss1_h_pipe = mk_fx("gauss_1ch_h");
        let fx_gauss1_v_pipe = mk_fx("gauss_1ch_v");
        let fx_gauss_rgb_h_pipe = mk_fx("gauss_rgb_h");
        let fx_gauss_rgb_v_pipe = mk_fx("gauss_rgb_v");
        let fx_sobel_pipe = mk_fx("sobel_mag");
        let fx_usm_pipe = mk_fx("usm_apply");
        let fx_morph1_pipe = mk_fx("morph_ellipse_1ch");
        let fx_orton_src_pipe = mk_fx("orton_glow_source");
        let fx_sd_uv_pipe = mk_fx("sd_build_uv");
        let fx_sd_seed_pipe = mk_fx("sd_seed_color");
        let fx_sd_dilate_pipe = mk_fx("sd_dilate_cross");
        let fx_blend_bloom_pipe = mk_fx("fx_blend_bloom");
        let fx_extract_log2_pipe = mk_fx("extract_log2_luma");
        let fx_bilinear1_pipe = mk_fx("bilinear_1ch");
        let fx_box1_h_pipe = mk_fx("box_blur_1ch_h");
        let fx_box1_v_pipe = mk_fx("box_blur_1ch_v");
        let fx_guided_ab_pipe = mk_fx("guided_ab_calc");
        let fx_accum2_pipe = mk_fx("accum_weighted_2ch");
        let fx_accum1_pipe = mk_fx("accum_weighted_1ch");
        let fx_guided_recon_pipe = mk_fx("guided_log_reconstruct");

        // 10. Layer Compositor + Blend If (6C)
        let compose_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("compose_layers.wgsl"),
            source: ShaderSource::Wgsl(include_str!("../shaders/compose_layers.wgsl").into()),
        });
        let compose_bgl = ctx.device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("compose_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let compose_pl = Arc::new(ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("compose_pl"),
            bind_group_layouts: &[&compose_bgl],
            push_constant_ranges: &[],
        }));
        let compose_layer_pipe = Arc::new(ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("compose_layer_fused"),
            layout: Some(&compose_pl),
            module: &compose_shader,
            entry_point: Some("compose_layer_fused"),
            compilation_options: Default::default(),
            cache: None,
        }));
        let compose_spec = super::wgsl_spec::SpecializedComposeCache::new(
            Arc::clone(&ctx.device),
            compose_pl,
            compose_layer_pipe,
        );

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
            resample_1ch_pipe,
            pack_u8_pipe,
            rl_bgl,
            rl_fwd_pipe,
            rl_bwd_pipe,
            rl_sep_h_pipe,
            rl_sep_v_ratio_pipe,
            rl_sep_v_update_pipe,
            denoise_bgl,
            denoise_split_pipe,
            denoise_cdown_pipe,
            denoise_bhv2_pipe,
            denoise_bvv2_pipe,
            denoise_cup_pipe,
            denoise_g7h_pipe,
            denoise_g7v_pipe,
            denoise_gfh_m_pipe,
            denoise_gfv_ab_pipe,
            denoise_gfh_ab_pipe,
            denoise_gfq_pipe,
            denoise_recon_pipe,
            quantile_bgl,
            quantile_hist_pipe,
            quantile_rgb_hist_pipe,
            quantile_resolve_pipe,
            tone_bgl,
            tone_gnd_pipe,
            tone_ghs_pipe,
            tone_curves_pipe,
            fx_bgl,
            fx_luma299_pipe,
            fx_luma2126_pipe,
            fx_gauss1_h_pipe,
            fx_gauss1_v_pipe,
            fx_gauss_rgb_h_pipe,
            fx_gauss_rgb_v_pipe,
            fx_sobel_pipe,
            fx_usm_pipe,
            fx_morph1_pipe,
            fx_orton_src_pipe,
            fx_sd_uv_pipe,
            fx_sd_seed_pipe,
            fx_sd_dilate_pipe,
            fx_blend_bloom_pipe,
            fx_extract_log2_pipe,
            fx_bilinear1_pipe,
            fx_box1_h_pipe,
            fx_box1_v_pipe,
            fx_guided_ab_pipe,
            fx_accum2_pipe,
            fx_accum1_pipe,
            fx_guided_recon_pipe,
            compose_bgl,
            compose_spec,
            resident_images: Mutex::new(HashMap::new()),
            next_image_id: Mutex::new(1),
            prefix_cache: Mutex::new(PrefixCache::new((vram_budget_bytes / 4).max(128 * 1024 * 1024))),
            layer_vram_cache: Mutex::new(LayerVramCache::new((vram_budget_bytes / 3).max(256 * 1024 * 1024) as usize)),
            pacer: Mutex::new(super::pace::GpuPacer::new()),
            last_chain_timing: Mutex::new(None),
            scope_lock: Mutex::new(()),
        })
    }

    pub fn last_chain_timing(&self) -> Option<ChainTiming> {
        *self.last_chain_timing.lock().unwrap()
    }

    pub(super) fn poll_wait(&self) -> Result<(), String> {
        self.ctx
            .device
            .poll(wgpu::PollType::Wait)
            .map(|_| ())
            .map_err(|e| {
                self.ctx.device_faulted.store(true, Ordering::Release);
                format!("wgpu poll(Wait) failed: {e:?}")
            })
    }

    pub(super) fn poll_wait_submission(&self, idx: wgpu::SubmissionIndex) -> Result<(), String> {
        self.ctx
            .device
            .poll(wgpu::PollType::WaitForSubmissionIndex(idx))
            .map(|_| ())
            .map_err(|e| {
                self.ctx.device_faulted.store(true, Ordering::Release);
                format!("wgpu poll(WaitForSubmissionIndex) failed: {e:?}")
            })
    }

    pub fn with_error_scopes<F, R>(&self, f: F) -> Result<R, GpuError>
    where
        F: FnOnce() -> Result<R, String>,
    {
        let _scope_guard = self.scope_lock.lock().unwrap();
        self.ensure_healthy().map_err(GpuError::Other)?;
        self.ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let res = f();
        let poll_res = self.poll_wait();
        let err_int = gpu_context::block_on(self.ctx.device.pop_error_scope());
        let err_oom = gpu_context::block_on(self.ctx.device.pop_error_scope());
        let err_val = gpu_context::block_on(self.ctx.device.pop_error_scope());
        if let Some(e) = err_oom {
            return Err(GpuError::OutOfMemory(format!("wgpu OutOfMemory: {e:?}")));
        }
        if let Some(e) = err_val.or(err_int) {
            return Err(GpuError::Other(format!("wgpu error scope caught: {e:?}")));
        }
        poll_res.map_err(GpuError::Other)?;
        res.map_err(GpuError::Other)
    }

    pub(super) fn with_oom_retry<F, R>(&self, mut f: F) -> Result<R, GpuError>
    where
        F: FnMut() -> Result<R, String>,
    {
        match self.with_error_scopes(&mut f) {
            Err(GpuError::OutOfMemory(_)) => {
                // Free cached VRAM buffers once and retry the stage before falling back to CPU.
                self.clear_pool();
                self.with_error_scopes(&mut f)
            }
            other => other,
        }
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
        self.prefix_cache.lock().unwrap().clear();
        self.layer_vram_cache.lock().unwrap().clear();
        self.pool.clear();
    }

    pub fn clear_resident_images(&self) {
        self.resident_images.lock().unwrap().clear();
        self.layer_vram_cache.lock().unwrap().clear();
    }

    pub fn prefix_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.lock().unwrap().stats.clone()
    }

    pub fn set_vram_budget(&self, budget_bytes: u64) {
        self.pool.set_budget(budget_bytes);
        self.prefix_cache
            .lock()
            .unwrap()
            .set_budget((budget_bytes / 4).max(128 * 1024 * 1024));
    }

    pub(super) fn alloc_storage(&self, bytes: u64, usage: BufferUsages, label: &str) -> PooledBuffer {
        self.pool.acquire(bytes, usage, Some(label))
    }

    pub(super) fn make_uniform<T: Pod>(&self, val: &T, label: &str) -> PooledBuffer {
        let bytes = std::mem::size_of::<T>() as u64;
        let buf = self.pool.acquire(
            bytes.max(16),
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            Some(label),
        );
        self.ctx.queue.write_buffer(buf.buffer(), 0, bytemuck::bytes_of(val));
        buf
    }

    pub(super) fn upload_f32(&self, data: &[f32], extra_usage: BufferUsages, label: &str) -> Result<PooledBuffer, String> {
        let byte_len = std::mem::size_of_val(data);
        if byte_len >= super::transfer::BANDED_THRESHOLD_BYTES {
            return self.upload_f32_banded(data, extra_usage, label);
        }
        self.ensure_healthy()?;
        let byte_len_u64 = byte_len as u64;
        let max_bind = self.ctx.limits.max_storage_buffer_binding_size as u64;
        if byte_len_u64 > max_bind {
            return Err(format!(
                "Buffer {label} ({byte_len_u64} bytes) exceeds adapter max_storage_buffer_binding_size ({max_bind} bytes)"
            ));
        }
        let buf = self.alloc_storage(
            byte_len_u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST | extra_usage,
            label,
        );
        self.ctx
            .queue
            .write_buffer(buf.buffer(), 0, bytemuck::cast_slice(data));
        Ok(buf)
    }

    pub(super) fn readback_f32(&self, src_buf: &Buffer, num_floats: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; num_floats];
        self.readback_f32_banded_into(src_buf, &mut out)?;
        Ok(out)
    }

    pub(super) fn readback_u8_packed(&self, src_buf: &Buffer, num_bytes: usize) -> Result<Vec<u8>, String> {
        let num_words = num_bytes.div_ceil(4);
        let mut words = vec![0u32; num_words];
        let float_view: &mut [f32] = bytemuck::cast_slice_mut(&mut words);
        self.readback_f32_banded_into(src_buf, float_view)?;
        let mut out: Vec<u8> = bytemuck::cast_slice(&words)[..num_bytes].to_vec();
        out.shrink_to_fit();
        Ok(out)
    }

    pub fn upload_resident_rgb(
        &self,
        data: &[f32],
        h: usize,
        w: usize,
        c: usize,
        sky_mask: Option<&[f32]>,
    ) -> Result<u64, String> {
        let buf = Arc::new(self.upload_f32(data, BufferUsages::COPY_SRC, "resident_rgb")?);
        let mask_buf = match sky_mask {
            Some(m) => Some(Arc::new(self.upload_f32(m, BufferUsages::empty(), "resident_mask")?)),
            None => None,
        };
        let mut id_guard = self.next_image_id.lock().unwrap();
        let id = *id_guard;
        *id_guard += 1;
        drop(id_guard);

        let pcc_bg = crate::photometry::compute_pcc_bg_rgb(data);
        self.resident_images.lock().unwrap().insert(
            id,
            ResidentImage {
                w,
                h,
                c,
                buffer: buf,
                mask_buffer: mask_buf,
                pcc_bg,
            },
        );
        Ok(id)
    }

    pub(super) fn paced_band_rows(&self, op: &'static str, w: usize, h: usize, work_per_row: f64) -> usize {
        self.pacer
            .lock()
            .unwrap()
            .recommended_band_rows(op, w, h, work_per_row, super::pace::SUBMIT_BUDGET_S)
    }

    pub fn release_resident_image(&self, id: u64) -> bool {
        self.prefix_cache.lock().unwrap().invalidate_image(id);
        self.resident_images.lock().unwrap().remove(&id).is_some()
    }

    #[inline]
    pub(super) fn wg_dim(n: usize) -> u32 {
        (n as u32).div_ceil(16)
    }

}
