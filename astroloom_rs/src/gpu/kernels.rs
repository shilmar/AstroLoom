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
use super::paging::{
    compute_chunk_pad_margin, downsample_for_global_proxy, extract_padded_chunk,
    write_chunk_interior, PagingStats,
};
use super::prefix_cache::{compute_prefix_sigs, PrefixCache, PrefixCacheStats};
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct QuantileParams {
    pub w: u32,
    pub h: u32,
    pub stride: u32,
    pub quantile: f32,
    pub has_mask: u32,
    pub scale_max: f32,
    pub empty_fallback: f32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ToneParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub flags: u32,
    pub lut_a_len: u32,
    pub ghs_luma_mode: u32,
    pub has_hue_lut: u32,
    pub has_luma_lut: u32,
    pub gnd_ev_mul: f32,
    pub gnd_sh: f32,
    pub gnd_bp: f32,
    pub contrast_starless: f32,
    pub contrast_global: f32,
    pub use_q_pivot: u32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FxParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub scope: u32,
    pub radius: i32,
    pub blend_mode: u32,
    pub preview_mask: u32,
    pub flags: u32,
    pub sigma: f32,
    pub param0: f32,
    pub param1: f32,
    pub param2: f32,
    pub tint_r: f32,
    pub tint_g: f32,
    pub tint_b: f32,
    pub strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LayerComposeParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub has_top: u32,
    pub blend_mode: u32,
    pub lut_len: u32,
    pub has_bif: u32,
    pub bif_ch: u32,
    pub opacity: f32,
    pub g_r: f32,
    pub g_g: f32,
    pub g_b: f32,
    pub shadows: f32,
    pub highlights: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub u_sh_lo: f32,
    pub u_sh_f: f32,
    pub u_hi_hi: f32,
    pub u_hi_f: f32,
    pub t_sh_lo: f32,
    pub t_sh_f: f32,
    pub t_hi_hi: f32,
    pub t_hi_f: f32,
}

pub struct LayerComposeSpec {
    pub top_rgb: Option<Vec<f32>>,
    pub mask_2d: Option<Vec<f32>>,
    pub curve_lut: Option<Vec<f32>>,
    pub blend_mode: u32,
    pub opacity: f32,
    pub exposure: f32,
    pub shadows: f32,
    pub highlights: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub temp: f32,
    pub tint: f32,
    pub blend_if: Option<[f32; 9]>,
}

pub struct ResidentChainParams<'a> {
    pub temp_val: f32,
    pub tint_val: f32,
    pub scnr_amount: f32,
    pub unpurple_amount: f32,
    pub sat_sky: f32,
    pub sat_gnd: f32,
    pub vibrance: f32,
    pub gnd_ev: f32,
    pub gnd_sh: f32,
    pub gnd_bp: f32,
    pub use_ghs: bool,
    pub ghs_luma_mode: bool,
    pub ghs_lut: Option<&'a [f32]>,
    pub black_point: f32,
    pub midtone: f32,
    pub highlight_protection: f32,
    pub curve_rgb_lut: Option<&'a [f32]>,
    pub curve_hue_lut: Option<&'a [f32]>,
    pub curve_luma_lut: Option<&'a [f32]>,
    pub contrast_starless: f32,
    pub contrast_global: f32,
    pub clarity_strength: f32,
    pub orton_strength: f32,
    pub orton_radius: f32,
    pub orton_threshold: f32,
    pub orton_tint: [f32; 3],
    pub orton_blend_mode: u32,
    pub star_diff_strength: f32,
    pub star_diff_radius: f32,
    pub star_diff_threshold: f32,
    pub star_diff_color: f32,
    pub star_diff_mode: u32,
    pub sharp_amount: f32,
    pub sharp_radius: f32,
    pub sharp_masking: f32,
    pub sharp_detail: f32,
    pub sharp_scope: u32,
    pub sharp_mask_preview: bool,
    pub atrous_structure: f32,
    pub atrous_bg: f32,
    pub atrous_step_scale: usize,
    pub atrous_scope: u32,
    pub clarity_log: f32,
    pub texture_log: f32,
    pub clarity_log_scope: u32,
    pub fit_scale: f32,
    pub ref_min_dim: Option<usize>,
    pub preview_max_dim: Option<usize>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DenoiseParams {
    pub w: u32,
    pub h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub radius: i32,
    pub factor: u32,
    pub has_mask: u32,
    pub do_luma: u32,
    pub strength: f32,
    pub blend_c: f32,
    pub eps_gf: f32,
    pub lum_exp: f32,
    pub edge_sens: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[derive(Clone)]
pub struct ResidentImage {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub buffer: Arc<PooledBuffer>,
    pub mask_buffer: Option<Arc<PooledBuffer>>,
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
    resample_1ch_pipe: ComputePipeline,

    rl_bgl: BindGroupLayout,
    rl_fwd_pipe: ComputePipeline,
    rl_bwd_pipe: ComputePipeline,

    denoise_bgl: BindGroupLayout,
    denoise_split_pipe: ComputePipeline,
    denoise_cdown_pipe: ComputePipeline,
    denoise_bhv2_pipe: ComputePipeline,
    denoise_bvv2_pipe: ComputePipeline,
    denoise_cup_pipe: ComputePipeline,
    denoise_g7h_pipe: ComputePipeline,
    denoise_g7v_pipe: ComputePipeline,
    denoise_gfh_m_pipe: ComputePipeline,
    denoise_gfv_ab_pipe: ComputePipeline,
    denoise_gfh_ab_pipe: ComputePipeline,
    denoise_gfq_pipe: ComputePipeline,
    denoise_recon_pipe: ComputePipeline,

    quantile_bgl: BindGroupLayout,
    quantile_hist_pipe: ComputePipeline,
    quantile_rgb_hist_pipe: ComputePipeline,
    quantile_resolve_pipe: ComputePipeline,

    tone_bgl: BindGroupLayout,
    tone_gnd_pipe: ComputePipeline,
    tone_ghs_pipe: ComputePipeline,
    tone_curves_pipe: ComputePipeline,

    fx_bgl: BindGroupLayout,
    fx_luma299_pipe: ComputePipeline,
    fx_luma2126_pipe: ComputePipeline,
    fx_gauss1_h_pipe: ComputePipeline,
    fx_gauss1_v_pipe: ComputePipeline,
    fx_gauss_rgb_h_pipe: ComputePipeline,
    fx_gauss_rgb_v_pipe: ComputePipeline,
    fx_sobel_pipe: ComputePipeline,
    fx_usm_pipe: ComputePipeline,
    fx_morph1_pipe: ComputePipeline,
    fx_orton_src_pipe: ComputePipeline,
    fx_sd_uv_pipe: ComputePipeline,
    fx_sd_seed_pipe: ComputePipeline,
    fx_sd_dilate_pipe: ComputePipeline,
    fx_blend_bloom_pipe: ComputePipeline,
    fx_extract_log2_pipe: ComputePipeline,
    fx_bilinear1_pipe: ComputePipeline,
    fx_box1_h_pipe: ComputePipeline,
    fx_box1_v_pipe: ComputePipeline,
    fx_guided_ab_pipe: ComputePipeline,
    fx_accum2_pipe: ComputePipeline,
    fx_accum1_pipe: ComputePipeline,
    fx_guided_recon_pipe: ComputePipeline,

    compose_bgl: BindGroupLayout,
    compose_layer_pipe: ComputePipeline,

    resident_images: Mutex<HashMap<u64, ResidentImage>>,
    next_image_id: Mutex<u64>,
    prefix_cache: Mutex<PrefixCache>,
    scope_lock: Mutex<()>,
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
        let resample_1ch_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("resample_1ch_bilinear"),
            layout: Some(&sr_pl),
            module: &sr_shader,
            entry_point: "resample_1ch_bilinear",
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

        // 6. Astro Denoise (YCrCb + multiscale chroma + Self-Guided + Sobel)
        let denoise_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("astro_denoise.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/astro_denoise.wgsl").into()),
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
                entry_point: entry,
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
            source: ShaderSource::Wgsl(include_str!("shaders/quantile.wgsl").into()),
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
            entry_point: "hist_sample_2d",
            compilation_options: Default::default(),
            cache: None,
        });
        let quantile_rgb_hist_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("hist_sample_rgb_masked"),
            layout: Some(&quantile_pl),
            module: &quantile_shader,
            entry_point: "hist_sample_rgb_masked",
            compilation_options: Default::default(),
            cache: None,
        });
        let quantile_resolve_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("resolve_quantile"),
            layout: Some(&quantile_pl),
            module: &quantile_shader,
            entry_point: "resolve_quantile",
            compilation_options: Default::default(),
            cache: None,
        });

        // 8. Tone, Ground, GHS & Curves
        let tone_shader = ctx.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("tone_curves.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/tone_curves.wgsl").into()),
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
                entry_point: entry,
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
            source: ShaderSource::Wgsl(include_str!("shaders/sharpen_and_fx.wgsl").into()),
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
                entry_point: entry,
                compilation_options: Default::default(),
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
            source: ShaderSource::Wgsl(include_str!("shaders/compose_layers.wgsl").into()),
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
        let compose_pl = ctx.device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("compose_pl"),
            bind_group_layouts: &[&compose_bgl],
            push_constant_ranges: &[],
        });
        let compose_layer_pipe = ctx.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("compose_layer_fused"),
            layout: Some(&compose_pl),
            module: &compose_shader,
            entry_point: "compose_layer_fused",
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
            resample_1ch_pipe,
            rl_bgl,
            rl_fwd_pipe,
            rl_bwd_pipe,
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
            compose_layer_pipe,
            resident_images: Mutex::new(HashMap::new()),
            next_image_id: Mutex::new(1),
            prefix_cache: Mutex::new(PrefixCache::new((vram_budget_bytes / 4).max(128 * 1024 * 1024))),
            scope_lock: Mutex::new(()),
        })
    }

    pub fn with_error_scopes<F, R>(&self, f: F) -> Result<R, String>
    where
        F: FnOnce() -> Result<R, String>,
    {
        let _scope_guard = self.scope_lock.lock().unwrap();
        self.ensure_healthy()?;
        self.ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        self.ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let res = f();
        self.ctx.device.poll(wgpu::Maintain::Wait);
        let err_int = super::gpu_context::block_on(self.ctx.device.pop_error_scope());
        let err_oom = super::gpu_context::block_on(self.ctx.device.pop_error_scope());
        let err_val = super::gpu_context::block_on(self.ctx.device.pop_error_scope());
        if let Some(e) = err_val.or(err_oom).or(err_int) {
            return Err(format!("wgpu error scope caught: {e:?}"));
        }
        res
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
        self.pool.clear();
    }

    pub fn clear_resident_images(&self) {
        self.resident_images.lock().unwrap().clear();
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

        self.resident_images.lock().unwrap().insert(
            id,
            ResidentImage {
                w,
                h,
                c,
                buffer: buf,
                mask_buffer: mask_buf,
            },
        );
        Ok(id)
    }

    pub fn release_resident_image(&self, id: u64) -> bool {
        self.prefix_cache.lock().unwrap().invalidate_image(id);
        self.resident_images.lock().unwrap().remove(&id).is_some()
    }

    #[inline]
    fn wg_dim(n: usize) -> u32 {
        (n as u32).div_ceil(16)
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

    fn encode_atrous_lowpass_and_pedestal(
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
            step_scale,
            1,
            &mut keep_alive,
        );
        self.ctx.queue.submit(Some(encoder.finish()));
        self.readback_f32(dst_buf.buffer(), h * w * c)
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
    ) -> Result<Vec<f32>, String> {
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

    #[allow(clippy::too_many_arguments)]
    fn encode_quantile_hist_scaled(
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
    fn dispatch_fx(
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
            pass.dispatch_workgroups(Self::wg_dim(w), Self::wg_dim(h), 1);
        }
        keep_alive.push(u);
    }

    fn fx_params_base(w: usize, h: usize) -> FxParams {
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
        keep_alive: &mut Vec<PooledBuffer>,
    ) {
        let tmp = self.alloc_storage(
            (h * w * std::mem::size_of::<f32>()) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            "box1_tmp",
        );
        let mut ph = Self::fx_params_base(w, h);
        ph.radius = radius.max(0);
        ph.flags = if square_input { 1 } else { 0 };
        self.dispatch_fx(
            encoder,
            &self.fx_box1_h_pipe,
            &ph,
            src,
            &self.dummy_ro_a,
            &self.dummy_ro_b,
            &self.dummy_ro_a,
            tmp.buffer(),
            &self.dummy_rw,
            &self.dummy_rw,
            w,
            h,
            "box1_h",
            keep_alive,
        );
        let mut pv = Self::fx_params_base(w, h);
        pv.radius = radius.max(0);
        self.dispatch_fx(
            encoder,
            &self.fx_box1_v_pipe,
            &pv,
            tmp.buffer(),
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
        keep_alive.push(tmp);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_guided_log_clarity_texture(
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

        let (a_up_buf, b_up_buf) = if has_clar {
            const CLARITY_RADII: [f32; 4] = [2.0, 8.0, 32.0, 128.0];
            const CLARITY_WEIGHTS: [f32; 4] = [0.16, 0.28, 0.32, 0.24];
            let r_cap = (wh.min(ww) / 2).max(1) as i32;

            let mean_i = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_mi");
            let mean_ii = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_mii");
            let a_cur = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_a");
            let b_cur = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_b");
            let ma = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_ma");
            let mb = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_mb");
            let a_sum = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_asum");
            let b_sum = self.alloc_storage(work_1ch_bytes, rw_usage, "glc_bsum");

            for idx in 0..4usize {
                let r = ((CLARITY_RADII[idx] * rad_scale).round() as i32).clamp(1, r_cap);
                let wt = CLARITY_WEIGHTS[idx];
                self.encode_box_blur_1ch(batch.encoder_mut(), l_work_ref, mean_i.buffer(), wh, ww, r, false, keep_alive);
                self.encode_box_blur_1ch(batch.encoder_mut(), l_work_ref, mean_ii.buffer(), wh, ww, r, true, keep_alive);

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
                self.encode_box_blur_1ch(batch.encoder_mut(), a_cur.buffer(), ma.buffer(), wh, ww, r, false, keep_alive);
                self.encode_box_blur_1ch(batch.encoder_mut(), b_cur.buffer(), mb.buffer(), wh, ww, r, false, keep_alive);

                let mut pacc = Self::fx_params_base(ww, wh);
                pacc.strength = wt;
                pacc.flags = if idx > 0 { 1 } else { 0 };
                self.dispatch_fx(
                    batch.encoder_mut(),
                    &self.fx_accum2_pipe,
                    &pacc,
                    ma.buffer(),
                    mb.buffer(),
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
            keep_alive.push(ma);
            keep_alive.push(mb);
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
                self.encode_gauss_1ch(batch.encoder_mut(), l_work_ref, tex_cur.buffer(), wh, ww, sig, None, keep_alive);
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
    fn encode_gauss_1ch(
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
            (h * w * std::mem::size_of::<f32>()) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            "gauss1_tmp",
        );
        let mut p = Self::fx_params_base(w, h);
        p.radius = r;
        p.sigma = sig;
        self.dispatch_fx(
            encoder,
            &self.fx_gauss1_h_pipe,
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
            "gauss1_h",
            keep_alive,
        );
        self.dispatch_fx(
            encoder,
            &self.fx_gauss1_v_pipe,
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
            "gauss1_v",
            keep_alive,
        );
        keep_alive.push(tmp);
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
        self.dispatch_fx(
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
            "gaussrgb_h",
            keep_alive,
        );
        self.dispatch_fx(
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
        self.dispatch_fx(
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
        self.dispatch_fx(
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
    fn dispatch_tone(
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
    fn encode_usm(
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
        let luma_grad = if s_fit > 1.05 {
            let lg = self.alloc_storage((h * w * 4) as u64, rw, "usm_luma_grad");
            self.encode_gauss_1ch(encoder, luma.buffer(), lg.buffer(), h, w, 0.55 * s_fit, None, keep_alive);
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
        self.encode_gauss_1ch(encoder, mag_raw.buffer(), mag_smooth.buffer(), h, w, blur_sig, None, keep_alive);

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
            self.encode_gauss_1ch(encoder, luma.buffer(), luma_blur.buffer(), h, w, sig_usm, None, keep_alive);
        }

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
    fn encode_orton(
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
    fn encode_star_diffusion(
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

    pub fn run_resident_chain(
        &self,
        image_id: u64,
        p: &ResidentChainParams<'_>,
    ) -> Result<(Vec<f32>, usize, usize, usize), String> {
        self.with_error_scopes(|| self.run_resident_chain_inner(image_id, p))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_chain_stages(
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

        // Stage 0: Linear / Proxy WB + SCNR + Unpurple + Saturation + Vibrance
        if start_stage == 0 {
            self.encode_proxy_fused(
                batch.encoder_mut(),
                src_buf,
                mask_ref,
                cur_buf.buffer(),
                h,
                w,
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

            let has_rgb_curve = p.curve_rgb_lut.map_or(false, |l| l.len() >= 2);
            let has_hue_curve = p.curve_hue_lut.map_or(false, |l| l.len() == 256);
            let has_luma_curve = p.curve_luma_lut.map_or(false, |l| l.len() == 256);
            let has_c_starless = p.contrast_starless.abs() > 1e-4;
            let has_c_global = p.contrast_global.abs() > 1e-4;
            if has_rgb_curve || has_hue_curve || has_luma_curve || has_c_starless || has_c_global {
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
                let q_sky_ref = global_q_sky
                    .or_else(|| q_sky_local.as_ref().map(|b| b.buffer()));
                let tp_curves = ToneParams {
                    w: w as u32,
                    h: h as u32,
                    has_mask: has_mask_u32,
                    flags: u32::from(has_rgb_curve),
                    lut_a_len: p.curve_rgb_lut.map_or(0, |l| l.len() as u32),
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
                    rgb_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()),
                    hue_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()),
                    lum_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()),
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
            }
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

        let sigs = compute_prefix_sigs(image_id, p);
        let hit = self.prefix_cache.lock().unwrap().lookup_deepest(image_id, sigs);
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
        let out_vec = self.readback_f32(final_buf, out_h * out_w * c)?;
        Ok((out_vec, out_h, out_w, c))
    }

    /// Executes the full GPU developer chain over arbitrarily large (60–120+ MP) images
    /// using `Rgba32Float` paged surfaces + padded chunks (<=1024 px) and global proxy quantiles,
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
    ) -> Result<(Vec<f32>, PagingStats), String> {
        self.with_error_scopes(|| self.run_chunked_chain_inner(src_rgb, sky_mask, h, w, p, chunk_size))
    }

    fn run_chunked_chain_inner(
        &self,
        src_rgb: &[f32],
        sky_mask: Option<&[f32]>,
        h: usize,
        w: usize,
        p: &ResidentChainParams<'_>,
        chunk_size: usize,
    ) -> Result<(Vec<f32>, PagingStats), String> {
        let max_bind = self.ctx.limits.max_storage_buffer_binding_size as u64;
        let max_chunk_by_bind = if max_bind < 64 * 1024 * 1024 { 512 } else { 1024 };
        let eff_chunk = chunk_size.clamp(512, max_chunk_by_bind);
        let pad = compute_chunk_pad_margin(p);
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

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
            let mut p_batch = BatchSubmitter::new(self, "chunk_global_stats", 8);

            // Run Stage 0 + stretch to measure global sky median if needed
            let mut p_proxy = ResidentChainParams {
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
                black_point: p.black_point,
                midtone: p.midtone,
                highlight_protection: p.highlight_protection,
                curve_rgb_lut: None,
                curve_hue_lut: None,
                curve_luma_lut: None,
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
                &mut global_keep,
                &mut unused_ckpts,
            )?;

            if need_q_sky {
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
                p_proxy.curve_rgb_lut = p.curve_rgb_lut;
                p_proxy.curve_hue_lut = p.curve_hue_lut;
                p_proxy.curve_luma_lut = p.curve_luma_lut;
                p_proxy.contrast_starless = p.contrast_starless;
                p_proxy.contrast_global = p.contrast_global;
                p_proxy.clarity_strength = p.clarity_strength;
                p_proxy.orton_strength = p.orton_strength;
                p_proxy.star_diff_strength = p.star_diff_strength;
                // Re-run stage 1+2 cleanly on proxy using global_q_sky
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
                    global_q_sky.as_ref().map(|b| b.buffer()),
                    None,
                    None,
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

            if let Some(pb) = ond_ped_q_buf {
                let ped_vec = self.readback_f32(pb.buffer(), 4098)?;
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

        // 2. Chunked GPU dispatch (chunks uploaded directly without dead PagedGpuSurface shadow upload)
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
                    &mut keep_alive,
                    &mut chunk_ckpts,
                )?;
                batch.finish();

                let chunk_out = self.readback_f32(cur_buf.buffer(), ch * cw * 3)?;
                write_chunk_interior(&mut out_rgb, &chunk_out, w, cw, ix1, iy1, ix2, iy2, ox1, oy1);
                self.ctx.device.poll(wgpu::Maintain::Poll);
            }
        }

        Ok((out_rgb, PagingStats::default()))
    }

    fn upload_fixed_quantile(&self, val: f32, label: &str) -> PooledBuffer {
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

    /// 6C: Executes a sequence of GPU-eligible adjustment / raster / Blend-If layers in VRAM
    /// with ping-pong buffers and a single readback at the end.
    pub fn compose_layers_gpu(
        &self,
        base_rgb: &[f32],
        h: usize,
        w: usize,
        layers: &[LayerComposeSpec],
    ) -> Result<Vec<f32>, String> {
        self.with_error_scopes(|| self.compose_layers_gpu_inner(base_rgb, h, w, layers))
    }

    fn compose_layers_gpu_inner(
        &self,
        base_rgb: &[f32],
        h: usize,
        w: usize,
        layers: &[LayerComposeSpec],
    ) -> Result<Vec<f32>, String> {
        if layers.is_empty() {
            return Ok(base_rgb.to_vec());
        }
        let full_bytes = (h * w * 3 * std::mem::size_of::<f32>()) as u64;
        let rw_rgb = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;

        let mut cur_buf = self.upload_f32(base_rgb, BufferUsages::COPY_SRC, "comp_base")?;
        let mut next_buf = self.alloc_storage(full_bytes, rw_rgb, "comp_pong");
        let mut keep_alive: Vec<PooledBuffer> = Vec::new();
        let mut batch = BatchSubmitter::new(self, "compose_layers", 8);

        for layer in layers {
            let (mut g_r, mut g_g, mut g_b) = if layer.temp.abs() > 1e-4 || layer.tint.abs() > 1e-4 {
                let rg = 1.0 + (layer.temp * 0.5) + (layer.tint * 0.25);
                let gg = 1.0 - (layer.tint * 0.5);
                let bg = 1.0 - (layer.temp * 0.5) + (layer.tint * 0.25);
                let mean = (rg + gg + bg) / 3.0;
                (rg / mean, gg / mean, bg / mean)
            } else {
                (1.0, 1.0, 1.0)
            };
            if layer.exposure.abs() > 1e-3 {
                let ev = 2.0f32.powf(layer.exposure);
                g_r *= ev;
                g_g *= ev;
                g_b *= ev;
            }

            let top_buf = match layer.top_rgb.as_deref() {
                Some(t) => Some(self.upload_f32(t, BufferUsages::empty(), "comp_top")?),
                None => None,
            };
            let mask_buf = match layer.mask_2d.as_deref() {
                Some(m) => Some(self.upload_f32(m, BufferUsages::empty(), "comp_mask")?),
                None => None,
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

            let params = LayerComposeParams {
                w: w as u32,
                h: h as u32,
                has_mask: u32::from(mask_buf.is_some()),
                has_top: u32::from(top_buf.is_some()),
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
            };

            let u = self.make_uniform(&params, "comp_u");
            let bg = self.ctx.device.create_bind_group(&BindGroupDescriptor {
                label: Some("compose_bg"),
                layout: &self.compose_bgl,
                entries: &[
                    BindGroupEntry { binding: 0, resource: u.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 1, resource: cur_buf.buffer().as_entire_binding() },
                    BindGroupEntry { binding: 2, resource: top_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()).as_entire_binding() },
                    BindGroupEntry { binding: 3, resource: mask_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()).as_entire_binding() },
                    BindGroupEntry { binding: 4, resource: lut_buf.as_ref().map_or(&self.dummy_ro_a, |b| b.buffer()).as_entire_binding() },
                    BindGroupEntry { binding: 5, resource: next_buf.buffer().as_entire_binding() },
                ],
            });
            {
                let mut pass = batch.encoder_mut().begin_compute_pass(&ComputePassDescriptor {
                    label: Some("compose_layer_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.compose_layer_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(Self::wg_dim(w), Self::wg_dim(h), 1);
            }
            keep_alive.push(u);
            if let Some(b) = top_buf { keep_alive.push(b); }
            if let Some(b) = mask_buf { keep_alive.push(b); }
            if let Some(b) = lut_buf { keep_alive.push(b); }
            std::mem::swap(&mut cur_buf, &mut next_buf);
            batch.submit_batch(1);
        }

        batch.finish();
        self.readback_f32(cur_buf.buffer(), h * w * 3)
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
    ) -> Result<Vec<u8>, String> {
        self.with_error_scopes(|| {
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

struct BatchSubmitter<'a> {
    engine: &'a ComputeEngine,
    encoder: CommandEncoder,
    passes: usize,
    max_passes: usize,
    label: &'static str,
}

impl<'a> BatchSubmitter<'a> {
    fn new(engine: &'a ComputeEngine, label: &'static str, max_passes: usize) -> Self {
        let encoder = engine.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(label),
        });
        Self {
            engine,
            encoder,
            passes: 0,
            max_passes,
            label,
        }
    }

    fn encoder_mut(&mut self) -> &mut CommandEncoder {
        &mut self.encoder
    }

    fn submit_batch(&mut self, added_passes: usize) {
        self.passes += added_passes;
        if self.passes >= self.max_passes {
            let next = self.engine.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(self.label),
            });
            let done = std::mem::replace(&mut self.encoder, next);
            self.engine.ctx.queue.submit(Some(done.finish()));
            self.engine.ctx.device.poll(wgpu::Maintain::Poll);
            self.passes = 0;
        }
    }

    fn finish(self) {
        self.engine.ctx.queue.submit(Some(self.encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        let shaders: [(&str, &str); 10] = [
            ("proxy_fused.wgsl", include_str!("shaders/proxy_fused.wgsl")),
            ("atrous_wavelets.wgsl", include_str!("shaders/atrous_wavelets.wgsl")),
            ("clarity.wgsl", include_str!("shaders/clarity.wgsl")),
            ("stretch_and_resample.wgsl", include_str!("shaders/stretch_and_resample.wgsl")),
            ("deconv_rl.wgsl", include_str!("shaders/deconv_rl.wgsl")),
            ("astro_denoise.wgsl", include_str!("shaders/astro_denoise.wgsl")),
            ("quantile.wgsl", include_str!("shaders/quantile.wgsl")),
            ("tone_curves.wgsl", include_str!("shaders/tone_curves.wgsl")),
            ("sharpen_and_fx.wgsl", include_str!("shaders/sharpen_and_fx.wgsl")),
            ("compose_layers.wgsl", include_str!("shaders/compose_layers.wgsl")),
        ];

        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        );

        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|err| panic!("WGSL parse failed in {name}:\n{}", err.emit_to_string(src)));
            validator
                .validate(&module)
                .unwrap_or_else(|err| panic!("WGSL validation failed in {name}: {err:?}"));
            assert!(
                !module.entry_points.is_empty(),
                "Shader {name} has no compute entry points"
            );
        }
    }

    #[test]
    fn uniform_structs_are_16_byte_aligned() {
        for (name, sz) in [
            ("ProxyParams", std::mem::size_of::<ProxyParams>()),
            ("AtrousParams", std::mem::size_of::<AtrousParams>()),
            ("ClarityParams", std::mem::size_of::<ClarityParams>()),
            ("StretchParams", std::mem::size_of::<StretchParams>()),
            ("ResampleParams", std::mem::size_of::<ResampleParams>()),
            ("RlParams", std::mem::size_of::<RlParams>()),
            ("QuantileParams", std::mem::size_of::<QuantileParams>()),
            ("ToneParams", std::mem::size_of::<ToneParams>()),
            ("FxParams", std::mem::size_of::<FxParams>()),
            ("LayerComposeParams", std::mem::size_of::<LayerComposeParams>()),
        ] {
            assert_eq!(sz % 16, 0, "{name} size ({sz}) must be a multiple of 16 bytes");
        }
    }
}
