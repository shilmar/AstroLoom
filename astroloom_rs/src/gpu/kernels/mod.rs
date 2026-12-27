mod chain;
mod engine;
mod layers_tiles;
mod pace;
mod params;
mod stages_core;
mod stages_fx;
mod transfer;
mod wgsl_spec;

pub use params::*;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use wgpu::{
    BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType,
    CommandEncoder, ComputePipeline, ShaderStages,
};

use super::gpu_context::GpuContext;
use super::prefix_cache::PrefixCache;
use super::vram_pool::{PooledBuffer, VramBufferPool};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    OutOfMemory(String),
    Other(String),
}

impl GpuError {
    pub fn is_oom(&self) -> bool {
        matches!(self, Self::OutOfMemory(_))
    }
}

impl From<String> for GpuError {
    fn from(s: String) -> Self {
        Self::Other(s)
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfMemory(s) | Self::Other(s) => f.write_str(s),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChainTiming {
    pub mode: &'static str,
    pub start_stage: u8,
    pub chunks: usize,
    pub queued_ms: f64,
    pub readback_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone)]
pub struct ResidentImage {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub buffer: Arc<PooledBuffer>,
    pub mask_buffer: Option<Arc<PooledBuffer>>,
    pub pcc_bg: [f32; 3],
}

pub(super) struct LayerVramCache {
    map: HashMap<u64, (usize, Arc<PooledBuffer>)>,
    order: VecDeque<u64>,
    bytes: usize,
    max_bytes: usize,
}

impl LayerVramCache {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_bytes,
        }
    }

    pub(super) fn get(&mut self, key: u64, expected_elems: usize) -> Option<Arc<PooledBuffer>> {
        let (elems, buf) = self.map.get(&key)?;
        if *elems != expected_elems {
            return None;
        }
        let cloned = Arc::clone(buf);
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        Some(cloned)
    }

    pub(super) fn put(&mut self, key: u64, elems: usize, buf: Arc<PooledBuffer>) {
        let nbytes = elems * std::mem::size_of::<f32>();
        if nbytes > self.max_bytes / 2 {
            return;
        }
        if let Some((old_e, _)) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old_e * std::mem::size_of::<f32>());
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        while self.bytes + nbytes > self.max_bytes {
            if let Some(evicted_k) = self.order.pop_front() {
                if let Some((ev_e, _)) = self.map.remove(&evicted_k) {
                    self.bytes = self.bytes.saturating_sub(ev_e * std::mem::size_of::<f32>());
                }
            } else {
                break;
            }
        }
        self.map.insert(key, (elems, buf));
        self.order.push_back(key);
        self.bytes += nbytes;
    }

    pub(super) fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.bytes = 0;
    }
}

pub struct ComputeEngine {
    pub ctx: Arc<GpuContext>,
    pub pool: Arc<VramBufferPool>,

    pub(super) dummy_ro_a: Buffer,
    pub(super) dummy_ro_b: Buffer,
    pub(super) dummy_rw: Buffer,

    pub(super) proxy_bgl: BindGroupLayout,
    pub(super) proxy_pipe: ComputePipeline,

    pub(super) atrous_bgl: BindGroupLayout,
    pub(super) atrous_extract_pipe: ComputePipeline,
    pub(super) atrous_h_pipe: ComputePipeline,
    pub(super) atrous_v_pipe: ComputePipeline,
    pub(super) atrous_bg_pipe: ComputePipeline,
    pub(super) atrous_recon_pipe: ComputePipeline,

    pub(super) clarity_bgl: BindGroupLayout,
    pub(super) clarity_extract_pipe: ComputePipeline,
    pub(super) clarity_h_pipe: ComputePipeline,
    pub(super) clarity_v_pipe: ComputePipeline,
    pub(super) clarity_fuse_pipe: ComputePipeline,

    pub(super) sr_bgl: BindGroupLayout,
    pub(super) stretch_pipe: ComputePipeline,
    pub(super) resample_pipe: ComputePipeline,
    pub(super) resample_1ch_pipe: ComputePipeline,
    pub(super) pack_u8_pipe: ComputePipeline,

    pub(super) rl_bgl: BindGroupLayout,
    pub(super) rl_fwd_pipe: ComputePipeline,
    pub(super) rl_bwd_pipe: ComputePipeline,
    pub(super) rl_sep_h_pipe: ComputePipeline,
    pub(super) rl_sep_v_ratio_pipe: ComputePipeline,
    pub(super) rl_sep_v_update_pipe: ComputePipeline,

    pub(super) denoise_bgl: BindGroupLayout,
    pub(super) denoise_split_pipe: ComputePipeline,
    pub(super) denoise_cdown_pipe: ComputePipeline,
    pub(super) denoise_bhv2_pipe: ComputePipeline,
    pub(super) denoise_bvv2_pipe: ComputePipeline,
    pub(super) denoise_cup_pipe: ComputePipeline,
    pub(super) denoise_g7h_pipe: ComputePipeline,
    pub(super) denoise_g7v_pipe: ComputePipeline,
    pub(super) denoise_gfh_m_pipe: ComputePipeline,
    pub(super) denoise_gfv_ab_pipe: ComputePipeline,
    pub(super) denoise_gfh_ab_pipe: ComputePipeline,
    pub(super) denoise_gfq_pipe: ComputePipeline,
    pub(super) denoise_recon_pipe: ComputePipeline,

    pub(super) quantile_bgl: BindGroupLayout,
    pub(super) quantile_hist_pipe: ComputePipeline,
    pub(super) quantile_rgb_hist_pipe: ComputePipeline,
    pub(super) quantile_resolve_pipe: ComputePipeline,

    pub(super) tone_bgl: BindGroupLayout,
    pub(super) tone_gnd_pipe: ComputePipeline,
    pub(super) tone_ghs_pipe: ComputePipeline,
    pub(super) tone_curves_pipe: ComputePipeline,

    pub(super) fx_bgl: BindGroupLayout,
    pub(super) fx_luma299_pipe: ComputePipeline,
    pub(super) fx_luma2126_pipe: ComputePipeline,
    pub(super) fx_gauss1_h_pipe: ComputePipeline,
    pub(super) fx_gauss1_v_pipe: ComputePipeline,
    pub(super) fx_gauss_rgb_h_pipe: ComputePipeline,
    pub(super) fx_gauss_rgb_v_pipe: ComputePipeline,
    pub(super) fx_sobel_pipe: ComputePipeline,
    pub(super) fx_usm_pipe: ComputePipeline,
    pub(super) fx_morph1_pipe: ComputePipeline,
    pub(super) fx_orton_src_pipe: ComputePipeline,
    pub(super) fx_sd_uv_pipe: ComputePipeline,
    pub(super) fx_sd_seed_pipe: ComputePipeline,
    pub(super) fx_sd_dilate_pipe: ComputePipeline,
    pub(super) fx_blend_bloom_pipe: ComputePipeline,
    pub(super) fx_extract_log2_pipe: ComputePipeline,
    pub(super) fx_bilinear1_pipe: ComputePipeline,
    pub(super) fx_box1_h_pipe: ComputePipeline,
    pub(super) fx_box1_v_pipe: ComputePipeline,
    pub(super) fx_guided_ab_pipe: ComputePipeline,
    pub(super) fx_accum2_pipe: ComputePipeline,
    pub(super) fx_accum1_pipe: ComputePipeline,
    pub(super) fx_guided_recon_pipe: ComputePipeline,

    pub(super) compose_bgl: BindGroupLayout,
    compose_spec: wgsl_spec::SpecializedComposeCache,

    pub(super) resident_images: Mutex<HashMap<u64, ResidentImage>>,
    pub(super) next_image_id: Mutex<u64>,
    pub(super) prefix_cache: Mutex<PrefixCache>,
    pub(super) layer_vram_cache: Mutex<LayerVramCache>,
    pacer: Mutex<pace::GpuPacer>,
    pub(super) last_chain_timing: Mutex<Option<ChainTiming>>,
    pub(super) scope_lock: Mutex<()>,
}

pub(super) fn storage_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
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

pub(super) fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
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


pub(super) struct BatchSubmitter<'a> {
    engine: &'a ComputeEngine,
    encoder: CommandEncoder,
    passes: usize,
    max_passes: usize,
    label: &'static str,
    started: std::time::Instant,
}

impl<'a> BatchSubmitter<'a> {
    pub(super) fn new(engine: &'a ComputeEngine, label: &'static str, max_passes: usize) -> Self {
        let encoder = engine.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(label),
        });
        Self {
            engine,
            encoder,
            passes: 0,
            max_passes,
            label,
            started: std::time::Instant::now(),
        }
    }

    pub(super) fn encoder_mut(&mut self) -> &mut CommandEncoder {
        &mut self.encoder
    }

    pub(super) fn submit_batch(&mut self, added_passes: usize) {
        self.passes += added_passes;
        if self.passes >= self.max_passes || self.started.elapsed().as_secs_f64() >= pace::SUBMIT_BUDGET_S {
            let next = self.engine.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(self.label),
            });
            let done = std::mem::replace(&mut self.encoder, next);
            self.engine.ctx.queue.submit(Some(done.finish()));
            let _ = self.engine.ctx.device.poll(wgpu::PollType::Poll);
            self.passes = 0;
            self.started = std::time::Instant::now();
        }
    }

    pub(super) fn finish(self) {
        self.engine.ctx.queue.submit(Some(self.encoder.finish()));
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        let shaders: [(&str, &str); 10] = [
            ("proxy_fused.wgsl", include_str!("../shaders/proxy_fused.wgsl")),
            ("atrous_wavelets.wgsl", include_str!("../shaders/atrous_wavelets.wgsl")),
            ("clarity.wgsl", include_str!("../shaders/clarity.wgsl")),
            ("stretch_and_resample.wgsl", include_str!("../shaders/stretch_and_resample.wgsl")),
            ("deconv_rl.wgsl", include_str!("../shaders/deconv_rl.wgsl")),
            ("astro_denoise.wgsl", include_str!("../shaders/astro_denoise.wgsl")),
            ("quantile.wgsl", include_str!("../shaders/quantile.wgsl")),
            ("tone_curves.wgsl", include_str!("../shaders/tone_curves.wgsl")),
            ("sharpen_and_fx.wgsl", include_str!("../shaders/sharpen_and_fx.wgsl")),
            ("compose_layers.wgsl", include_str!("../shaders/compose_layers.wgsl")),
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
