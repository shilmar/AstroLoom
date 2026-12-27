//! Minimal WGSL `// #if` specialization preprocessor and 6-slot LRU pipeline cache
//! for `compose_layers.wgsl` (strips inactive mask/luma/top/LUT/Blend-If branches on iGPUs).

use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use wgpu::{ComputePipeline, ComputePipelineDescriptor, Device, PipelineLayout, ShaderModuleDescriptor, ShaderSource};

pub(super) const COMPOSE_WGSL_SRC: &str = include_str!("../shaders/compose_layers.wgsl");

const LRU_CAPACITY: usize = 6;

pub(super) const FLAG_MASK: u8 = 1 << 0;
pub(super) const FLAG_LUMA: u8 = 1 << 1;
pub(super) const FLAG_TOP: u8 = 1 << 2;
pub(super) const FLAG_LUT: u8 = 1 << 3;
pub(super) const FLAG_BIF: u8 = 1 << 4;
pub(super) const ALL_FLAGS: u8 = FLAG_MASK | FLAG_LUMA | FLAG_TOP | FLAG_LUT | FLAG_BIF;

#[inline]
pub(super) fn compose_variant_key(
    has_mask: bool,
    has_luma: bool,
    has_top: bool,
    has_lut: bool,
    has_bif: bool,
) -> u8 {
    (u8::from(has_mask) * FLAG_MASK)
        | (u8::from(has_luma) * FLAG_LUMA)
        | (u8::from(has_top) * FLAG_TOP)
        | (u8::from(has_lut) * FLAG_LUT)
        | (u8::from(has_bif) * FLAG_BIF)
}

fn defines_for_key(key: u8) -> [(&'static str, bool); 5] {
    [
        ("HAS_MASK", (key & FLAG_MASK) != 0),
        ("HAS_LUMA", (key & FLAG_LUMA) != 0),
        ("HAS_TOP", (key & FLAG_TOP) != 0),
        ("HAS_LUT", (key & FLAG_LUT) != 0),
        ("HAS_BIF", (key & FLAG_BIF) != 0),
    ]
}

/// Evaluates `// #if NAME`, `// #else`, and `// #endif` directives in WGSL source.
pub(super) fn preprocess_wgsl(src: &str, defines: &[(&str, bool)]) -> String {
    let mut out = String::with_capacity(src.len());
    // Each stack entry: (parent_active, branch_cond, in_else)
    let mut stack: Vec<(bool, bool, bool)> = Vec::new();
    let mut active = true;

    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("// #if ") {
            let name = rest.trim();
            let cond = defines.iter().find(|&&(k, _)| k == name).map_or(false, |&(_, v)| v);
            let parent_active = active;
            stack.push((parent_active, cond, false));
            active = parent_active && cond;
            continue;
        }
        if trimmed == "// #else" {
            if let Some(top) = stack.last_mut() {
                if !top.2 {
                    top.2 = true;
                    active = top.0 && !top.1;
                }
            }
            continue;
        }
        if trimmed == "// #endif" {
            if let Some((parent_active, _, _)) = stack.pop() {
                active = parent_active;
            }
            continue;
        }
        if active {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

struct SpecCacheState {
    lru: VecDeque<(u8, Arc<ComputePipeline>)>,
    in_flight: HashSet<u8>,
    failed: HashSet<u8>,
    active_threads: usize,
}

pub(super) struct SpecializedComposeCache {
    device: Arc<Device>,
    layout: Arc<PipelineLayout>,
    fallback: Arc<ComputePipeline>,
    state: Arc<Mutex<SpecCacheState>>,
}

impl SpecializedComposeCache {
    pub(super) fn new(
        device: Arc<Device>,
        layout: Arc<PipelineLayout>,
        fallback: Arc<ComputePipeline>,
    ) -> Self {
        Self {
            device,
            layout,
            fallback,
            state: Arc::new(Mutex::new(SpecCacheState {
                lru: VecDeque::with_capacity(LRU_CAPACITY),
                in_flight: HashSet::new(),
                failed: HashSet::new(),
                active_threads: 0,
            })),
        }
    }

    fn compile_variant(
        device: &Device,
        layout: &PipelineLayout,
        key: u8,
    ) -> Result<Arc<ComputePipeline>, String> {
        let defs = defines_for_key(key);
        let src = preprocess_wgsl(COMPOSE_WGSL_SRC, &defs);
        let label = format!("compose_layer_v{key:02x}");
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some(&label),
            source: ShaderSource::Wgsl(src.into()),
        });
        let pipe = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(&label),
            layout: Some(layout),
            module: &module,
            entry_point: Some("compose_layer_fused"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Arc::new(pipe))
    }

    /// Returns a specialized cached pipeline if ready; otherwise returns the full fallback
    /// immediately (0 ms stall) and compiles the variant asynchronously on a background thread.
    pub(super) fn get_or_schedule(&self, key: u8) -> Arc<ComputePipeline> {
        if key == ALL_FLAGS {
            return Arc::clone(&self.fallback);
        }
        let mut st = self.state.lock().unwrap();
        if let Some(pos) = st.lru.iter().position(|(k, _)| *k == key) {
            let entry = st.lru.remove(pos).unwrap();
            let pipe = Arc::clone(&entry.1);
            st.lru.push_back(entry);
            return pipe;
        }
        if !st.in_flight.contains(&key) && !st.failed.contains(&key) && st.active_threads == 0 {
            st.in_flight.insert(key);
            st.active_threads += 1;
            let device = Arc::clone(&self.device);
            let layout = Arc::clone(&self.layout);
            let state = Arc::clone(&self.state);
            let _ = std::thread::Builder::new()
                .name(format!("wgsl-spec-{key:02x}"))
                .spawn(move || {
                    let compiled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        Self::compile_variant(&device, &layout, key)
                    }));
                    let mut guard = state.lock().unwrap();
                    guard.in_flight.remove(&key);
                    guard.active_threads = guard.active_threads.saturating_sub(1);
                    match compiled {
                        Ok(Ok(pipe)) => {
                            if let Some(pos) = guard.lru.iter().position(|(k, _)| *k == key) {
                                guard.lru.remove(pos);
                            }
                            while guard.lru.len() >= LRU_CAPACITY {
                                guard.lru.pop_front();
                            }
                            guard.lru.push_back((key, pipe));
                        }
                        _ => {
                            guard.failed.insert(key);
                        }
                    }
                });
        }
        Arc::clone(&self.fallback)
    }

    #[cfg(test)]
    pub(super) fn compile_and_insert_sync(&self, key: u8) -> Result<Arc<ComputePipeline>, String> {
        if key == ALL_FLAGS {
            return Ok(Arc::clone(&self.fallback));
        }
        let pipe = Self::compile_variant(&self.device, &self.layout, key)?;
        let mut guard = self.state.lock().unwrap();
        if let Some(pos) = guard.lru.iter().position(|(k, _)| *k == key) {
            guard.lru.remove(pos);
        }
        while guard.lru.len() >= LRU_CAPACITY {
            guard.lru.pop_front();
        }
        guard.lru.push_back((key, Arc::clone(&pipe)));
        Ok(pipe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_32_compose_layer_variants_parse_and_validate() {
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        );
        for key in 0..=ALL_FLAGS {
            let defs = defines_for_key(key);
            let src = preprocess_wgsl(COMPOSE_WGSL_SRC, &defs);
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for variant 0x{key:02x}:\n{}", e.emit_to_string(&src)));
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for variant 0x{key:02x}: {e:?}"));
        }
    }

    #[test]
    fn preprocessor_strips_disabled_blocks_cleanly() {
        let src = preprocess_wgsl(COMPOSE_WGSL_SRC, &defines_for_key(0));
        assert!(!src.contains("mask_2d[p]"));
        assert!(!src.contains("top_rgb[i]"));
        assert!(!src.contains("eval_lut_linear(fv.x"));
        assert!(!src.contains("range_ramp(vu"));
        assert!(src.contains("fn compose_layer_fused"));
    }

    #[test]
    fn specialized_variant_compiles_on_gpu_if_adapter_available() {
        let Ok(engine) = super::super::ComputeEngine::new(None, 256 * 1024 * 1024) else {
            return;
        };
        let key = compose_variant_key(false, false, false, false, false);
        let pipe = engine.compose_spec.compile_and_insert_sync(key).expect("variant 0x00 compile");
        let cached = engine.compose_spec.get_or_schedule(key);
        assert!(Arc::ptr_eq(&pipe, &cached));
    }
}
