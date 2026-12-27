//! VRAM Prefix Reuse Cache for `WgpuSessionRs`.
//! Caches full 32-bit float intermediate checkpoints (`Stage0: Linear/Proxy`,
//! `Stage1: Stretched/Toned/Curved`, `Stage2: Pre-Detail Orton/StarDiff`) so scrubbing
//! late sliders (USM, Wavelets, Guided Clarity/Texture) skips all upstream GPU stages.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use super::kernels::ResidentChainParams;
use super::vram_pool::PooledBuffer;

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub struct PrefixKey {
    pub image_id: u64,
    pub stage: u8,
    pub sig: u64,
}

#[derive(Clone, Debug, Default)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub stage0_hits: u64,
    pub stage1_hits: u64,
    pub stage2_hits: u64,
    pub cached_entries: usize,
    pub cached_bytes: u64,
    pub evictions: u64,
}

struct PrefixEntry {
    buf: Arc<PooledBuffer>,
    bytes: u64,
}

pub struct PrefixCache {
    entries: HashMap<PrefixKey, PrefixEntry>,
    lru: VecDeque<PrefixKey>,
    cached_bytes: u64,
    budget_bytes: u64,
    pub stats: PrefixCacheStats,
}

#[inline]
fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x100000001b3)
}

#[inline]
fn mix_f32(h: u64, v: f32) -> u64 {
    // Normalize -0.0 to +0.0 so bit hashes match cleanly
    let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
    fnv_mix(h, bits as u64)
}

fn mix_f32_slice(mut h: u64, s: Option<&[f32]>) -> u64 {
    match s {
        None => fnv_mix(h, 0),
        Some(slice) => {
            h = fnv_mix(h, (slice.len() as u64).wrapping_add(1));
            for &v in slice {
                h = mix_f32(h, v);
            }
            h
        }
    }
}

/// Computes deterministic stage signature tuple `(sig_stage0, sig_stage1, sig_stage2)`.
pub fn compute_prefix_sigs(image_id: u64, p: &ResidentChainParams<'_>) -> (u64, u64, u64) {
    let mut s0 = 0xcbf29ce484222325u64;
    s0 = fnv_mix(s0, image_id);
    s0 = mix_f32(s0, p.pcc_kr);
    s0 = mix_f32(s0, p.pcc_kb);
    if let Some(bg) = p.pcc_bg {
        s0 = fnv_mix(s0, 1);
        s0 = mix_f32(s0, bg[0]);
        s0 = mix_f32(s0, bg[1]);
        s0 = mix_f32(s0, bg[2]);
    }
    s0 = mix_f32(s0, p.temp_val);
    s0 = mix_f32(s0, p.tint_val);
    s0 = mix_f32(s0, p.scnr_amount);
    s0 = mix_f32(s0, p.unpurple_amount);
    s0 = mix_f32(s0, p.sat_sky);
    s0 = mix_f32(s0, p.sat_gnd);
    s0 = mix_f32(s0, p.vibrance);

    let mut s1 = fnv_mix(s0, 0x51a9e1);
    s1 = mix_f32(s1, p.gnd_ev);
    s1 = mix_f32(s1, p.gnd_sh);
    s1 = mix_f32(s1, p.gnd_bp);
    s1 = fnv_mix(s1, u64::from(p.use_ghs));
    s1 = fnv_mix(s1, u64::from(p.ghs_luma_mode));
    s1 = match p.ghs_sig {
        Some(sig) => fnv_mix(fnv_mix(s1, 0x9e3779b97f4a7c15), sig),
        None => mix_f32_slice(s1, p.ghs_lut),
    };
    s1 = mix_f32(s1, p.black_point);
    s1 = mix_f32(s1, p.midtone);
    s1 = mix_f32(s1, p.highlight_protection);
    s1 = mix_f32_slice(s1, p.curve_rgb_lut);
    s1 = mix_f32_slice(s1, p.curve_hue_lut);
    s1 = mix_f32_slice(s1, p.curve_luma_lut);
    s1 = fnv_mix(s1, p.curve_scope as u64);
    s1 = mix_f32(s1, p.contrast_starless);
    s1 = mix_f32(s1, p.contrast_global);

    let mut s2 = fnv_mix(s1, 0x51a9e2);
    s2 = mix_f32(s2, p.clarity_strength);
    s2 = mix_f32(s2, p.orton_strength);
    s2 = mix_f32(s2, p.orton_radius);
    s2 = mix_f32(s2, p.orton_threshold);
    s2 = mix_f32(s2, p.orton_tint[0]);
    s2 = mix_f32(s2, p.orton_tint[1]);
    s2 = mix_f32(s2, p.orton_tint[2]);
    s2 = fnv_mix(s2, p.orton_blend_mode as u64);
    s2 = mix_f32(s2, p.star_diff_strength);
    s2 = mix_f32(s2, p.star_diff_radius);
    s2 = mix_f32(s2, p.star_diff_threshold);
    s2 = mix_f32(s2, p.star_diff_color);
    s2 = fnv_mix(s2, p.star_diff_mode as u64);
    s2 = fnv_mix(s2, p.ref_min_dim.unwrap_or(0) as u64);

    (s0, s1, s2)
}

impl PrefixCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            cached_bytes: 0,
            budget_bytes: budget_bytes.max(64 * 1024 * 1024),
            stats: PrefixCacheStats::default(),
        }
    }

    pub fn set_budget(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes.max(64 * 1024 * 1024);
        self.evict_to_budget(0);
    }

    pub fn lookup_deepest(
        &mut self,
        image_id: u64,
        sigs: (u64, u64, u64),
    ) -> Option<(u8, Arc<PooledBuffer>)> {
        let candidates = [
            (2u8, sigs.2),
            (1u8, sigs.1),
            (0u8, sigs.0),
        ];
        for (stage, sig) in candidates {
            let key = PrefixKey { image_id, stage, sig };
            if let Some(entry) = self.entries.get(&key) {
                let buf = Arc::clone(&entry.buf);
                if let Some(pos) = self.lru.iter().position(|k| *k == key) {
                    self.lru.remove(pos);
                }
                self.lru.push_back(key);
                self.stats.hits += 1;
                match stage {
                    0 => self.stats.stage0_hits += 1,
                    1 => self.stats.stage1_hits += 1,
                    _ => self.stats.stage2_hits += 1,
                }
                return Some((stage, buf));
            }
        }
        self.stats.misses += 1;
        None
    }

    pub fn insert(&mut self, image_id: u64, stage: u8, sig: u64, buf: Arc<PooledBuffer>, bytes: u64) {
        if bytes > self.budget_bytes {
            return;
        }
        // Keep only one active checkpoint per (image_id, stage) to bound VRAM strictly
        let stale_keys: Vec<PrefixKey> = self
            .entries
            .keys()
            .copied()
            .filter(|k| k.image_id == image_id && k.stage == stage)
            .collect();
        for sk in stale_keys {
            self.remove_key(&sk);
        }

        self.evict_to_budget(bytes);

        let key = PrefixKey { image_id, stage, sig };
        self.entries.insert(key, PrefixEntry { buf, bytes });
        self.lru.push_back(key);
        self.cached_bytes += bytes;
        self.stats.cached_entries = self.entries.len();
        self.stats.cached_bytes = self.cached_bytes;
    }

    pub fn invalidate_image(&mut self, image_id: u64) {
        let keys: Vec<PrefixKey> = self
            .entries
            .keys()
            .copied()
            .filter(|k| k.image_id == image_id)
            .collect();
        for k in keys {
            self.remove_key(&k);
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.cached_bytes = 0;
        self.stats.cached_entries = 0;
        self.stats.cached_bytes = 0;
    }

    fn remove_key(&mut self, key: &PrefixKey) {
        if let Some(old) = self.entries.remove(key) {
            self.cached_bytes = self.cached_bytes.saturating_sub(old.bytes);
            if let Some(pos) = self.lru.iter().position(|k| k == key) {
                self.lru.remove(pos);
            }
            self.stats.cached_entries = self.entries.len();
            self.stats.cached_bytes = self.cached_bytes;
        }
    }

    fn evict_to_budget(&mut self, incoming: u64) {
        while self.cached_bytes + incoming > self.budget_bytes {
            if let Some(old_key) = self.lru.pop_front() {
                if let Some(old) = self.entries.remove(&old_key) {
                    self.cached_bytes = self.cached_bytes.saturating_sub(old.bytes);
                    self.stats.evictions += 1;
                }
            } else {
                break;
            }
        }
        self.stats.cached_entries = self.entries.len();
        self.stats.cached_bytes = self.cached_bytes;
    }
}
