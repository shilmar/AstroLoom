//! Paged GPU Surface (`Rgba32Float` `wgpu::Texture` pages with LRU budget) and
//! chunked spatial region helpers so 60–120+ MP images never hit `max_storage_buffer_binding_size`.

use std::collections::{HashMap, VecDeque};
use wgpu::{
    Device, Extent3d, ImageCopyTexture, ImageDataLayout, Origin3d, Queue, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};

use super::kernels::ResidentChainParams;

pub const DEFAULT_PAGE_SIZE: usize = 1024;
/// Bytes per pixel in `TextureFormat::Rgba32Float` (R, G, B, sky_mask).
pub const RGBA32F_BPP: usize = 16;

#[derive(Clone, Debug, Default)]
pub struct PagingStats {
    pub page_uploads: u64,
    pub page_evictions: u64,
    pub resident_pages: usize,
    pub resident_bytes: u64,
}

/// Manages `Rgba32Float` `wgpu::Texture` pages (`page_size x page_size`) in VRAM with LRU eviction.
/// Alpha stores the optional `sky_mask` (or `1.0` when absent), keeping RGB + mask unified at full f32 precision.
pub struct PagedGpuSurface {
    pub h: usize,
    pub w: usize,
    pub page_size: usize,
    pub grid_x: usize,
    pub grid_y: usize,
    pub has_mask: bool,
    budget_bytes: u64,
    pages: HashMap<(usize, usize), (Texture, u64)>,
    lru: VecDeque<(usize, usize)>,
    resident_bytes: u64,
    pub stats: PagingStats,
}

impl PagedGpuSurface {
    pub fn new(h: usize, w: usize, has_mask: bool, page_size: usize, budget_bytes: u64) -> Self {
        let ps = page_size.clamp(256, 2048);
        let grid_x = (w + ps - 1) / ps;
        let grid_y = (h + ps - 1) / ps;
        Self {
            h,
            w,
            page_size: ps,
            grid_x,
            grid_y,
            has_mask,
            budget_bytes: budget_bytes.max(64 * 1024 * 1024),
            pages: HashMap::new(),
            lru: VecDeque::new(),
            resident_bytes: 0,
            stats: PagingStats::default(),
        }
    }

    /// Uploads a single page `(py, px)` into a `TextureFormat::Rgba32Float` GPU texture,
    /// evicting LRU pages if needed to stay within `budget_bytes`.
    pub fn ensure_page_rgba32f(
        &mut self,
        device: &Device,
        queue: &Queue,
        src_rgb: &[f32],
        src_mask: Option<&[f32]>,
        px: usize,
        py: usize,
    ) {
        let key = (py, px);
        if self.pages.contains_key(&key) {
            if let Some(pos) = self.lru.iter().position(|k| *k == key) {
                self.lru.remove(pos);
            }
            self.lru.push_back(key);
            return;
        }

        let x0 = px * self.page_size;
        let y0 = py * self.page_size;
        let pw = (self.w - x0).min(self.page_size);
        let ph = (self.h - y0).min(self.page_size);
        // wgpu requires bytes_per_row to be a multiple of 256 bytes (16 pixels * 16 Bpp = 256 B).
        let aligned_w = pw.next_multiple_of(16);
        let bytes_per_row = (aligned_w * RGBA32F_BPP) as u32;
        let tex_bytes = (pw * ph * RGBA32F_BPP) as u64;

        while self.resident_bytes + tex_bytes > self.budget_bytes {
            if let Some(old_key) = self.lru.pop_front() {
                if let Some((old_tex, old_bytes)) = self.pages.remove(&old_key) {
                    old_tex.destroy();
                    self.resident_bytes = self.resident_bytes.saturating_sub(old_bytes);
                    self.stats.page_evictions += 1;
                }
            } else {
                break;
            }
        }

        let tex = device.create_texture(&TextureDescriptor {
            label: Some("paged_rgba32f"),
            size: Extent3d {
                width: pw as u32,
                height: ph as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba32Float,
            usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let mut staging = vec![0.0f32; ph * aligned_w * 4];
        for row in 0..ph {
            let sy = y0 + row;
            let dst_off = row * aligned_w * 4;
            let src_rgb_row = (sy * self.w + x0) * 3;
            let src_m_row = sy * self.w + x0;
            for col in 0..pw {
                let di = dst_off + col * 4;
                let si = src_rgb_row + col * 3;
                staging[di] = src_rgb[si];
                staging[di + 1] = src_rgb[si + 1];
                staging[di + 2] = src_rgb[si + 2];
                staging[di + 3] = match src_mask {
                    Some(m) => m[src_m_row + col],
                    None => 1.0,
                };
            }
        }

        queue.write_texture(
            ImageCopyTexture {
                texture: &tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            bytemuck::cast_slice(&staging),
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(ph as u32),
            },
            Extent3d {
                width: pw as u32,
                height: ph as u32,
                depth_or_array_layers: 1,
            },
        );

        self.pages.insert(key, (tex, tex_bytes));
        self.lru.push_back(key);
        self.resident_bytes += tex_bytes;
        self.stats.page_uploads += 1;
        self.stats.resident_pages = self.pages.len();
        self.stats.resident_bytes = self.resident_bytes;
    }

    pub fn destroy_all(&mut self) {
        for (_, (tex, _)) in self.pages.drain() {
            tex.destroy();
        }
        self.lru.clear();
        self.resident_bytes = 0;
        self.stats.resident_pages = 0;
        self.stats.resident_bytes = 0;
    }
}

impl Drop for PagedGpuSurface {
    fn drop(&mut self) {
        self.destroy_all();
    }
}

/// Computes minimal symmetric halo padding (0..128 px) for seamless GPU chunked execution.
pub fn compute_chunk_pad_margin(p: &ResidentChainParams<'_>) -> usize {
    let mut pad = 0usize;
    if p.orton_strength > 1e-4 {
        let r = (p.orton_radius * 2.0).round() as usize;
        pad = pad.max(r.clamp(48, 128));
    }
    if p.star_diff_strength > 1e-4 {
        let r = (p.star_diff_radius * 2.0).round() as usize;
        pad = pad.max(r.clamp(48, 128));
    }
    if p.clarity_log.abs() >= 1e-4 || p.texture_log.abs() >= 1e-4 {
        pad = pad.max(96);
    }
    if p.atrous_structure.abs() > 1e-4 || p.atrous_bg > 1e-4 {
        pad = pad.max((32 * p.atrous_step_scale.max(1)).min(96));
    }
    if p.clarity_strength.abs() > 1e-4 {
        pad = pad.max(64);
    }
    if p.sharp_amount > 1e-4 || p.sharp_mask_preview {
        let r = (3.0 * p.sharp_radius * p.fit_scale.max(1.0)).round() as usize;
        pad = pad.max(r.clamp(16, 96));
    }
    pad
}

/// Extracts a contiguous padded RGB (and optional 2D mask) chunk from a full-res CPU slice.
pub fn extract_padded_chunk(
    src_rgb: &[f32],
    src_mask: Option<&[f32]>,
    full_h: usize,
    full_w: usize,
    px1: usize,
    py1: usize,
    px2: usize,
    py2: usize,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let cw = px2.saturating_sub(px1);
    let ch = py2.saturating_sub(py1);
    if full_h == 0 || full_w == 0 || cw == 0 || ch == 0 {
        return (Vec::new(), src_mask.map(|_| Vec::new()));
    }
    let mut rgb_out = vec![0.0f32; ch * cw * 3];
    for row in 0..ch {
        let sy = (py1 + row).min(full_h - 1);
        let src_off = (sy * full_w + px1) * 3;
        let dst_off = row * cw * 3;
        rgb_out[dst_off..dst_off + cw * 3].copy_from_slice(&src_rgb[src_off..src_off + cw * 3]);
    }
    let mask_out = src_mask.map(|m| {
        let mut mo = vec![0.0f32; ch * cw];
        for row in 0..ch {
            let sy = (py1 + row).min(full_h - 1);
            let src_off = sy * full_w + px1;
            let dst_off = row * cw;
            mo[dst_off..dst_off + cw].copy_from_slice(&m[src_off..src_off + cw]);
        }
        mo
    });
    (rgb_out, mask_out)
}

/// Copies the inner unpadded chunk region back into the full-res output buffer.
#[allow(clippy::too_many_arguments)]
pub fn write_chunk_interior(
    dst_rgb: &mut [f32],
    chunk_rgb: &[f32],
    full_w: usize,
    chunk_w: usize,
    ix1: usize,
    iy1: usize,
    ix2: usize,
    iy2: usize,
    ox1: usize,
    oy1: usize,
) {
    let copy_w = ix2 - ix1;
    let copy_h = iy2 - iy1;
    for row in 0..copy_h {
        let dst_off = ((iy1 + row) * full_w + ix1) * 3;
        let src_off = ((oy1 + row) * chunk_w + ox1) * 3;
        dst_rgb[dst_off..dst_off + copy_w * 3]
            .copy_from_slice(&chunk_rgb[src_off..src_off + copy_w * 3]);
    }
}

/// Builds a downsampled RGB (and optional 2D mask) proxy (`max_dim <= target_max`) for global stats.
pub fn downsample_for_global_proxy(
    src_rgb: &[f32],
    src_mask: Option<&[f32]>,
    h: usize,
    w: usize,
    target_max: usize,
) -> (Vec<f32>, Option<Vec<f32>>, usize, usize) {
    if h == 0 || w == 0 {
        return (Vec::new(), src_mask.map(|_| Vec::new()), h, w);
    }
    let max_d = h.max(w);
    if max_d <= target_max {
        return (src_rgb.to_vec(), src_mask.map(|m| m.to_vec()), h, w);
    }
    let scale = (target_max as f32) / (max_d as f32);
    let dh = ((h as f32) * scale).round().max(32.0) as usize;
    let dw = ((w as f32) * scale).round().max(32.0) as usize;
    let sy_step = (h as f32) / (dh as f32);
    let sx_step = (w as f32) / (dw as f32);

    let mut out_rgb = vec![0.0f32; dh * dw * 3];
    for dy in 0..dh {
        let sy = (((dy as f32 + 0.5) * sy_step) as usize).min(h - 1);
        for dx in 0..dw {
            let sx = (((dx as f32 + 0.5) * sx_step) as usize).min(w - 1);
            let si = (sy * w + sx) * 3;
            let di = (dy * dw + dx) * 3;
            out_rgb[di] = src_rgb[si];
            out_rgb[di + 1] = src_rgb[si + 1];
            out_rgb[di + 2] = src_rgb[si + 2];
        }
    }
    let out_mask = src_mask.map(|m| {
        let mut om = vec![0.0f32; dh * dw];
        for dy in 0..dh {
            let sy = (((dy as f32 + 0.5) * sy_step) as usize).min(h - 1);
            for dx in 0..dw {
                let sx = (((dx as f32 + 0.5) * sx_step) as usize).min(w - 1);
                om[dy * dw + dx] = m[sy * w + sx];
            }
        }
        om
    });
    (out_rgb, out_mask, dh, dw)
}
