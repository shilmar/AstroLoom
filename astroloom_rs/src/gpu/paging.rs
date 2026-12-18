//! Chunked spatial region helpers so 60–120+ MP images never hit `max_storage_buffer_binding_size`.

use super::kernels::ResidentChainParams;

#[derive(Clone, Debug, Default)]
pub struct PagingStats {
    pub page_uploads: u64,
    pub page_evictions: u64,
    pub resident_pages: usize,
    pub resident_bytes: u64,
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
