struct ToneParams {
    w: u32,
    h: u32,
    has_mask: u32,
    flags: u32,
    lut_a_len: u32,
    ghs_luma_mode: u32,
    has_hue_lut: u32,
    has_luma_lut: u32,
    gnd_ev_mul: f32,
    gnd_sh: f32,
    gnd_bp: f32,
    contrast_starless: f32,
    contrast_global: f32,
    use_q_pivot: u32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: ToneParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(3) var<storage, read> lut_a: array<f32>;
@group(0) @binding(4) var<storage, read> lut_b: array<f32>;
@group(0) @binding(5) var<storage, read> lut_c: array<f32>;
@group(0) @binding(6) var<storage, read> q_u32: array<u32>;
@group(0) @binding(7) var<storage, read_write> dst_rgb: array<f32>;

fn eval_lut_linear_a(val: f32, len: u32) -> f32 {
    let max_idx = f32(len - 1u);
    let fidx = clamp(val, 0.0, 1.0) * max_idx;
    let lo = min(u32(floor(fidx)), len - 1u);
    let hi = min(lo + 1u, len - 1u);
    let frac = fidx - f32(lo);
    let v0 = lut_a[lo];
    return v0 + (lut_a[hi] - v0) * frac;
}

fn adjust_contrast_val(x: f32, contrast: f32, pivot: f32) -> f32 {
    if (abs(contrast) < 1e-4) {
        return x;
    }
    if (contrast > 0.0) {
        let k = 1.0 + (contrast * 9.0);
        let sig = 1.0 / (1.0 + exp(-k * (x - pivot)));
        let sig_0 = 1.0 / (1.0 + exp(k * pivot));
        let sig_1 = 1.0 / (1.0 + exp(-k * (1.0 - pivot)));
        let norm_s = (sig - sig_0) / max(1e-7, sig_1 - sig_0);
        return (1.0 - contrast) * x + contrast * norm_s;
    }
    let factor = 1.0 + (contrast * 0.5);
    return pivot + (x - pivot) * factor;
}

fn rgb_to_hue(r: f32, g: f32, b: f32) -> f32 {
    let v = max(r, max(g, b));
    let min_c = min(r, min(g, b));
    let c = v - min_c;
    if (v <= 1e-7 || c <= 1e-7) {
        return 0.0;
    }
    var h: f32 = 0.0;
    if (abs(v - r) < 1e-7) {
        h = 60.0 * (g - b) / c;
    } else if (abs(v - g) < 1e-7) {
        h = 120.0 + 60.0 * (b - r) / c;
    } else {
        h = 240.0 + 60.0 * (r - g) / c;
    }
    if (h < 0.0) {
        h = h + 360.0;
    } else if (h >= 360.0) {
        h = h - 360.0;
    }
    return h;
}

@compute @workgroup_size(16, 16, 1)
fn ground_tone(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;
    let r0 = src_rgb[i];
    let g0 = src_rgb[i + 1u];
    let b0 = src_rgb[i + 2u];
    if (params.has_mask == 0u) {
        dst_rgb[i] = r0;
        dst_rgb[i + 1u] = g0;
        dst_rgb[i + 2u] = b0;
        return;
    }
    let m = clamp(mask_buf[p], 0.0, 1.0);
    let inv_m = 1.0 - m;
    if (inv_m <= 1e-6) {
        dst_rgb[i] = r0;
        dst_rgb[i + 1u] = g0;
        dst_rgb[i + 2u] = b0;
        return;
    }
    var pr = r0 * params.gnd_ev_mul;
    var pg = g0 * params.gnd_ev_mul;
    var pb = b0 * params.gnd_ev_mul;
    if (params.gnd_sh > 1e-4) {
        let lr = 1.0 - clamp(pr, 0.0, 1.0);
        let lg = 1.0 - clamp(pg, 0.0, 1.0);
        let lb = 1.0 - clamp(pb, 0.0, 1.0);
        pr = pr * (1.0 + params.gnd_sh * lr * lr);
        pg = pg * (1.0 + params.gnd_sh * lg * lg);
        pb = pb * (1.0 + params.gnd_sh * lb * lb);
    }
    if (abs(params.gnd_bp) > 1e-4) {
        if (params.gnd_bp < 0.0) {
            pr = clamp(pr - params.gnd_bp, 0.0, 1.0);
            pg = clamp(pg - params.gnd_bp, 0.0, 1.0);
            pb = clamp(pb - params.gnd_bp, 0.0, 1.0);
        } else {
            let denom = max(1e-4, 1.0 - params.gnd_bp);
            pr = clamp((pr - params.gnd_bp) / denom, 0.0, 1.0);
            pg = clamp((pg - params.gnd_bp) / denom, 0.0, 1.0);
            pb = clamp((pb - params.gnd_bp) / denom, 0.0, 1.0);
        }
    }
    dst_rgb[i] = clamp(pr * inv_m + r0 * m, 0.0, 1.0);
    dst_rgb[i + 1u] = clamp(pg * inv_m + g0 * m, 0.0, 1.0);
    dst_rgb[i + 2u] = clamp(pb * inv_m + b0 * m, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn ghs_stretch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;
    let r = src_rgb[i];
    let g = src_rgb[i + 1u];
    let b = src_rgb[i + 2u];
    if (params.ghs_luma_mode != 0u) {
        let lum = clamp(0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0, 1.0);
        let lum_s = eval_lut_linear_a(lum, params.lut_a_len);
        let ratio = (lum_s + 1e-6) / (lum + 1e-6);
        dst_rgb[i] = clamp(r * ratio, 0.0, 1.0);
        dst_rgb[i + 1u] = clamp(g * ratio, 0.0, 1.0);
        dst_rgb[i + 2u] = clamp(b * ratio, 0.0, 1.0);
    } else {
        dst_rgb[i] = eval_lut_linear_a(r, params.lut_a_len);
        dst_rgb[i + 1u] = eval_lut_linear_a(g, params.lut_a_len);
        dst_rgb[i + 2u] = eval_lut_linear_a(b, params.lut_a_len);
    }
}

@compute @workgroup_size(16, 16, 1)
fn curves_and_contrast(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;
    var r = src_rgb[i];
    var g = src_rgb[i + 1u];
    var b = src_rgb[i + 2u];
    let has_m = params.has_mask != 0u;
    var m: f32 = 1.0;
    if (has_m) {
        m = clamp(mask_buf[p], 0.0, 1.0);
    }

    let curve_scope = (params.flags >> 1u) & 3u;
    var cm: f32 = 1.0;
    if (has_m && curve_scope == 1u) {
        cm = m;
    } else if (has_m && curve_scope == 2u) {
        cm = 1.0 - m;
    }
    let has_cm = has_m && (curve_scope != 0u);

    // 1. RGB curve LUT (interpolated f32), scoped by curve_scope (0=global, 1=sky, 2=ground)
    if ((params.flags & 1u) != 0u) {
        let cr = eval_lut_linear_a(r, params.lut_a_len);
        let cg = eval_lut_linear_a(g, params.lut_a_len);
        let cb = eval_lut_linear_a(b, params.lut_a_len);
        if (has_cm) {
            r = r * (1.0 - cm) + cr * cm;
            g = g * (1.0 - cm) + cg * cm;
            b = b * (1.0 - cm) + cb * cm;
        } else {
            r = cr;
            g = cg;
            b = cb;
        }
    }

    // 2. Hue vs Sat and Luma vs Sat 256-entry curves (luminance-preserving + linear interp)
    if (params.has_hue_lut != 0u || params.has_luma_lut != 0u) {
        let v = max(r, max(g, b));
        let min_c = min(r, min(g, b));
        let chroma = v - min_c;
        if (v > 1e-7 && chroma > 1e-7) {
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            var mult: f32 = 1.0;
            if (params.has_hue_lut != 0u) {
                let hue = rgb_to_hue(r, g, b);
                let hf = clamp((hue / 360.0) * 255.0, 0.0, 255.0);
                let h_lo = min(255u, u32(floor(hf)));
                let h_hi = min(255u, h_lo + 1u);
                let h_frac = hf - f32(h_lo);
                let h_val = lut_b[h_lo] + (lut_b[h_hi] - lut_b[h_lo]) * h_frac;
                mult = mult * (h_val * 2.0);
            }
            if (params.has_luma_lut != 0u) {
                let lf = clamp(luma * 255.0, 0.0, 255.0);
                let l_lo = min(255u, u32(floor(lf)));
                let l_hi = min(255u, l_lo + 1u);
                let l_frac = lf - f32(l_lo);
                let l_val = lut_c[l_lo] + (lut_c[l_hi] - lut_c[l_lo]) * l_frac;
                mult = mult * (l_val * 2.0);
            }
            var hr = clamp(luma + (r - luma) * mult, 0.0, 1.0);
            var hg = clamp(luma + (g - luma) * mult, 0.0, 1.0);
            var hb = clamp(luma + (b - luma) * mult, 0.0, 1.0);
            if (has_cm) {
                hr = hr * cm + r * (1.0 - cm);
                hg = hg * cm + g * (1.0 - cm);
                hb = hb * cm + b * (1.0 - cm);
            }
            r = hr;
            g = hg;
            b = hb;
        }
    }

    // 3. Starless contrast (pivot from sky median)
    if (abs(params.contrast_starless) > 1e-4) {
        var pivot_raw: f32 = 0.20;
        if (params.use_q_pivot != 0u) {
            pivot_raw = bitcast<f32>(q_u32[4097u]);
        }
        let pivot = clamp(pivot_raw, 0.10, 0.70);
        let sr = clamp(adjust_contrast_val(r, params.contrast_starless, pivot), 0.0, 1.0);
        let sg = clamp(adjust_contrast_val(g, params.contrast_starless, pivot), 0.0, 1.0);
        let sb = clamp(adjust_contrast_val(b, params.contrast_starless, pivot), 0.0, 1.0);
        if (has_m) {
            r = sr * m + r * (1.0 - m);
            g = sg * m + g * (1.0 - m);
            b = sb * m + b * (1.0 - m);
        } else {
            r = sr;
            g = sg;
            b = sb;
        }
    }

    // 4. Global contrast (fixed safe pivot 0.35)
    if (abs(params.contrast_global) > 1e-4) {
        r = clamp(adjust_contrast_val(r, params.contrast_global, 0.35), 0.0, 1.0);
        g = clamp(adjust_contrast_val(g, params.contrast_global, 0.35), 0.0, 1.0);
        b = clamp(adjust_contrast_val(b, params.contrast_global, 0.35), 0.0, 1.0);
    }

    dst_rgb[i] = r;
    dst_rgb[i + 1u] = g;
    dst_rgb[i + 2u] = b;
}
