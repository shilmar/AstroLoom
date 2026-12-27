struct LayerComposeParams {
    w: u32,
    h: u32,
    has_mask: u32,
    has_top: u32,
    blend_mode: u32,
    lut_len: u32,
    has_bif: u32,
    bif_ch: u32,
    opacity: f32,
    g_r: f32,
    g_g: f32,
    g_b: f32,
    shadows: f32,
    highlights: f32,
    saturation: f32,
    vibrance: f32,
    u_sh_lo: f32,
    u_sh_f: f32,
    u_hi_hi: f32,
    u_hi_f: f32,
    t_sh_lo: f32,
    t_sh_f: f32,
    t_hi_hi: f32,
    t_hi_f: f32,
    luma_flags: u32,
    luma_min: f32,
    luma_max: f32,
    luma_feather: f32,
};

@group(0) @binding(0) var<uniform> lp: LayerComposeParams;
@group(0) @binding(1) var<storage, read> canvas: array<f32>;
@group(0) @binding(2) var<storage, read> top_rgb: array<f32>;
@group(0) @binding(3) var<storage, read> mask_2d: array<f32>;
@group(0) @binding(4) var<storage, read> curve_lut: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst_rgb: array<f32>;

fn eval_ch(c: vec3<f32>, ch: u32) -> f32 {
    if (ch == 1u) {
        return c.x;
    } else if (ch == 2u) {
        return c.y;
    } else if (ch == 3u) {
        return c.z;
    }
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn smooth_ramp(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn range_ramp(v: f32, sh_lo: f32, sh_f: f32, hi_hi: f32, hi_f: f32) -> f32 {
    var f_sh: f32 = 1.0;
    if (sh_lo > 1e-4 || sh_f > 1e-4) {
        if (sh_f <= 1e-5) {
            f_sh = select(0.0, 1.0, v >= sh_lo);
        } else {
            f_sh = smooth_ramp(sh_lo, sh_lo + sh_f, v);
        }
    }
    var f_hi: f32 = 1.0;
    if (hi_hi < 1.0 - 1e-4 || hi_f > 1e-4) {
        if (hi_f <= 1e-5) {
            f_hi = select(0.0, 1.0, v <= hi_hi);
        } else {
            f_hi = 1.0 - smooth_ramp(hi_hi - hi_f, hi_hi, v);
        }
    }
    return clamp(f_sh * f_hi, 0.0, 1.0);
}

fn eval_lut_linear(v: f32, n: u32) -> f32 {
    let max_idx = f32(n - 1u);
    let pos = clamp(v, 0.0, 1.0) * max_idx;
    let i0 = u32(floor(pos));
    let i1 = min(n - 1u, i0 + 1u);
    let frac = pos - f32(i0);
    return curve_lut[i0] * (1.0 - frac) + curve_lut[i1] * frac;
}

fn adjust_sat_vib(c: vec3<f32>, sat: f32, vib: f32) -> vec3<f32> {
    let max_c = max(c.x, max(c.y, c.z));
    let min_c = min(c.x, min(c.y, c.z));
    let delta = max_c - min_c;
    if (delta <= 1e-6 || max_c <= 1e-6) {
        return c;
    }
    let s_old = delta / max_c;
    var sat_mult = sat;
    if (abs(vib) > 1e-4) {
        if (vib > 0.0) {
            sat_mult = sat_mult * (1.0 + vib * (1.0 - s_old));
        } else {
            sat_mult = sat_mult * (1.0 + vib);
        }
    }
    let s_new = clamp(s_old * sat_mult, 0.0, 1.0);
    let ratio = s_new / s_old;
    return vec3<f32>(
        max_c - (max_c - c.x) * ratio,
        max_c - (max_c - c.y) * ratio,
        max_c - (max_c - c.z) * ratio,
    );
}

fn apply_blend(cv: vec3<f32>, fv: vec3<f32>, w: f32, mode: u32) -> vec3<f32> {
    let inv_w = 1.0 - w;
    if (mode == 1u) {
        // Screen
        let s = clamp(fv * w, vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(cv + s - cv * s, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 2u) {
        // Luminosity
        let l_base = 0.2126 * cv.x + 0.7152 * cv.y + 0.0722 * cv.z;
        let l_top = 0.2126 * fv.x + 0.7152 * fv.y + 0.0722 * fv.z;
        var col = cv + vec3<f32>(l_top - l_base);
        let n = min(col.x, min(col.y, col.z));
        let x = max(col.x, max(col.y, col.z));
        if (n < 0.0 && l_top != n) {
            let f = l_top / max(l_top - n, 1e-6);
            col = vec3<f32>(l_top) + (col - vec3<f32>(l_top)) * f;
        }
        if (x > 1.0 && x != l_top) {
            let f = (1.0 - l_top) / max(x - l_top, 1e-6);
            col = vec3<f32>(l_top) + (col - vec3<f32>(l_top)) * f;
        }
        return clamp(inv_w * cv + w * clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 3u) {
        // Soft Light
        let low = cv - (vec3<f32>(1.0) - 2.0 * fv) * cv * (vec3<f32>(1.0) - cv);
        let sq = sqrt(max(cv, vec3<f32>(0.0)));
        let high = cv + (2.0 * fv - vec3<f32>(1.0)) * (sq - cv);
        let d = clamp(select(high, low, fv <= vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(inv_w * cv + w * d, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 4u) {
        // Overlay
        let low = 2.0 * cv * fv;
        let high = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - cv) * (vec3<f32>(1.0) - fv);
        let d = clamp(select(high, low, cv <= vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(1.0));
        return clamp(inv_w * cv + w * d, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 5u) {
        // Multiply
        return clamp(inv_w * cv + w * (cv * fv), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // Normal
    return clamp(inv_w * cv + w * fv, vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16, 1)
fn compose_layer_fused(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lp.w || gid.y >= lp.h) {
        return;
    }
    let p = gid.y * lp.w + gid.x;
    let i = p * 3u;

    let cv = vec3<f32>(canvas[i], canvas[i + 1u], canvas[i + 2u]);
    var mv: f32 = 1.0;
// #if HAS_MASK
    if (lp.has_mask != 0u) {
        mv = mask_2d[p];
    }
// #endif
// #if HAS_LUMA
    if ((lp.luma_flags & 1u) != 0u) {
        let luma = 0.2126 * cv.x + 0.7152 * cv.y + 0.0722 * cv.z;
        let f = max(lp.luma_feather, 1e-4);
        let low_r = select(1.0, smooth_ramp(lp.luma_min - f, lp.luma_min, luma), lp.luma_min > 0.0);
        let high_r = select(1.0, 1.0 - smooth_ramp(lp.luma_max, lp.luma_max + f, luma), lp.luma_max < 1.0);
        var lm = clamp(low_r * high_r, 0.0, 1.0);
        if ((lp.luma_flags & 2u) != 0u) {
            lm = 1.0 - lm;
        }
        mv = mv * lm;
    }
// #endif
    let base_w = clamp(mv * lp.opacity, 0.0, 1.0);
    if (base_w <= 1e-6) {
        dst_rgb[i] = cv.x;
        dst_rgb[i + 1u] = cv.y;
        dst_rgb[i + 2u] = cv.z;
        return;
    }

    var fv = cv;
// #if HAS_TOP
    if (lp.has_top != 0u) {
        fv = vec3<f32>(top_rgb[i], top_rgb[i + 1u], top_rgb[i + 2u]);
    }
// #endif

    // 1. Saturation & Vibrance
    if (abs(lp.saturation - 1.0) > 1e-3 || abs(lp.vibrance) > 1e-3) {
        fv = adjust_sat_vib(fv, lp.saturation, lp.vibrance);
    }

    // 2. WB + Exposure gains
    fv = clamp(fv * vec3<f32>(lp.g_r, lp.g_g, lp.g_b), vec3<f32>(0.0), vec3<f32>(1.0));

    // 3. Shadows
    if (abs(lp.shadows) > 1e-3) {
        let lift = (vec3<f32>(1.0) - fv) * (vec3<f32>(1.0) - fv);
        fv = fv * (vec3<f32>(1.0) + lp.shadows * lift);
    }

    // 4. Highlights
    if (abs(lp.highlights) > 1e-3) {
        fv = fv + lp.highlights * (fv * fv) * 0.4;
    }
    fv = clamp(fv, vec3<f32>(0.0), vec3<f32>(1.0));

    // 5. Curve / Contrast LUT f32
// #if HAS_LUT
    if (lp.lut_len >= 2u) {
        fv = vec3<f32>(
            eval_lut_linear(fv.x, lp.lut_len),
            eval_lut_linear(fv.y, lp.lut_len),
            eval_lut_linear(fv.z, lp.lut_len),
        );
    }
// #endif

    // 6. Blend If
    var eff_w = base_w;
// #if HAS_BIF
    if (lp.has_bif != 0u) {
        let vu = eval_ch(cv, lp.bif_ch);
        let vt = eval_ch(fv, lp.bif_ch);
        let wu = range_ramp(vu, lp.u_sh_lo, lp.u_sh_f, lp.u_hi_hi, lp.u_hi_f);
        let wt = range_ramp(vt, lp.t_sh_lo, lp.t_sh_f, lp.t_hi_hi, lp.t_hi_f);
        eff_w = base_w * wu * wt;
    }
// #endif
    if (eff_w <= 1e-6) {
        dst_rgb[i] = cv.x;
        dst_rgb[i + 1u] = cv.y;
        dst_rgb[i + 2u] = cv.z;
        return;
    }

    let out_c = apply_blend(cv, fv, eff_w, lp.blend_mode);
    dst_rgb[i] = out_c.x;
    dst_rgb[i + 1u] = out_c.y;
    dst_rgb[i + 2u] = out_c.z;
}
