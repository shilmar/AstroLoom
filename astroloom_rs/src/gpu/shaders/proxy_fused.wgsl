struct ProxyParams {
    w: u32,
    h: u32,
    has_mask: u32,
    has_mtf: u32,
    temp_val: f32,
    tint_val: f32,
    r_gain: f32,
    g_gain: f32,
    b_gain: f32,
    amt_scnr: f32,
    amt_unpurple: f32,
    sat_sky: f32,
    sat_gnd: f32,
    vibrance: f32,
    contrast: f32,
    contrast_pivot: f32,
    mtf_mid: f32,
    mtf_bp: f32,
    pcc_kr: f32,
    pcc_kb: f32,
    pcc_bg_r: f32,
    pcc_bg_g: f32,
    pcc_bg_b: f32,
    pcc_bg_t: f32,
};

@group(0) @binding(0) var<uniform> params: ProxyParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> sky_mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_rgb: array<f32>;

fn adjust_contrast_val(x: f32, contrast: f32, pivot: f32) -> f32 {
    if (abs(contrast) < 1e-4) {
        return x;
    }
    if (contrast > 0.0) {
        let k = 1.0 + (contrast * 9.0);
        let sig = 1.0 / (1.0 + exp(-k * (x - pivot)));
        let sig_0 = 1.0 / (1.0 + exp(k * pivot));
        let sig_1 = 1.0 / (1.0 + exp(-k * (1.0 - pivot)));
        let norm_s = (sig - sig_0) / max(sig_1 - sig_0, 1e-7);
        return (1.0 - contrast) * x + contrast * norm_s;
    } else {
        let factor = 1.0 + (contrast * 0.5);
        return pivot + (x - pivot) * factor;
    }
}

fn adjust_sat_and_vibrance(rgb: vec3<f32>, saturation: f32, vibrance: f32) -> vec3<f32> {
    var r = rgb.x;
    var g = rgb.y;
    var b = rgb.z;
    let v = max(r, max(g, b));
    let min_c = min(r, min(g, b));
    let c = v - min_c;
    if (v > 1e-7 && c > 1e-7) {
        let s = c / v;
        var sat_mult = saturation;
        if (abs(vibrance) > 1e-4) {
            if (vibrance > 0.0) {
                sat_mult = sat_mult * (1.0 + vibrance * (1.0 - s));
            } else {
                sat_mult = sat_mult * (1.0 + vibrance);
            }
        }
        let c_new = min(c * sat_mult, v);
        let ratio = c_new / c;
        r = v - (v - r) * ratio;
        g = v - (v - g) * ratio;
        b = v - (v - b) * ratio;
    }
    return vec3<f32>(r, g, b);
}

fn mtf(v: f32, m: f32) -> f32 {
    let denom = (2.0 * m - 1.0) * v - m;
    if (abs(denom) < 1e-7) {
        return v;
    }
    return ((m - 1.0) * v) / denom;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;

    var r = src_rgb[i];
    var g = src_rgb[i + 1u];
    var b = src_rgb[i + 2u];

    if (abs(params.pcc_kr - 1.0) > 1e-4 || abs(params.pcc_kb - 1.0) > 1e-4) {
        r = (r - params.pcc_bg_r) * params.pcc_kr + params.pcc_bg_t;
        g = (g - params.pcc_bg_g) + params.pcc_bg_t;
        b = (b - params.pcc_bg_b) * params.pcc_kb + params.pcc_bg_t;
    }

    r = clamp(r, 0.0, 1.0);
    g = clamp(g, 0.0, 1.0);
    b = clamp(b, 0.0, 1.0);

    if (abs(params.temp_val) > 1e-5 || abs(params.tint_val) > 1e-5) {
        r = clamp(r * params.r_gain, 0.0, 1.0);
        g = clamp(g * params.g_gain, 0.0, 1.0);
        b = clamp(b * params.b_gain, 0.0, 1.0);
    }

    if (params.amt_unpurple > 1e-4) {
        var fringe = max(min(r - g, b - g), 0.0);
        if (fringe > 0.0) {
            let ha_dom = clamp((r - b) / (r + 1e-4), 0.0, 1.0);
            fringe = fringe * (1.0 - ha_dom);
            r = clamp(r - params.amt_unpurple * fringe * 0.75, 0.0, 1.0);
            b = clamp(b - params.amt_unpurple * fringe, 0.0, 1.0);
        }
    }

    if (params.amt_scnr > 1e-4) {
        let neutral = 0.5 * (r + b);
        let excess = max(g - neutral, 0.0);
        if (excess > 0.0) {
            let g_corr = max(g - params.amt_scnr * excess, 0.0);
            let y_orig = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let y_corr = 0.2126 * r + 0.7152 * g_corr + 0.0722 * b;
            let s = select(1.0, min(y_orig / y_corr, 1.5), y_corr > 1e-6);
            r = clamp(r * s, 0.0, 1.0);
            g = clamp(g_corr * s, 0.0, 1.0);
            b = clamp(b * s, 0.0, 1.0);
        }
    }

    var effective_sat = params.sat_sky;
    if (params.has_mask != 0u) {
        let sky_w = clamp(sky_mask[p], 0.0, 1.0);
        effective_sat = params.sat_sky * sky_w + params.sat_gnd * (1.0 - sky_w);
    }

    if (abs(effective_sat - 1.0) > 1e-4 || abs(params.vibrance) > 1e-4) {
        let adj = adjust_sat_and_vibrance(vec3<f32>(r, g, b), effective_sat, params.vibrance);
        r = adj.x;
        g = adj.y;
        b = adj.z;
    }

    if (params.has_mtf != 0u) {
        let m_clamped = clamp(params.mtf_mid, 0.0001, 0.9999);
        let denom_norm = max(1.0 - params.mtf_bp, 1e-6);
        let r_norm = clamp((r - params.mtf_bp) / denom_norm, 0.0, 1.0);
        let g_norm = clamp((g - params.mtf_bp) / denom_norm, 0.0, 1.0);
        let b_norm = clamp((b - params.mtf_bp) / denom_norm, 0.0, 1.0);
        r = clamp(mtf(r_norm, m_clamped), 0.0, 1.0);
        g = clamp(mtf(g_norm, m_clamped), 0.0, 1.0);
        b = clamp(mtf(b_norm, m_clamped), 0.0, 1.0);
    }

    if (abs(params.contrast) > 1e-4) {
        r = clamp(adjust_contrast_val(r, params.contrast, params.contrast_pivot), 0.0, 1.0);
        g = clamp(adjust_contrast_val(g, params.contrast, params.contrast_pivot), 0.0, 1.0);
        b = clamp(adjust_contrast_val(b, params.contrast, params.contrast_pivot), 0.0, 1.0);
    }

    dst_rgb[i] = r;
    dst_rgb[i + 1u] = g;
    dst_rgb[i + 2u] = b;
}
