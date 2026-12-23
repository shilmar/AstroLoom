struct StretchParams {
    w: u32,
    h: u32,
    use_hp: u32,
    _pad0: u32,
    bp: f32,
    inv_span: f32,
    m: f32,
    m_minus_1: f32,
    two_m_minus_1: f32,
    knee: f32,
    scale: f32,
    inv_scale: f32,
    c_hp: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> params: StretchParams;
@group(0) @binding(1) var<storage, read> src_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_rgb: array<f32>;

fn eval_mtf_px(v: f32) -> f32 {
    let x = clamp((v - params.bp) * params.inv_span, 0.0, 1.0);
    let den = params.two_m_minus_1 * x - params.m;
    var s = select(0.0, (params.m_minus_1 * x) / den, abs(den) > 1e-7);
    if (params.use_hp != 0u && s > params.knee) {
        let u = (s - params.knee) * params.inv_scale;
        s = params.knee + params.scale * (u - params.c_hp * u * (1.0 - u));
    }
    return clamp(s, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn manual_stretch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let i = (gid.y * params.w + gid.x) * 3u;
    dst_rgb[i] = eval_mtf_px(src_rgb[i]);
    dst_rgb[i + 1u] = eval_mtf_px(src_rgb[i + 1u]);
    dst_rgb[i + 2u] = eval_mtf_px(src_rgb[i + 2u]);
}

struct ResampleParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<uniform> rparams: ResampleParams;
@group(0) @binding(1) var<storage, read> r_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> r_dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn resample_bilinear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rparams.dst_w || gid.y >= rparams.dst_h) {
        return;
    }
    let scale_x = f32(rparams.src_w) / f32(rparams.dst_w);
    let scale_y = f32(rparams.src_h) / f32(rparams.dst_h);
    let fx = clamp((f32(gid.x) + 0.5) * scale_x - 0.5, 0.0, f32(rparams.src_w - 1u));
    let fy = clamp((f32(gid.y) + 0.5) * scale_y - 0.5, 0.0, f32(rparams.src_h - 1u));
    let x0 = u32(fx);
    let y0 = u32(fy);
    let x1 = min(x0 + 1u, rparams.src_w - 1u);
    let y1 = min(y0 + 1u, rparams.src_h - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);

    let i00 = (y0 * rparams.src_w + x0) * 3u;
    let i10 = (y0 * rparams.src_w + x1) * 3u;
    let i01 = (y1 * rparams.src_w + x0) * 3u;
    let i11 = (y1 * rparams.src_w + x1) * 3u;

    let o = (gid.y * rparams.dst_w + gid.x) * 3u;
    for (var c: u32 = 0u; c < 3u; c = c + 1u) {
        let top = r_src[i00 + c] * (1.0 - wx) + r_src[i10 + c] * wx;
        let bot = r_src[i01 + c] * (1.0 - wx) + r_src[i11 + c] * wx;
        r_dst[o + c] = top * (1.0 - wy) + bot * wy;
    }
}

@compute @workgroup_size(16, 16, 1)
fn resample_1ch_bilinear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rparams.dst_w || gid.y >= rparams.dst_h) {
        return;
    }
    let scale_x = f32(rparams.src_w) / f32(rparams.dst_w);
    let scale_y = f32(rparams.src_h) / f32(rparams.dst_h);
    let fx_c = clamp((f32(gid.x) + 0.5) * scale_x - 0.5, 0.0, f32(rparams.src_w - 1u));
    let fy_c = clamp((f32(gid.y) + 0.5) * scale_y - 0.5, 0.0, f32(rparams.src_h - 1u));
    let x0 = u32(fx_c);
    let y0 = u32(fy_c);
    let x1 = min(x0 + 1u, rparams.src_w - 1u);
    let y1 = min(y0 + 1u, rparams.src_h - 1u);
    let wx = fx_c - f32(x0);
    let wy = fy_c - f32(y0);

    let top = r_src[y0 * rparams.src_w + x0] * (1.0 - wx) + r_src[y0 * rparams.src_w + x1] * wx;
    let bot = r_src[y1 * rparams.src_w + x0] * (1.0 - wx) + r_src[y1 * rparams.src_w + x1] * wx;
    r_dst[gid.y * rparams.dst_w + gid.x] = top * (1.0 - wy) + bot * wy;
}

@group(0) @binding(2) var<storage, read_write> p_dst: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn pack_rgb_u8(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Reuses ResampleParams layout: src_w=num_elems, src_h=num_words
    let wi = gid.x;
    if (wi >= rparams.src_h) {
        return;
    }
    let base = wi * 4u;
    var word: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx = base + k;
        if (idx < rparams.src_w) {
            let v = clamp(r_src[idx], 0.0, 1.0);
            let q = min(u32(round(v * 255.0)), 255u);
            word = word | (q << (k * 8u));
        }
    }
    p_dst[wi] = word;
}
