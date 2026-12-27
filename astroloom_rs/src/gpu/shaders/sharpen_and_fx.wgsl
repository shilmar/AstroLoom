struct FxParams {
    w: u32,
    h: u32,
    has_mask: u32,
    scope: u32,
    radius: i32,
    blend_mode: u32,
    preview_mask: u32,
    flags: u32,
    sigma: f32,
    param0: f32,
    param1: f32,
    param2: f32,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
    strength: f32,
    row_offset: u32,
    row_end: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> fx: FxParams;
@group(0) @binding(1) var<storage, read> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read> buf_c: array<f32>;
@group(0) @binding(4) var<storage, read> q_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst_a: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst_b: array<f32>;
@group(0) @binding(7) var<storage, read_write> dst_c: array<f32>;

fn reflect_idx(pos: i32, len_u: u32) -> u32 {
    if (len_u <= 1u) {
        return 0u;
    }
    let m = i32(len_u) - 1;
    var v = pos;
    if (v < 0) {
        v = -v;
    }
    if (v > m) {
        let cycle = 2 * m;
        v = v % cycle;
        if (v > m) {
            v = cycle - v;
        }
    }
    return u32(v);
}

fn rem_euclid(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> vec3<f32> {
    let max_c = max(r, max(g, b));
    let min_c = min(r, min(g, b));
    let d = max_c - min_c;
    let s = select(0.0, d / max_c, max_c > 1e-6);
    var h: f32 = 0.0;
    if (d > 1e-6) {
        if (max_c == r) {
            h = 60.0 * rem_euclid((g - b) / d, 6.0);
        } else if (max_c == g) {
            h = 60.0 * (((b - r) / d) + 2.0);
        } else {
            h = 60.0 * (((r - g) / d) + 4.0);
        }
    }
    return vec3<f32>(h, s, max_c);
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let c = v * s;
    let hp = rem_euclid(h, 360.0) / 60.0;
    let x = c * (1.0 - abs(rem_euclid(hp, 2.0) - 1.0));
    var r1: f32 = 0.0;
    var g1: f32 = 0.0;
    var b1: f32 = 0.0;
    if (hp < 1.0) {
        r1 = c; g1 = x;
    } else if (hp < 2.0) {
        r1 = x; g1 = c;
    } else if (hp < 3.0) {
        g1 = c; b1 = x;
    } else if (hp < 4.0) {
        g1 = x; b1 = c;
    } else if (hp < 5.0) {
        r1 = x; b1 = c;
    } else {
        r1 = c; b1 = x;
    }
    let m = v - c;
    return vec3<f32>(r1 + m, g1 + m, b1 + m);
}

@compute @workgroup_size(16, 16, 1)
fn extract_luma_299(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let i = p * 3u;
    dst_a[p] = 0.299 * buf_a[i] + 0.587 * buf_a[i + 1u] + 0.114 * buf_a[i + 2u];
}

@compute @workgroup_size(16, 16, 1)
fn extract_luma_2126(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let i = p * 3u;
    dst_a[p] = 0.2126 * buf_a[i] + 0.7152 * buf_a[i + 1u] + 0.0722 * buf_a[i + 2u];
}

@compute @workgroup_size(16, 16, 1)
fn gauss_1ch_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = fx.row_offset + gid.y;
    if (gid.x >= fx.w || gy >= fx.row_end) {
        return;
    }
    let r = fx.radius;
    let sig = max(0.05, fx.sigma);
    let inv2s2 = 0.5 / (sig * sig);
    let row = gy * fx.w;
    let xi = i32(gid.x);
    var acc: f32 = 0.0;
    var wsum: f32 = 0.0;
    for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
        let d = f32(dx);
        let wt = exp(-d * d * inv2s2);
        let gx = reflect_idx(xi + dx, fx.w);
        acc = acc + buf_a[row + gx] * wt;
        wsum = wsum + wt;
    }
    dst_a[row + gid.x] = acc / wsum;
}

@compute @workgroup_size(16, 16, 1)
fn gauss_1ch_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy_out = fx.row_offset + gid.y;
    if (gid.x >= fx.w || gy_out >= fx.row_end) {
        return;
    }
    let r = fx.radius;
    let sig = max(0.05, fx.sigma);
    let inv2s2 = 0.5 / (sig * sig);
    let yi = i32(gy_out);
    var acc: f32 = 0.0;
    var wsum: f32 = 0.0;
    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let d = f32(dy);
        let wt = exp(-d * d * inv2s2);
        let gy = reflect_idx(yi + dy, fx.h);
        acc = acc + buf_a[gy * fx.w + gid.x] * wt;
        wsum = wsum + wt;
    }
    dst_a[gy_out * fx.w + gid.x] = acc / wsum;
}

@compute @workgroup_size(16, 16, 1)
fn gauss_rgb_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = fx.row_offset + gid.y;
    if (gid.x >= fx.w || gy >= fx.row_end) {
        return;
    }
    let r = fx.radius;
    let sig = max(0.05, fx.sigma);
    let inv2s2 = 0.5 / (sig * sig);
    let row = gy * fx.w;
    let xi = i32(gid.x);
    var acc = vec3<f32>(0.0);
    var wsum: f32 = 0.0;
    for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
        let d = f32(dx);
        let wt = exp(-d * d * inv2s2);
        let idx = (row + reflect_idx(xi + dx, fx.w)) * 3u;
        acc = acc + vec3<f32>(buf_a[idx], buf_a[idx + 1u], buf_a[idx + 2u]) * wt;
        wsum = wsum + wt;
    }
    let res = acc / wsum;
    let oi = (row + gid.x) * 3u;
    dst_a[oi] = res.x;
    dst_a[oi + 1u] = res.y;
    dst_a[oi + 2u] = res.z;
}

@compute @workgroup_size(16, 16, 1)
fn gauss_rgb_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy_out = fx.row_offset + gid.y;
    if (gid.x >= fx.w || gy_out >= fx.row_end) {
        return;
    }
    let r = fx.radius;
    let sig = max(0.05, fx.sigma);
    let inv2s2 = 0.5 / (sig * sig);
    let yi = i32(gy_out);
    var acc = vec3<f32>(0.0);
    var wsum: f32 = 0.0;
    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let d = f32(dy);
        let wt = exp(-d * d * inv2s2);
        let idx = (reflect_idx(yi + dy, fx.h) * fx.w + gid.x) * 3u;
        acc = acc + vec3<f32>(buf_a[idx], buf_a[idx + 1u], buf_a[idx + 2u]) * wt;
        wsum = wsum + wt;
    }
    let res = acc / wsum;
    let oi = (gy_out * fx.w + gid.x) * 3u;
    dst_a[oi] = res.x;
    dst_a[oi + 1u] = res.y;
    dst_a[oi + 2u] = res.z;
}

@compute @workgroup_size(16, 16, 1)
fn sobel_mag(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let ym = reflect_idx(yi - 1, fx.h) * fx.w;
    let y0 = u32(yi) * fx.w;
    let yp = reflect_idx(yi + 1, fx.h) * fx.w;
    let xm = reflect_idx(xi - 1, fx.w);
    let x0 = u32(xi);
    let xp = reflect_idx(xi + 1, fx.w);

    let a00 = buf_a[ym + xm]; let a01 = buf_a[ym + x0]; let a02 = buf_a[ym + xp];
    let a10 = buf_a[y0 + xm]; let a12 = buf_a[y0 + xp];
    let a20 = buf_a[yp + xm]; let a21 = buf_a[yp + x0]; let a22 = buf_a[yp + xp];

    let gx = (a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20);
    let gy = (a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02);
    dst_a[y0 + x0] = sqrt(gx * gx + gy * gy) * fx.param0;
}

@compute @workgroup_size(16, 16, 1)
fn usm_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let masking = fx.param0;
    var edge_mask: f32 = 1.0;
    if (masking > 1e-4) {
        let p99 = bitcast<f32>(q_u32[4097u]);
        let m_ref = max(0.08, p99);
        let threshold = (masking / 100.0) * m_ref;
        let trans_width = max(1e-4, 0.15 * m_ref);
        let mag_v = buf_b[p];
        let t = clamp((mag_v - threshold) / trans_width, 0.0, 1.0);
        edge_mask = t * t * (3.0 - 2.0 * t);
    }
    if (fx.has_mask != 0u) {
        let sm = clamp(buf_c[p], 0.0, 1.0);
        if (fx.scope == 0u) {
            edge_mask = edge_mask * (1.0 - sm);
        } else if (fx.scope == 1u) {
            edge_mask = edge_mask * sm;
        }
    }

    let i = p * 3u;
    if (fx.preview_mask != 0u) {
        dst_a[i] = edge_mask;
        dst_a[i + 1u] = edge_mask;
        dst_a[i + 2u] = edge_mask;
        return;
    }

    let luma_blurred = dst_c[p];
    let r = buf_a[i];
    let g = buf_a[i + 1u];
    let b = buf_a[i + 2u];
    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
    var diff = luma - luma_blurred;
    let noise_thresh = fx.param1;
    if (noise_thresh > 1e-5) {
        let ad = abs(diff);
        if (ad < noise_thresh) {
            diff = diff * (ad / noise_thresh);
        }
    }
    let delta = diff * fx.strength * edge_mask;
    dst_a[i] = clamp(r + delta, 0.0, 1.0);
    dst_a[i + 1u] = clamp(g + delta, 0.0, 1.0);
    dst_a[i + 2u] = clamp(b + delta, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn morph_ellipse_1ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy_out = fx.row_offset + gid.y;
    if (gid.x >= fx.w || gy_out >= fx.row_end) {
        return;
    }
    let r = fx.radius;
    let is_dilate = (fx.flags & 1u) != 0u;
    let xi = i32(gid.x);
    let yi = i32(gy_out);
    let r2 = f32(max(1, r) * max(1, r));
    var best: f32 = select(1e9, -1e9, is_dilate);
    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let gy = reflect_idx(yi + dy, fx.h);
        let fy = f32(dy);
        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
            let fx_d = f32(dx);
            if ((fx_d * fx_d + fy * fy) <= r2 + 0.25) {
                let gx = reflect_idx(xi + dx, fx.w);
                let v = buf_a[gy * fx.w + gx];
                if (is_dilate) {
                    best = max(best, v);
                } else {
                    best = min(best, v);
                }
            }
        }
    }
    dst_a[gy_out * fx.w + gid.x] = best;
}

@compute @workgroup_size(16, 16, 1)
fn orton_glow_source(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let i = p * 3u;
    let r = buf_a[i];
    let g = buf_a[i + 1u];
    let b = buf_a[i + 2u];
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let diffuse_luma = buf_b[p];
    let star_peak = clamp(luma - diffuse_luma, 0.0, 1.0);
    let star_atten = 1.0 - clamp(star_peak * 2.0, 0.0, 0.95);

    let thr = max(0.0, fx.param0);
    let knee = max(0.04, thr * 0.5);
    let t = clamp((diffuse_luma - thr) / knee, 0.0, 1.0);
    let em = t * t * (3.0 - 2.0 * t) * star_atten;
    dst_a[i] = r * em;
    dst_a[i + 1u] = g * em;
    dst_a[i + 2u] = b * em;
}

@compute @workgroup_size(16, 16, 1)
fn sd_build_uv(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    var m: f32 = 1.0;
    if (fx.has_mask != 0u) {
        m = clamp(buf_c[p], 0.0, 1.0);
    }
    let luma = buf_a[p];
    let diff = buf_b[p];
    let pk = clamp(luma - diff, 0.0, 1.0) * m;

    let thr = max(0.05, fx.param0);
    let inv_knee = 1.0 / 0.12;
    var sw: f32 = 0.0;
    if (pk > thr) {
        let t = clamp((pk - thr) * inv_knee, 0.0, 1.0);
        let sw_cand = t * t * (3.0 - 2.0 * t) * m;
        if (sw_cand >= 1e-4) {
            sw = sw_cand;
        }
    }
    // Re-pack: dst_c[p] = sw, q_u32/dst_a unused directly here -> store u,v,w in dst_a[p], dst_b[p], dst_c[p],Wait: pack peaks & weights
    dst_a[p] = sw;
    dst_b[p] = pk;
    if (pk > 0.12 && fx.param1 > 1e-4) {
        let i = p * 3u;
        let er = clamp(dst_c[i] * m, 0.0, 1.0);
        let eg = clamp(dst_c[i + 1u] * m, 0.0, 1.0);
        let eb = clamp(dst_c[i + 2u] * m, 0.0, 1.0);
        let hsv = rgb_to_hsv(er, eg, eb);
        if (hsv.y > 0.06) {
            let rad = hsv.x * 0.0174532925;
            dst_c[i] = hsv.y * cos(rad);
            dst_c[i + 1u] = hsv.y * sin(rad);
            dst_c[i + 2u] = 1.0;
            return;
        }
    }
    let i = p * 3u;
    dst_c[i] = 0.0;
    dst_c[i + 1u] = 0.0;
    dst_c[i + 2u] = 0.0;
}

@compute @workgroup_size(16, 16, 1)
fn sd_seed_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let sw = buf_b[p];
    let i = p * 3u;
    if (sw <= 0.0) {
        dst_a[i] = 0.0;
        dst_a[i + 1u] = 0.0;
        dst_a[i + 2u] = 0.0;
        return;
    }
    let er = buf_a[i];
    let eg = buf_a[i + 1u];
    let eb = buf_a[i + 2u];
    if (fx.param1 <= 1e-4) {
        dst_a[i] = er * sw;
        dst_a[i + 1u] = eg * sw;
        dst_a[i + 2u] = eb * sw;
        return;
    }

    let r_c = clamp(er, 0.0, 1.0);
    let g_c = clamp(eg, 0.0, 1.0);
    let b_c = clamp(eb, 0.0, 1.0);
    let hsv = rgb_to_hsv(r_c, g_c, b_c);
    let pk = dst_c[p];
    let thr_desat = max(0.05, fx.param0) * 0.8;
    let sat_mul_desat = 1.0 + fx.param1 * 2.0;
    let sat_mul_norm = 1.0 + fx.param1 * 1.5;

    var fh = hsv.x;
    var fs = clamp(hsv.y * sat_mul_norm, 0.0, 1.0);
    if (hsv.z > 0.50 && pk > thr_desat && buf_c[i + 2u] > 1e-4) {
        let wb = buf_c[i + 2u] + 1e-4;
        let ur = buf_c[i] / wb;
        let vr = buf_c[i + 1u] / wb;
        let rec_s = clamp(sqrt(ur * ur + vr * vr) * sat_mul_desat, 0.0, 1.0);
        let rec_h = rem_euclid(atan2(vr, ur) * 57.2957795, 360.0);
        fh = rec_h;
        fs = clamp(max(hsv.y, rec_s), 0.0, 1.0);
    }
    let rgb = hsv_to_rgb(fh, fs, hsv.z);
    dst_a[i] = rgb.x * sw;
    dst_a[i + 1u] = rgb.y * sw;
    dst_a[i + 2u] = rgb.z * sw;
}

@compute @workgroup_size(16, 16, 1)
fn sd_dilate_cross(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let ym1 = u32(max(0, yi - 1)) * fx.w;
    let y0 = gid.y * fx.w;
    let yp1 = min(fx.h - 1u, gid.y + 1u) * fx.w;
    let xm1 = u32(max(0, xi - 1));
    let x0 = gid.x;
    let xp1 = min(fx.w - 1u, gid.x + 1u);

    let i0 = (y0 + x0) * 3u;
    let iu = (ym1 + x0) * 3u;
    let id = (yp1 + x0) * 3u;
    let il = (y0 + xm1) * 3u;
    let ir = (y0 + xp1) * 3u;
    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        let v = max(
            buf_a[i0 + ch],
            max(max(buf_a[iu + ch], buf_a[id + ch]), max(buf_a[il + ch], buf_a[ir + ch]))
        );
        dst_a[i0 + ch] = v;
    }
}

@compute @workgroup_size(16, 16, 1)
fn fx_blend_bloom(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let i = p * 3u;
    var m_val: f32 = 1.0;
    if (fx.has_mask != 0u) {
        m_val = buf_c[p];
    }
    let tint = vec3<f32>(fx.tint_r, fx.tint_g, fx.tint_b);

    let b1 = vec3<f32>(buf_b[i], buf_b[i + 1u], buf_b[i + 2u]);
    let b2 = vec3<f32>(dst_c[i], dst_c[i + 1u], dst_c[i + 2u]);
    let bloom = (b1 * fx.param0 + b2 * fx.param1) * fx.param2;

    let img = vec3<f32>(buf_a[i], buf_a[i + 1u], buf_a[i + 2u]);
    let bv = bloom * tint * m_val;

    var blended = img;
    if (fx.blend_mode == 1u) {
        let bc = clamp(bv, vec3<f32>(0.0), vec3<f32>(1.0));
        blended = 1.0 - (1.0 - img) * (1.0 - bc);
    } else if (fx.blend_mode == 2u) {
        blended = img + bv;
    } else {
        blended = img + 2.0 * bv * img * (1.0 - img);
    }
    let final_rgb = clamp((1.0 - fx.strength) * img + fx.strength * blended, vec3<f32>(0.0), vec3<f32>(1.0));
    dst_a[i] = final_rgb.x;
    dst_a[i + 1u] = final_rgb.y;
    dst_a[i + 2u] = final_rgb.z;
}

fn smoothstep_scalar(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@compute @workgroup_size(16, 16, 1)
fn extract_log2_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let i = p * 3u;
    let lum = max(1.5258789e-5, 0.2126 * buf_a[i] + 0.7152 * buf_a[i + 1u] + 0.0722 * buf_a[i + 2u]);
    dst_a[p] = log2(lum);
}

@compute @workgroup_size(16, 16, 1)
fn bilinear_1ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let sw = max(1u, u32(round(fx.param0)));
    let sh = max(1u, u32(round(fx.param1)));
    let fy = clamp((f32(gid.y) + 0.5) * (f32(sh) / f32(fx.h)) - 0.5, 0.0, f32(sh - 1u));
    let fx_pos = clamp((f32(gid.x) + 0.5) * (f32(sw) / f32(fx.w)) - 0.5, 0.0, f32(sw - 1u));
    let y0 = u32(floor(fy));
    let y1 = min(sh - 1u, y0 + 1u);
    let x0 = u32(floor(fx_pos));
    let x1 = min(sw - 1u, x0 + 1u);
    let wy = fy - f32(y0);
    let wx = fx_pos - f32(x0);
    let r0 = y0 * sw;
    let r1 = y1 * sw;
    let v00 = buf_a[r0 + x0];
    let v10 = buf_a[r0 + x1];
    let v01 = buf_a[r1 + x0];
    let v11 = buf_a[r1 + x1];
    let top = v00 + (v10 - v00) * wx;
    let bot = v01 + (v11 - v01) * wx;
    dst_a[gid.y * fx.w + gid.x] = top + (bot - top) * wy;
}

var<workgroup> fx_h_tile: array<f32, 512>;

@compute @workgroup_size(256, 1, 1)
fn box_blur_1ch_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    if (fx.w == 0u || fx.h == 0u) {
        return;
    }
    let y = min(wg.y, fx.h - 1u);
    let row = y * fx.w;
    let r = fx.radius;
    let sq = (fx.flags & 1u) != 0u;

    if (r >= 0 && r <= 128) {
        let tile_x0 = i32(wg.x) * 256;
        let tile_len = u32(256 + 2 * r);
        for (var idx: u32 = lid.x; idx < tile_len; idx = idx + 256u) {
            let gx = reflect_idx(tile_x0 - r + i32(idx), fx.w);
            let v = buf_a[row + gx];
            fx_h_tile[idx] = select(v, v * v, sq);
        }
        workgroupBarrier();

        if (gid.x < fx.w && wg.y < fx.h) {
            let c = i32(lid.x) + r;
            var acc: f32 = 0.0;
            for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
                acc = acc + fx_h_tile[c + dx];
            }
            dst_a[row + gid.x] = acc / f32(2 * r + 1);
        }
    } else if (gid.x < fx.w && wg.y < fx.h) {
        let xi = i32(gid.x);
        var acc: f32 = 0.0;
        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
            let v = buf_a[row + reflect_idx(xi + dx, fx.w)];
            acc = acc + select(v, v * v, sq);
        }
        dst_a[row + gid.x] = acc / f32(2 * r + 1);
    }
}

var<workgroup> fx_v_tile: array<f32, 2304>;

@compute @workgroup_size(16, 16, 1)
fn box_blur_1ch_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    if (fx.w == 0u || fx.h == 0u) {
        return;
    }
    let r = fx.radius;
    if (r >= 0 && r <= 64) {
        let tile_y0 = i32(wg.y) * 16;
        let tile_h = u32(16 + 2 * r);
        let gx = min(wg.x * 16u + lid.x, fx.w - 1u);
        for (var ty: u32 = lid.y; ty < tile_h; ty = ty + 16u) {
            let gy = reflect_idx(tile_y0 - r + i32(ty), fx.h);
            fx_v_tile[ty * 16u + lid.x] = buf_a[gy * fx.w + gx];
        }
        workgroupBarrier();

        if (gid.x < fx.w && gid.y < fx.h) {
            let cy = i32(lid.y) + r;
            var acc: f32 = 0.0;
            for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
                acc = acc + fx_v_tile[u32(cy + dy) * 16u + lid.x];
            }
            dst_a[gid.y * fx.w + gid.x] = acc / f32(2 * r + 1);
        }
    } else if (gid.x < fx.w && gid.y < fx.h) {
        let yi = i32(gid.y);
        var acc: f32 = 0.0;
        for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
            acc = acc + buf_a[reflect_idx(yi + dy, fx.h) * fx.w + gid.x];
        }
        dst_a[gid.y * fx.w + gid.x] = acc / f32(2 * r + 1);
    }
}

@compute @workgroup_size(16, 16, 1)
fn guided_ab_calc(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let mi = buf_a[p];
    let mii = buf_b[p];
    let variance = max(0.0, mii - mi * mi);
    let a = variance / (variance + fx.param0);
    dst_a[p] = a;
    dst_b[p] = mi * (1.0 - a);
}

@compute @workgroup_size(16, 16, 1)
fn accum_weighted_2ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let w = fx.strength;
    let va = buf_a[p] * w;
    let vb = buf_b[p] * w;
    if ((fx.flags & 1u) != 0u) {
        dst_a[p] = dst_a[p] + va;
        dst_b[p] = dst_b[p] + vb;
    } else {
        dst_a[p] = va;
        dst_b[p] = vb;
    }
}

@compute @workgroup_size(16, 16, 1)
fn accum_weighted_1ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let v = buf_a[p] * fx.strength;
    if ((fx.flags & 1u) != 0u) {
        dst_a[p] = dst_a[p] + v;
    } else {
        dst_a[p] = v;
    }
}

@compute @workgroup_size(16, 16, 1)
fn guided_log_reconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fx.w || gid.y >= fx.h) {
        return;
    }
    let p = gid.y * fx.w + gid.x;
    let i = p * 3u;
    let r = buf_a[i];
    let g = buf_a[i + 1u];
    let b = buf_a[i + 2u];
    let lum = max(1.5258789e-5, 0.2126 * r + 0.7152 * g + 0.0722 * b);
    let lv = log2(lum);

    var d_log: f32 = 0.0;
    if ((fx.flags & 1u) != 0u) {
        let base_c = buf_b[p] * lv + dst_b[p];
        let d_c = lv - base_c;
        let w_c = smoothstep_scalar(-10.0, -5.5, lv) * (1.0 - 0.5 * smoothstep_scalar(-0.35, -0.03, lv));
        d_log = d_log + fx.param0 * w_c * d_c;
    }
    if ((fx.flags & 2u) != 0u) {
        let d_t = lv - dst_c[p];
        let w_t = smoothstep_scalar(-7.5, -4.0, lv) * (1.0 - smoothstep_scalar(-0.40, -0.05, lv));
        d_log = d_log + fx.param1 * w_t * d_t;
    }
    if (fx.has_mask != 0u && fx.scope != 2u) {
        let sm = clamp(buf_c[p], 0.0, 1.0);
        let sw = select(sm, 1.0 - sm, fx.scope == 0u);
        d_log = d_log * sw;
    }

    let ratio = exp2(clamp(d_log, -2.0, 2.0));
    dst_a[i] = clamp(r * ratio, 0.0, 1.0);
    dst_a[i + 1u] = clamp(g * ratio, 0.0, 1.0);
    dst_a[i + 2u] = clamp(b * ratio, 0.0, 1.0);
}
