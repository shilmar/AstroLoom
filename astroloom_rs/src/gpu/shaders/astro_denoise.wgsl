struct DenoiseParams {
    w: u32,
    h: u32,
    dst_w: u32,
    dst_h: u32,
    radius: i32,
    factor: u32,
    has_mask: u32,
    do_luma: u32,
    strength: f32,
    blend_c: f32,
    eps_gf: f32,
    lum_exp: f32,
    edge_sens: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: DenoiseParams;
@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_b: array<f32>;
@group(0) @binding(3) var<storage, read> in_c: array<f32>;
@group(0) @binding(4) var<storage, read> in_d: array<f32>;
@group(0) @binding(5) var<storage, read> in_e: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_a: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_b: array<f32>;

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

// 1. RGB -> Y + interleaved (Cr, Cb)
@compute @workgroup_size(16, 16, 1)
fn split_ycbcr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;
    let r = clamp(in_a[i], 0.0, 1.0);
    let g = clamp(in_a[i + 1u], 0.0, 1.0);
    let b = clamp(in_a[i + 2u], 0.0, 1.0);
    let yv = 0.299 * r + 0.587 * g + 0.114 * b;
    out_a[p] = yv;
    out_b[p * 2u] = (r - yv) * 0.71326676 + 0.5;
    out_b[p * 2u + 1u] = (b - yv) * 0.5643341 + 0.5;
}

// 2. Area downsample on interleaved (Cr, Cb): (w, h) -> (dst_w, dst_h)
@compute @workgroup_size(16, 16, 1)
fn chroma_downsample_area(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let sy_scale = f32(params.h) / f32(params.dst_h);
    let sx_scale = f32(params.w) / f32(params.dst_w);
    let y0 = min(u32(f32(gid.y) * sy_scale), params.h - 1u);
    let y1 = min(max(u32(ceil(f32(gid.y + 1u) * sy_scale)), y0 + 1u), params.h);
    let x0 = min(u32(f32(gid.x) * sx_scale), params.w - 1u);
    let x1 = min(max(u32(ceil(f32(gid.x + 1u) * sx_scale)), x0 + 1u), params.w);

    var acc_cr: f32 = 0.0;
    var acc_cb: f32 = 0.0;
    for (var y: u32 = y0; y < y1; y = y + 1u) {
        let row = y * params.w;
        for (var x: u32 = x0; x < x1; x = x + 1u) {
            let idx = (row + x) * 2u;
            acc_cr = acc_cr + in_a[idx];
            acc_cb = acc_cb + in_a[idx + 1u];
        }
    }
    let cnt = f32((y1 - y0) * (x1 - x0));
    let dst_idx = (gid.y * params.dst_w + gid.x) * 2u;
    out_a[dst_idx] = acc_cr / cnt;
    out_a[dst_idx + 1u] = acc_cb / cnt;
}

// 3a. Box blur horizontal on interleaved vec2 (Cr, Cb) of dimensions (dst_w, dst_h)
@compute @workgroup_size(16, 16, 1)
fn box_blur_h_vec2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let row = gid.y * params.dst_w;
    let xi = i32(gid.x);
    let r = params.radius;
    var acc_cr: f32 = 0.0;
    var acc_cb: f32 = 0.0;
    for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
        let gx = reflect_idx(xi + dx, params.dst_w);
        let idx = (row + gx) * 2u;
        acc_cr = acc_cr + in_a[idx];
        acc_cb = acc_cb + in_a[idx + 1u];
    }
    let inv = 1.0 / f32(2 * r + 1);
    let oidx = (row + gid.x) * 2u;
    out_a[oidx] = acc_cr * inv;
    out_a[oidx + 1u] = acc_cb * inv;
}

// 3b. Box blur vertical on interleaved vec2 (Cr, Cb) of dimensions (dst_w, dst_h)
@compute @workgroup_size(16, 16, 1)
fn box_blur_v_vec2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let yi = i32(gid.y);
    let r = params.radius;
    var acc_cr: f32 = 0.0;
    var acc_cb: f32 = 0.0;
    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let gy = reflect_idx(yi + dy, params.dst_h);
        let idx = (gy * params.dst_w + gid.x) * 2u;
        acc_cr = acc_cr + in_a[idx];
        acc_cb = acc_cb + in_a[idx + 1u];
    }
    let inv = 1.0 / f32(2 * r + 1);
    let oidx = (gid.y * params.dst_w + gid.x) * 2u;
    out_a[oidx] = acc_cr * inv;
    out_a[oidx + 1u] = acc_cb * inv;
}

// 4. Bilinear upsample + blend chroma: in_a=(dst_w, dst_h) smoothed, in_b=(w, h) original
@compute @workgroup_size(16, 16, 1)
fn chroma_upsample_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let y_scale = f32(params.dst_h) / f32(params.h);
    let x_scale = f32(params.dst_w) / f32(params.w);
    let fy = clamp((f32(gid.y) + 0.5) * y_scale - 0.5, 0.0, f32(params.dst_h - 1u));
    let fx = clamp((f32(gid.x) + 0.5) * x_scale - 0.5, 0.0, f32(params.dst_w - 1u));
    let y0 = u32(fy);
    let x0 = u32(fx);
    let y1 = min(y0 + 1u, params.dst_h - 1u);
    let x1 = min(x0 + 1u, params.dst_w - 1u);
    let wy = fy - f32(y0);
    let wx = fx - f32(x0);
    let inv_wx = 1.0 - wx;
    let inv_wy = 1.0 - wy;

    let i00 = (y0 * params.dst_w + x0) * 2u;
    let i01 = (y0 * params.dst_w + x1) * 2u;
    let i10 = (y1 * params.dst_w + x0) * 2u;
    let i11 = (y1 * params.dst_w + x1) * 2u;

    let cr_clean = (in_a[i00] * inv_wx + in_a[i01] * wx) * inv_wy + (in_a[i10] * inv_wx + in_a[i11] * wx) * wy;
    let cb_clean = (in_a[i00 + 1u] * inv_wx + in_a[i01 + 1u] * wx) * inv_wy + (in_a[i10 + 1u] * inv_wx + in_a[i11 + 1u] * wx) * wy;

    let oidx = (gid.y * params.w + gid.x) * 2u;
    let inv_bc = 1.0 - params.blend_c;
    out_a[oidx] = in_b[oidx] * inv_bc + cr_clean * params.blend_c;
    out_a[oidx + 1u] = in_b[oidx + 1u] * inv_bc + cb_clean * params.blend_c;
}

// 5. 7-tap Gaussian blur (sigma = 1.5) horizontal & vertical for Sobel edge protection
var<private> G7: array<f32, 7> = array<f32, 7>(
    0.03663286, 0.11128075, 0.21674521, 0.27068236, 0.21674521, 0.11128075, 0.03663286
);

@compute @workgroup_size(16, 16, 1)
fn gauss7_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let row = gid.y * params.w;
    let xi = i32(gid.x);
    var acc: f32 = 0.0;
    for (var k: i32 = 0; k < 7; k = k + 1) {
        acc = acc + in_a[row + reflect_idx(xi + k - 3, params.w)] * G7[u32(k)];
    }
    out_a[row + gid.x] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn gauss7_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let yi = i32(gid.y);
    var acc: f32 = 0.0;
    for (var k: i32 = 0; k < 7; k = k + 1) {
        let ry = reflect_idx(yi + k - 3, params.h);
        acc = acc + in_a[ry * params.w + gid.x] * G7[u32(k)];
    }
    out_a[gid.y * params.w + gid.x] = acc;
}

// 6. Self-Guided Filter pass 1: horizontal box mean of I -> out_a and I*I -> out_b
@compute @workgroup_size(16, 16, 1)
fn gf_h_moments(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let row = gid.y * params.w;
    let xi = i32(gid.x);
    let r = params.radius;
    var acc_i: f32 = 0.0;
    var acc_ii: f32 = 0.0;
    for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
        let v = in_a[row + reflect_idx(xi + dx, params.w)];
        acc_i = acc_i + v;
        acc_ii = acc_ii + v * v;
    }
    let inv = 1.0 / f32(2 * r + 1);
    let p = row + gid.x;
    out_a[p] = acc_i * inv;
    out_b[p] = acc_ii * inv;
}

// 7. Self-Guided Filter pass 2: vertical box mean -> var -> (a, b)
@compute @workgroup_size(16, 16, 1)
fn gf_v_ab(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let yi = i32(gid.y);
    let r = params.radius;
    var acc_i: f32 = 0.0;
    var acc_ii: f32 = 0.0;
    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let q = reflect_idx(yi + dy, params.h) * params.w + gid.x;
        acc_i = acc_i + in_a[q];
        acc_ii = acc_ii + in_b[q];
    }
    let inv = 1.0 / f32(2 * r + 1);
    let mi = acc_i * inv;
    let mii = acc_ii * inv;
    let variance = max(mii - mi * mi, 0.0);
    let a = variance / (variance + params.eps_gf);
    let p = gid.y * params.w + gid.x;
    out_a[p] = a;
    out_b[p] = mi * (1.0 - a);
}

// 8. Self-Guided Filter pass 3: horizontal box mean of (a, b)
@compute @workgroup_size(16, 16, 1)
fn gf_h_ab(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let row = gid.y * params.w;
    let xi = i32(gid.x);
    let r = params.radius;
    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
        let q = row + reflect_idx(xi + dx, params.w);
        acc_a = acc_a + in_a[q];
        acc_b = acc_b + in_b[q];
    }
    let inv = 1.0 / f32(2 * r + 1);
    let p = row + gid.x;
    out_a[p] = acc_a * inv;
    out_b[p] = acc_b * inv;
}

// 9. Self-Guided Filter pass 4: vertical box mean of (a, b) -> y_filtered = mean_a * Y + mean_b
@compute @workgroup_size(16, 16, 1)
fn gf_v_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let yi = i32(gid.y);
    let r = params.radius;
    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let q = reflect_idx(yi + dy, params.h) * params.w + gid.x;
        acc_a = acc_a + in_a[q];
        acc_b = acc_b + in_b[q];
    }
    let inv = 1.0 / f32(2 * r + 1);
    let p = gid.y * params.w + gid.x;
    let ma = acc_a * inv;
    let mb = acc_b * inv;
    out_a[p] = clamp(ma * in_c[p] + mb, 0.0, 1.0);
}

// 10. Fused Sobel edge mask + luma mask + YCrCb -> RGB reconstruction
// in_a=Y, in_b=y_filtered, in_c=y_smooth, in_d=cr_cb, in_e=sky_mask -> out_a=img_rgb
@compute @workgroup_size(16, 16, 1)
fn reconstruct_rgb(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let yv = in_a[p];
    var y_out: f32 = yv;

    if (params.do_luma != 0u) {
        let xi = i32(gid.x);
        let yi = i32(gid.y);
        let rm1 = reflect_idx(yi - 1, params.h) * params.w;
        let r0 = gid.y * params.w;
        let rp1 = reflect_idx(yi + 1, params.h) * params.w;
        let xm1 = reflect_idx(xi - 1, params.w);
        let xp1 = reflect_idx(xi + 1, params.w);

        let p00 = in_c[rm1 + xm1];
        let p01 = in_c[rm1 + gid.x];
        let p02 = in_c[rm1 + xp1];
        let p10 = in_c[r0 + xm1];
        let p12 = in_c[r0 + xp1];
        let p20 = in_c[rp1 + xm1];
        let p21 = in_c[rp1 + gid.x];
        let p22 = in_c[rp1 + xp1];

        let gx = -p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22;
        let gy = -p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22;
        let grad = sqrt(gx * gx + gy * gy);

        let lum_mask = pow(clamp(1.0 - yv, 0.0, 1.0), params.lum_exp);
        let edge_prot = clamp(1.0 - grad * params.edge_sens, 0.0, 1.0);
        var mask_val = lum_mask * edge_prot;
        if (params.has_mask != 0u) {
            mask_val = mask_val * in_e[p];
        }
        let blend_y = clamp(params.strength * clamp(mask_val, 0.0, 1.0), 0.0, 1.0);
        y_out = yv * (1.0 - blend_y) + in_b[p] * blend_y;
    }

    let cr_d = in_d[p * 2u] - 0.5;
    let cb_d = in_d[p * 2u + 1u] - 0.5;
    let o = p * 3u;
    out_a[o] = clamp(y_out + 1.402 * cr_d, 0.0, 1.0);
    out_a[o + 1u] = clamp(y_out - 0.7141363 * cr_d - 0.3441363 * cb_d, 0.0, 1.0);
    out_a[o + 2u] = clamp(y_out + 1.772 * cb_d, 0.0, 1.0);
}
