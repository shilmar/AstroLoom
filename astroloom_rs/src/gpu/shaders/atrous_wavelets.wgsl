struct AtrousParams {
    w: u32,
    h: u32,
    step_s: i32,
    has_mask: u32,
    w_delta: f32,
    bg_scale: f32,
    pedestal: f32,
    apply_bg: u32,
    row_offset: u32,
    row_end: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: AtrousParams;
@group(0) @binding(1) var<storage, read> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read> sky_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_a: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_b: array<f32>;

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

@compute @workgroup_size(16, 16, 1)
fn extract_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let p = gy * params.w + gid.x;
    let i = p * 3u;
    let l = clamp(0.2126 * buf_a[i] + 0.7152 * buf_a[i + 1u] + 0.0722 * buf_a[i + 2u], 0.0, 1.0);
    out_a[p] = l;
    out_b[p] = 0.0;
}

@compute @workgroup_size(16, 16, 1)
fn atrous_horiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let row = gy * params.w;
    let xi = i32(gid.x);
    let s = params.step_s;
    let s2 = s * 2;
    let v0 = buf_a[row + reflect_idx(xi - s2, params.w)];
    let v1 = buf_a[row + reflect_idx(xi - s, params.w)];
    let v2 = buf_a[row + gid.x];
    let v3 = buf_a[row + reflect_idx(xi + s, params.w)];
    let v4 = buf_a[row + reflect_idx(xi + s2, params.w)];
    out_a[row + gid.x] = 0.0625 * (v0 + v4) + 0.25 * (v1 + v3) + 0.375 * v2;
}

@compute @workgroup_size(16, 16, 1)
fn atrous_vert_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let yi = i32(gy);
    let s = params.step_s;
    let s2 = s * 2;
    let r0 = reflect_idx(yi - s2, params.h) * params.w;
    let r1 = reflect_idx(yi - s, params.h) * params.w;
    let r2 = gy * params.w;
    let r3 = reflect_idx(yi + s, params.h) * params.w;
    let r4 = reflect_idx(yi + s2, params.h) * params.w;
    let x = gid.x;

    let lp = 0.0625 * (buf_a[r0 + x] + buf_a[r4 + x])
           + 0.25 * (buf_a[r1 + x] + buf_a[r3 + x])
           + 0.375 * buf_a[r2 + x];

    let p = r2 + x;
    out_a[p] = lp;
    if (abs(params.w_delta) > 1e-5) {
        out_b[p] = out_b[p] + (buf_b[p] - lp) * params.w_delta;
    }
}

@compute @workgroup_size(16, 16, 1)
fn atrous_bg_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let p = gy * params.w + gid.x;
    var ped = params.pedestal;
    if (params.apply_bg == 2u) {
        ped = sky_mask[4097u];
    }
    out_b[p] = out_b[p] - (buf_a[p] - ped) * params.bg_scale;
}

@compute @workgroup_size(16, 16, 1)
fn atrous_reconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let p = gy * params.w + gid.x;
    let i = p * 3u;
    var d = out_b[p];
    if (params.has_mask == 1u) {
        d = d * clamp(sky_mask[p], 0.0, 1.0);
    } else if (params.has_mask == 2u) {
        d = d * (1.0 - clamp(sky_mask[p], 0.0, 1.0));
    }
    let l = buf_b[p];
    let ratio = (l + d) / (l + 1e-6);
    out_a[i] = clamp(buf_a[i] * ratio, 0.0, 1.0);
    out_a[i + 1u] = clamp(buf_a[i + 1u] * ratio, 0.0, 1.0);
    out_a[i + 2u] = clamp(buf_a[i + 2u] * ratio, 0.0, 1.0);
}
