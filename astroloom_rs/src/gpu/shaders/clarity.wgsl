struct ClarityParams {
    w: u32,
    h: u32,
    radius: i32,
    _pad0: u32,
    factor: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<uniform> params: ClarityParams;
@group(0) @binding(1) var<storage, read> src_a: array<f32>;
@group(0) @binding(2) var<storage, read> src_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_a: array<f32>;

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
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;
    dst_a[p] = 0.2126 * src_a[i] + 0.7152 * src_a[i + 1u] + 0.0722 * src_a[i + 2u];
}

var<workgroup> h_tile: array<f32, 512>;

@compute @workgroup_size(256, 1, 1)
fn box_blur_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let y = min(wg.y, params.h - 1u);
    let row = y * params.w;
    let r = params.radius;

    if (r <= 128) {
        let tile_x0 = i32(wg.x) * 256;
        let tile_len = u32(256 + 2 * r);
        for (var idx: u32 = lid.x; idx < tile_len; idx = idx + 256u) {
            let gx = reflect_idx(tile_x0 - r + i32(idx), params.w);
            h_tile[idx] = src_a[row + gx];
        }
        workgroupBarrier();

        if (gid.x < params.w && wg.y < params.h) {
            let c = i32(lid.x) + r;
            var acc: f32 = 0.0;
            for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
                acc = acc + h_tile[c + dx];
            }
            dst_a[row + gid.x] = acc / f32(2 * r + 1);
        }
    } else if (gid.x < params.w && wg.y < params.h) {
        let xi = i32(gid.x);
        var acc: f32 = 0.0;
        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
            acc = acc + src_a[row + reflect_idx(xi + dx, params.w)];
        }
        dst_a[row + gid.x] = acc / f32(2 * r + 1);
    }
}

var<workgroup> v_tile: array<f32, 2304>;

@compute @workgroup_size(16, 16, 1)
fn box_blur_v(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let r = params.radius;
    if (r <= 64) {
        let tile_y0 = i32(wg.y) * 16;
        let tile_h = u32(16 + 2 * r);
        let gx = min(wg.x * 16u + lid.x, params.w - 1u);
        for (var ty: u32 = lid.y; ty < tile_h; ty = ty + 16u) {
            let gy = reflect_idx(tile_y0 - r + i32(ty), params.h);
            v_tile[ty * 16u + lid.x] = src_a[gy * params.w + gx];
        }
        workgroupBarrier();

        if (gid.x < params.w && gid.y < params.h) {
            let cy = i32(lid.y) + r;
            var acc: f32 = 0.0;
            for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
                acc = acc + v_tile[u32(cy + dy) * 16u + lid.x];
            }
            dst_a[gid.y * params.w + gid.x] = acc / f32(2 * r + 1);
        }
    } else if (gid.x < params.w && gid.y < params.h) {
        let x = gid.x;
        let yi = i32(gid.y);
        var acc: f32 = 0.0;
        for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
            acc = acc + src_a[reflect_idx(yi + dy, params.h) * params.w + x];
        }
        dst_a[gid.y * params.w + x] = acc / f32(2 * r + 1);
    }
}

@compute @workgroup_size(16, 16, 1)
fn clarity_fuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.w || gid.y >= params.h) {
        return;
    }
    let p = gid.y * params.w + gid.x;
    let i = p * 3u;
    let r = src_a[i];
    let g = src_a[i + 1u];
    let b = src_a[i + 2u];
    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let new_l = clamp(l + (l - src_b[p]) * params.factor, 1e-6, 1.0);
    let ratio = new_l / max(l, 1e-6);
    dst_a[i] = clamp(r * ratio, 0.0, 1.0);
    dst_a[i + 1u] = clamp(g * ratio, 0.0, 1.0);
    dst_a[i + 2u] = clamp(b * ratio, 0.0, 1.0);
}
