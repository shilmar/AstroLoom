struct RlParams {
    w: u32,
    h: u32,
    ksize: u32,
    rad: i32,
    noise_threshold_sq: f32,
    has_deringing: u32,
    row_offset: u32,
    row_end: u32,
};

@group(0) @binding(0) var<uniform> params: RlParams;
@group(0) @binding(1) var<storage, read> img_in: array<f32>;
@group(0) @binding(2) var<storage, read> work_in: array<f32>;
@group(0) @binding(3) var<storage, read> psf: array<f32>;
@group(0) @binding(4) var<storage, read_write> img_out: array<f32>;
@group(0) @binding(5) var<storage, read> star_mask: array<f32>;
@group(0) @binding(6) var<storage, read> deringing_floor: array<f32>;

fn reflect_index(idx_in: i32, max_len: u32) -> u32 {
    let m = i32(max_len);
    if (m <= 1) {
        return 0u;
    }
    var idx = idx_in;
    loop {
        if (idx >= 0 && idx < m) {
            break;
        }
        if (idx < 0) {
            idx = -idx - 1;
        } else {
            idx = 2 * m - 1 - idx;
        }
    }
    return u32(idx);
}

// Max ksize = 49 (rad <= 24) -> tile dim <= 16 + 48 = 64 -> 64*64 = 4096 floats (16 KiB)
var<workgroup> rl_tile: array<f32, 4096>;

fn load_tile(wg: vec3<u32>, lid: vec3<u32>, rad: i32) {
    let tile_w = 16 + 2 * rad;
    let base_x = i32(wg.x) * 16 - rad;
    let base_y = i32(params.row_offset + wg.y * 16u) - rad;
    let total = u32(tile_w * tile_w);
    let tid = lid.y * 16u + lid.x;

    for (var i: u32 = tid; i < total; i = i + 256u) {
        let ty = i32(i) / tile_w;
        let tx = i32(i) % tile_w;
        let gy = reflect_index(base_y + ty, params.h);
        let gx = reflect_index(base_x + tx, params.w);
        rl_tile[i] = img_in[gy * params.w + gx];
    }
}

fn convolve_from_tile(lid: vec3<u32>, rad: i32) -> f32 {
    let tile_w = 16 + 2 * rad;
    let cx = i32(lid.x) + rad;
    let cy = i32(lid.y) + rad;
    var sum: f32 = 0.0;
    var k_idx: u32 = 0u;
    for (var ky: i32 = -rad; ky <= rad; ky = ky + 1) {
        let row_off = (cy + ky) * tile_w + cx;
        for (var kx: i32 = -rad; kx <= rad; kx = kx + 1) {
            sum = sum + rl_tile[u32(row_off + kx)] * psf[k_idx];
            k_idx = k_idx + 1u;
        }
    }
    return sum;
}

// Pass A: img_in = est, work_in = work -> img_out = ratio
@compute @workgroup_size(16, 16, 1)
fn rl_forward_ratio(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let rad = params.rad;
    let gy = params.row_offset + gid.y;
    if (rad <= 24) {
        load_tile(wg, lid, rad);
        workgroupBarrier();
        if (gid.x >= params.w || gy >= params.row_end) {
            return;
        }
        let conv = convolve_from_tile(lid, rad);
        let idx = gy * params.w + gid.x;
        img_out[idx] = work_in[idx] / (conv + 1e-6);
    } else if (gid.x < params.w && gy < params.row_end) {
        var conv: f32 = 0.0;
        var k_idx: u32 = 0u;
        for (var ky: i32 = -rad; ky <= rad; ky = ky + 1) {
            let ry = reflect_index(i32(gy) + ky, params.h) * params.w;
            for (var kx: i32 = -rad; kx <= rad; kx = kx + 1) {
                let rx = reflect_index(i32(gid.x) + kx, params.w);
                conv = conv + img_in[ry + rx] * psf[k_idx];
                k_idx = k_idx + 1u;
            }
        }
        let idx = gy * params.w + gid.x;
        img_out[idx] = work_in[idx] / (conv + 1e-6);
    }
}

// Pass B: img_in = ratio, work_in = est_cur, psf = psf_flipped -> img_out = est_next
@compute @workgroup_size(16, 16, 1)
fn rl_backproj_update(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let rad = params.rad;
    let gy = params.row_offset + gid.y;
    var b_proj: f32 = 0.0;
    if (rad <= 24) {
        load_tile(wg, lid, rad);
        workgroupBarrier();
        if (gid.x >= params.w || gy >= params.row_end) {
            return;
        }
        b_proj = convolve_from_tile(lid, rad);
    } else if (gid.x < params.w && gy < params.row_end) {
        var k_idx: u32 = 0u;
        for (var ky: i32 = -rad; ky <= rad; ky = ky + 1) {
            let ry = reflect_index(i32(gy) + ky, params.h) * params.w;
            for (var kx: i32 = -rad; kx <= rad; kx = kx + 1) {
                let rx = reflect_index(i32(gid.x) + kx, params.w);
                b_proj = b_proj + img_in[ry + rx] * psf[k_idx];
                k_idx = k_idx + 1u;
            }
        }
    } else {
        return;
    }

    let idx = gy * params.w + gid.x;
    let delta = b_proj - 1.0;
    var update_factor = b_proj;
    if (params.noise_threshold_sq > 0.0) {
        let cur_est = max(work_in[idx], 0.05);
        let local_thresh_sq = params.noise_threshold_sq / (cur_est * cur_est);
        let delta_sq = delta * delta;
        let damp_weight = delta_sq / (delta_sq + local_thresh_sq + 1e-7);
        update_factor = 1.0 + delta * damp_weight;
    }
    var new_est = clamp(work_in[idx] * update_factor, 0.0, 1.0);
    if (params.has_deringing != 0u) {
        if (star_mask[idx] > 0.1) {
            let floor_val = deringing_floor[idx];
            if (new_est < floor_val) {
                new_est = floor_val;
            }
        }
    }
    img_out[idx] = new_est;
}

// Separable 1D+1D RL passes (reusing exact same rl_bgl; psf holds kx/ky or flipped variants).
@compute @workgroup_size(16, 16, 1)
fn rl_sep_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let rad = params.rad;
    let row_off = gy * params.w;
    var sum: f32 = 0.0;
    var k_idx: u32 = 0u;
    for (var kx: i32 = -rad; kx <= rad; kx = kx + 1) {
        let rx = reflect_index(i32(gid.x) + kx, params.w);
        sum = sum + img_in[row_off + rx] * psf[k_idx];
        k_idx = k_idx + 1u;
    }
    img_out[row_off + gid.x] = sum;
}

@compute @workgroup_size(16, 16, 1)
fn rl_sep_v_ratio(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let rad = params.rad;
    var conv: f32 = 0.0;
    var k_idx: u32 = 0u;
    for (var ky: i32 = -rad; ky <= rad; ky = ky + 1) {
        let ry = reflect_index(i32(gy) + ky, params.h) * params.w;
        conv = conv + img_in[ry + gid.x] * psf[k_idx];
        k_idx = k_idx + 1u;
    }
    let idx = gy * params.w + gid.x;
    img_out[idx] = work_in[idx] / (conv + 1e-6);
}

@compute @workgroup_size(16, 16, 1)
fn rl_sep_v_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gy = params.row_offset + gid.y;
    if (gid.x >= params.w || gy >= params.row_end) {
        return;
    }
    let rad = params.rad;
    var b_proj: f32 = 0.0;
    var k_idx: u32 = 0u;
    for (var ky: i32 = -rad; ky <= rad; ky = ky + 1) {
        let ry = reflect_index(i32(gy) + ky, params.h) * params.w;
        b_proj = b_proj + img_in[ry + gid.x] * psf[k_idx];
        k_idx = k_idx + 1u;
    }
    let idx = gy * params.w + gid.x;
    let delta = b_proj - 1.0;
    var update_factor = b_proj;
    if (params.noise_threshold_sq > 0.0) {
        let cur_est = max(work_in[idx], 0.05);
        let local_thresh_sq = params.noise_threshold_sq / (cur_est * cur_est);
        let delta_sq = delta * delta;
        let damp_weight = delta_sq / (delta_sq + local_thresh_sq + 1e-7);
        update_factor = 1.0 + delta * damp_weight;
    }
    var new_est = clamp(work_in[idx] * update_factor, 0.0, 1.0);
    if (params.has_deringing != 0u) {
        if (star_mask[idx] > 0.1) {
            let floor_val = deringing_floor[idx];
            if (new_est < floor_val) {
                new_est = floor_val;
            }
        }
    }
    img_out[idx] = new_est;
}
