struct QuantileParams {
    w: u32,
    h: u32,
    stride: u32,
    quantile: f32,
    has_mask: u32,
    scale_max: f32,
    empty_fallback: f32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> qparams: QuantileParams;
@group(0) @binding(1) var<storage, read> q_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> hist_and_out: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> q_mask: array<f32>;

// Exact 16 KiB (4096 * 4 B), matching the WebGPU minimum maxComputeWorkgroupStorageSize.
// Bins use sqrt compression over [0, scale_max] for finer shadow/edge precision.
var<workgroup> wg_hist: array<atomic<u32>, 4096>;

fn value_to_bin(raw: f32, scale: f32) -> u32 {
    let norm = sqrt(clamp(raw / scale, 0.0, 1.0));
    return min(4095u, u32(round(norm * 4095.0)));
}

fn flush_wg_hist(lid: u32) {
    var local_total: u32 = 0u;
    for (var idx: u32 = lid; idx < 4096u; idx = idx + 256u) {
        let c = atomicLoad(&wg_hist[idx]);
        if (c > 0u) {
            atomicAdd(&hist_and_out[idx], c);
            local_total = local_total + c;
        }
    }
    if (local_total > 0u) {
        atomicAdd(&hist_and_out[4096u], local_total);
    }
}

@compute @workgroup_size(16, 16, 1)
fn hist_sample_2d(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    for (var idx: u32 = lid; idx < 4096u; idx = idx + 256u) {
        atomicStore(&wg_hist[idx], 0u);
    }
    workgroupBarrier();

    let sx = gid.x * qparams.stride;
    let sy = gid.y * qparams.stride;
    if (sx < qparams.w && sy < qparams.h) {
        let scale = select(1.0, qparams.scale_max, qparams.scale_max > 0.0);
        let bin = value_to_bin(q_src[sy * qparams.w + sx], scale);
        atomicAdd(&wg_hist[bin], 1u);
    }
    workgroupBarrier();
    flush_wg_hist(lid);
}

@compute @workgroup_size(16, 16, 1)
fn hist_sample_rgb_masked(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    for (var idx: u32 = lid; idx < 4096u; idx = idx + 256u) {
        atomicStore(&wg_hist[idx], 0u);
    }
    workgroupBarrier();

    let sx = gid.x * qparams.stride;
    let sy = gid.y * qparams.stride;
    if (sx < qparams.w && sy < qparams.h) {
        let p = sy * qparams.w + sx;
        if (qparams.has_mask == 0u || q_mask[p] > 0.5) {
            let scale = select(1.0, qparams.scale_max, qparams.scale_max > 0.0);
            let i = p * 3u;
            for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
                let bin = value_to_bin(q_src[i + ch], scale);
                atomicAdd(&wg_hist[bin], 1u);
            }
        }
    }
    workgroupBarrier();
    flush_wg_hist(lid);
}

@compute @workgroup_size(1, 1, 1)
fn resolve_quantile() {
    let total = atomicLoad(&hist_and_out[4096u]);
    let scale = select(1.0, qparams.scale_max, qparams.scale_max > 0.0);
    var result: f32 = qparams.empty_fallback;
    if (total > 0u) {
        let target_rank = u32(round(f32(total - 1u) * clamp(qparams.quantile, 0.0, 1.0)));
        var acc: u32 = 0u;
        for (var b: u32 = 0u; b < 4096u; b = b + 1u) {
            acc = acc + atomicLoad(&hist_and_out[b]);
            if (acc > target_rank) {
                let u = f32(b) / 4095.0;
                result = u * u * scale;
                break;
            }
        }
    }
    atomicStore(&hist_and_out[4097u], bitcast<u32>(result));
}
