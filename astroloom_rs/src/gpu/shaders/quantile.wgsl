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

@compute @workgroup_size(16, 16, 1)
fn hist_sample_2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sx = gid.x * qparams.stride;
    let sy = gid.y * qparams.stride;
    if (sx >= qparams.w || sy >= qparams.h) {
        return;
    }
    let scale = select(1.0, qparams.scale_max, qparams.scale_max > 0.0);
    let val = clamp(q_src[sy * qparams.w + sx] / scale, 0.0, 1.0);
    let bin = min(4095u, u32(round(val * 4095.0)));
    atomicAdd(&hist_and_out[bin], 1u);
    atomicAdd(&hist_and_out[4096u], 1u);
}

@compute @workgroup_size(16, 16, 1)
fn hist_sample_rgb_masked(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sx = gid.x * qparams.stride;
    let sy = gid.y * qparams.stride;
    if (sx >= qparams.w || sy >= qparams.h) {
        return;
    }
    let p = sy * qparams.w + sx;
    if (qparams.has_mask != 0u && q_mask[p] <= 0.5) {
        return;
    }
    let i = p * 3u;
    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        let val = clamp(q_src[i + ch], 0.0, 1.0);
        let bin = min(4095u, u32(round(val * 4095.0)));
        atomicAdd(&hist_and_out[bin], 1u);
        atomicAdd(&hist_and_out[4096u], 1u);
    }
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
                result = (f32(b) / 4095.0) * scale;
                break;
            }
        }
    }
    atomicStore(&hist_and_out[4097u], bitcast<u32>(result));
}
