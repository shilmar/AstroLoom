"""Tests de paridad numérica y bordes para los kernels Rust optimizados de la Ola 3."""
from unittest.mock import MagicMock, patch

import astroloom_rs
import cv2
import numpy as np
import pytest


def test_stacking_l1_tiled_kernels_parity():
    rng = np.random.default_rng(42)
    # 1. Tamaño pequeño que cruza varios tiles de 64 elementos + resto
    data = rng.uniform(0.05, 0.95, size=(9, 145)).astype(np.float32)
    # Añadir outliers y centinelas -1.0
    data[0, 10] = 5.0
    data[1, 10] = -1.0
    data[:, 70] = -1.0  # todos inválidos -> 0.0
    data[2:5, 130] = -1.0  # parciales

    med_rs = np.asarray(astroloom_rs.median_kernel(data))
    for j in range(data.shape[1]):
        valid = data[:, j][data[:, j] >= 0.0]
        exp = float(np.median(valid)) if valid.size else 0.0
        assert abs(float(med_rs[j]) - exp) < 1e-5

    weights = np.ones(data.shape[0], dtype=np.float32)
    ks_rs = np.asarray(astroloom_rs.kappa_sigma_kernel(data, 2.0, weights))
    assert ks_rs[70] == pytest.approx(0.0, abs=1e-6)
    # El outlier 5.0 en columna 10 debe ser rechazado (resultado < 1.0)
    assert 0.0 <= float(ks_rs[10]) <= 1.0

    pct_rs = np.asarray(astroloom_rs.percentile_kernel(data, 20.0))
    assert pct_rs[70] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 <= float(pct_rs[10]) <= 1.0

    # 2. Pila grande (> 128 frames -> ruta heap de tiling)
    big = rng.uniform(0.1, 0.9, size=(140, 135)).astype(np.float32)
    med_big = np.asarray(astroloom_rs.median_kernel(big))
    np.testing.assert_allclose(med_big, np.median(big, axis=0), atol=1e-5)

    ks_big = np.asarray(astroloom_rs.kappa_sigma_kernel(big, 2.5, np.ones(140, dtype=np.float32)))
    assert ks_big.shape == (135,)
    assert np.all(np.isfinite(ks_big))


def test_median_kernel_u16_parity_and_cfa_chunked(tmp_path):
    rng = np.random.default_rng(7)
    for n_frames in (5, 6, 135):
        arr = rng.integers(0, 65535, size=(n_frames, 137), dtype=np.uint16)
        res = np.asarray(astroloom_rs.median_kernel_u16(arr))
        exp = np.median(arr.astype(np.float32), axis=0)
        assert res.dtype == np.float32
        np.testing.assert_allclose(res, exp, atol=1e-4)

    # Verificar que _median_stack_chunked usa binarios uint16 (mitad de bytes) para CFA RAW
    from core.stacking import calibration as cal_mod

    h, w = 24, 32
    frames = [rng.integers(500, 4000, size=(h, w), dtype=np.uint16) for _ in range(3)]
    paths = [str(tmp_path / f"dark_{i}.cr3") for i in range(3)]
    for p in paths:
        open(p, "wb").close()

    by_path = dict(zip(paths, frames))

    class _FakeRaw:
        def __init__(self, arr):
            # Simular búfer C de libraw que se invalida al cerrar el contexto
            self.raw_image = arr.copy()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.raw_image.fill(0)
            return False

    with patch.object(cal_mod, "_is_raw_file", return_value=True), \
         patch.object(cal_mod, "get_raw_cfa_dimensions", return_value=(h, w)), \
         patch.object(cal_mod.rawpy, "imread", side_effect=lambda p: _FakeRaw(by_path[p])):
        master = cal_mod._median_stack_chunked(paths, chunk_size=10, temp_dir=str(tmp_path))

    exp = np.median(np.stack([f.astype(np.float32) for f in frames], axis=0), axis=0)
    assert master.shape == (h, w)
    assert master.dtype == np.float32
    np.testing.assert_allclose(master, exp, atol=1e-4)


def test_prepare_star_detection_u8_rs_parity_and_detect_sky_stars():
    from core.stacking.alignment import _POW_06_LUT, build_eroded_star_mask, detect_sky_stars

    rng = np.random.default_rng(11)
    h, w = 96, 128
    rgb = rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:60, :] = 255

    gray_rs, stretched_rs = astroloom_rs.prepare_star_detection_u8_rs(rgb, mask)

    gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_ref = np.clip(gray_f * 255.0, 0, 255).astype(np.uint8)
    masked_gray = cv2.bitwise_and(gray_f, gray_f, mask=mask)
    stretched_ref = _POW_06_LUT[np.clip(masked_gray * np.float32(4095.0), 0, 4095).astype(np.uint16)]

    assert np.max(np.abs(gray_rs.astype(np.int16) - gray_ref.astype(np.int16))) <= 1
    assert np.max(np.abs(stretched_rs.astype(np.int16) - stretched_ref.astype(np.int16))) <= 1
    assert np.all(stretched_rs[60:, :] == 0)

    # Verificar compatibilidad 3-tupla y 4-tupla en detect_sky_stars
    sky = np.zeros((h, w), dtype=np.float32)
    sky[:70, :] = 1.0
    pre = build_eroded_star_mask(sky, (h, w))
    r3 = detect_sky_stars(rgb, sky_mask=sky, pre_eroded_mask=pre)
    r4 = detect_sky_stars(rgb, sky_mask=sky, pre_eroded_mask=pre, return_gray_u8=True)
    assert len(r3) == 3
    assert len(r4) == 4
    assert r4[3].shape == (h, w) and r4[3].dtype == np.uint8


def test_accumulate_weighted_window_inplace_rs_parity():
    rng = np.random.default_rng(21)
    h, w = 48, 64
    frames = [rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32) for _ in range(3)]
    warped = [rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32) for _ in range(3)]
    masks = [rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32) for _ in range(3)]
    weights = [0.25, 0.5, 0.25]

    # Con máscara y suelo
    sky_acc = np.zeros((h, w, 3), dtype=np.float32)
    w_acc = np.zeros((h, w, 1), dtype=np.float32)
    gnd_acc = np.zeros((h, w, 3), dtype=np.float32)

    sky_ref = np.zeros_like(sky_acc)
    w_ref = np.zeros_like(w_acc)
    gnd_ref = np.zeros_like(gnd_acc)

    for ws, wm, fj, wt in zip(warped, masks, frames, weights):
        astroloom_rs.accumulate_weighted_window_inplace_rs(
            sky_acc, w_acc, ws, wt, warped_mask=wm, ground_accum=gnd_acc, frame_j=fj
        )
        sky_ref += ws * wm[..., None] * wt
        w_ref += wm[..., None] * wt
        gnd_ref += fj * wt

    np.testing.assert_allclose(sky_acc, sky_ref, atol=1e-5)
    np.testing.assert_allclose(w_acc, w_ref, atol=1e-5)
    np.testing.assert_allclose(gnd_acc, gnd_ref, atol=1e-5)

    # Sin máscara y sin suelo
    sky_acc2 = np.zeros((h, w, 3), dtype=np.float32)
    w_acc2 = np.zeros((h, w, 1), dtype=np.float32)
    for ws, wt in zip(warped, weights):
        astroloom_rs.accumulate_weighted_window_inplace_rs(sky_acc2, w_acc2, ws, wt)
    np.testing.assert_allclose(sky_acc2, sum(ws * wt for ws, wt in zip(warped, weights)), atol=1e-5)
    np.testing.assert_allclose(w_acc2, np.full((h, w, 1), sum(weights), dtype=np.float32), atol=1e-5)


def test_compose_sky_ground_sdf_rs_parallel_consistency():
    h, w = 96, 128
    sky = np.full((h, w, 3), 0.3, dtype=np.float32)
    sky[10:30, 20:40] = 0.85
    gnd = np.full((h, w, 3), 0.15, dtype=np.float32)
    # Ramas oscuras sobresaliendo cerca del horizonte
    gnd[42:52, 50:70] = 0.01

    mask = np.zeros((h, w), dtype=np.float32)
    mask[:48, :] = 1.0
    sdf = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        sdf[y, :] = float(48 - y)

    out1 = astroloom_rs.compose_sky_ground_sdf_rs(sky, gnd, sdf, mask, 8.0, 0.5)
    sky_in = sky.copy()
    astroloom_rs.compose_sky_ground_sdf_inplace_rs(sky_in, gnd, sdf, mask, 8.0, 0.5)

    np.testing.assert_allclose(sky_in, out1, atol=1e-6)
    assert float(out1.min()) >= 0.0 and float(out1.max()) <= 1.0
    # Cielo lejano conserva cielo; suelo lejano conserva suelo
    np.testing.assert_allclose(out1[15, 25], sky[15, 25], atol=1e-4)
    np.testing.assert_allclose(out1[80, 60], gnd[80, 60], atol=1e-4)


def test_startrails_fused_ground_acc_blend_dilate_and_streaks():
    rng = np.random.default_rng(33)
    h, w = 64, 80
    f0 = rng.uniform(0.05, 0.2, size=(h, w, 3)).astype(np.float32)
    f1 = rng.uniform(0.05, 0.2, size=(h, w, 3)).astype(np.float32)
    f1[20, 30] = [0.9, 0.7, 0.5]

    sky_acc = f0.copy()
    gnd_acc = f0.copy()
    pd = np.zeros_like(f0)
    cd = np.zeros_like(f0)
    pd[10, 10] = [0.5, 0.5, 0.5]
    cd[10, 10] = [0.4, 0.4, 0.4]

    astroloom_rs.accumulate_startrail_step_rs(
        sky_acc, f1, weight=0.8, prev_dilated=pd, curr_dilated=cd, w_bridge=0.9, ground_acc=gnd_acc
    )
    np.testing.assert_allclose(gnd_acc, f0 + f1, atol=1e-5)
    exp_sky = np.maximum(f0, f1 * 0.8)
    exp_sky[10, 10] = np.maximum(exp_sky[10, 10], 0.4 * 0.9)
    np.testing.assert_allclose(sky_acc, exp_sky, atol=1e-5)

    # blend_sky_ground_inplace_rs
    mask_2d = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    sky_copy = sky_acc.copy()
    gnd_clean = gnd_acc * 0.5
    astroloom_rs.blend_sky_ground_inplace_rs(sky_copy, gnd_clean, mask_2d)
    exp_blend = np.clip(sky_acc * mask_2d[..., None] + gnd_clean * (1.0 - mask_2d[..., None]), 0.0, 1.0)
    np.testing.assert_allclose(sky_copy, exp_blend, atol=1e-5)

    # extract_dilated_stars_rs
    sky_img = np.full((h, w, 3), 0.05, dtype=np.float32)
    sky_img[15, 25] = [0.9, 0.6, 0.3]
    sky_img[55, 25] = [0.9, 0.9, 0.9]  # en zona de suelo
    sky_bool = np.zeros((h, w), dtype=bool)
    sky_bool[:40, :] = True
    dil = astroloom_rs.extract_dilated_stars_rs(sky_img, radius=3, threshold_factor=3.0, sky_mask=sky_bool)
    assert dil.shape == (h, w, 3)
    assert dil[15, 25, 0] > 0.7
    assert dil[15, 28, 0] > 0.7  # dilatada 3 px
    assert float(np.max(dil[45:, :])) == 0.0  # suelo limpio

    # replace_streaks_rs (sin mutar curr_img)
    curr = f1.copy()
    prev = f0.copy()
    nxt = rng.uniform(0.02, 0.15, size=(h, w, 3)).astype(np.float32)
    smask = np.zeros((h, w), dtype=np.uint8)
    smask[18:23, 28:35] = 255

    replaced = astroloom_rs.replace_streaks_rs(curr, smask, prev_img=prev, next_img=nxt)
    exp_rep = curr.copy()
    exp_rep[smask > 0] = np.minimum(prev, nxt)[smask > 0]
    np.testing.assert_allclose(replaced, exp_rep, atol=1e-6)
    np.testing.assert_allclose(curr, f1, atol=0.0)  # entrada intacta


def test_recover_star_trail_colors_rs_optimized():
    h, w = 80, 96
    img = np.full((h, w, 3), 0.04, dtype=np.float32)
    # Halo naranja saturado rodeando un núcleo blanco quemado
    cv2.circle(img, (48, 30), 6, (0.85, 0.45, 0.12), -1)
    cv2.circle(img, (48, 30), 2, (0.98, 0.96, 0.95), -1)
    # Suelo abajo
    img[60:, :] = [0.2, 0.25, 0.18]
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:55, :] = 1.0

    out = astroloom_rs.recover_star_trail_colors_rs(
        img, saturation_boost=1.6, core_recovery=0.7, sky_mask=sky_mask, bg_protect=True
    )
    assert out.shape == (h, w, 3)
    # Suelo protegido sin cambios
    np.testing.assert_allclose(out[65:, :], img[65:, :], atol=1e-5)
    # El núcleo quemado debe haber recuperado saturación (R > B significativamente)
    assert float(out[30, 48, 0] - out[30, 48, 2]) > float(img[30, 48, 0] - img[30, 48, 2]) + 0.05


def test_meteors_kernels_optimized_and_fused():
    rng = np.random.default_rng(99)

    # 1. compute_meteor_capsule_mask_rs (secuencial <65536 y paralelo >=65536)
    m_small = astroloom_rs.compute_meteor_capsule_mask_rs(64, 64, (10.0, 10.0), (50.0, 50.0), 6.0, 8.0)
    assert m_small[30, 30] == pytest.approx(1.0, abs=1e-5)
    assert m_small[0, 63] == pytest.approx(0.0, abs=1e-5)

    m_big = astroloom_rs.compute_meteor_capsule_mask_rs(300, 300, (50.0, 50.0), (250.0, 250.0), 8.0, 10.0)
    assert m_big[150, 150] == pytest.approx(1.0, abs=1e-5)

    # 2. estimate_channel_percentile_rs single-pass RGB
    patch = rng.uniform(0.02, 0.3, size=(50, 60, 3)).astype(np.float32)
    pmask = np.zeros((50, 60), dtype=np.uint8)
    pmask[20:30, 20:40] = 1
    p_rs = astroloom_rs.estimate_channel_percentile_rs(patch, pmask, 30.0)
    p_ref = np.percentile(patch[pmask == 0], 30.0, axis=0)
    np.testing.assert_allclose(p_rs, p_ref, atol=1e-5)

    # 3. extract_meteor_net_patch_rs paridad con pipeline Python
    patch_m = rng.normal(0.08, 0.008, size=(70, 90, 3)).clip(0.0, 1.0).astype(np.float32)
    cv2.line(patch_m, (15, 35), (75, 35), (0.85, 0.90, 0.80), thickness=2)
    delta_rs, mask_rs = astroloom_rs.extract_meteor_net_patch_rs(patch_m, (15.0, 35.0), (75.0, 35.0), 6.0, 8.0)

    cap = astroloom_rs.compute_meteor_capsule_mask_rs(70, 90, (15.0, 35.0), (75.0, 35.0), 6.0, 8.0)
    is_sky = cap <= 0.5
    bg_ref = np.percentile(patch_m[is_sky], 30.0, axis=0).astype(np.float32)
    delta_ref = patch_m - bg_ref
    np.testing.assert_allclose(delta_rs, delta_ref, atol=1e-5)
    assert mask_rs[35, 45] > 0.85
    assert mask_rs[2, 2] < 0.05

    # 4. blend_meteor_capsule_lighten_rs Caso 1 (homografía incremental) y Caso 3 (offset acotado)
    out_h = np.full((120, 140, 3), 0.1, dtype=np.float32)
    H = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 15.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    res_h = astroloom_rs.blend_meteor_capsule_lighten_rs(out_h, delta_rs + 0.1, mask_rs, homography=H)
    assert res_h[35 + 15, 45 + 20, 1] > 0.6
    assert res_h[5, 5, 0] == pytest.approx(0.1, abs=1e-6)

    out_off = np.full((120, 140, 3), 0.1, dtype=np.float32)
    res_off = astroloom_rs.blend_meteor_capsule_lighten_rs(out_off, delta_rs + 0.1, mask_rs, x_offset=20, y_offset=15)
    assert res_off[35 + 15, 45 + 20, 1] > 0.6
    assert res_off[5, 5, 0] == pytest.approx(0.1, abs=1e-6)

    # 5. merge_collinear_segments_rs incremental
    segs = [
        ((0.0, 0.0), (20.0, 0.0), 20.0, 2.0),
        ((30.0, 0.5), (50.0, 0.5), 20.0, 3.0),
        ((60.0, 1.0), (80.0, 1.0), 20.0, 2.5),
        ((10.0, 80.0), (10.0, 110.0), 30.0, 2.0),  # ortogonal
    ]
    merged = astroloom_rs.merge_collinear_segments_rs(segs, max_gap=20.0, angle_tol=10.0, min_seed_len=12.0)
    assert len(merged) == 2
    lengths = sorted(m[2] for m in merged)
    assert lengths[0] == pytest.approx(30.0, abs=0.5)
    assert lengths[1] == pytest.approx(80.0, abs=1.0)

    # 6. meteor_detect_preprocess_rs (RGB 3D + sky_mask_u8) vs pipeline anterior
    bg = rng.normal(0.08, 0.006, size=(120, 160, 3)).clip(0.0, 1.0).astype(np.float32)
    curr = bg.copy()
    cv2.line(curr, (30, 25), (120, 45), (0.75, 0.80, 0.70), thickness=2)
    cv2.line(curr, (30, 100), (120, 105), (0.85, 0.85, 0.85), thickness=2)  # en el suelo (enmascarado)
    sky_u8 = np.zeros((120, 160), dtype=np.uint8)
    sky_u8[:85, :] = 1

    diff_rs, bin_rs, med_rs, mad_rs, thresh_rs = astroloom_rs.meteor_detect_preprocess_rs(
        curr, bg, sky_mask_u8=sky_u8, sensitivity_sigma=4.0
    )
    g_c = cv2.cvtColor(curr, cv2.COLOR_RGB2GRAY)
    g_b = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY)
    diff_old, _, _, med_old, mad_old = astroloom_rs.meteor_positive_diff_and_stats_rs(g_c, g_b)
    diff_old *= sky_u8
    thresh_old = med_old + (4.0 * 0.72) * max(1.4826 * mad_old, 0.0025)
    bin_old = (cv2.GaussianBlur(diff_old, (3, 3), 0.8) > thresh_old).astype(np.uint8) * 255

    assert abs(med_rs - med_old) < 1e-5
    assert abs(mad_rs - mad_old) < 1e-5
    assert abs(thresh_rs - thresh_old) < 1e-5
    np.testing.assert_allclose(diff_rs, diff_old, atol=1e-5)
    # Al menos 99.8% de paridad exacta en la máscara binaria (bordes de redondeo mínimo)
    assert float(np.mean(bin_rs == bin_old)) > 0.998
    assert np.all(bin_rs[90:, :] == 0)
