# tests/test_ola1_optimizations.py
"""Pruebas de regresión para la Ola 1 (Startrails, Meteoros y Apilador)."""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading
import time
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import tifffile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ---------------------------------------------------------------------------
# 1. Startrails: sin doble calibración no-RAW + Time-Lapse post-resize
# ---------------------------------------------------------------------------

def test_startrails_non_raw_calibrated_once_not_twice(tmp_path):
    from core.startrails import generate_startrail

    # Luz uniforme 0.60, dark 0.10, flat 1.0 -> (0.60 - 0.10) / 1.0 = 0.50
    # Si hubiera doble calibración daría 0.40.
    h, w = 32, 32
    light_arr = np.full((h, w, 3), 0.60, dtype=np.float32)
    dark_arr = np.full((h, w, 3), 0.10, dtype=np.float32)
    flat_arr = np.full((h, w, 3), 0.50, dtype=np.float32)  # tras normalizar a media 1.0 -> 1.0

    l1 = str(tmp_path / "l1.tif")
    l2 = str(tmp_path / "l2.tif")
    d1 = str(tmp_path / "d1.tif")
    f1 = str(tmp_path / "f1.tif")
    tifffile.imwrite(l1, light_arr, photometric="rgb")
    tifffile.imwrite(l2, light_arr, photometric="rgb")
    tifffile.imwrite(d1, dark_arr, photometric="rgb")
    tifffile.imwrite(f1, flat_arr, photometric="rgb")

    out, _ = generate_startrail(
        files=[l1, l2],
        dark_files=[d1],
        flat_files=[f1],
        use_clean_ground=False,
    )
    assert out.shape == (h, w, 3)
    assert float(np.mean(out)) == pytest.approx(0.50, abs=1e-3)


def test_startrails_timelapse_reuses_ref0_and_composites_at_target_res(tmp_path, monkeypatch):
    import core.startrails as st_mod

    h, w = 80, 120
    f0 = str(tmp_path / "s0.tif")
    f1 = str(tmp_path / "s1.tif")
    arr0 = np.full((h, w, 3), 0.25, dtype=np.float32)
    arr1 = np.full((h, w, 3), 0.25, dtype=np.float32)
    arr1[10:14, 30:34, :] = 0.9
    tifffile.imwrite(f0, arr0, photometric="rgb")
    tifffile.imwrite(f1, arr1, photometric="rgb")

    mask = np.zeros((h, w), dtype=np.float32)
    mask[:40, :] = 1.0

    load_counts = {f0: 0, f1: 0}
    real_loader = st_mod.load_image_as_float32

    def _counting_loader(fp, *args, **kwargs):
        if fp in load_counts:
            load_counts[fp] += 1
        return real_loader(fp, *args, **kwargs)

    monkeypatch.setattr(st_mod, "load_image_as_float32", _counting_loader)

    vid_path = str(tmp_path / "tl.mp4")
    out, actual_vid = st_mod.generate_startrail(
        files=[f0, f1],
        mask=mask,
        use_clean_ground=True,
        ref_idx=0,
        timelapse_params={
            "enabled": True,
            "output_video_path": vid_path,
            "fps": 10.0,
            "resolution": "original",
        },
    )
    assert out.shape == (h, w, 3)
    # Toma 0 precargada para el suelo de timelapse debe reutilizarse sin segunda decodificación
    assert load_counts[f0] == 1
    assert load_counts[f1] == 1
    assert actual_vid == vid_path


# ---------------------------------------------------------------------------
# 2. Meteoros: LRU + dedup in-flight + sin timestamp + PSD ROI + culling RAM
# ---------------------------------------------------------------------------

def test_thread_safe_frame_cache_true_lru_inflight_dedup_and_seed(monkeypatch):
    import core.meteors as mt

    load_calls = {}
    barrier = threading.Event()

    def _slow_loader(path, max_dim=2400):
        load_calls[path] = load_calls.get(path, 0) + 1
        time.sleep(0.05)
        barrier.set()
        return np.full((8, 8, 3), float(len(path)), dtype=np.float32), 2.0

    monkeypatch.setattr(mt, "load_fast_meteor_frame", _slow_loader)

    cache = mt.ThreadSafeFrameCache(max_items=2)
    seeded = np.zeros((8, 8, 3), dtype=np.float32)
    cache.seed("ref.nef", seeded, 1.5)

    # Seed evita cualquier llamada al cargador
    img_r, sc_r = cache.get_or_load("ref.nef")
    assert img_r is seeded and sc_r == pytest.approx(1.5)
    assert load_calls == {}

    # 4 hilos concurrentes pidiendo la misma ruta solo deben decodificarla 1 vez
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda _: cache.get_or_load("f1.nef"), range(4)))
    assert load_calls["f1.nef"] == 1
    assert all(r[0] is results[0][0] for r in results)

    # LRU verdadero: tocar "ref.nef" la hace más reciente que "f1.nef"; al insertar "f2.nef" sale "f1.nef"
    cache.get_or_load("ref.nef")
    cache.get_or_load("f2.nef")
    assert "ref.nef" in cache.cache
    assert "f2.nef" in cache.cache
    assert "f1.nef" not in cache.cache


def test_detect_streaks_skips_unconditional_timestamp_read(monkeypatch):
    import core.meteors.detection as det_mod
    import core.meteors.models as models_mod

    monkeypatch.setattr(
        models_mod,
        "extract_frame_timestamp",
        lambda _p: (_ for _ in ()).throw(AssertionError("No debe leer EXIF/timestamp por frame en detección")),
    )
    img_bg = np.full((64, 64, 3), 0.1, dtype=np.float32)
    img_curr = img_bg.copy()
    cv2.line(img_curr, (10, 10), (50, 50), (0.9, 0.9, 0.9), 2)

    cands = det_mod.detect_streaks_in_frame(img_curr, img_bg, "dummy_01.nef", frame_idx=1)
    assert isinstance(cands, list)


def test_compose_skips_out_of_frame_meteor_without_full_percentile(tmp_path):
    from core.meteors.compositing import compose_meteor_shower_image
    from core.meteors.models import MeteorCandidate

    h, w = 80, 100
    base = np.full((h, w, 3), 0.12, dtype=np.float32)
    src = base.copy()
    cv2.line(src, (20, 20), (60, 40), (0.95, 0.95, 0.95), 2)
    src_path = str(tmp_path / "m_oof.tif")
    tifffile.imwrite(src_path, src, photometric="rgb")

    cand = MeteorCandidate(
        id=1,
        frame_index=1,
        filepath=src_path,
        filename="m_oof.tif",
        start_pt=(20.0, 20.0),
        end_pt=(60.0, 40.0),
        bbox=(18, 18, 62, 42),
        length_px=45.0,
        thickness_px=2.0,
        reprojected_start=(5000.0, 5000.0),
        reprojected_end=(5040.0, 5020.0),
        is_meteor=True,
    )
    H_far = np.array([[1.0, 0.0, 4980.0], [0.0, 1.0, 4980.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    out = compose_meteor_shower_image(base, [cand], {1: H_far}, boost_flux=1.0)
    np.testing.assert_allclose(out, base, atol=1e-6)


def test_export_meteor_layered_psd_warps_roi_only(tmp_path, monkeypatch):
    from core.meteors.compositing import export_meteor_layered_psd
    from core.meteors.models import MeteorCandidate

    h, w = 240, 320
    base = np.full((h, w, 3), 0.08, dtype=np.float32)
    src = base.copy()
    cv2.line(src, (40, 50), (90, 75), (0.9, 0.85, 0.8), 2)
    src_path = str(tmp_path / "m_roi.tif")
    tifffile.imwrite(src_path, src, photometric="rgb")

    cand = MeteorCandidate(
        id=7,
        frame_index=1,
        filepath=src_path,
        filename="m_roi.tif",
        start_pt=(40.0, 50.0),
        end_pt=(90.0, 75.0),
        bbox=(38, 48, 92, 77),
        length_px=56.0,
        thickness_px=2.0,
        is_meteor=True,
    )
    H = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    warp_dsizes = []
    real_warp = cv2.warpPerspective

    def _spy_warp(src_a, M, dsize, *args, **kwargs):
        warp_dsizes.append(tuple(dsize))
        return real_warp(src_a, M, dsize, *args, **kwargs)

    monkeypatch.setattr(cv2, "warpPerspective", _spy_warp)

    captured_layers = []

    def _fake_write_psd(output_path, pw, ph, depth, comp, layers):
        captured_layers.extend(layers)
        return output_path

    import core.psd_export as psd_mod
    monkeypatch.setattr(psd_mod, "write_psd_layers", _fake_write_psd)

    out_psd = str(tmp_path / "shower.psd")
    res = export_meteor_layered_psd(out_psd, base, [cand], {1: H}, return_path=True)
    assert res == out_psd
    assert len(warp_dsizes) == 1
    assert warp_dsizes[0][0] < w and warp_dsizes[0][1] < h
    assert len(captured_layers) == 2
    m_layer = captured_layers[1]
    assert m_layer["left"] >= 40 and m_layer["top"] >= 40
    assert float(np.max(m_layer["rgb"])) > 0.2


def test_render_meteor_proxy_filters_active_ids_in_ram(tmp_path):
    from core.meteors.compositing import build_meteor_proxy_cache, render_meteor_proxy_at_time
    from core.meteors.models import MeteorCandidate

    h, w = 120, 160
    base = np.full((h, w, 3), 0.10, dtype=np.float32)
    src = base.copy()
    cv2.line(src, (20, 25), (60, 25), (0.95, 0.95, 0.95), 3)
    cv2.line(src, (90, 80), (130, 80), (0.95, 0.95, 0.95), 3)
    src_path = str(tmp_path / "m_cull.tif")
    tifffile.imwrite(src_path, src, photometric="rgb")

    c1 = MeteorCandidate(
        id=1, frame_index=1, filepath=src_path, filename="m_cull.tif",
        start_pt=(20.0, 25.0), end_pt=(60.0, 25.0), bbox=(18, 22, 62, 28),
        length_px=40.0, thickness_px=3.0, is_meteor=True, is_sporadic=False,
    )
    c2 = MeteorCandidate(
        id=2, frame_index=1, filepath=src_path, filename="m_cull.tif",
        start_pt=(90.0, 80.0), end_pt=(130.0, 80.0), bbox=(88, 77, 132, 83),
        length_px=40.0, thickness_px=3.0, is_meteor=True, is_sporadic=False,
    )
    cache = build_meteor_proxy_cache(base, [c1, c2], {1: np.eye(3, dtype=np.float32)}, max_dim=160)
    assert cache["cached_cand_ids"] == {1, 2}

    img_both = render_meteor_proxy_at_time(cache, None, active_ids={1, 2})
    img_only_1 = render_meteor_proxy_at_time(cache, None, active_ids={1})
    img_none = render_meteor_proxy_at_time(cache, None, active_ids=set())

    assert float(np.max(img_both[20:30, 20:60])) > 0.4
    assert float(np.max(img_both[75:85, 90:130])) > 0.4
    assert float(np.max(img_only_1[20:30, 20:60])) > 0.4
    assert float(np.max(img_only_1[75:85, 90:130])) < 0.2
    assert float(np.max(img_none[20:30, 20:60])) < 0.2


# ---------------------------------------------------------------------------
# 3. Apilador: SDF precalculado + in_place + shared arrays + icc + pre_eroded
# ---------------------------------------------------------------------------

def test_compose_sky_ground_precomputed_sdf_and_three_region_inplace(monkeypatch):
    from core.stacking.compositing import (
        compose_sky_ground_with_anti_ghosting,
        compose_three_region_with_anti_ghosting,
        compute_sky_ground_sdf,
    )

    h, w = 64, 80
    sky = np.full((h, w, 3), 0.20, dtype=np.float32)
    gnd = np.full((h, w, 3), 0.55, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:32, :] = 1.0

    ref_out = compose_sky_ground_with_anti_ghosting(sky, gnd, mask, enable_anti_ghosting=True)
    raw_mask, sdf = compute_sky_ground_sdf(mask, (h, w))

    # Con precomputed_sdf no debe invocar cv2.distanceTransform
    monkeypatch.setattr(
        cv2,
        "distanceTransform",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe recalcular distanceTransform")),
    )
    sky_in = sky.copy()
    fast_out = compose_sky_ground_with_anti_ghosting(
        sky_in, gnd, raw_mask, enable_anti_ghosting=True, in_place=True, precomputed_sdf=sdf
    )
    assert fast_out is sky_in
    np.testing.assert_allclose(fast_out, ref_out, atol=1e-6)

    # compose_three_region_with_anti_ghosting(..., in_place=True) escribe in-place sobre sky_stacked
    monkeypatch.undo()
    sky_3 = sky.copy()
    out_3 = compose_three_region_with_anti_ghosting(
        sky_stacked=sky_3,
        ground_layer=gnd,
        sky_mask=mask,
        enable_anti_ghosting=True,
        in_place=True,
    )
    assert out_3 is sky_3
    np.testing.assert_allclose(out_3, ref_out, atol=1e-6)


def test_align_single_light_task_shared_arrays_icc_and_pre_eroded_mask(tmp_path):
    from core.stacking.alignment import align_single_light_task, build_eroded_star_mask, detect_sky_stars

    h, w = 160, 200
    rng = np.random.default_rng(7)
    base = np.full((h, w, 3), 0.05, dtype=np.float32)
    for _ in range(45):
        sy = int(rng.integers(12, 95))
        sx = int(rng.integers(12, w - 12))
        cv2.circle(base, (sx, sy), 2, (0.9, 0.9, 0.9), -1)

    p_light = str(tmp_path / "l2.tif")
    tifffile.imwrite(p_light, base, photometric="rgb")

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:110, :] = 1.0
    pre_eroded = build_eroded_star_mask(sky_mask, (h, w))
    ref_gray = (np.clip(cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), 0.0, 1.0) * 255.0).astype(np.uint8)
    ref_kp, ref_desc, norm_type = detect_sky_stars(base, sky_mask=sky_mask, pre_eroded_mask=pre_eroded)
    ref_pts = [(kp.pt[0], kp.pt[1]) for kp in ref_kp]

    seen_cs = []
    seen_pre = []
    from core.stacking import alignment as align_mod

    real_load = align_mod.load_image_as_float32
    real_detect = align_mod.detect_sky_stars

    def _spy_load(*a, **kw):
        seen_cs.append(kw.get("color_space"))
        return real_load(*a, **kw)

    def _spy_detect(*a, **kw):
        seen_pre.append(kw.get("pre_eroded_mask"))
        return real_detect(*a, **kw)

    shared_ctx = {"icc_profile": "adobe", "pre_eroded_mask": pre_eroded, "raw_shape": None}
    task = (
        2, p_light, 2, str(tmp_path), "fixed_tripod",
        None, None, None, sky_mask, ref_gray,
        ref_pts, ref_desc, norm_type,
        w, h, "standard", 0.0, {"median": np.array([0.05, 0.05, 0.05], dtype=np.float32), "linear_fit": False},
        True, None, None, None,
        None, (None, None), False, shared_ctx,
    )

    with patch.object(align_mod, "load_image_as_float32", side_effect=_spy_load), \
         patch.object(align_mod, "detect_sky_stars", side_effect=_spy_detect):
        res = align_single_light_task(task)

    assert res["success"], f"Fallo alineación: {res.get('error')}"
    assert seen_cs == ["adobe"]
    assert seen_pre and seen_pre[0] is pre_eroded


def test_substack_success_shows_progress_without_modal_popup(qapp, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        vid_path = str(tmp_path / "timelapse_out.mp4")
        with patch.object(QMessageBox, "exec", side_effect=AssertionError("No debe abrir popup modal al finalizar vídeo")):
            tab.on_substack_success(vid_path, {"total_frames": 12, "resolution": "1080p", "fps": 24})

        assert tab.canvas_footer.progress_bar.value() == 100
        assert not tab.canvas_footer.progress_bar.isHidden()
        assert "timelapse_out.mp4" in tab.canvas_footer.progress_bar.format()
    finally:
        close_widget(tab, qapp)

