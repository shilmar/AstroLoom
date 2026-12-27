"""Tests para #10 (tokens de caché estrictamente versionados) y #12 (pipeline_version + bloqueo de fondo)."""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

import core.mask_layers as ml
from core.mask_layers.cache import (
    _STATIC_MASK_CACHE,
    _SUBCOMPOSITE_CACHE,
    _UNCACHEABLE,
    _array_cache_token,
    _compute_subcomposite_key,
    clear_vram_token_map,
    next_array_version,
    vram_token_id,
)
from core.mask_layers.composer import _try_build_layer_specs
from core.project_io import load_devloom_project, save_devloom_project


def test_point10_unversioned_arrays_skip_caches_and_vram():
    ml.clear_subcomposite_cache()
    clear_vram_token_map()
    arr = np.zeros((64, 64, 3), dtype=np.float32)
    assert _array_cache_token(arr) is _UNCACHEABLE
    assert vram_token_id(arr) is None

    l_base = ml.MaskLayer(id="b", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_BASE)
    l_top = ml.MaskLayer(id="t", mask_type=ml.MASK_TYPE_SKY, exposure=0.5)
    _ = ml.apply_all_mask_layers(arr, [l_top, l_base], use_cache=True)
    assert len(_SUBCOMPOSITE_CACHE) == 0

    big = np.full((512, 512, 3), 0.25, dtype=np.float32)
    sky = np.zeros((512, 512), dtype=np.float32)
    _ = _try_build_layer_specs(big, [l_top], master_sky_mask=sky)
    assert len(_STATIC_MASK_CACHE) == 0

    # Mutar fuera de los 5 píxeles antiguos no puede producir stale hit en CPU ni VRAM
    sky[50:100, 50:100] = 1.0
    _, _, specs = _try_build_layer_specs(big, [l_top], master_sky_mask=sky)
    assert float(specs[0]["mask"][75, 75]) == pytest.approx(1.0)


@pytest.mark.gpu
def test_point10_gpu_no_stale_vram_hit_for_unversioned_buffer():
    from core.gpu_backend import get_wgpu_session, is_wgpu_available

    if not is_wgpu_available():
        pytest.skip("WGPU not available")

    clear_vram_token_map()
    ml.clear_subcomposite_cache()
    sess = get_wgpu_session()
    if sess is not None:
        sess.clear_pool()

    g_base = np.full((512, 512, 3), 0.25, dtype=np.float32)
    l_exp = ml.MaskLayer(id="g1", mask_type=ml.MASK_TYPE_SKY, exposure=1.0)
    _ = ml.compose_layers_gpu_if_eligible(g_base, [l_exp])
    g_base[50:100, 50:100] = 0.60
    out = ml.compose_layers_gpu_if_eligible(g_base, [l_exp])
    assert out is not None
    assert float(out[75, 75, 0]) == pytest.approx(1.0, abs=1e-3)


def test_point10_subcomposite_key_and_layer_versions_and_readonly():
    ml.clear_subcomposite_cache()
    img = np.full((64, 64, 3), 0.25, dtype=np.float32)
    bv = next_array_version()

    l_a = ml.MaskLayer(id="lx", target_scope=ml.SCOPE_TARGET_ALL, exposure=0.5)
    l_b = ml.MaskLayer(id="lx", target_scope=ml.SCOPE_TARGET_STARLESS, exposure=0.5)
    assert _compute_subcomposite_key(img, [l_a], base_version=bv) != _compute_subcomposite_key(img, [l_b], base_version=bv)
    assert _compute_subcomposite_key(img, [l_a], base_version=bv, full_image_shape=(64, 64)) != _compute_subcomposite_key(
        img, [l_a], base_version=bv, full_image_shape=(128, 128)
    )
    assert _compute_subcomposite_key(img, [l_a], base_version=bv, pipeline_version=1) != _compute_subcomposite_key(
        img, [l_a], base_version=bv, pipeline_version=2
    )

    # MaskLayer version tracking + shallow_snapshot preservation
    raster = ml.MaskLayer(
        id="r", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_RASTER,
        image_data=np.zeros((16, 16, 3), dtype=np.float32),
    )
    v_img_0 = raster.image_data_version
    assert v_img_0 > 0
    snap = raster.shallow_snapshot()
    assert snap.image_data_version == v_img_0
    raster.set_image_data(np.ones((16, 16, 3), dtype=np.float32))
    assert raster.image_data_version > v_img_0

    v_cm_0 = raster.custom_mask_version
    raster.set_custom_mask(np.ones((16, 16), dtype=np.float32))
    assert raster.custom_mask_version > v_cm_0
    v_cm_1 = raster.custom_mask_version
    raster.set_custom_mask(np.zeros((16, 16), dtype=np.float32))
    assert raster.custom_mask_version > v_cm_1

    # Salidas cacheadas quedan protegidas como solo lectura
    l_base = ml.MaskLayer(id="b", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_BASE)
    _ = ml.apply_all_mask_layers(img, [l_a, l_base], use_cache=True, base_version=bv)
    assert len(_SUBCOMPOSITE_CACHE) > 0
    for cached_arr in _SUBCOMPOSITE_CACHE.values():
        assert cached_arr.flags.writeable is False


@pytest.mark.parametrize("shape", [(64, 64, 3), (512, 512, 3)])
def test_point12_unified_bottom_up_v2_vs_legacy_v1(shape):
    ml.clear_subcomposite_cache()
    h, w, _ = shape
    img = np.full(shape, 0.30, dtype=np.float32)
    img[:, w // 2 :, :] = 0.60
    bv = next_array_version()

    l_top = ml.MaskLayer(
        id="top", name="TopLuma", mask_type=ml.MASK_TYPE_LUMA,
        luma_min=0.5, luma_max=1.0, feather=0.05, exposure=-2.0,
    )
    l_bot = ml.MaskLayer(id="bot", name="BotExp", mask_type=ml.MASK_TYPE_SKY, exposure=1.5)
    l_base = ml.MaskLayer(id="base", name="Base", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_BASE)

    out_v2_no_img = ml.apply_all_mask_layers(img, [l_top, l_bot], use_cache=True, base_version=bv, pipeline_version=2)
    if h * w < 262_144:
        assert len(_SUBCOMPOSITE_CACHE) > 0
    out_v2_with_base = ml.apply_all_mask_layers(img, [l_top, l_bot, l_base], use_cache=False, base_version=bv, pipeline_version=2)
    out_v1_no_img = ml.apply_all_mask_layers(img, [l_top, l_bot], use_cache=False, base_version=bv, pipeline_version=1)

    np.testing.assert_allclose(out_v2_no_img, out_v2_with_base, atol=1e-4)
    assert float(np.max(np.abs(out_v2_no_img - out_v1_no_img))) > 0.5

    # get_canvas_below_layer coincide con la convención de cada versión
    below_v2 = ml.get_canvas_below_layer(img, [l_top, l_bot], "top", base_version=bv, pipeline_version=2)
    below_v1 = ml.get_canvas_below_layer(img, [l_top, l_bot], "top", base_version=bv, pipeline_version=1)
    assert float(below_v2[10, 10, 0]) > 0.8   # BotExp ya aplicado debajo en v2
    assert float(below_v1[10, 10, 0]) == pytest.approx(0.30, abs=1e-4)  # Nada aplicado antes en v1


def test_point12_devloom_pipeline_version_roundtrip_and_legacy_default():
    import astroloom_rs

    with tempfile.TemporaryDirectory() as tmp:
        p_v2 = os.path.join(tmp, "proj_v2.devloom")
        assert save_devloom_project(p_v2, {"bp_val": 0.0}, [], pipeline_version=2)
        assert load_devloom_project(p_v2)["pipeline_version"] == 2

        p_v1 = os.path.join(tmp, "proj_v1.devloom")
        assert save_devloom_project(p_v1, {"bp_val": 0.0}, [], pipeline_version=1)
        assert load_devloom_project(p_v1)["pipeline_version"] == 1

        # Simular proyecto antiguo sin campo pipeline_version en el manifiesto
        p_legacy = os.path.join(tmp, "proj_legacy.devloom")
        legacy_manifest = json.dumps({"version": "1.0", "app": "AstroLoom", "developer_state": {}, "mask_layers": []})
        assert astroloom_rs.write_devloom_project_rs(p_legacy, legacy_manifest, [])
        assert load_devloom_project(p_legacy)["pipeline_version"] == 1


def test_point12_widget_bottom_anchor_lock_and_migrate_button(qapp):
    from gui.widgets.mask_layers_widget import MaskLayersWidget

    w = MaskLayersWidget()
    try:
        assert w.btn_migrate_pipeline_v2.isHidden()
        w.set_pipeline_version(1)
        assert not w.btn_migrate_pipeline_v2.isHidden()
        w.set_pipeline_version(2)
        assert w.btn_migrate_pipeline_v2.isHidden()

        w.ensure_base_layer()
        adj = w.add_new_layer(ml.MASK_TYPE_SKY)
        assert w.layers[0].id == adj.id
        assert w.layers[1].mask_type == ml.MASK_TYPE_IMAGE_BASE

        # No permite bajar la capa de ajuste por debajo de image_base
        w.list_layers.setCurrentRow(0)
        assert not w.btn_move_down.isEnabled()
        w._move_selected_down()
        assert w.layers[-1].mask_type == ml.MASK_TYPE_IMAGE_BASE

        # Duplicar mantiene el duplicado encima de image_base
        w._duplicate_selected()
        assert w.layers[-1].mask_type == ml.MASK_TYPE_IMAGE_BASE
        assert len(w.layers) == 3

        # Añadir ráster en posición muy baja queda encima de image_base
        r = w.add_raster_layer(name="R", image_data=np.zeros((8, 8, 3), dtype=np.float32), position=99)
        assert w.layers[-1].mask_type == ml.MASK_TYPE_IMAGE_BASE
        assert w.layers[-2].id == r.id

        # No permite subir image_base
        w.list_layers.setCurrentRow(len(w.layers) - 1)
        assert not w.btn_move_up.isEnabled()
        w._move_selected_up()
        assert w.layers[-1].mask_type == ml.MASK_TYPE_IMAGE_BASE
    finally:
        w.close()


def test_point12_developer_tab_migrate_and_undo_plus_versioned_fields(qapp):
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    tab = DeveloperTab()
    try:
        img = np.full((64, 64, 3), 0.30, dtype=np.float32)
        tab.image_32bit = img
        v0 = tab._buf_ver("image_32bit")
        assert v0 is not None and v0 > 0
        tab.image_32bit = img.copy()
        assert tab._buf_ver("image_32bit") > v0

        # Simular proyecto v1 con una capa de ajuste huérfana debajo de image_base
        l_adj = ml.MaskLayer(id="a1", name="Adj", mask_type=ml.MASK_TYPE_SKY, exposure=0.5)
        l_base = ml.MaskLayer(id="b1", name="Base", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_BASE, is_system_layer=True)
        tab.mask_layers_widget.layers = [l_base, l_adj]
        tab.pipeline_version = 1
        tab.mask_layers_widget.set_pipeline_version(1)

        assert tab.migrate_pipeline_to_v2(confirm=False) is True
        assert tab.pipeline_version == 2
        assert tab.mask_layers_widget.btn_migrate_pipeline_v2.isHidden()
        assert tab.mask_layers_widget.layers[-1].mask_type == ml.MASK_TYPE_IMAGE_BASE
        assert tab._is_dirty is True

        # Undo vuelve a v1 para poder comparar antes de guardar
        tab.undo()
        assert tab.pipeline_version == 1
        assert not tab.mask_layers_widget.btn_migrate_pipeline_v2.isHidden()
    finally:
        close_widget(tab, qapp)


def test_tile_cache_milestone_versions_and_stretched_stars_forwarding():
    from unittest.mock import patch
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import apply_developer_pipeline
    from gui.developer.tile_engine import TileCache

    tc = TileCache()
    arr = np.zeros((16, 16, 3), dtype=np.float32)
    tc.put_milestone("spatial", 0, 0, "k1", arr)
    tc.put_milestone("stars", 0, 0, "k1", arr)
    v_spt_1 = tc.get_milestone_version("spatial", 0, 0, "k1")
    v_st_1 = tc.get_milestone_version("stars", 0, 0, "k1")
    assert v_spt_1 is not None and v_st_1 is not None and v_spt_1 != v_st_1

    tc.put_milestone("spatial", 0, 0, "k1", arr.copy())
    v_spt_2 = tc.get_milestone_version("spatial", 0, 0, "k1")
    assert v_spt_2 > v_spt_1
    tc.clear()
    assert tc.get_milestone_version("spatial", 0, 0, "k1") is None

    st = DeveloperState()
    layer = ml.MaskLayer(id="s1", name="Stars", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_STARS)
    seen = []

    def _fake_apply_all(*args, **kwargs):
        seen.append(kwargs.get("stars_version"))
        return args[0]

    with patch("gui.developer.pipeline_stages.apply_all_mask_layers", side_effect=_fake_apply_all):
        apply_developer_pipeline(
            arr, st, image_stars=arr, mask_layers=[layer],
            precomputed_spatial_base=arr, precomputed_stretched_stars=arr,
            spatial_base_version=11, stars_version=22, stretched_stars_version=33,
        )
        apply_developer_pipeline(
            arr, st, image_stars=arr, mask_layers=[layer],
            precomputed_spatial_base=arr, precomputed_stretched_stars=None,
            spatial_base_version=11, stars_version=22, stretched_stars_version=33,
        )
    assert seen == [33, None]
