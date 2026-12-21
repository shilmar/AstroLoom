"""Tests del Bloque 4A (Eje 4 RAM): Caché LRU por bytes, .devloom por lotes y streaming StarNet."""
from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest


def test_subcomposite_cache_lru_and_byte_budget(monkeypatch):
    import core.mask_layers as ml

    ml.clear_subcomposite_cache()
    monkeypatch.setattr(ml, "_MAX_SUBCOMPOSITE_CACHE", 16)
    monkeypatch.setattr(ml, "_MAX_SUBCOMPOSITE_BYTES", 600_000)  # 600 KB -> max single entry 300 KB

    # Cada array float32 (128, 128, 3) ocupa 196,608 bytes (~192 KB)
    a1 = np.full((128, 128, 3), 0.1, dtype=np.float32)
    a2 = np.full((128, 128, 3), 0.2, dtype=np.float32)
    a3 = np.full((128, 128, 3), 0.3, dtype=np.float32)
    a4 = np.full((128, 128, 3), 0.4, dtype=np.float32)

    ml._lru_cache_put(ml._SUBCOMPOSITE_CACHE, "sub", ("k1",), a1, 16, 600_000)
    ml._lru_cache_put(ml._SUBCOMPOSITE_CACHE, "sub", ("k2",), a2, 16, 600_000)
    ml._lru_cache_put(ml._SUBCOMPOSITE_CACHE, "sub", ("k3",), a3, 16, 600_000)
    assert list(ml._SUBCOMPOSITE_CACHE.keys()) == [("k1",), ("k2",), ("k3",)]
    assert ml._CACHE_BYTES["sub"] == 3 * a1.nbytes

    # Acceso a k1 debe moverlo al final (LRU), por lo que al insertar k4 se evicta k2
    assert ml._lru_cache_get(ml._SUBCOMPOSITE_CACHE, ("k1",)) is a1
    ml._lru_cache_put(ml._SUBCOMPOSITE_CACHE, "sub", ("k4",), a4, 16, 600_000)
    assert ("k2",) not in ml._SUBCOMPOSITE_CACHE
    assert list(ml._SUBCOMPOSITE_CACHE.keys()) == [("k3",), ("k1",), ("k4",)]
    assert ml._CACHE_BYTES["sub"] <= 600_000

    # Tensor > 50% del presupuesto no debe evictar ni poblar la caché interactiva
    huge = np.zeros((256, 256, 3), dtype=np.float32)  # 768 KB > 300 KB
    ml._lru_cache_put(ml._SUBCOMPOSITE_CACHE, "sub", ("huge",), huge, 16, 600_000)
    assert ("huge",) not in ml._SUBCOMPOSITE_CACHE
    assert list(ml._SUBCOMPOSITE_CACHE.keys()) == [("k3",), ("k1",), ("k4",)]

    ml.clear_subcomposite_cache()
    assert ml._CACHE_BYTES["sub"] == 0
    assert ml._CACHE_BYTES["ref"] == 0


def test_array_cache_token_detects_content_changes():
    from core.mask_layers import _UNCACHEABLE, _array_cache_token, next_array_version

    arr = np.zeros((64, 64, 3), dtype=np.float32)
    # Opción B estricta: sin versión explícita no es cacheable
    assert _array_cache_token(arr) is _UNCACHEABLE
    assert _array_cache_token(None) is None

    v1 = next_array_version()
    v2 = next_array_version()
    t1 = _array_cache_token(arr, version=v1)
    t2 = _array_cache_token(arr, version=v2)
    assert t1 is not _UNCACHEABLE
    assert t1 != t2
    # Vistas con distintos strides pero misma versión tampoco colisionan
    big = np.zeros((128, 128), dtype=np.float32)
    assert _array_cache_token(big[:64, :64], version=v1) != _array_cache_token(big[::2, ::2], version=v1)


def test_apply_layers_export_bypasses_subcomposite_cache():
    import core.mask_layers as ml
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import apply_developer_pipeline

    ml.clear_subcomposite_cache()
    img = np.full((64, 64, 3), 0.25, dtype=np.float32)
    layers = [
        ml.MaskLayer(name="Bot", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_BASE),
        ml.MaskLayer(name="Top", mask_type=ml.MASK_TYPE_LUMA, luma_min=0.1, luma_max=0.9, exposure=0.2),
    ]

    # use_cache=False o is_preview=False sin crop_rect no retiene subcompuestos
    bv = ml.next_array_version()
    res_no_cache = ml.apply_all_mask_layers(img, layers, use_cache=False, base_version=bv)
    assert len(ml._SUBCOMPOSITE_CACHE) == 0

    state = DeveloperState(bp_val=0.0, mtf_val=0.5)
    res_export = apply_developer_pipeline(
        img, state, is_preview=False, mask_layers=layers, crop_rect=None,
        precomputed_spatial_base=img, spatial_base_version=bv,
    )
    assert np.allclose(res_export, res_no_cache, atol=1e-5)
    assert len(ml._SUBCOMPOSITE_CACHE) == 0

    # Preview sí puebla la caché incremental cuando recibe un hito versionado
    _ = apply_developer_pipeline(
        img, state, is_preview=True, mask_layers=layers, crop_rect=None,
        precomputed_spatial_base=img, spatial_base_version=bv,
    )
    assert len(ml._SUBCOMPOSITE_CACHE) > 0
    ml.clear_subcomposite_cache()


def test_pipeline_3d_mask_and_horizon_reuse_subcomposite_cache():
    import core.mask_layers as ml
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import _PREPARED_MASK_CACHE, apply_developer_pipeline

    arr = np.zeros((64, 64, 3), dtype=np.float32)
    va = ml.next_array_version()
    vb = ml.next_array_version()
    assert ml._array_cache_token(arr[..., 0], version=va) == ml._array_cache_token(arr[..., 0], version=va)
    assert ml._array_cache_token(arr[..., 0], version=va) != ml._array_cache_token(arr[..., 0], version=vb)

    img = np.full((64, 64, 3), 0.25, dtype=np.float32)
    img_ver = ml.next_array_version()
    mask_3d = np.full((64, 64, 3), 0.8, dtype=np.float32)
    mask_3d[40:, :, :] = 0.2
    mask_ver = ml.next_array_version()
    layers = [
        ml.MaskLayer(name="Top", mask_type=ml.MASK_TYPE_LUMA, luma_min=0.1, luma_max=0.9, exposure=0.1),
        ml.MaskLayer(name="Mid", mask_type=ml.MASK_TYPE_LUMA, luma_min=0.1, luma_max=0.9, contrast=0.2),
        ml.MaskLayer(name="Bot", layer_kind=ml.LAYER_KIND_IMAGE, mask_type=ml.MASK_TYPE_IMAGE_BASE),
    ]

    for edge_shift, feather_px in [(0, 0), (-1, 4)]:
        ml.clear_subcomposite_cache()
        _PREPARED_MASK_CACHE.clear()
        state = DeveloperState(bp_val=0.0, mtf_val=0.5, gnd_edge_shift_val=edge_shift, gnd_feather_val=feather_px)
        apply_developer_pipeline(
            img, state, precomputed_mask=mask_3d, mask_layers=layers,
            is_preview=True, is_scrubbing=False, precomputed_spatial_base=img,
            base_version=img_ver, mask_version=mask_ver, spatial_base_version=img_ver,
        )
        cache_after_cold = len(ml._SUBCOMPOSITE_CACHE)
        assert cache_after_cold == 2

        snap = [l.shallow_snapshot() for l in layers]
        snap[0].exposure = 0.35
        apply_developer_pipeline(
            img, state, precomputed_mask=mask_3d, mask_layers=snap,
            is_preview=True, is_scrubbing=True, precomputed_spatial_base=img,
            base_version=img_ver, mask_version=mask_ver, spatial_base_version=img_ver,
        )
        # Reutiliza la misma entrada de máscara y subcompuestos sin duplicar caché
        assert len(ml._SUBCOMPOSITE_CACHE) == cache_after_cold
        assert len(_PREPARED_MASK_CACHE) == (1 if (edge_shift or feather_px) else 0)

    # Cambiar imagen guía (nueva versión) debe invalidar/crear nueva entrada en la caché de máscara preparada
    img2 = np.full((64, 64, 3), 0.6, dtype=np.float32)
    img2_ver = ml.next_array_version()
    apply_developer_pipeline(
        img2, state, precomputed_mask=mask_3d, mask_layers=snap,
        is_preview=True, is_scrubbing=True, precomputed_spatial_base=img2,
        base_version=img2_ver, mask_version=mask_ver, spatial_base_version=img2_ver,
    )
    assert len(_PREPARED_MASK_CACHE) == 2

    # Exportación full-res sin crop no añade entradas a _PREPARED_MASK_CACHE
    _PREPARED_MASK_CACHE.clear()
    apply_developer_pipeline(
        img, state, precomputed_mask=mask_3d, mask_layers=layers,
        is_preview=False, crop_rect=None,
        base_version=img_ver, mask_version=mask_ver,
    )
    assert len(_PREPARED_MASK_CACHE) == 0
    ml.clear_subcomposite_cache()


def test_devloom_batched_codec_roundtrip_5_arrays():
    import astroloom_rs

    rng = np.random.default_rng(7)
    arr_rgb1 = rng.uniform(0.0, 1.0, (96, 128, 3)).astype(np.float32)
    arr_rgb2 = rng.uniform(0.0, 1.0, (96, 128, 3)).astype(np.float32)
    arr_rgba = rng.uniform(0.0, 1.0, (48, 64, 4)).astype(np.float32)
    arr_mask = rng.uniform(0.0, 1.0, (96, 128)).astype(np.float32)
    arr_rgb3 = rng.uniform(0.0, 1.0, (80, 100, 3)).astype(np.float32)

    images = [
        ("a.png", arr_rgb1),
        ("b.png", arr_rgb2),
        ("c.png", arr_rgba),
        ("d.png", arr_mask),
        ("e.png", arr_rgb3),
    ]
    manifest = '{"version": 2, "layers": 5}'

    with tempfile.NamedTemporaryFile(suffix=".devloom", delete=False) as tf:
        path = tf.name
    try:
        ok = astroloom_rs.write_devloom_project_rs(path, manifest, images)
        assert ok is True
        loaded_manifest, loaded_imgs = astroloom_rs.read_devloom_project_rs(path)
        assert loaded_manifest == manifest
        assert set(loaded_imgs.keys()) == {"a.png", "b.png", "c.png", "d.png", "e.png"}
        for name, expected in images:
            got = loaded_imgs[name]
            assert got.shape == expected.shape
            assert got.dtype == np.float32
            assert float(np.max(np.abs(got - expected))) <= (1.0 / 65535.0) + 1e-5
    finally:
        if os.path.exists(path):
            os.remove(path)


@pytest.mark.parametrize("is_linear", [True, False])
def test_starnet_streaming_parity_with_batch_rust(is_linear):
    import astroloom_rs

    rng = np.random.default_rng(123 if is_linear else 456)
    # Imagen más grande que un tile (stride=384, tile=512) -> múltiples filas/columnas y resto no divisible
    img = rng.uniform(0.01, 0.85, (600, 900, 3)).astype(np.float32)

    # Ruta clásica 4D completa
    tiles_4d, coords_ref, bps_ref, ms_ref = astroloom_rs.prepare_starnet_tiles_rs(
        img, tile_size=512, stride=384, is_linear=is_linear
    )
    ref_out = astroloom_rs.assemble_starnet_tiles_rs(
        tiles_4d,
        coords_ref,
        orig_h=img.shape[0],
        orig_w=img.shape[1],
        stride=384,
        tile_size=512,
        is_linear=is_linear,
        bps=bps_ref,
        ms=ms_ref,
        orig_img=img,
        use_hann=False,
    )

    # Ruta streaming por micro-lotes de 2 teselas
    coords_s, bps_s, ms_s = astroloom_rs.prepare_starnet_stream_rs(
        img, tile_size=512, stride=384, is_linear=is_linear
    )
    assert coords_s == coords_ref
    assert bps_s == bps_ref
    assert ms_s == ms_ref

    stream_out = np.empty_like(img)
    for start in range(0, len(coords_s), 2):
        batch_coords = coords_s[start : start + 2]
        in_batch = astroloom_rs.extract_starnet_tile_batch_rs(
            img,
            batch_coords,
            tile_size=512,
            stride=384,
            is_linear=is_linear,
            bps=bps_s,
            ms=ms_s,
        )
        assert np.array_equal(in_batch, tiles_4d[start : start + 2])
        astroloom_rs.write_starnet_tile_batch_inplace_rs(
            stream_out,
            in_batch,
            batch_coords,
            tile_size=512,
            stride=384,
            is_linear=is_linear,
            bps=bps_s,
            ms=ms_s,
            orig_img=img,
        )

    assert float(np.max(np.abs(stream_out - ref_out))) <= 1e-6


def test_run_starnet_onnx_streaming_mock_and_sky_mask(tmp_path):
    from core import starnet_onnx

    fake_model = tmp_path / "starnet2.onnx"
    fake_model.write_bytes(b"mock")

    rng = np.random.default_rng(99)
    img = rng.uniform(0.05, 0.7, (480, 700, 3)).astype(np.float32)
    sky_mask = np.zeros((480, 700), dtype=np.float32)
    sky_mask[:300, :] = 1.0

    class _FakeIO:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _FakeSess:
        def __init__(self):
            self.batch_sizes = []

        def get_inputs(self):
            return [_FakeIO("x:0", [None, 512, 512, 3])]

        def run(self, _out, feeds):
            arr = feeds["x:0"]
            self.batch_sizes.append(arr.shape[0])
            # Fuerza fallback de batch>1 a batch=1 en el primer intento para ejercitar la ruta
            if arr.shape[0] > 1 and len(self.batch_sizes) == 1:
                raise RuntimeError("DirectML dynamic batch unsupported")
            return [arr * 0.5]

    sess = _FakeSess()
    with patch.object(starnet_onnx, "HAS_ONNX", True), patch.object(
        starnet_onnx, "_create_inference_session", return_value=sess
    ):
        starless, stars = starnet_onnx.run_starnet_onnx(
            img,
            model_path=str(fake_model),
            stride=384,
            is_linear=False,
            sky_mask=sky_mask,
        )

    assert starless.shape == img.shape
    assert stars.shape == img.shape
    assert sess.batch_sizes[0] > 1 and 1 in sess.batch_sizes[1:]
    # Zona de suelo (mask==0) debe quedar restaurada exactamente como img
    assert np.allclose(starless[300:, :, :], img[300:, :, :], atol=1e-6)
    assert float(np.max(np.abs(stars[300:, :, :]))) <= 1e-6


def test_resolution_pyramid_defaults_to_3_levels():
    from gui.developer.pipeline import ResolutionPyramid

    img = np.zeros((2400, 3200, 3), dtype=np.float32)
    pyr = ResolutionPyramid(img)
    assert len(pyr.levels) == 3
    assert pyr.preview.shape[:2] == (1200, 1600)
    assert pyr.draft.shape[:2] == (748, 1000) or max(pyr.draft.shape[:2]) <= 1000


def test_raw_linear_starless_copy_on_write_and_autostretch(qapp):
    from gui.tab_developer import DeveloperTab
    from tests.conftest import close_widget

    tab = DeveloperTab()
    try:
        base = np.full((128, 128, 3), 0.12, dtype=np.float32)
        sl = np.full((128, 128, 3), 0.05, dtype=np.float32)
        st = np.full((128, 128, 3), 0.07, dtype=np.float32)
        tab.image_32bit = base.copy()

        tab.on_starnet_success(sl, st)
        assert tab.image_starless is not None
        assert tab.raw_linear_starless is None
        assert tab.starless_is_stretched is False

        with patch("gui.developer.ai_workers_controller.QMessageBox.question") as mock_q:
            tab.on_auto_stretch_starless_requested()
            mock_q.assert_not_called()

        assert tab.starless_is_stretched is True
        assert tab.raw_linear_starless is not None
        assert np.allclose(tab.raw_linear_starless, sl, atol=1e-6)
        assert float(tab.image_starless.mean()) > float(tab.raw_linear_starless.mean())

        tab.undo()
        assert tab.starless_is_stretched is False
        assert np.allclose(tab.image_starless, sl, atol=1e-6)
    finally:
        close_widget(tab, qapp)

