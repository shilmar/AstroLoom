import numpy as np
import pytest

from core.ai_denoise import run_nafnet_tiled_inference
from core.ai_horizon import _recover_fine_foliage
from core.mask_layers import (
    LAYER_KIND_IMAGE,
    MASK_TYPE_IMAGE_GROUND,
    MaskLayer,
    apply_local_adjustments_to_image,
)
from core.masking import pad_outside_mask, prepare_horizon_mask, suppress_horizon_halos
from core.orton import apply_astronomical_orton
from core.stretch import apply_dehaze


def test_pad_outside_mask_and_clarity_isolation():
    h, w = 128, 128
    img = np.empty((h, w, 3), dtype=np.float32)
    img[:64, :] = [0.65, 0.70, 0.80]
    img[64:, :] = [0.08, 0.08, 0.08]

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:64, :] = 1.0
    gnd_mask = 1.0 - sky_mask

    padded_gnd = pad_outside_mask(img, gnd_mask)
    assert np.allclose(padded_gnd[:64, :], 0.08, atol=1e-5)

    gnd_layer = MaskLayer(
        name="Paisaje (Suelo)",
        layer_kind=LAYER_KIND_IMAGE,
        mask_type=MASK_TYPE_IMAGE_GROUND,
        clarity_log=1.0,
    )
    out = apply_local_adjustments_to_image(img, gnd_mask, gnd_layer, fast_draft=False)
    # Sin aislamiento el filtro guiado multi-escala oscurecia ~0.02-0.06 el borde del suelo
    assert np.max(np.abs(out[64:84, :] - 0.08)) < 1e-3

    # Dehaze y Orton en cielo aislado no deben hundirse junto al suelo negro
    img_dark_gnd = img.copy()
    img_dark_gnd[64:, :] = 0.0
    dehazed = apply_dehaze(img_dark_gnd, strength=0.6, sky_mask=sky_mask)
    assert np.all(np.isfinite(dehazed))
    assert np.max(np.abs(dehazed[62, :] - dehazed[10, :])) < 0.03
    assert np.allclose(dehazed[64:, :], 0.0, atol=1e-5)

    # Claridad guiada con scope='ground' no debe contaminar el cielo con el relleno de pad_outside_mask
    from core.sharpening import apply_guided_log_clarity_texture
    clar_gnd = apply_guided_log_clarity_texture(img_dark_gnd, clarity=0.45, texture=0.35, sky_mask=sky_mask, scope="ground")
    assert np.allclose(clar_gnd[:60, :], img_dark_gnd[:60, :], atol=1e-5)

    orton = apply_astronomical_orton(
        img_dark_gnd, strength=0.5, radius=20.0, threshold=0.05, sky_mask=sky_mask, is_starless=True
    )
    assert np.allclose(orton[64:, :], 0.0, atol=1e-5)
    assert np.max(np.abs(orton[62, :] - orton[10, :])) < 0.03


def test_suppress_horizon_halos_bidirectional_and_chroma():
    h, w = 64, 64
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:32, :] = [0.20, 0.30, 0.55]
    img[32:, :] = [0.15, 0.10, 0.05]
    # Halo brillante en lado suelo y halo oscuro en lado cielo
    img[32, :] = [0.55, 0.55, 0.55]
    img[31, :] = [0.02, 0.03, 0.05]

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:32, :] = 1.0

    out = suppress_horizon_halos(
        img, sky_mask, radius=3, strength=0.9, suppress_dark_halos=True, chroma_blend=True
    )
    assert out[32, :, 0].mean() < img[32, :, 0].mean() - 0.15
    assert out[31, :, 2].mean() > img[31, :, 2].mean() + 0.15

    # Costura cromatica entre pixeles de igual luminancia a ambos lados de mask=0.5
    same_y = np.zeros((h, w, 3), dtype=np.float32)
    same_y[:32, :] = [0.30, 0.40, 0.55]
    same_y[32:, :] = [0.50, 0.38, 0.25]
    out_c = suppress_horizon_halos(
        same_y, sky_mask, radius=3, strength=1.0, suppress_dark_halos=True, chroma_blend=True
    )
    diff_before = float(np.mean(np.abs(same_y[31] - same_y[32])))
    diff_after = float(np.mean(np.abs(out_c[31] - out_c[32])))
    assert diff_after < diff_before * 0.7

    # Roca iluminada junto a grieta oscura no debe generar halo negro en el borde de la montana,
    # ni una estrella cercana debe generar un cordon brillante en el borde del cielo.
    rock = np.zeros((h, w, 3), dtype=np.float32)
    rock[:32, :] = [0.18, 0.22, 0.30]
    rock[29, 32] = [0.95, 0.95, 0.95]  # estrella cercana al horizonte
    rock[32:, :] = [0.35, 0.25, 0.15]  # roca iluminada
    rock[35, :] = [0.02, 0.02, 0.02]   # grieta oscura 3 px adentro
    out_rock = suppress_horizon_halos(
        rock, sky_mask, radius=3, strength=0.8, suppress_dark_halos=True, chroma_blend=False
    )
    assert out_rock[32, 32, 0] > 0.30
    assert out_rock[31, 32, 0] < 0.25


def test_recover_fine_foliage_local_ground_and_pockets():
    h, w = 240, 320
    # Gradiente horizontal fuerte de polucion en el cielo (0.12 -> 0.70)
    x_grad = np.linspace(0.12, 0.70, w, dtype=np.float32)[None, :]
    gray = np.repeat(x_grad, h, axis=0)
    # Suelo oscuro abajo + roca iluminada en el centro (0.14)
    gray[150:, :] = 0.02
    gray[135:165, 110:180] = 0.14

    # Espigas verticales finas a la derecha (x=240..280, y=125..150) con cielo brillante entre ellas
    for x in (242, 252, 262, 272):
        gray[125:152, x : x + 2] = 0.03

    # Mascara inicial gruesa que marco demasiado alto en la zona de espigas (y >= 122)
    mask = np.ones((h, w), dtype=np.float32)
    mask[150:, :] = 0.0
    mask[135:165, 110:180] = 0.0
    mask[122:150, 238:282] = 0.25

    refined = _recover_fine_foliage(mask, gray, max_reach=40)
    # Las espigas conectadas deben seguir como suelo (< 0.45)
    assert float(np.median(refined[130:148, 252:254])) < 0.45
    # Los huecos de cielo brillante entre espigas deben recuperarse (> 0.65)
    assert float(np.median(refined[130:148, 246:250])) > 0.65
    # La roca iluminada central no debe perforarse
    assert float(np.max(refined[142:160, 120:170])) < 0.25


def test_nafnet_ground_floor_zero_preserves_ground_and_skips_tiles(monkeypatch, tmp_path):
    fake_model = tmp_path / "nafnet_fake.onnx"
    fake_model.write_bytes(b"fake")

    calls = []

    class _DummyIO:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _DummySession:
        def get_inputs(self):
            return [_DummyIO("input", [1, 3, 64, 64])]

        def get_outputs(self):
            return [_DummyIO("output", [1, 3, 64, 64])]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _out_names, feed):
            arr = feed["input"]
            calls.append(arr.shape)
            # Devuelve valor verde brillante artificial para detectar cualquier fuga al suelo
            out = np.zeros_like(arr)
            out[:, 1, :, :] = 0.85
            return [out]

    import core.ai_denoise as ad

    monkeypatch.setattr(ad, "HAS_ONNX", True)
    monkeypatch.setattr(ad, "_create_inference_session", lambda *_a, **_kw: _DummySession())

    img = np.full((128, 64, 3), 0.25, dtype=np.float32)
    img[64:, :] = 0.01
    sky_mask = np.zeros((128, 64), dtype=np.float32)
    sky_mask[:48, :] = 1.0  # El tile inferior [64:128, 0:64] tiene sky_mask == 0 completo

    out = run_nafnet_tiled_inference(
        img,
        model_path=str(fake_model),
        tile_size=64,
        overlap=16,
        clean_chroma=False,
        chroma_strength=0.0,
        strength=1.0,
        multiscale_chroma=False,
        auto_mtf=False,
        sky_mask=sky_mask,
        ground_floor_strength=0.0,
    )
    # El suelo debe salir intacto al bit original
    assert np.allclose(out[48:, :], img[48:, :], atol=1e-6)
    # Con altura 128, tile 64 y overlap 16 (stride 48): y=0..64, 48..112, 64..128; los 2 tiles inferiores (y>=48) son 100% suelo y se omiten
    assert len(calls) == 1


def test_nafnet_fills_ground_locally_in_horizon_tile(tmp_path, monkeypatch):
    """En bloques que cruzan el horizonte, NAFNet no debe ver el suelo negro sino el cielo local extrapolado."""
    fake_model = tmp_path / "nafnet_fill.onnx"
    fake_model.write_bytes(b"mock")
    seen_inputs = []

    class _DummyIO:
        def __init__(self, name):
            self.name = name
            self.shape = [None, 3, 64, 64]

    class _DummySession:
        def get_inputs(self):
            return [_DummyIO("input")]

        def get_outputs(self):
            return [_DummyIO("output")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _outputs, feed):
            arr = feed["input"]
            seen_inputs.append(arr.copy())
            return [arr.copy()]

    import core.ai_denoise as ad

    monkeypatch.setattr(ad, "HAS_ONNX", True)
    monkeypatch.setattr(ad, "_create_inference_session", lambda *_a, **_kw: _DummySession())

    img = np.zeros((64, 128, 3), dtype=np.float32)
    img[:32, :64] = [0.2, 0.2, 0.2]   # Cielo oscuro izquierda
    img[:32, 64:] = [0.7, 0.7, 0.7]   # Cielo brillante derecha
    sky_mask = np.zeros((64, 128), dtype=np.float32)
    sky_mask[:32, :] = 1.0

    out = run_nafnet_tiled_inference(
        img,
        model_path=str(fake_model),
        tile_size=64,
        overlap=16,
        clean_chroma=False,
        chroma_strength=0.0,
        strength=1.0,
        multiscale_chroma=False,
        auto_mtf=False,
        sky_mask=sky_mask,
        ground_floor_strength=0.0,
    )
    assert len(seen_inputs) >= 1
    first_tile = seen_inputs[0][0]   # (3, 64, 64) izquierda
    last_tile = seen_inputs[-1][-1]  # (3, 64, 64) derecha (último del micro-lote)
    # El suelo que entra a la red debe acercarse al cielo local, nunca a 0.0
    assert float(first_tile[:, 48:, :32].mean()) > 0.15
    assert float(last_tile[:, 48:, 32:].mean()) > 0.55
    # Y en la salida final el suelo sigue intacto al bit original (0.0)
    assert np.allclose(out[32:, :], 0.0, atol=1e-6)


def test_gnd_feather_ui_and_pipeline_wiring(qapp):
    from tests.conftest import close_widget
    from gui.tab_developer import DeveloperTab
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import apply_developer_pipeline

    tab = DeveloperTab()
    try:
        img = np.full((64, 64, 3), 0.3, dtype=np.float32)
        img[32:, :] = 0.05
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[:32, :] = 1.0

        tab.image_32bit = img.copy()
        tab.current_mask = mask.copy()
        tab._generate_preview_proxy()
        tab.update_stretch_preview(immediate=True, synchronous=True)

        tab.mask_layers_widget.slider_gnd_special_feather.setValue(6)
        assert tab.gnd_feather_val == 6
        assert tab.panel_ground_sky.slider_gnd_feather.value() == 6

        st = tab._capture_state()
        assert st["gnd_feather_val"] == 6

        tab.reset_gnd_tone()
        assert tab.gnd_feather_val == 0
        assert tab.mask_layers_widget.slider_gnd_special_feather.value() == 0

        tab._restore_state(st, render_preview=False)
        assert tab.gnd_feather_val == 6
        assert tab.mask_layers_widget.slider_gnd_special_feather.value() == 6

        tab._inspect_horizon_border_1_1()
        assert tab.canvas.is_zoomed is True

        dstate = DeveloperState.from_dict(st)
        out = apply_developer_pipeline(
            img, dstate, precomputed_mask=mask, is_preview=False, full_shape=(64, 64)
        )
        assert out.shape == img.shape
        assert np.all(np.isfinite(out))

        prep = prepare_horizon_mask(mask, guide_rgb=img, edge_shift=-1, feather_px=4, scale=1.0)
        assert prep.shape == mask.shape

        # Recalcular NAFNet sin re-estirar cuando ya hay cache
        import core.ai_denoise as ad
        recalc_calls = []
        tab.image_starless = img.copy()
        tab.image_stars = np.zeros_like(img)
        tab.starless_is_stretched = True
        tab._cache_starless_ai = img.copy()
        tab.starless_ai_denoise_enabled = True
        orig_avail = ad.is_nafnet_available
        orig_run = tab.ai_ctrl._run_nafnet_inference
        try:
            ad.is_nafnet_available = lambda: True
            tab.ai_ctrl._run_nafnet_inference = lambda: recalc_calls.append("ran")
            # Clic normal conmuta cache sin recalcular
            tab.on_run_ai_denoise_requested()
            assert tab.starless_ai_denoise_enabled is False
            assert len(recalc_calls) == 0
            # Boton recalcular fuerza inferencia sin re-estirar
            tab.mask_layers_widget.grp_starless_special.btn_sl_ai_recalc.click()
            assert len(recalc_calls) == 1
        finally:
            ad.is_nafnet_available = orig_avail
            tab.ai_ctrl._run_nafnet_inference = orig_run
    finally:
        close_widget(tab, qapp)


def test_zoom_1_1_and_inspect_horizon_border_no_stale_state(qapp):
    from tests.conftest import close_widget
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        # Imagen mayor que el proxy Fit y horizonte desplazado abajo para probar re-centrado
        h, w = 256, 320
        img = np.full((h, w, 3), 0.25, dtype=np.float32)
        img[192:, :] = 0.04
        mask = np.zeros((h, w), dtype=np.float32)
        mask[:192, :] = 1.0

        tab.image_32bit = img.copy()
        tab.current_mask = mask.copy()
        tab._generate_preview_proxy()
        tab.update_stretch_preview(immediate=True, synchronous=True)

        fit_size = (tab.canvas.base_pixmap.width(), tab.canvas.base_pixmap.height())

        # 1. Entrar en 1:1 desde barra superior (centro 0.5, 0.5)
        tab.btn_toggle_zoom.setChecked(True)
        qapp.processEvents()
        assert tab.is_zoomed_100 is True
        assert tab.canvas.is_zoomed is True
        assert tab._fit_view_pixmap is not None
        orig_fit_pm = tab._fit_view_pixmap

        # Simular mosaico 1:1 recortado reemplazando base_pixmap antes de re-centrar
        crop_u8 = np.zeros((100, 120, 3), dtype=np.uint8)
        tab.canvas.set_external_crop((0, 0, 120, 100), (h, w), sensor_center=(60.0, 50.0))
        tab.canvas.load_image(img[:100, :120], display_stretched=crop_u8)

        # 2. Pulsar "Inspeccionar Borde 1:1" ya estando en Zoom 1:1 + simular cambio de slider
        tab._slider_changed_during_zoom = True
        tab._inspect_horizon_border_1_1()
        qapp.processEvents()
        assert tab.is_zoomed_100 is True
        assert tab.canvas.is_zoomed is True
        assert tab.btn_toggle_zoom.isChecked() is True
        assert tab._fit_view_pixmap is orig_fit_pm
        assert (tab._fit_view_pixmap.width(), tab._fit_view_pixmap.height()) == fit_size
        assert tab._slider_changed_during_zoom is True
        assert abs(tab.zoom_rel_coords[1] - 0.75) < 0.05

        # 3. Salir a Fit (clic derecho o boton 1:1): no debe quedar recorte ni _zoom_crop_rect activo
        tab.btn_toggle_zoom.setChecked(False)
        qapp.processEvents()
        assert tab.is_zoomed_100 is False
        assert tab.canvas.is_zoomed is False
        assert tab.canvas._zoom_factor is None
        assert tab._zoom_crop_rect is None
        assert tab.canvas.external_crop_rect is None
        assert (tab.canvas.base_pixmap.width(), tab.canvas.base_pixmap.height()) == fit_size

        # 4. Re-entrar con _inspect_horizon_border_1_1 y salir sin cambios (ruta restore_base_pixmap)
        tab._inspect_horizon_border_1_1()
        qapp.processEvents()
        assert tab.is_zoomed_100 is True
        tab.canvas._toggle_right_click_zoom(tab.canvas.rect().center())
        qapp.processEvents()
        assert tab.is_zoomed_100 is False
        assert tab.canvas.is_zoomed is False
        assert tab.btn_toggle_zoom.isChecked() is False
        assert tab._zoom_crop_rect is None
        assert (tab.canvas.base_pixmap.width(), tab.canvas.base_pixmap.height()) == fit_size
    finally:
        close_widget(tab, qapp)


def test_chroma_blend_does_not_amplify_color_speckles_in_foliage():
    rng = np.random.default_rng(7)
    h, w = 64, 64
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:32, :] = 1.0
    for y in range(32, 56, 4):
        for x in range(8, 56, 4):
            mask[y : y + 2, x : x + 2] = 0.6

    sky = np.array([0.32, 0.34, 0.38], dtype=np.float32)
    gnd = np.array([0.04, 0.03, 0.02], dtype=np.float32)
    img = mask[..., None] * sky + (1.0 - mask[..., None]) * gnd
    img += rng.normal(0.0, 0.02, img.shape).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)

    out_nocb = suppress_horizon_halos(
        img, mask, radius=3, strength=0.7, suppress_dark_halos=True, chroma_blend=False
    )
    out_cb = suppress_horizon_halos(
        img, mask, radius=3, strength=0.7, suppress_dark_halos=True, chroma_blend=True
    )
    spread_in = np.max(out_nocb, axis=-1) - np.min(out_nocb, axis=-1)
    spread_cb = np.max(out_cb, axis=-1) - np.min(out_cb, axis=-1)
    # chroma_blend no debe disparar picos cromáticos por pendiente lineal en follaje ruidoso
    assert float(np.percentile(spread_cb - spread_in, 99.5)) < 0.02


def test_suppress_horizon_halos_uniform_and_isolated_pixel():
    rng = np.random.default_rng(13)
    img = rng.uniform(0.05, 0.85, (48, 64, 3)).astype(np.float32)

    for val in (0.0, 1.0):
        uniform_mask = np.full((48, 64), val, dtype=np.float32)
        out = suppress_horizon_halos(img, uniform_mask, radius=3, strength=0.9, suppress_dark_halos=True, chroma_blend=True)
        assert np.array_equal(out, img)

    # Pequeño parche de suelo en la banda media no debe ser saltado por el fast-path de filas puras
    mask = np.ones((48, 64), dtype=np.float32)
    mask[24, 32:34] = 0.0
    img_dot = np.full((48, 64, 3), 0.25, dtype=np.float32)
    img_dot[24, 32] = [0.95, 0.95, 0.95]
    img_dot[24, 33] = [0.10, 0.10, 0.10]
    out_dot = suppress_horizon_halos(img_dot, mask, radius=3, strength=0.9, suppress_dark_halos=False, chroma_blend=False)
    assert out_dot[24, 32, 0] < img_dot[24, 32, 0]
    assert np.array_equal(out_dot[:10], img_dot[:10])
    assert np.array_equal(out_dot[38:], img_dot[38:])


def test_fused_guided_cross_and_texture_clarity_parity():
    import astroloom_rs
    from core.masking import refine_mask_guided_cross
    from core.sharpening import apply_texture_clarity

    rng = np.random.default_rng(42)
    h, w = 96, 128
    img = rng.uniform(0.0, 1.0, (h, w, 3)).astype(np.float32)
    mask = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)

    # Parity: refine_mask_guided_cross_rs vs Python reference (fast_guided_filter_rs)
    lum = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)
    g = np.ascontiguousarray(np.log1p(np.float32(255.0) * lum) * np.float32(1.0 / np.log(256.0)), dtype=np.float32)
    r = max(3, int(round(0.04 * max(h, w))))
    q_ref = np.clip(astroloom_rs.fast_guided_filter_rs(g, mask, radius=r, eps=0.02), 0.0, 1.0)
    ref_mask = np.clip(mask + (q_ref - mask) * np.sqrt(0.75), 0.0, 1.0).astype(np.float32)
    got_mask = refine_mask_guided_cross(mask, img, strength=0.75, eps=0.02)
    assert got_mask.shape == (h, w)
    assert np.max(np.abs(got_mask - ref_mask)) < 1e-5
    got_mask_3d = refine_mask_guided_cross(mask[..., None], img, strength=0.75, eps=0.02)
    assert got_mask_3d.shape == (h, w, 1)

    # Parity: apply_texture_clarity_rs vs Python reference (self_guided_filter_rs)
    luma = np.ascontiguousarray(np.clip(lum, 0.0, 1.0), dtype=np.float32)
    ls_ref = astroloom_rs.self_guided_filter_rs(luma, radius=3, eps=0.0144)
    mid = np.clip(4.0 * luma * (1.0 - luma), 0.0, 1.0)
    ref_tc = np.clip(img + ((luma - ls_ref) * (0.6 * 0.85) * mid)[..., None], 0.0, 1.0).astype(np.float32)
    got_tc = apply_texture_clarity(img, strength=0.6, radius=3.0, scope="global")
    assert got_tc.shape == (h, w, 3)
    assert np.max(np.abs(got_tc - ref_tc)) < 1e-5
    # Zero strength returns unchanged
    assert np.array_equal(apply_texture_clarity(img, strength=0.0), img)


def test_ground_denoise_roi_matches_full_and_skips_pure_sky():
    from core.denoise import apply_astro_denoise
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline_stages import run_tone_and_contrast_stage
    from core.mask_layers.blending import apply_blend_mode
    from core.mask_layers.constants import BLEND_MODE_NORMAL

    rng = np.random.default_rng(17)
    h, w = 240, 200
    img = np.clip(rng.normal(0.25, 0.08, (h, w, 3)), 0.0, 1.0).astype(np.float32)
    state = DeveloperState(gnd_dn_val=40, contrast_starless_val=0, contrast_val=0)

    # All-sky mask: no ground rows, must return unchanged
    sky_only = np.ones((h, w), dtype=np.float32)
    out_sky = run_tone_and_contrast_stage(img, state, sky_only, None, None, None, None, None, is_scrubbing=True, is_full_res=False)
    assert np.array_equal(out_sky, img)

    # Bottom 25% ground: ROI path must leave sky untouched and match full-frame denoise on ground
    mask = np.ones((h, w), dtype=np.float32)
    mask[180:, :] = 0.0
    out_roi = run_tone_and_contrast_stage(img, state, mask, None, None, None, None, None, is_scrubbing=True, is_full_res=False)
    full_dn = apply_astro_denoise(img, strength=0.4, color_strength=0.5, is_draft=True, is_full_res=False)
    out_full = apply_blend_mode(full_dn, img, BLEND_MODE_NORMAL, mask)
    assert np.array_equal(out_roi[:140], img[:140])
    assert float(np.max(np.abs(out_roi - out_full))) < 1e-3


def test_pure_sky_and_pure_ground_early_exits_and_layer_pruning():
    from unittest.mock import patch
    from core.mask_layers import LAYER_KIND_IMAGE, MASK_TYPE_IMAGE_GROUND, MASK_TYPE_IMAGE_STARLESS, MaskLayer
    from core.mask_layers.composer import _try_build_layer_specs
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline_stages import (
        render_stars_layer,
        run_linear_stage,
        run_spatial_stage,
        run_tone_and_contrast_stage,
    )

    h, w = 520, 520
    img = np.full((h, w, 3), 0.25, dtype=np.float32)
    stars = np.zeros((h, w, 3), dtype=np.float32)
    sky_only = np.ones((h, w), dtype=np.float32)
    gnd_only = np.zeros((h, w), dtype=np.float32)

    # gnd_dn only must not invoke step 5 blend; pure sky skips step 5 even with gnd_ev set
    st_gnd = DeveloperState(gnd_dn_val=30, gnd_ev_val=50, gnd_sh_val=40, gnd_bp_val=20, lp_val=40, contrast_starless_val=30, deconv_iterations=5, deconv_scope_idx=1)
    with patch("gui.developer.pipeline_stages.apply_blend_mode", side_effect=AssertionError("should skip")):
        out_lin, _, _ = run_linear_stage(img, st_gnd, sky_only, img, None, (h, w), img, is_scrubbing=False)
        assert out_lin is not None

    # gnd_dn only must not invoke step 5 blend even on pure ground
    st_dn_only = DeveloperState(gnd_dn_val=30, gnd_ev_val=0, gnd_sh_val=0, gnd_bp_val=0)
    with patch("gui.developer.pipeline_stages.apply_blend_mode", side_effect=AssertionError("should skip step 5")):
        out_dn_g, _, _ = run_linear_stage(img, st_dn_only, gnd_only, img, None, (h, w), img, is_scrubbing=False)
        assert out_dn_g is img

    # Pure ground skips LP, contrast_starless, RL deconv and render_stars_layer
    with patch("gui.developer.pipeline_stages.apply_parametric_light_pollution", side_effect=AssertionError("should skip LP")), \
         patch("gui.developer.pipeline_stages.richardson_lucy_deconvolve", side_effect=AssertionError("should skip RL")):
        out_lin_g, _, _ = run_linear_stage(img, st_gnd, gnd_only, img, None, (h, w), img, is_scrubbing=False)
        assert float(out_lin_g.mean()) > 0.25  # step 5 applied to ground, LP skipped
        out_sp_g = run_spatial_stage(img, st_gnd, gnd_only, stars, img, [], None, False, False, None, None, lambda s: None, None, (h, w))
        assert out_sp_g is img
    assert np.array_equal(render_stars_layer(stars + 0.5, st_gnd, precomputed_mask=gnd_only), np.zeros_like(stars))

    # Empty star_mask skips RL when deconv_scope == stars_only
    with patch("gui.developer.pipeline_stages.richardson_lucy_deconvolve", side_effect=AssertionError("should skip empty stars")):
        assert run_spatial_stage(img, st_gnd, sky_only, stars, img, [], None, False, False, None, None, lambda s: None, None, (h, w)) is img

    # composer._try_build_layer_specs prunes GROUND on pure sky and STARLESS on pure ground
    l_gnd = MaskLayer(name="G", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_GROUND, contrast=0.3)
    l_sl = MaskLayer(name="SL", layer_kind=LAYER_KIND_IMAGE, mask_type=MASK_TYPE_IMAGE_STARLESS, contrast=0.3)
    built_sky = _try_build_layer_specs(img, [l_gnd, l_sl], master_sky_mask=sky_only, starless_image=img, stars_image=stars)
    built_gnd = _try_build_layer_specs(img, [l_gnd, l_sl], master_sky_mask=gnd_only, starless_image=img, stars_image=stars)
    assert built_sky is not None and len(built_sky[2]) == 1
    assert built_gnd is not None and len(built_gnd[2]) == 2  # restore ground + tonal adjust, starless pruned

    # Pure ground skips contrast_starless
    st_cs = DeveloperState(contrast_starless_val=40, gnd_dn_val=0, contrast_val=0)
    assert run_tone_and_contrast_stage(img, st_cs, gnd_only, None, None, None, None, None, is_scrubbing=False, is_full_res=False) is img
