"""Tests de regresión para las correcciones P0 del Bloque 1 de la auditoría."""
import os
import struct
import numpy as np
import pytest


def test_mask_scope_stars_no_nameerror():
    from core.mask_layers.masks import compute_effective_layer_mask
    from core.mask_layers.model import MaskLayer
    from core.mask_layers.constants import SCOPE_TARGET_STARS

    layer = MaskLayer(target_scope=SCOPE_TARGET_STARS)
    layer.brush_mask = np.ones((32, 32), dtype=np.float32)
    img = np.full((32, 32, 3), 0.1, dtype=np.float32)
    stars = np.zeros((32, 32, 3), dtype=np.float32)
    stars[10:14, 10:14, :] = 0.5
    m = compute_effective_layer_mask(layer, img, stars_image=stars)
    assert m.shape == (32, 32)
    assert m[12, 12] > 0.9
    assert m[0, 0] < 0.01


def test_ai_denoise_stats_preserves_all_rgb_channels_on_masked_2d():
    from core.ai_denoise import _compute_image_stats

    # Simular base[sm_norm > 0.5] con >200k píxeles y canales R != G == B
    n = 250_000
    masked = np.empty((n, 3), dtype=np.float32)
    masked[:, 0] = 0.9   # Rojo muy distinto
    masked[:, 1] = 0.1   # Verde
    masked[:, 2] = 0.1   # Azul
    med, _, _ = _compute_image_stats(masked)
    # Con los 3 canales (1/3 en 0.9, 2/3 en 0.1) la mediana DEBE ser 0.1 (antes devolvía 0.9!)
    assert abs(med - 0.1) < 1e-4


def test_startrails_morphological_streak_masks_at_actual_offset():
    from core.startrails import clean_frame_streaks

    # Imagen >800px para activar use_half_scale=True
    h, w = 900, 900
    bg = np.full((h, w, 3), 0.05, dtype=np.float32)
    curr = bg.copy()
    # Traza satélite en el cuadrante inferior derecho (lejos de (0, 0))
    for i in range(120):
        curr[600 + i, 650 + i, :] = 0.95
    # Señal estable en la esquina superior izquierda que NO debe borrarse
    curr[20:40, 20:40, :] = 0.60
    bg_corner_prev = bg.copy()
    bg_corner_prev[20:40, 20:40, :] = 0.60

    cleaned, count = clean_frame_streaks(
        curr, bg_corner_prev, bg_corner_prev,
        method="morphological", sensitivity=0.8,
    )
    assert count >= 1
    # La esquina (20:40, 20:40) permanece intacta y la traza en (650, 600) se limpia
    assert float(cleaned[30, 30, 0]) > 0.55
    assert float(cleaned[660, 710, 0]) < 0.25


def test_stacking_raw_extensions_include_fuji_olympus_panasonic():
    from core.stacking import _is_raw_file

    for ext in (".nef", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"):
        assert _is_raw_file(f"shot{ext}")


def test_stacking_calibrate_light_subtracts_bias_when_dark_is_bias_subtracted():
    from core.stacking import calibrate_light

    bias = np.full((8, 8, 3), 0.10, dtype=np.float32)
    dark_thermal = np.full((8, 8, 3), 0.01, dtype=np.float32)  # dark ya sin bias
    light = np.full((8, 8, 3), 0.50, dtype=np.float32)
    out = calibrate_light(light, master_dark=dark_thermal, master_bias=bias)
    assert np.allclose(out, 0.39, atol=1e-5)


def test_psd_blend_modes_mul_and_slit(tmp_path):
    import astroloom_rs

    comp = np.full((8, 8, 3), 0.5, dtype=np.float32)
    layer_mul = {"name": "Cav", "top": 0, "left": 0, "bottom": 8, "right": 8, "blend_mode": "mul", "opacity": 255, "visible": True, "rgb": comp}
    layer_slit = {"name": "Soft", "top": 0, "left": 0, "bottom": 8, "right": 8, "blend_mode": "sLit", "opacity": 255, "visible": True, "rgb": comp}
    out_psd = str(tmp_path / "test_modes.psd")
    astroloom_rs.write_psd_file(out_psd, 8, 8, 8, comp, [layer_mul, layer_slit], None)
    raw = open(out_psd, "rb").read()
    assert b"8BIMmul " in raw
    assert b"8BIMsLit" in raw


def test_rust_boundary_guards_raise_value_error_not_abort():
    import astroloom_rs

    # convert_colorspace_bradford_rs con <3 canales o matriz != (3,3)
    bad_ch = np.zeros((4, 4, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        astroloom_rs.convert_colorspace_bradford_rs(bad_ch, "srgb", "prophoto", None)

    ok_img = np.zeros((4, 4, 3), dtype=np.float32)
    bad_mat = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError):
        astroloom_rs.convert_colorspace_bradford_rs(ok_img, "srgb", "prophoto", bad_mat)

    # compute_ghs_lut_rs con lut_size=0/1 no debe abortar ni emitir NaN
    lut = astroloom_rs.compute_ghs_lut_rs(0.1, 2.0, 1.0, 0.0, 0.0, 0.0, 1)
    assert lut.shape == (2,) and np.all(np.isfinite(lut))

    # stamp_brush_stroke_rs con stroke_buf de forma distinta
    mask = np.zeros((8, 8), dtype=np.float32)
    orig = mask.copy()
    bad_buf = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        astroloom_rs.stamp_brush_stroke_rs(mask, (2.0, 2.0), (4.0, 4.0), 2.0, 0.5, 1.0, False, bad_buf, orig)


def test_pipeline_psf_model_order_and_deringing_scale():
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import get_psf_for_state

    st_moffat = DeveloperState(deconv_model_idx=0, deconv_fwhm=30)
    st_gauss = DeveloperState(deconv_model_idx=1, deconv_fwhm=30)
    psf_m = get_psf_for_state(st_moffat)
    psf_g = get_psf_for_state(st_gauss)
    # Moffat (idx 0) usa un soporte mayor (colas más pesadas) que Gaussian (idx 1)
    assert psf_m.shape[0] > psf_g.shape[0]
    assert np.isclose(psf_m.sum(), 1.0, atol=1e-4)
    assert np.isclose(psf_g.sum(), 1.0, atol=1e-4)


def test_astroloom_spec_includes_icc_profiles_and_excludes_bak():
    spec_text = open(os.path.join(os.path.dirname(__file__), "..", "Astroloom.spec"), encoding="utf-8").read()
    assert "('core/icc_profiles', 'core/icc_profiles')" in spec_text
    assert ".endswith('.bak')" in spec_text
    assert "'torch'" in spec_text and "'cupy'" in spec_text and "'astropy'" in spec_text


def test_theme_qss_urls_are_quoted():
    theme_text = open(os.path.join(os.path.dirname(__file__), "..", "gui", "theme.py"), encoding="utf-8").read()
    assert "url({" not in theme_text
    assert 'url("{' in theme_text
