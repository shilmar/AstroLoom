# tests/test_audit_part5_1a.py
"""Tests de verificación de Parte 5.1a: DeveloperState SSOT, stage_keys() y fast-path LUT 1D (#12)."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gui.developer.developer_state import DeveloperState
from tests.conftest import close_widget


def test_developer_state_roundtrip_and_legacy_compat():
    st = DeveloperState(
        temp_val=120,
        deconv_beta=3.2,
        orton_custom_tint=(0.9, 0.7, 0.4),
        orton_tint_strength=0.65,
        dust_spots=[{"x": 0.25, "y": 0.75, "radius": 0.02}],
    )
    d = st.to_dict()
    assert d["deconv_beta"] == 3.2
    assert d["orton_custom_tint"] == (0.9, 0.7, 0.4)
    assert d["orton_tint_strength"] == 0.65

    # Simular JSON deserializado (tuplas convertidas en listas + clave obsoleta ignorada)
    d["lp_custom_tint"] = [0.8, 0.5, 0.2]
    d["orton_custom_tint"] = [0.9, 0.7, 0.4]
    d["legacy_unknown_key"] = 999
    restored = DeveloperState.from_dict(d)
    assert restored.lp_custom_tint == (0.8, 0.5, 0.2)
    assert restored.orton_custom_tint == (0.9, 0.7, 0.4)
    assert restored.deconv_beta == 3.2
    assert restored.orton_tint_strength == 0.65
    assert restored.dust_spots == [{"x": 0.25, "y": 0.75, "radius": 0.02}]

    # Compatibilidad con dict antiguo sin nuevos campos
    legacy = DeveloperState.from_dict({"mtf_val": 0.22, "temp_val": -50})
    assert legacy.mtf_val == 0.22
    assert legacy.deconv_beta == 4.5
    assert legacy.orton_custom_tint == (1.0, 0.85, 0.55)


def test_stage_keys_deterministic_and_selective_invalidation():
    base = DeveloperState()
    k0 = base.stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
    k0_repeat = base.stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
    assert k0 == k0_repeat

    # 1. Pre-LP (temp_val) invalida pre_lp..spatial pero NO stars
    k_temp = DeveloperState(temp_val=50).stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
    assert k_temp["pre_lp"] != k0["pre_lp"]
    assert k_temp["linear"] != k0["linear"]
    assert k_temp["spatial"] != k0["spatial"]
    assert k_temp["stars"] == k0["stars"]

    # 2. Linear (lp_val y banding_val) conserva pre_lp e invalida linear..spatial
    for kw in ({"lp_val": 30}, {"banding_val": 40}, {"banding_dir_idx": 1}):
        k_lin = DeveloperState(**kw).stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
        assert k_lin["pre_lp"] == k0["pre_lp"]
        assert k_lin["linear"] != k0["linear"]
        assert k_lin["stretch"] != k0["stretch"]

    # 3. Stretch (mtf_val) conserva pre_lp y linear, invalida stretch..spatial y stars
    k_str = DeveloperState(mtf_val=0.35).stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
    assert k_str["pre_lp"] == k0["pre_lp"]
    assert k_str["linear"] == k0["linear"]
    assert k_str["stretch"] != k0["stretch"]
    assert k_str["stars"] != k0["stars"]

    # 4. Graded (contrast_val y gnd_dn_val) conserva hasta stretch e invalida graded y spatial
    for kw in ({"contrast_val": 25}, {"gnd_dn_val": 40}):
        k_grd = DeveloperState(**kw).stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
        assert k_grd["linear"] == k0["linear"]
        assert k_grd["stretch"] == k0["stretch"]
        assert k_grd["graded"] != k0["graded"]
        assert k_grd["spatial"] != k0["spatial"]

    # 5. Spatial (deconv_beta y star_diff_strength sin capas starless) conserva hasta graded
    for kw in ({"deconv_beta": 2.5}, {"star_diff_strength": 30}):
        k_spt = DeveloperState(**kw).stage_keys(base_key="img1", mask_key="m1", stars_base_key="st1")
        assert k_spt["graded"] == k0["graded"]
        assert k_spt["spatial"] != k0["spatial"]

    # 6. Post-spatial (sharp_amount, dust_visualize) conserva pre_lp..spatial
    k_post = DeveloperState(sharp_amount=50, dust_visualize=True).stage_keys(
        base_key="img1", mask_key="m1", stars_base_key="st1"
    )
    assert k_post["spatial"] == k0["spatial"]
    assert k_post["stars"] == k0["stars"]


@pytest.mark.parametrize(
    "state_kwargs,ctx_kwargs,expected",
    [
        ({}, {}, True),
        ({"stretch_mode": "ghs", "ghs_color_mode": "rgb"}, {}, True),
        ({"stretch_mode": "ghs", "ghs_color_mode": "luma"}, {}, False),
        ({"contrast_val": 25}, {}, True),
        ({}, {"has_curve_rgb": True, "has_mask": False}, True),
        ({"curve_scope_idx": 0}, {"has_curve_rgb": True, "has_mask": True}, True),
        ({"curve_scope_idx": 1}, {"has_curve_rgb": True, "has_mask": True}, False),
        ({"curve_scope_idx": 2}, {"has_curve_rgb": True, "has_mask": True}, False),
        ({}, {"has_curve_hue_sat": True}, False),
        ({}, {"has_curve_luma_sat": True}, False),
        ({}, {"has_mask_layers": True}, False),
        ({}, {"view_layer_mode": 2}, False),
        ({"starless_is_stretched": True}, {"has_starless": True}, False),
        ({"starless_is_stretched": True}, {"has_starless": False}, True),
        ({"contrast_starless_val": 15}, {}, False),
        ({"gnd_dn_val": 30}, {"has_mask": True}, False),
        ({"gnd_dn_val": 30}, {"has_mask": False}, True),
        ({"deconv_iterations": 5}, {}, False),
        ({"orton_strength": 20}, {"has_starless": False}, False),
        ({"orton_strength": 20}, {"has_starless": True}, True),
        ({"star_diff_strength": 20}, {}, False),
        ({"sharp_amount": 35}, {}, False),
        ({"sharp_mask_preview": True}, {}, False),
        ({"ond_est_val": 20}, {"has_starless": False}, False),
        ({"ond_bg_val": 20}, {"has_starless": False}, False),
        ({"ond_est_val": 20}, {"has_starless": True}, True),
        ({"clarity_log_val": 15}, {}, False),
        ({"texture_log_val": -15}, {}, False),
        ({"gnd_antihalo_val": 40}, {"has_mask": True}, False),
        ({"gnd_antihalo_val": 40}, {"has_mask": False}, True),
        ({"dust_visualize": True}, {}, False),
    ],
)
def test_is_lut_preview_compatible_matrix(state_kwargs, ctx_kwargs, expected):
    st = DeveloperState(**state_kwargs)
    assert st.is_lut_preview_compatible(**ctx_kwargs) is expected


def test_ui_lut_preview_respects_mask_curve_and_post_filters(qapp):
    """UI headless: verifica bug #12 en DeveloperTab real durante arrastre de sliders."""
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        rng = np.random.default_rng(7)
        tab.image_32bit = rng.uniform(0.05, 0.35, (128, 160, 3)).astype(np.float32)
        tab._generate_preview_proxy()
        tab.update_stretch_preview(immediate=True, synchronous=True)

        # 1. Sin máscara ni filtros post-estirado, el fast-path LUT está activo en MTF
        tab._is_scrubbing_lut_slider = True
        assert tab._is_lut_preview_applicable() is True

        # 2. En GHS luma debe desactivarse (la LUT 1D es por canal RGB)
        tab.panel_stretch.set_state({"stretch_mode": "ghs", "ghs_color_mode": "luma"})
        assert tab._is_lut_preview_applicable() is False
        tab.panel_stretch.set_state({"stretch_mode": "mtf"})
        assert tab._is_lut_preview_applicable() is True

        # 3. Curva RGB global -> permitido; con ámbito Solo Cielo/Suelo + current_mask -> bloqueado (#12)
        tab.curve_widget.set_state({"rgb": [(0.0, 0.0), (0.5, 0.72), (1.0, 1.0)]})
        assert tab._is_lut_preview_applicable() is True
        tab.current_mask = np.zeros((128, 160), dtype=np.float32)
        tab.current_mask[:64, :] = 1.0
        assert tab._is_lut_preview_applicable() is True  # Global (0)
        tab.combo_curve_scope.setCurrentIndex(1)  # Solo Cielo
        assert tab._is_lut_preview_applicable() is False
        tab.combo_curve_scope.setCurrentIndex(0)

        # 4. Sin máscara pero con sharp_amount > 0 o clarity_log_val != 0 -> bloqueado
        tab.current_mask = None
        tab.curve_widget.set_state({"rgb": [(0.0, 0.0), (1.0, 1.0)]})
        assert tab._is_lut_preview_applicable() is True
        tab.panel_sharpening.set_state({"sharp_amount": 40})
        assert tab._is_lut_preview_applicable() is False
        tab.panel_sharpening.set_state({"sharp_amount": 0, "clarity_log_val": 25})
        assert tab._is_lut_preview_applicable() is False
        tab.panel_sharpening.set_state({"clarity_log_val": 0})
        assert tab._is_lut_preview_applicable() is True

        # 5. Cambio en banding_val invalida _cache_ms_linear_key (antes omitido en key_linear)
        tab._is_scrubbing_lut_slider = False
        tab.update_stretch_preview(immediate=True, synchronous=True)
        lin_key_before = tab._cache_ms_linear_key
        tab.panel_starnet.set_state({"banding_val": 35})
        tab.update_stretch_preview(immediate=True, synchronous=True)
        assert tab._cache_ms_linear_key != lin_key_before
    finally:
        close_widget(tab, qapp)


def test_hue_luma_curves_preserve_luminance_and_boost_saturation():
    """Verifica desaturación conservando luminancia Y (no max V) y aumento real de saturación."""
    from core.stretch import apply_hue_luma_curves_fused

    # Naranja saturado (R=0.8, G=0.4, B=0.1) -> Y = 0.2126*0.8 + 0.7152*0.4 + 0.0722*0.1 = 0.46338
    img = np.zeros((16, 16, 3), dtype=np.float32)
    img[..., 0] = 0.8
    img[..., 1] = 0.4
    img[..., 2] = 0.1
    expected_y = 0.2126 * 0.8 + 0.7152 * 0.4 + 0.0722 * 0.1

    # 1. Desaturación total (LUT = 0.0 -> mult = 0.0x): debe dar (Y, Y, Y), NO (0.8, 0.8, 0.8)
    lut_zero = np.zeros(256, dtype=np.float32)
    out_desat = apply_hue_luma_curves_fused(img, lut_hue_sat=lut_zero)
    assert np.allclose(out_desat, expected_y, atol=1e-4)

    # 2. Saturación 2.0x (LUT = 1.0 -> mult = 2.0x): amplía distancia cromática desde Y
    lut_boost = np.ones(256, dtype=np.float32)
    out_boost = apply_hue_luma_curves_fused(img, lut_luma_sat=lut_boost)
    expected_boost = np.clip(expected_y + (img - expected_y) * 2.0, 0.0, 1.0)
    assert np.allclose(out_boost, expected_boost, atol=1e-4)
    assert float(out_boost[0, 0, 0]) > 0.99  # R sube en lugar de quedarse clavado en v=0.8


@pytest.mark.gpu
@pytest.mark.parametrize("scope_idx", [0, 1, 2])
def test_curve_scope_cpu_vs_wgpu_parity(scope_idx):
    """Paridad exacta CPU vs WGPU para ámbito Global (0), Solo Cielo (1) y Solo Suelo (2)."""
    from core.gpu_backend import get_wgpu_session, is_wgpu_available
    from gui.developer.pipeline import apply_developer_pipeline
    from gui.developer.pipeline_stages import build_wgpu_chain_config

    if not is_wgpu_available():
        pytest.skip("Adaptador WGPU no disponible")
    sess = get_wgpu_session()
    if sess is None:
        pytest.skip("Sesión WGPU no disponible")

    h, w = 96, 128
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Mitad superior (cielo): azulado; mitad inferior (suelo): naranja
    img[: h // 2] = [0.25, 0.35, 0.70]
    img[h // 2 :] = [0.75, 0.38, 0.12]
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[: h // 2, :] = 1.0

    # LUT Tono vs Sat a 0.0x en todo el espectro (desatura totalmente donde se aplique)
    lut_hue_zero = np.zeros(256, dtype=np.float32)
    lut_luma_id = np.full(256, 0.5, dtype=np.float32)
    curve_luts = {"hue_sat": lut_hue_zero, "luma_sat": lut_luma_id}

    state = DeveloperState(mtf_val=0.5, bp_val=0.0, mtf_hp_val=0.0, curve_scope_idx=scope_idx)
    cpu_out = apply_developer_pipeline(
        img, state, precomputed_mask=sky_mask, curve_luts=curve_luts, is_preview=True, full_shape=(h, w)
    )

    cfg = build_wgpu_chain_config(state, curve_luts)
    img_id = sess.upload_rgb(np.ascontiguousarray(img, dtype=np.float32), sky_mask)
    try:
        gpu_out = np.asarray(sess.run_developer_chain(img_id, config=cfg), dtype=np.float32)
    finally:
        sess.release_image(img_id)

    assert np.allclose(cpu_out, gpu_out, atol=2e-3), f"Divergencia CPU/GPU en scope={scope_idx}"

    # Verificar efecto real por zona (croma = max - min)
    sky_chroma = float(np.max(cpu_out[: h // 2], axis=-1).mean() - np.min(cpu_out[: h // 2], axis=-1).mean())
    gnd_chroma = float(np.max(cpu_out[h // 2 :], axis=-1).mean() - np.min(cpu_out[h // 2 :], axis=-1).mean())
    if scope_idx == 0:  # Global: ambos desaturados
        assert sky_chroma < 1e-3 and gnd_chroma < 1e-3
    elif scope_idx == 1:  # Solo Cielo: cielo gris, suelo sigue naranja
        assert sky_chroma < 1e-3 and gnd_chroma > 0.4
    else:  # Solo Suelo: suelo gris, cielo sigue azulado
        assert sky_chroma > 0.3 and gnd_chroma < 1e-3
