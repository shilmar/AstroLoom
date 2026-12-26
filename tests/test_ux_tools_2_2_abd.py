"""Tests de verificación para Punto 2.2 (a: Focus Peaking, b: Óptica Física, d: Inpainting no local / Donante)."""
from __future__ import annotations

import os
import sys
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication


def _ensure_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


# =============================================================================
# (a) Focus Peaking en zoom 1:1 (Rust CPU + MaskCanvas + Toolbars)
# =============================================================================


def test_render_canvas_frame_focus_peaking_highlights_edges_only():
    import astroloom_rs

    # Imagen sintética: izquierda negra (20), derecha blanca (235) con borde vertical nítido en x=32
    img = np.full((64, 64, 3), 20, dtype=np.uint8)
    img[:, 32:] = 235

    buf_off = bytes(astroloom_rs.render_canvas_frame_rs(img, show_focus_peaking=False))
    buf_on = bytes(astroloom_rs.render_canvas_frame_rs(img, show_focus_peaking=True, focus_peaking_threshold=0.14))

    arr_off = np.frombuffer(buf_off, dtype=np.uint8).reshape(64, 64, 4)
    arr_on = np.frombuffer(buf_on, dtype=np.uint8).reshape(64, 64, 4)

    # Zonas planas lejos del borde deben permanecer idénticas
    assert np.array_equal(arr_off[:, :28], arr_on[:, :28])
    assert np.array_equal(arr_off[:, 36:], arr_on[:, 36:])

    # En el borde (x=31..32), el canal verde BGRA[1] debe subir hacia el verde peaking (#00f273)
    edge_px = arr_on[32, 31]
    assert int(edge_px[1]) > int(arr_off[32, 31, 1]) + 80
    assert int(edge_px[1]) > int(edge_px[2])


def test_canvas_and_viewer_toolbar_focus_peaking_wiring():
    _ensure_qapp()
    from gui.canvas import MaskCanvas
    from gui.widgets.viewer_toolbar import ViewerToolbar

    canvas = MaskCanvas(enable_masking=False, use_gpu_viewport=False)
    img = np.full((64, 64, 3), 0.1, dtype=np.float32)
    img[:, 32:] = 0.9
    canvas.load_image(img, display_stretched=(img * 255).astype(np.uint8))

    tb = ViewerToolbar(show_clipping=True, show_focus_peaking=True, show_zoom=True)
    tb.connect_canvas(canvas)

    assert not canvas.show_focus_peaking
    tb.btn_focus_peaking.setChecked(True)
    assert canvas.show_focus_peaking
    tb.btn_focus_peaking.setChecked(False)
    assert not canvas.show_focus_peaking

    canvas.deleteLater()
    tb.deleteLater()


# =============================================================================
# (b) Modelos físicos de Bloom / Halation / Diffusion
# =============================================================================


def test_physical_optical_fx_identity_and_components():
    from core.optical_fx import apply_physical_optical_fx

    h, w = 96, 96
    img = np.full((h, w, 3), 0.04, dtype=np.float32)
    # Estrella / foco blanco brillante en el centro
    img[45:51, 45:51, :] = 1.0

    # Identidad con fuerzas a 0
    same = apply_physical_optical_fx(img, bloom_strength=0.0, halation_strength=0.0, diffusion_strength=0.0)
    assert same is img

    # 1. Bloom: crea halo simétrico brillante alrededor del centro, sin NaN/Inf
    bloomed = apply_physical_optical_fx(img, bloom_strength=0.7, radius=35.0, threshold=0.6)
    assert bloomed.shape == img.shape and bloomed.dtype == np.float32
    assert np.all(np.isfinite(bloomed))
    assert float(bloomed[48, 38, 1]) > float(img[48, 38, 1]) + 0.02

    # 2. Halation: dispersión espectral fuertemente dominada por rojo frente a azul
    halated = apply_physical_optical_fx(img, halation_strength=0.8, radius=35.0, threshold=0.6, halation_warmth=0.8)
    halo_r = float(halated[48, 38, 0] - img[48, 38, 0])
    halo_b = float(halated[48, 38, 2] - img[48, 38, 2])
    assert halo_r > 0.03
    assert halo_r > halo_b * 3.0

    # 3. Difusión (Mist): suaviza y conserva energía en luz lineal sin lavar el cielo oscuro
    diffused = apply_physical_optical_fx(img, diffusion_strength=0.6, radius=30.0)
    assert float(diffused[48, 38, 1]) > float(img[48, 38, 1])
    assert float(diffused[4, 4, 1]) < 0.08  # fondo oscuro permanece oscuro


def test_physical_bloom_and_halation_visible_on_24mp_pinpoint_stars():
    """Regresión: estrellas puntuales 3x3 en recorte 1:1 de 24.5 MP deben mostrar halo visible."""
    from core.optical_fx import apply_physical_optical_fx

    crop = np.full((256, 256, 3), 0.12, dtype=np.float32)
    crop[127:130, 127:130, :] = 0.80  # estrella puntual 3x3 realista

    bloomed = apply_physical_optical_fx(
        crop, bloom_strength=1.0, radius=30.0, threshold=0.45, ref_min_dim=4040, scale_vs_1_1=1.0
    )
    halated = apply_physical_optical_fx(
        crop, halation_strength=1.0, radius=30.0, threshold=0.45, halation_warmth=0.65, ref_min_dim=4040, scale_vs_1_1=1.0
    )

    # Halo claramente visible a 3 px del centro de la estrella 3x3 sin levantar el fondo oscuro
    assert float(bloomed[128, 131, 1] - crop[128, 131, 1]) > 0.10
    assert float(bloomed[10, 10, 1]) < 0.13

    hal_dr = float(halated[128, 131, 0] - crop[128, 131, 0])
    hal_db = float(halated[128, 131, 2] - crop[128, 131, 2])
    assert hal_dr > 0.12
    assert hal_dr > hal_db * 4.0
    assert float(halated[10, 10, 0]) < 0.13


def test_optical_fx_state_and_pipeline_integration():
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import apply_developer_pipeline
    from gui.developer.pipeline_stages import is_state_wgpu_eligible

    st_off = DeveloperState()
    st_on = DeveloperState(bloom_strength=40, halation_strength=30, diffusion_strength=20, optical_fx_radius=25)

    assert st_off.is_lut_preview_compatible()
    assert not st_on.is_lut_preview_compatible()
    assert is_state_wgpu_eligible(st_off)
    assert not is_state_wgpu_eligible(st_on)
    assert st_off.stage_keys()["stars"] != st_on.stage_keys()["stars"]

    img = np.full((64, 64, 3), 0.05, dtype=np.float32)
    img[30:34, 30:34, :] = 0.95
    out_off = apply_developer_pipeline(img, st_off)
    out_on = apply_developer_pipeline(img, st_on)
    assert out_on is not None and out_off is not None
    assert np.all(np.isfinite(out_on))
    assert float(np.max(np.abs(out_on - out_off))) > 0.02


def test_optical_fx_scope_isolates_stars_and_protects_lp_and_ground():
    """Con ámbito Estrellas/Cielo, la contaminación lumínica y el suelo/árbol no generan halos."""
    from core.optical_fx import apply_physical_optical_fx
    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline_stages import render_stars_layer

    h, w = 128, 128
    # Escena con cielo oscuro arriba, cúpula brillante de contaminación lumínica en el horizonte y suelo oscuro abajo
    img = np.full((h, w, 3), 0.08, dtype=np.float32)
    img[55:90, :, :] = 0.78  # banda brillante de contaminación lumínica
    img[90:, :, :] = 0.05    # suelo/árbol oscuro
    img[24:27, 62:65, :] = 0.95  # estrella puntual en el cielo superior

    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[90:, :] = 0.0

    # 1. Sin StarNet + star_isolate=True: la estrella brilla pero el suelo queda intacto y la banda LP no genera halo hacia arriba
    out_stars_only = apply_physical_optical_fx(
        img,
        bloom_strength=0.9,
        halation_strength=0.9,
        diffusion_strength=0.4,
        radius=30.0,
        threshold=0.45,
        sky_mask=sky_mask,
        star_isolate=True,
    )
    assert float(np.max(np.abs(out_stars_only[90:, :] - img[90:, :]))) < 1e-6  # suelo intacto bit a bit
    assert float(out_stars_only[25, 68, 0] - img[25, 68, 0]) > 0.05  # halo alrededor de la estrella
    assert float(out_stars_only[48, 20, 0] - img[48, 20, 0]) < 0.03  # sin halo enorme desde la cúpula de LP

    # 2. Con StarNet (render_stars_layer): aplica exclusivamente sobre capa de estrellas y recorta al cielo
    stars_layer = np.zeros((h, w, 3), dtype=np.float32)
    stars_layer[24:27, 62:65, :] = 0.95
    st = DeveloperState(bloom_strength=80, halation_strength=80, optical_fx_scope_idx=0)
    rendered_stars = render_stars_layer(stars_layer, st, precomputed_mask=sky_mask, apply_stretch=False)
    assert float(rendered_stars[25, 68, 0]) > 0.08
    assert float(np.max(rendered_stars[90:, :])) == 0.0


# =============================================================================
# (d) Inpainting no local (ROI por componente + HDR) y pick_donor_source Rust
# =============================================================================


def test_inpaint_nonlocal_component_rois_and_hdr_preservation():
    from core.dust import inpaint_mask_nonlocal

    h, w = 160, 160
    rng = np.random.default_rng(42)
    img = (0.18 + rng.normal(0.0, 0.008, (h, w, 3))).clip(0.0, 1.0).astype(np.float32)

    # Dos trazas separadas en esquinas opuestas (para validar segmentación por componente)
    mask = np.zeros((h, w), dtype=np.float32)
    img[20:24, 18:36, :] = 0.95
    mask[19:25, 17:37] = 1.0

    img[136:140, 120:142, :] = 0.95
    mask[135:141, 119:143] = 1.0

    # Píxel HDR (> 1.0) en zona intacta y en borde de una traza HDR
    img[80, 80, :] = 2.5

    healed = inpaint_mask_nonlocal(img, mask, patch_radius=3, search_radius=24, poisson_iters=80)
    assert healed.shape == img.shape
    # Las trazas brillantes deben desaparecer acercándose al fondo (~0.18)
    assert float(np.mean(healed[20:24, 18:36])) < 0.25
    assert float(np.mean(healed[136:140, 120:142])) < 0.25
    # Píxeles fuera de la máscara permanecen intactos (incluido HDR)
    assert abs(float(healed[80, 80, 0]) - 2.5) < 1e-5

    # Caso HDR dentro del parche curado: no debe recortarse a 1.0
    hdr_img = np.full((64, 64, 3), 1.8, dtype=np.float32)
    hdr_mask = np.zeros((64, 64), dtype=np.float32)
    hdr_mask[30:34, 30:34] = 1.0
    hdr_img[30:34, 30:34] = 0.1
    hdr_healed = inpaint_mask_nonlocal(hdr_img, hdr_mask, patch_radius=3, search_radius=20, poisson_iters=80)
    assert float(np.mean(hdr_healed[30:34, 30:34])) > 1.5


def test_pick_donor_source_rust_and_avoid_offset():
    from core.dust import pick_donor_source

    h, w = 128, 128
    img = np.full((h, w, 3), 0.2, dtype=np.float32)
    # Contaminar la mitad derecha con textura de alto contraste (estrellas/ruido denso)
    yy, xx = np.indices((h, w))
    noisy = np.where(((xx + yy) % 2) == 0, 0.9, 0.05).astype(np.float32)
    img[:, 66:, :] = noisy[:, 66:, None]

    off1 = pick_donor_source(img, (0.5, 0.5), 0.04)
    assert off1 is not None
    assert off1[0] < 0.0  # debe elegir el lado izquierdo limpio

    off2 = pick_donor_source(img, (0.5, 0.5), 0.04, avoid_offset=off1)
    assert off2 is not None
    assert np.hypot(off2[0] - off1[0], off2[1] - off1[1]) >= 0.035


def test_inpaint_strokes_rasterization_and_crop_rect():
    from core.dust import apply_inpaint_strokes, rasterize_inpaint_strokes

    strokes = [{"points": [[0.2, 0.2], [0.4, 0.4]], "radius": 0.015}]
    m_full = rasterize_inpaint_strokes((100, 100), strokes)
    assert m_full.shape == (100, 100)
    assert float(m_full[30, 30]) > 0.5
    assert float(m_full[80, 80]) < 0.05

    # En crop_rect que cubre [20..50, 20..50] de una imagen 100x100 -> el centro (30,30) cae en (10,10)
    m_crop = rasterize_inpaint_strokes((30, 30), strokes, crop_rect=(20, 20, 50, 50), full_shape=(100, 100))
    assert float(m_crop[10, 10]) > 0.5

    img = np.full((100, 100, 3), 0.2, dtype=np.float32)
    img[28:33, 28:33] = 0.95
    healed = apply_inpaint_strokes(img, strokes, patch_radius=3, search_radius=20, poisson_iters=60)
    assert float(np.mean(healed[29:32, 29:32])) < 0.35


def test_developer_ui_exposes_focus_peaking_optical_fx_and_inpaint_tools():
    _ensure_qapp()
    from gui.tab_developer import DeveloperTab
    from gui.developer.developer_state import DeveloperState

    tab = DeveloperTab()
    try:
        img = np.full((96, 96, 3), 0.12, dtype=np.float32)
        img[46:50, 46:50, :] = 0.95
        tab.image_32bit = img
        tab.preview_proxy = img.copy()

        # (a) Focus Peaking en barra del Revelador
        assert hasattr(tab, "btn_focus_peaking")
        tab.btn_focus_peaking.setChecked(True)
        assert tab.canvas.show_focus_peaking is True
        tab.btn_focus_peaking.setChecked(False)
        assert tab.canvas.show_focus_peaking is False

        # (b) Sección Óptica Física visible y sincronizada con get_state/set_state
        assert hasattr(tab, "sec_optical_fx")
        tab.panel_effects.slider_bloom.setValue(45)
        tab.panel_effects.slider_halation.setValue(30)
        tab.panel_effects.slider_diffusion.setValue(25)
        st = tab._capture_state()
        assert st["bloom_strength"] == 45
        assert st["halation_strength"] == 30
        assert st["diffusion_strength"] == 25

        # (d) Pincel libre de trazas + refresco de donante + invalidación de cache por source_offset
        assert hasattr(tab.panel_dust, "btn_inpaint_brush")
        assert hasattr(tab.panel_dust, "btn_refresh_donor")
        tab.panel_dust.btn_inpaint_brush.setChecked(True)
        assert tab.canvas.inpaint_brush_mode is True
        tab.panel_dust.btn_inpaint_brush.setChecked(False)

        tab.canvas.set_dust_spots([{"x": 0.5, "y": 0.5, "radius": 0.03, "strength": 1.0}])
        tab._on_refresh_dust_donor(0)
        spots_after = tab.canvas.get_dust_spots()
        assert "source_offset" in spots_after[0]
        off_a = tuple(spots_after[0]["source_offset"])
        tab._on_refresh_dust_donor(0)
        off_b = tuple(tab.canvas.get_dust_spots()[0]["source_offset"])
        assert off_a != off_b

        ds1 = DeveloperState(dust_spots=[{"x": 0.5, "y": 0.5, "radius": 0.03, "source_offset": list(off_a)}])
        ds2 = DeveloperState(dust_spots=[{"x": 0.5, "y": 0.5, "radius": 0.03, "source_offset": list(off_b)}])
        assert ds1.stage_keys()["pre_lp"] != ds2.stage_keys()["pre_lp"]
    finally:
        tab.shutdown()
        tab.deleteLater()
