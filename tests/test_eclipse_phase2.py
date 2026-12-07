"""
Tests para Fase 2.2 y 2.3 de Mejoras Técnicas Eclipse HDR:
- Fase 2.2: Kernel FNRGF (Fourier Normalizing Radial Graded Filter, Morgan et al. 2006).
- Fase 2.3: Ecualización de gradiente crepuscular 2D con exclusión radial (R >= 6 R).
- Integración en GUI (EclipseTab, EclipseWorker, controles FNRGF y checkbox crepuscular).
"""

import sys
import os
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from core.eclipse import (
    subtract_twilight_gradient,
    apply_fnrgf,
    fuse_hdr_bracketing
)
from gui.tab_eclipse import EclipseTab


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_subtract_twilight_gradient_removes_tilt_preserves_mean():
    h, w = 200, 200
    cx, cy = 100.0, 100.0
    r_limb = 15.0

    y, x = np.indices((h, w), dtype=np.float32)
    dx = x - cx
    dy = y - cy
    dist = np.sqrt(dx * dx + dy * dy)

    # Nivel base del cielo 0.08 con una fuerte inclinación crepuscular (horizonte oblicuo)
    base_bg = 0.08
    tilt_true = 0.04 * ((x - 100) / 100.0) - 0.03 * ((y - 100) / 100.0)

    # Corona brillante en el centro que decae con la distancia
    corona = np.where(dist >= r_limb, 0.40 * (r_limb / np.maximum(dist, 1.0)) ** 1.5, 0.0)
    img = np.clip(corona + base_bg + tilt_true, 0.0, 1.0).astype(np.float32)

    # Zona de cielo lejana (dist >= 5 * r_limb = 75 px)
    sky_region = dist >= 75.0
    initial_sky_std = float(np.std(img[sky_region]))
    initial_sky_med = float(np.median(img[sky_region]))

    # Sustracción con grado 1 y r_min_factor = 4.5
    eq_img = subtract_twilight_gradient(img, cx, cy, r_limb, r_min_factor=4.5, degree=1)

    final_sky_std = float(np.std(eq_img[sky_region]))
    final_sky_med = float(np.median(eq_img[sky_region]))

    # El gradiente/desviación estándar en el cielo debe reducirse drásticamente (> 70%)
    assert final_sky_std < initial_sky_std * 0.30, (
        f"La dispersión del cielo no se redujo lo suficiente: {initial_sky_std:.4f} -> {final_sky_std:.4f}"
    )

    # La mediana del fondo de cielo debe mantenerse invariante (sin black clipping ni alteración del nivel medio)
    assert abs(final_sky_med - initial_sky_med) < 0.015, (
        f"La mediana del fondo cambió excesivamente: inicial {initial_sky_med:.4f}, final {final_sky_med:.4f}"
    )


def test_subtract_twilight_gradient_3d_and_degree2():
    h, w = 150, 150
    cx, cy = 75.0, 75.0
    r_limb = 12.0

    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # 3 canales con inclinaciones cromáticas distintas (típico atardecer: más rojo en un lado)
    ch_r = 0.10 + 0.03 * ((x - 75) / 75.0)
    ch_g = 0.06 + 0.02 * ((x - 75) / 75.0) - 0.01 * ((y - 75) / 75.0)
    ch_b = 0.04 - 0.01 * ((y - 75) / 75.0)
    img_rgb = np.stack([ch_r, ch_g, ch_b], axis=-1).astype(np.float32)

    eq_rgb = subtract_twilight_gradient(img_rgb, cx, cy, r_limb, r_min_factor=3.5, degree=2)

    assert eq_rgb.shape == (h, w, 3)
    assert eq_rgb.dtype == np.float32
    assert eq_rgb.min() >= 0.0 and eq_rgb.max() <= 1.0

    # Cada canal debe tener gradiente reducido
    sky = dist >= 50.0
    for c in range(3):
        assert np.std(eq_rgb[sky, c]) < np.std(img_rgb[sky, c])


def test_subtract_twilight_gradient_edge_cases():
    # Imagen vacía / None
    assert subtract_twilight_gradient(None, 50, 50, 10) is None

    # Imagen diminuta con casi ningún píxel de cielo exterior
    tiny = np.full((20, 20), 0.5, dtype=np.float32)
    res_tiny = subtract_twilight_gradient(tiny, 10, 10, 8, r_min_factor=6.0)
    assert res_tiny.shape == (20, 20)
    assert np.allclose(tiny, res_tiny)


def test_apply_fnrgf_synthetic_streamers_and_detail():
    h, w = 220, 220
    cx, cy = 110.0, 110.0
    r_limb = 25.0

    y, x = np.indices((h, w), dtype=np.float32)
    dx = x - cx
    dy = y - cy
    dist = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Corona con decaimiento radial, componente cuadrupolar cos(2 theta) y filamentos finos sin(24 theta)
    rad_profile = (r_limb / np.maximum(dist, 1.0)) ** 1.8
    quad_streamer = 1.0 + 0.40 * np.cos(2.0 * theta)  # Rayos este-oeste
    fine_filaments = 0.05 * np.sin(24.0 * theta)      # Hilos magnéticos

    img_raw = np.where(dist >= r_limb, rad_profile * (quad_streamer + fine_filaments), 0.0)
    img_raw = np.clip(img_raw, 0.0, 1.0).astype(np.float32)

    # 1. Probar FNRGF con orden 4
    fnrgf_out = apply_fnrgf(
        img_raw,
        center_x=cx,
        center_y=cy,
        fourier_order=4,
        blend_ratio=0.60,
        radius_min=r_limb,
        radius_max_factor=3.5,
        use_detail_rings=False
    )

    assert fnrgf_out.shape == (h, w)
    assert fnrgf_out.dtype == np.float32
    assert fnrgf_out.min() >= 0.0 and fnrgf_out.max() <= 1.0

    # Interior del disco lunar debe permanecer en cero
    assert np.all(fnrgf_out[dist < (r_limb - 2)] == 0.0)

    # 2. Probar con color 3D RGB y use_detail_rings=True
    img_rgb = np.repeat(img_raw[..., None], 3, axis=2)
    fnrgf_rgb = apply_fnrgf(
        img_rgb,
        center_x=cx,
        center_y=cy,
        fourier_order=6,
        blend_ratio=0.50,
        radius_min=r_limb,
        radius_max_factor=3.0,
        use_detail_rings=True
    )

    assert fnrgf_rgb.shape == (h, w, 3)
    assert fnrgf_rgb.dtype == np.float32
    assert fnrgf_rgb.min() >= 0.0 and fnrgf_rgb.max() <= 1.0


def test_apply_fnrgf_zero_lattice_aliasing():
    # En una corona isotrópica pura, el algoritmo no debe inducir armónicos espurios k=4
    # (defecto clásico de la rejilla cartesiana a 45 grados)
    h, w = 160, 160
    cx, cy = 80.0, 80.0
    r_limb = 20.0

    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    # Corona perfectamente circular sin variación azimutal
    isotropic_corona = np.where(dist >= r_limb, 0.7 * (r_limb / np.maximum(dist, 1.0)) ** 1.5, 0.0).astype(np.float32)

    fnrgf_out = apply_fnrgf(
        isotropic_corona,
        center_x=cx,
        center_y=cy,
        fourier_order=4,
        blend_ratio=0.55,
        radius_min=r_limb,
        radius_max_factor=3.0
    )

    # Verificar a un radio intermedio r=45 que la variación angular sea despreciable (< 0.02)
    ring_mask = (dist >= 44.0) & (dist <= 46.0)
    vals = fnrgf_out[ring_mask]
    assert np.std(vals) < 0.015, f"Variación angular espuria detectada en corona isotrópica: std={np.std(vals)}"


def test_fuse_hdr_bracketing_with_equalize_sky_gradient():
    h, w = 120, 120
    cx, cy = 60.0, 60.0
    r_limb = 15.0

    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    profile = (r_limb / np.maximum(dist, 1.0)) ** 1.5

    # 2 tomas bracketing con tilt de cielo crepuscular
    tilt = 0.03 * ((x - 60) / 60.0)
    img1 = np.clip(profile * 0.2 + 0.02 + tilt, 0.0, 1.0).astype(np.float32)
    img2 = np.clip(profile * 1.5 + 0.08 + tilt * 4.0, 0.0, 1.0).astype(np.float32)

    # Convertir a 3D
    img1_rgb = np.repeat(img1[..., None], 3, axis=2)
    img2_rgb = np.repeat(img2[..., None], 3, axis=2)

    images = [img1_rgb, img2_rgb]
    exposures = [0.01, 0.1]
    lunar_mask = (cx, cy, r_limb)

    fused_plain = fuse_hdr_bracketing(
        images,
        exposures,
        mode="solar",
        lunar_mask_params=lunar_mask,
        equalize_sky_gradient=False
    )
    fused_eq = fuse_hdr_bracketing(
        images,
        exposures,
        mode="solar",
        lunar_mask_params=lunar_mask,
        equalize_sky_gradient=True
    )

    assert fused_plain.shape == (h, w, 3)
    assert fused_eq.shape == (h, w, 3)
    assert fused_eq.dtype == np.float32

    # El cielo lejano en la versión ecualizada debe tener menor gradiente este-oeste
    sky = dist >= 45.0
    std_plain = float(np.std(fused_plain[sky]))
    std_eq = float(np.std(fused_eq[sky]))
    assert std_eq <= std_plain + 1e-4


def test_eclipse_tab_phase2_ui_components(qapp):
    tab = EclipseTab()

    # 1. Verificar checkbox de gradiente crepuscular
    assert hasattr(tab, "chk_twilight_gradient")
    assert tab.chk_twilight_gradient.text().startswith("Ecualizar gradiente de cielo crepuscular")
    assert tab.chk_twilight_gradient.isChecked() is False

    # 2. Verificar que FNRGF está en combo_filter_algo en index 7
    assert tab.combo_filter_algo.count() >= 8
    fnrgf_text = tab.combo_filter_algo.itemText(7)
    assert "FNRGF" in fnrgf_text and "Fourier" in fnrgf_text

    # 3. Verificar contenedor FNRGF y sus controles
    assert hasattr(tab, "container_fnrgf")
    assert hasattr(tab, "spin_fnrgf_order")
    assert hasattr(tab, "slider_blend_fnrgf")
    assert hasattr(tab, "slider_reach_fnrgf")

    assert tab.spin_fnrgf_order.value() == 4
    assert tab.slider_blend_fnrgf.value() == 55
    assert tab.slider_reach_fnrgf.value() == 35

    # 4. Probar cambio a índice 7 en el combo
    tab.combo_filter_algo.setCurrentIndex(7)
    assert not tab.container_fnrgf.isHidden()
    assert tab.container_steerable.isHidden()
    assert tab.container_mgn.isHidden()
    assert tab.container_ls.isHidden()
    assert tab.container_swap.isHidden()
    assert tab.container_nrgf.isHidden()
    assert tab.container_nafe.isHidden()
    assert tab.container_wow.isHidden()
    assert not tab.chk_detail_rings.isHidden()


def test_eclipse_worker_apply_filters_fnrgf(qapp):
    from gui.tab_eclipse import EclipseWorker

    h, w = 100, 100
    cx, cy, r = 50.0, 50.0, 15.0
    mock_img = np.ones((h, w, 3), dtype=np.float32) * 0.2

    params = {
        "image": mock_img,
        "cx": cx,
        "cy": cy,
        "radius": r,
        "mask_radius": r - 2.0,
        "filter_type": "fnrgf",
        "fnrgf_order": 4,
        "blend": 0.55,
        "reach": 3.5,
        "use_detail_rings": True,
        "use_highpass": False
    }

    results = []
    errors = []

    worker = EclipseWorker("apply_filters", params)
    worker.finished.connect(lambda data, t: results.append((data, t)))
    worker.error.connect(lambda err: errors.append(err))

    # Ejecutar sincrónicamente el método run() del worker
    worker.run()

    assert len(errors) == 0, f"Error en EclipseWorker: {errors}"
    assert len(results) == 1
    filtered_data, task_type = results[0]
    assert task_type == "apply_filters"
    assert filtered_data.shape == (h, w, 3)
    assert filtered_data.dtype == np.float32


def test_phase2_1_proxy_ui_and_state(qapp):
    tab = EclipseTab()

    # 1. Controles de Proxy en Sección 4
    assert hasattr(tab, "chk_proxy_preview")
    assert tab.chk_proxy_preview.isChecked() is True
    assert "Proxy 50%" in tab.chk_proxy_preview.text()

    assert hasattr(tab, "btn_render_full")
    assert "RENDER FINAL 1:1" in tab.btn_render_full.text()

    assert "VISTA PREVIA 50%" in tab.btn_apply_filters.text()

    # 2. Conmutar checkbox cambia el texto del botón
    tab.chk_proxy_preview.setChecked(False)
    assert "1:1" in tab.btn_apply_filters.text()
    tab.chk_proxy_preview.setChecked(True)
    assert "50%" in tab.btn_apply_filters.text()

    # 3. Al asignar una imagen HDR fusionada >= 500 px, se genera automáticamente el proxy al 50%
    full_h, full_w = 600, 800
    mock_fused = np.ones((full_h, full_w, 3), dtype=np.float32) * 0.3
    tab.raw_fused_hdr = mock_fused
    tab.fused_hdr_img = mock_fused
    tab.fused_hdr_geom = (400.0, 300.0, 80.0)

    # Simular worker_finished de hdr_fusion
    tab._on_worker_finished({
        "hdr_raw": mock_fused,
        "hdr_image": mock_fused,
        "centers": [(400.0, 300.0, 80.0)],
        "raw_centers": [(400.0, 300.0, 80.0)],
        "shifts": [(0.0, 0.0)],
        "ref_idx": 0,
        "fused_geom": (400.0, 300.0, 80.0)
    }, "hdr_fusion")

    assert tab.proxy_hdr_img is not None
    assert tab.proxy_hdr_img.shape == (300, 400, 3)
    assert tab._current_is_proxy is False


def test_phase2_1_proxy_execution_and_scaling(qapp):
    from gui.tab_eclipse import EclipseWorker

    tab = EclipseTab()
    full_h, full_w = 600, 800
    mock_fused = np.ones((full_h, full_w, 3), dtype=np.float32) * 0.3
    tab.fused_hdr_img = mock_fused
    tab.fused_hdr_geom = (400.0, 300.0, 80.0)
    tab._set_geom_spin_values(400.0, 300.0, 80.0)

    # Simular pulsar botón con proxy activo
    tab.chk_proxy_preview.setChecked(True)
    tab._on_apply_filters_clicked(use_proxy=True)

    # Verificar que el worker se lanzó con la imagen proxy y coordenadas divididas entre 2
    assert tab.worker is not None
    worker_params = tab.worker.params
    assert worker_params["is_proxy"] is True
    assert worker_params["scale"] == 0.5
    assert worker_params["image"].shape == (300, 400, 3)
    assert worker_params["cx"] == 200.0
    assert worker_params["cy"] == 150.0
    assert worker_params["radius"] == 40.0

    # Ejecutar sincrónicamente el worker
    tab.worker.run()

    # Simular finalización
    assert tab.final_filtered_img is not None
    assert tab.final_filtered_img.shape == (300, 400, 3)
    assert tab._current_is_proxy is True
    assert "[Proxy" in tab.btn_bypass_tb.text()

    # Probar Bypass A/B con proxy: la imagen A debe tener dimensiones idénticas a B (300x400)
    tab.btn_bypass_tb.setChecked(True)
    assert tab.canvas.orig_f32.shape == (300, 400, 3)
    tab.btn_bypass_tb.setChecked(False)
    assert tab.canvas.orig_f32.shape == (300, 400, 3)


def test_phase2_1_canvas_guide_scaling_on_proxy(qapp):
    tab = EclipseTab()
    full_h, full_w = 600, 800
    mock_fused = np.ones((full_h, full_w, 3), dtype=np.float32) * 0.3
    tab.fused_hdr_img = mock_fused
    tab.fused_hdr_geom = (400.0, 300.0, 80.0)
    tab._set_geom_spin_values(400.0, 300.0, 80.0)

    # Asignar imagen proxy al lienzo
    mock_proxy = np.ones((300, 400, 3), dtype=np.float32) * 0.3
    tab.canvas.set_image(mock_proxy)
    tab._update_canvas_guide()

    # En el canvas, la guía geométrica debe haber sido escalada por 0.5 automáticamente
    assert tab.canvas.center_x == 200.0
    assert tab.canvas.center_y == 150.0
    assert tab.canvas.radius == 40.0


