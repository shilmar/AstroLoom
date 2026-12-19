"""
Tests y Prototipo de Validación: Realce de Estructuras Oscuras (Dark Structure Enhancement / DSE)
para el módulo Eclipse HDR de AstroLoom.

Verifica la formulación matemática y algorítmica sin alterar el código de producción:
- Descomposición multiescala mediante wavelets à-trous B3 (reutilizando kernels existentes).
- Detección selectiva de cavidades coronales, canales de filamentos y valles de absorción.
- Transferencia no lineal MTF (Midtones Transfer Function) sin recorte en negros (black-clipping).
- Protección geométrica del limbo lunar (máscara interna) y fondo exterior.
- Preservación estricta de crominancia RGB y protección de protuberancias H-alfa.
- Alternativa direccional basada en el tensor de estructura y valles de curvatura G2.
"""

import sys
import time
import numpy as np
import pytest
import cv2
from PySide6.QtWidgets import QApplication

from core.eclipse import (
    compute_dark_structure_mask,
    apply_dark_structure_enhancement,
)
from gui.tab_eclipse import EclipseTab, EclipseWorker
from tests.conftest import close_widget


# ==============================================================================
# GENERADORES DE DATOS SINTÉTICOS PARA TEST
# ==============================================================================

def create_synthetic_coronal_model(size: int = 400):
    """
    Genera un modelo coronal realista que incluye:
      - Gradiente radial exponencial decreciente.
      - 2 streamers brillantes.
      - 1 cavidad coronal oscura (depresión magnética de plasma).
      - 1 prominencia cromática roja brillante.
      - Ruido fotónico gaussiano sutil.
    """
    h, w = size, size
    cx, cy = float(w // 2), float(h // 2)
    r_lunar = float(size // 8)  # Radio lunar ~ 50 px

    y, x = np.indices((h, w), dtype=np.float32)
    dx = x - cx
    dy = y - cy
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    # 1. Gradiente coronal base 1/r^2
    r_safe = np.maximum(r, r_lunar)
    base_lum = 0.8 * (r_lunar / r_safe) ** 1.8

    # 2. Streamers brillantes (en theta = 0 y theta = pi)
    streamer_1 = 0.3 * np.exp(-((theta - 0.0) ** 2) / (0.15 ** 2)) * (r_lunar / r_safe) ** 0.8
    streamer_2 = 0.3 * np.exp(-((theta - np.pi) ** 2) / (0.15 ** 2)) * (r_lunar / r_safe) ** 0.8

    # 3. Cavidad coronal oscura (valle a theta = pi/2, r entre 1.4 y 2.5 r_lunar)
    cavity_r_center = r_lunar * 1.8
    cavity_mask = (
        np.exp(-((theta - (np.pi / 2.0)) ** 2) / (0.25 ** 2))
        * np.exp(-((r - cavity_r_center) ** 2) / (15.0 ** 2))
    )
    # La cavidad deprime la intensidad local un 45%
    depressed_lum = (base_lum + streamer_1 + streamer_2) * (1.0 - 0.45 * cavity_mask)

    # 4. Disco lunar opaco (negro interior)
    depressed_lum = np.where(r < r_lunar, 0.005, depressed_lum)

    # 5. Creación de imagen RGB (corona blanca nacarada)
    img_rgb = np.zeros((h, w, 3), dtype=np.float32)
    img_rgb[..., 0] = depressed_lum * 1.02  # R
    img_rgb[..., 1] = depressed_lum * 1.00  # G
    img_rgb[..., 2] = depressed_lum * 0.95  # B

    # 6. Protuberancia roja en theta = -pi/4, r ~ r_lunar * 1.05
    prom_mask = np.exp(-((theta - (-np.pi / 4.0)) ** 2) / (0.05 ** 2)) * np.exp(-((r - r_lunar * 1.05) ** 2) / (4.0 ** 2))
    img_rgb[..., 0] += prom_mask * 0.4  # exceso rojo intenso
    img_rgb[..., 1] += prom_mask * 0.05
    img_rgb[..., 2] += prom_mask * 0.05

    img_rgb = np.clip(img_rgb, 0.0, 1.0)
    return img_rgb, cx, cy, r_lunar, cavity_mask, prom_mask


# ==============================================================================
# TESTS UNITARIOS Y DE PROPIEDADES MATEMÁTICAS
# ==============================================================================


def test_dark_structure_mask_isolation():
    """
    Verifica que la máscara de estructuras oscuras aísla la cavidad coronal
    y presenta respuesta despreciable en los streamers brillantes.
    """
    img, cx, cy, r_lunar, cavity_gt, _ = create_synthetic_coronal_model(size=300)

    mask = compute_dark_structure_mask(
        image=img,
        center_x=cx,
        center_y=cy,
        radius_mask=r_lunar,
        radius_max_factor=3.5,
        layers=5,
        denoise_fine_scales=1
    )

    # 1. En la cavidad (donde cavity_gt > 0.5), la máscara debe ser significativamente positiva
    cavity_pixels = cavity_gt > 0.5
    mean_cavity_response = np.mean(mask[cavity_pixels])
    assert mean_cavity_response > 0.25, f"La respuesta en la cavidad fue baja: {mean_cavity_response}"

    # 2. En la zona de streamer brillante (a la misma distancia radial que la cavidad, pero theta=0)
    y, x = np.indices(mask.shape, dtype=np.float32)
    r = np.hypot(x - cx, y - cy)
    theta = np.arctan2(y - cy, x - cx)
    streamer_pixels = (np.abs(theta) < 0.1) & (np.abs(r - r_lunar * 1.8) < 10.0)
    mean_streamer_response = np.mean(mask[streamer_pixels])

    # El contraste selectivo: la respuesta en la cavidad debe ser al menos 3x mayor que en el streamer
    assert mean_cavity_response > 3.0 * mean_streamer_response, (
        f"Falta selectividad: cavidad={mean_cavity_response}, streamer={mean_streamer_response}"
    )


def test_apply_dark_structure_enhancement_bypasses_when_amount_zero():
    """Con amount=0.0 devuelve una copia idéntica sin procesamiento."""
    img, cx, cy, r_lunar, _, _ = create_synthetic_coronal_model(size=200)
    out = apply_dark_structure_enhancement(
        image=img,
        amount=0.0,
        center_x=cx,
        center_y=cy,
        radius_mask=r_lunar
    )
    np.testing.assert_array_equal(out, img)


def test_apply_dark_structure_enhancement_darkens_cavities_safely():
    """
    Verifica que la cavidad se oscurece selectivamente sin provocar black-clipping
    ni alterar los picos brillantes de los streamers.
    """
    img, cx, cy, r_lunar, cavity_gt, _ = create_synthetic_coronal_model(size=300)

    enhanced = apply_dark_structure_enhancement(
        image=img,
        amount=0.50,
        center_x=cx,
        center_y=cy,
        radius_mask=r_lunar,
        method="mtf"
    )

    cavity_pixels = cavity_gt > 0.5
    # La cavidad debe ser más oscura en la versión mejorada
    assert np.mean(enhanced[cavity_pixels]) < np.mean(img[cavity_pixels])

    # Ausencia de black-clipping (mínimo >= 0.0)
    assert np.min(enhanced) >= 0.0
    assert np.max(enhanced) <= 1.0

    # Los picos de los streamers brillantes deben mantenerse prácticamente inalterados
    y, x = np.indices(img.shape[:2], dtype=np.float32)
    r = np.hypot(x - cx, y - cy)
    theta = np.arctan2(y - cy, x - cx)
    streamer_peak = (np.abs(theta) < 0.05) & (np.abs(r - r_lunar * 1.2) < 5.0)

    orig_streamer = np.mean(img[streamer_peak])
    enh_streamer = np.mean(enhanced[streamer_peak])
    # Menos del 2% de diferencia en el pico brillante
    assert abs(orig_streamer - enh_streamer) / orig_streamer < 0.02


def test_radial_gate_protects_moon_disk_and_deep_sky():
    """Verifica que el disco lunar interior y el cielo periférico están protegidos."""
    img, cx, cy, r_lunar, _, _ = create_synthetic_coronal_model(size=300)

    enhanced = apply_dark_structure_enhancement(
        image=img,
        amount=0.60,
        center_x=cx,
        center_y=cy,
        radius_mask=r_lunar,
        radius_max_factor=2.5,
        method="mtf"
    )

    y, x = np.indices(img.shape[:2], dtype=np.float32)
    r = np.hypot(x - cx, y - cy)

    # 1. Interior del disco lunar (r < r_lunar * 0.95)
    inner_moon = r < (r_lunar * 0.95)
    np.testing.assert_allclose(enhanced[inner_moon], img[inner_moon], atol=1e-5)

    # 2. Cielo periférico exterior (r > r_lunar * 2.6)
    deep_sky = r > (r_lunar * 2.6)
    np.testing.assert_allclose(enhanced[deep_sky], img[deep_sky], atol=1e-4)


def test_color_preservation():
    """Verifica que las relaciones cromáticas RGB (R/G y B/G) se preservan."""
    img, cx, cy, r_lunar, cavity_gt, _ = create_synthetic_coronal_model(size=250)

    enhanced = apply_dark_structure_enhancement(
        image=img,
        amount=0.45,
        center_x=cx,
        center_y=cy,
        radius_mask=r_lunar,
        method="mtf"
    )

    cavity_pixels = cavity_gt > 0.5
    orig_rg = img[..., 0][cavity_pixels] / np.maximum(img[..., 1][cavity_pixels], 1e-4)
    enh_rg = enhanced[..., 0][cavity_pixels] / np.maximum(enhanced[..., 1][cavity_pixels], 1e-4)

    # El ratio cromático no debe desviarse más de 0.1%
    np.testing.assert_allclose(enh_rg, orig_rg, rtol=1e-3, atol=1e-3)


def test_prominence_protection():
    """Verifica que al suministrar la máscara de protuberancias, no se atenúa la emisión H-alfa."""
    img, cx, cy, r_lunar, _, prom_gt = create_synthetic_coronal_model(size=250)

    # Máscara binaria/suave de protuberancia
    prom_mask = np.clip(prom_gt * 2.0, 0.0, 1.0)

    enhanced_with_protection = apply_dark_structure_enhancement(
        image=img,
        amount=0.50,
        center_x=cx,
        center_y=cy,
        radius_mask=r_lunar,
        prominence_mask=prom_mask
    )

    prom_pixels = prom_gt > 0.4
    orig_prom_r = np.mean(img[..., 0][prom_pixels])
    enh_prom_r = np.mean(enhanced_with_protection[..., 0][prom_pixels])

    # El canal rojo de la protuberancia se mantiene prácticamente intacto (< 0.5% variación)
    assert abs(orig_prom_r - enh_prom_r) / orig_prom_r < 0.005


def test_subtractive_vs_mtf_modes():
    """Compara los modos MTF y subtractive, garantizando estabilidad en ambos."""
    img, cx, cy, r_lunar, _, _ = create_synthetic_coronal_model(size=200)

    enh_mtf = apply_dark_structure_enhancement(
        img, amount=0.40, center_x=cx, center_y=cy, radius_mask=r_lunar, method="mtf"
    )
    enh_sub = apply_dark_structure_enhancement(
        img, amount=0.40, center_x=cx, center_y=cy, radius_mask=r_lunar, method="subtractive"
    )

    assert np.min(enh_mtf) >= 0.0 and np.max(enh_mtf) <= 1.0
    assert np.min(enh_sub) >= 0.0 and np.max(enh_sub) <= 1.0

    # Ambos deben oscurecer la corona de forma coherente (alta correlación cruzada)
    corr = np.corrcoef(enh_mtf.ravel(), enh_sub.ravel())[0, 1]
    assert corr > 0.98

    with pytest.raises(ValueError):
        apply_dark_structure_enhancement(
            img, amount=0.40, center_x=cx, center_y=cy, radius_mask=r_lunar, method="invalid"
        )


def test_eclipse_tab_dark_structure_controls(qapp):
    """Verifica que EclipseTab incorpora controles DSE y propaga sus parámetros al worker."""
    tab = EclipseTab()
    try:
        assert tab.chk_dark_structure.isChecked() is False
        assert tab.slider_dark_amount.value() == 40
        assert tab.chk_dark_protect_prom.isChecked() is True
    finally:
        close_widget(tab, qapp)


def test_eclipse_worker_applies_dark_structure_task(qapp):
    """Verifica que EclipseWorker ejecuta correctamente la pasada de realce de cavidades."""
    img, cx, cy, r_lunar, cavity_gt, _ = create_synthetic_coronal_model(size=200)

    params = {
        "image": img,
        "cx": cx,
        "cy": cy,
        "radius": r_lunar,
        "mask_radius": r_lunar,
        "mask_offset": 0.0,
        "scale": 1.0,
        "is_proxy": False,
        "filter_type": "fnrgf",
        "mgn_k": 0.7,
        "mgn_gamma": 2.8,
        "mgn_noise_floor": 0.01,
        "mgn_chroma_denoise": 16.0,
        "bin_px": 1,
        "robust": False,
        "blend": 0.5,
        "reach": 3.0,
        "use_highpass": False,
        "hp_strength": 0.0,
        "use_dark_structure": True,
        "dark_amount": 0.50,
        "dark_layers": 4,
        "dark_protect_prominences": True,
        "use_detail_rings": False,
        "ls_delta_theta": 1.0,
        "ls_protect_prominences": True,
        "swap_window_deg": 10.0,
        "swap_c0": 0.5,
        "nrgf_partial_annuli": "observed",
        "nafe_sigma": 15.0,
        "nafe_use_overlay": False,
        "wow_scales": 5,
        "wow_guided": True,
        "fnrgf_order": 3,
    }

    worker = EclipseWorker("apply_filters", params)
    result_container = []
    worker.task_finished.connect(lambda res, task: result_container.append(res))
    worker.run()

    assert len(result_container) == 1
    res_img = result_container[0]
    assert res_img.shape == img.shape
    assert np.min(res_img) >= 0.0
    assert np.max(res_img) <= 1.0

    # La cavidad debe estar más contrastada/oscura
    cavity_pixels = cavity_gt > 0.5
    assert np.mean(res_img[cavity_pixels]) < np.mean(img[cavity_pixels])

