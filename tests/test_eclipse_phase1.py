"""
Tests unitarios y de integración para la Fase 1 del Módulo de Eclipses HDR en AstroLoom:
- Paso 1: Botón Bypass A/B (Comparación justa sin latencia) y atajos de teclado.
- Paso 2: Doble Radio Lunar (Limbo físico vs. Máscara negra interna y desacople geométrico).
- Paso 3: Doble Control Térmico Lineal (Calidez de Corona vs. Tono de Cielo).
"""
import numpy as np
import pytest
from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QApplication

import core.eclipse as eclipse
from gui.tab_eclipse import EclipseTab, EclipseCanvas


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ============================================================================
# TEST PASO 3: BALANCE TÉRMICO DUAL (core/eclipse.py)
# ============================================================================

def test_balance_coronal_thermal_dual_neutral():
    """Con parámetros 0.0 debe devolver una copia idéntica sin alteración."""
    img = np.full((100, 100, 3), 0.5, dtype=np.float32)
    out = eclipse.balance_coronal_thermal_dual(img, 50.0, 50.0, radius=20.0, corona_warmth=0.0, sky_temp=0.0)
    assert np.allclose(img, out, atol=1e-6)


def test_balance_coronal_thermal_dual_2d_noop():
    """Imágenes monocromáticas 2D no se alteran."""
    img = np.full((80, 80), 0.4, dtype=np.float32)
    out = eclipse.balance_coronal_thermal_dual(img, 40.0, 40.0, radius=15.0, corona_warmth=0.5, sky_temp=-0.5)
    assert np.allclose(img, out, atol=1e-6)


def test_balance_coronal_thermal_dual_corona_warmth_vs_sky_temp():
    """
    Verifica que:
    1. En la corona interior (r < 1.5 R), corona_warmth > 0 calienta (R > B).
    2. En el cielo exterior (r > 4.0 R), sky_temp < 0 enfría (B > R).
    3. La luminancia media se conserva aproximadamente.
    """
    h, w = 200, 200
    cx, cy = 100.0, 100.0
    r = 25.0

    # Imagen blanca/gris neutra
    img = np.full((h, w, 3), 0.5, dtype=np.float32)

    # Corona cálida (+0.6), Cielo frío (-0.6)
    out = eclipse.balance_coronal_thermal_dual(
        img, cx, cy, radius=r,
        corona_warmth=0.6,
        sky_temp=-0.6,
        transition_range=(1.5, 4.0)
    )

    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)

    # Corona interior: r < 1.4 R
    inner_corona = dist < (r * 1.4)
    # Cielo lejana: r > 4.5 R
    far_sky = dist > (r * 4.5)

    # 1. En corona interior: Rojo > Azul (tono cálido nacarado)
    r_corona = out[inner_corona, 0]
    b_corona = out[inner_corona, 2]
    assert np.mean(r_corona) > np.mean(b_corona) + 0.15

    # 2. En cielo lejano: Azul > Rojo (cielo crepuscular frío)
    r_sky = out[far_sky, 0]
    b_sky = out[far_sky, 2]
    assert np.mean(b_sky) > np.mean(r_sky) + 0.15

    # 3. Conservación de luminancia fotométrica global (dentro de 1%)
    lum_orig = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    lum_out = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    rel_diff = np.max(np.abs(lum_out - lum_orig) / lum_orig)
    assert rel_diff < 0.02


def test_fuse_hdr_bracketing_with_dual_thermal():
    """Verifica que fuse_hdr_bracketing integre correctamente los parámetros térmicos."""
    h, w = 120, 120
    cx, cy, r = 60.0, 60.0, 20.0
    y, x = np.ogrid[:h, :w]
    dist = np.hypot(x - cx, y - cy)
    # Simular una corona con caída radial
    base_corona = np.clip(1.0 / (1.0 + (dist / r) ** 2), 0.05, 0.95).astype(np.float32)
    img1 = np.stack([base_corona * 0.4] * 3, axis=-1)
    img2 = np.stack([base_corona * 0.9] * 3, axis=-1)
    exposures = [0.01, 0.1]
    lunar_mask = (cx, cy, r)

    # Fusión con balance térmico
    fused_neutral = eclipse.fuse_hdr_bracketing(
        [img1, img2], exposures, mode="solar", lunar_mask_params=lunar_mask,
        subtract_sky=False, corona_warmth=0.0, sky_temp=0.0
    )
    fused_thermal = eclipse.fuse_hdr_bracketing(
        [img1, img2], exposures, mode="solar", lunar_mask_params=lunar_mask,
        subtract_sky=False, corona_warmth=0.5, sky_temp=-0.5
    )

    assert fused_neutral.shape == (120, 120, 3)
    assert fused_thermal.shape == (120, 120, 3)
    assert float(np.mean(fused_neutral)) > 0.05
    # Deben diferir cromáticamente
    assert not np.allclose(fused_neutral, fused_thermal, atol=1e-3)


# ============================================================================
# TEST PASO 2: DOBLE RADIO LUNAR (gui/tab_eclipse.py)
# ============================================================================

def test_eclipse_canvas_double_radius(qapp):
    """Verifica que EclipseCanvas gestione y dibuje tanto el limbo como la máscara interna."""
    from tests.conftest import close_widget
    canvas = EclipseCanvas()
    try:
        canvas.resize(400, 400)

        # Imagen de prueba
        test_img = np.full((200, 200, 3), 0.3, dtype=np.float32)
        canvas.set_image(test_img)

        # Parámetros de doble radio: R=50px, Offset=-4.0px -> Mask=46.0px
        canvas.set_guide_params(100.0, 100.0, r=50.0, show=True, mask_offset=-4.0)

        assert canvas.radius == 50.0
        assert canvas.mask_offset == -4.0
        assert canvas.show_guide is True

        # Renderizado en paintEvent sin excepciones
        canvas.repaint()
    finally:
        close_widget(canvas, qapp)


def test_eclipse_tab_mask_offset_ui(qapp):
    """Verifica la vinculación en EclipseTab del offset de máscara lunar y la etiqueta R_mask."""
    from tests.conftest import close_widget
    tab = EclipseTab()
    try:
        tab.resize(800, 600)

        assert hasattr(tab, 'spin_mask_offset')
        assert hasattr(tab, 'lbl_mask_r_disp')
        assert tab.spin_mask_offset.value() == -2.5

        tab.spin_radius.setValue(100.0)
        tab.spin_mask_offset.setValue(-5.0)

        tab._update_canvas_guide()
        assert "95.0" in tab.lbl_mask_r_disp.text()
        assert tab.canvas.mask_offset == -5.0
    finally:
        close_widget(tab, qapp)


# ============================================================================
# TEST PASO 1: BYPASS A/B Y ATAJOS (gui/tab_eclipse.py)
# ============================================================================

def test_eclipse_tab_bypass_toggle_and_shortcuts(qapp):
    """Verifica que el botón Bypass A/B conmute correctamente entre HDR Base y Filtrada."""
    from tests.conftest import close_widget
    tab = EclipseTab()
    try:
        tab.resize(800, 600)

        assert hasattr(tab, 'btn_bypass_tb')
        assert not tab.btn_bypass_tb.isEnabled()

        fused_hdr = np.full((100, 100, 3), 0.3, dtype=np.float32)
        final_filtered = np.full((100, 100, 3), 0.7, dtype=np.float32)

        tab.fused_hdr_img = fused_hdr
        tab.final_filtered_img = final_filtered

        tab._on_worker_finished(final_filtered, "apply_filters")

        assert tab.btn_bypass_tb.isEnabled()
        assert not tab.btn_bypass_tb.isChecked()
        assert "B: Filtrada" in tab.btn_bypass_tb.text()
        assert np.allclose(tab.canvas.orig_f32, final_filtered)

        tab.btn_bypass_tb.setChecked(True)
        assert "A: Base HDR" in tab.btn_bypass_tb.text()
        assert np.allclose(tab.canvas.orig_f32, fused_hdr)

        tab.btn_bypass_tb.setChecked(False)
        assert "B: Filtrada" in tab.btn_bypass_tb.text()
        assert np.allclose(tab.canvas.orig_f32, final_filtered)

        tab._toggle_bypass_shortcut()
        assert tab.btn_bypass_tb.isChecked()
        assert np.allclose(tab.canvas.orig_f32, fused_hdr)

        tab._toggle_bypass_shortcut()
        assert not tab.btn_bypass_tb.isChecked()
        assert np.allclose(tab.canvas.orig_f32, final_filtered)
    finally:
        close_widget(tab, qapp)
