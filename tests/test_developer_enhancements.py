# tests/test_developer_enhancements.py
"""
Pruebas unitarias para herramientas avanzadas del Revelador y Apilador en AstroLoom:
1. SCNR Verde y Supresión de Halos Magenta (core/stretch.py, core/dualband.py, astroloom_rs).
2. Visor Rápido de Subframes Blink (gui/dialog_blink.py, gui/tab_stacker.py).
3. Pipeline Proxy en Tiempo Real en Rust a 60 FPS (astroloom_rs/src/developer.rs, gui/developer/pipeline.py).
"""

import os
import sys
import time
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.stretch import apply_scnr_green, apply_white_balance, adjust_vibrance
from core.dualband import unpurple
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import apply_developer_pipeline
from gui.dialog_blink import _fast_load_and_stretch, BlinkDialog

try:
    import astroloom_rs
    HAS_RUST = hasattr(astroloom_rs, 'apply_scnr_green_rs') and hasattr(astroloom_rs, 'eval_developer_proxy_fused_rs')
except ImportError:
    HAS_RUST = False


# =============================================================================
# FUNCIONALIDAD 1: SCNR VERDE Y ATENUACIÓN DE HALOS MAGENTA
# =============================================================================

def test_scnr_green_suppression():
    """Verifica que el SCNR verde reduce selectivamente la dominante verde del sensor."""
    # Imagen sintética con dominante verde (típico de matriz Bayer RGGB estirada)
    # R=0.2, G=0.6, B=0.3 -> Exceso de verde respecto al neutro (0.2 + 0.3) / 2 = 0.25 -> G - 0.25 = 0.35
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[..., 0] = 0.20
    img[..., 1] = 0.60
    img[..., 2] = 0.30

    # Sin corrección (amount = 0.0) debe ser idéntica
    unchanged = apply_scnr_green(img, amount=0.0)
    np.testing.assert_allclose(unchanged, img, atol=1e-5)

    # Corrección completa sin preservación de luminancia
    scnr_raw = apply_scnr_green(img, amount=1.0, preserve_lightness=False)
    # El nuevo canal verde debe igualar al neutro (0.25)
    assert np.allclose(scnr_raw[..., 1], 0.25, atol=1e-3)
    # Canales R y B no deben cambiar en modo sin preservación
    np.testing.assert_allclose(scnr_raw[..., 0], 0.20, atol=1e-5)
    np.testing.assert_allclose(scnr_raw[..., 2], 0.30, atol=1e-5)

    # Corrección con preservación de luminancia Rec.709
    scnr_luma = apply_scnr_green(img, amount=1.0, preserve_lightness=True)
    # El verde corregido debe ser sustancialmente menor que el verde original
    assert np.mean(scnr_luma[..., 1]) < np.mean(img[..., 1])
    # La preservación de luminancia debe haber compensado R y B hacia arriba para evitar oscurecimiento
    assert np.mean(scnr_luma[..., 0]) > np.mean(img[..., 0])
    assert np.mean(scnr_luma[..., 2]) > np.mean(img[..., 2])


def test_scnr_green_rust_parity():
    """Verifica paridad matemática exacta entre la implementación en Python y la aceleración en Rust."""
    if not HAS_RUST:
        pytest.skip("astroloom_rs no disponible para prueba de paridad de SCNR")

    rng = np.random.RandomState(42)
    img = rng.uniform(0.0, 1.0, (128, 128, 3)).astype(np.float32)

    # Ambos modos: average y max
    for method_max in [False, True]:
        method_str = "max" if method_max else "average"
        py_res = apply_scnr_green(img, amount=0.75, method=method_str, preserve_lightness=True)
        rs_res = astroloom_rs.apply_scnr_green_rs(img, 0.75, method_max, True)
        np.testing.assert_allclose(rs_res, py_res, atol=2e-3,
                                  err_msg=f"Discrepancia en SCNR entre Python y Rust (modo {method_str})")


def test_unpurple_magenta_halo_reduction():
    """Verifica que unpurple atenúa halos violeta/magenta (R y B >> G) sin tocar zonas normales."""
    # Píxel con aberración cromática violeta/magenta: R=0.8, G=0.2, B=0.8
    img = np.zeros((32, 32, 3), dtype=np.float32)
    img[..., 0] = 0.80
    img[..., 1] = 0.20
    img[..., 2] = 0.80

    corr = unpurple(img, amount=1.0, protect_ha=True)
    # Debe atenuar tanto R como B hacia el nivel de G
    assert corr[0, 0, 0] < 0.80
    assert corr[0, 0, 2] < 0.80
    assert corr[0, 0, 1] == 0.20  # G se preserva


# =============================================================================
# FUNCIONALIDAD 2: VISOR RÁPIDO DE SUBFRAMES (BLINK)
# =============================================================================

def test_blink_fast_load_and_stretch(tmp_path):
    """Verifica la carga acelerada y el estirado LUT al vuelo de subframes para Blink."""
    # Crear imagen sintética con gradiente astronómico suave y estrellas
    h, w = 200, 300
    y, x = np.mgrid[0:h, 0:w]
    # Gradiente de 5 a 35 (fondo oscuro típico)
    gradient = (5 + 30 * (x / w) * (y / h)).astype(np.uint8)
    test_img = np.repeat(gradient[..., np.newaxis], 3, axis=2)
    # Estrellas de brillo variable
    test_img[50:55, 50:55] = 220
    test_img[100:105, 150:155] = 255

    file_path = str(tmp_path / "test_frame.png")
    import cv2
    cv2.imwrite(file_path, test_img)

    # 1. Carga con auto-stretch activado
    stretched_u8 = _fast_load_and_stretch(file_path, auto_stretch=True, max_dim=800)
    assert stretched_u8 is not None
    assert stretched_u8.shape == (200, 300, 3)
    assert stretched_u8.dtype == np.uint8
    # El estirado debe haber levantado el fondo para inspección visual
    assert np.mean(stretched_u8) > np.mean(test_img)

    # 2. Carga sin auto-stretch (lineal directo)
    linear_u8 = _fast_load_and_stretch(file_path, auto_stretch=False, max_dim=800)
    assert linear_u8 is not None
    np.testing.assert_allclose(np.mean(linear_u8), np.mean(test_img), atol=2.0)


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_blink_dialog_selection_logic(qapp, tmp_path):
    """Prueba la lógica interactiva de descarte/conservar y avance de fotogramas del BlinkDialog."""
    import cv2
    # Crear 3 archivos ficticios
    paths = []
    for i in range(3):
        p = str(tmp_path / f"frame_{i}.png")
        cv2.imwrite(p, np.full((100, 100, 3), i * 30 + 20, dtype=np.uint8))
        paths.append(p)

    dlg = BlinkDialog(file_list=paths, excluded_files={paths[1]}, current_index=0)
    try:
        # Inicialmente: toma 0 incluida, toma 1 excluida, toma 2 incluida
        assert paths[0] not in dlg.excluded_files
        assert paths[1] in dlg.excluded_files

        # Descartar toma 0 (tecla X)
        dlg.discard_current_frame()
        assert paths[0] in dlg.excluded_files
        # Debe avanzar automáticamente a la toma 1
        assert dlg.current_idx == 1

        # Conservar toma 1 (tecla P)
        dlg.keep_current_frame()
        assert paths[1] not in dlg.excluded_files
        # Debe avanzar a la toma 2
        assert dlg.current_idx == 2
    finally:
        dlg.close()
        dlg._executor.shutdown(wait=True)


# =============================================================================
# FUNCIONALIDAD 3: PIPELINE PROXY EN TIEMPO REAL EN RUST A 60 FPS
# =============================================================================

def test_rust_proxy_pipeline_fused_performance():
    """Evalúa que la ejecución del pipeline proxy nativo en Rust se ejecute a más de 60 FPS (<16 ms)."""
    if not HAS_RUST:
        pytest.skip("astroloom_rs no disponible para prueba de rendimiento del proxy")

    # Tamaño típico de previsualización interactiva proxy (1600 x 1066 px)
    h, w = 1066, 1600
    img = np.full((h, w, 3), 0.15, dtype=np.float32)
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[700:, :] = 0.0  # Suelo en la parte inferior

    # Medir tiempo de evaluación en caliente
    _ = astroloom_rs.eval_developer_proxy_fused_rs(
        img,
        temp_val=0.15,
        tint_val=-0.05,
        scnr_amount=0.80,
        unpurple_amount=0.50,
        sat_sky=1.30,
        sat_gnd=0.90,
        vibrance=0.25,
        contrast=0.10,
        contrast_pivot=0.20,
        mtf_mid=0.18,
        mtf_bp=0.01,
        sky_mask=sky_mask
    )

    iterations = 20
    times_ms = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        out = astroloom_rs.eval_developer_proxy_fused_rs(
            img,
            temp_val=0.15,
            tint_val=-0.05,
            scnr_amount=0.80,
            unpurple_amount=0.50,
            sat_sky=1.30,
            sat_gnd=0.90,
            vibrance=0.25,
            contrast=0.10,
            contrast_pivot=0.20,
            mtf_mid=0.18,
            mtf_bp=0.01,
            sky_mask=sky_mask
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    # Mediana por frame para evitar falsos positivos por picos puntuales de SO/GC bajo carga
    elapsed_ms = float(np.median(times_ms))

    # Debe tardar ampliamente menos del presupuesto de 60 FPS (16.6 ms)
    print(f"\n[BENCHMARK PROXY RUST] Tiempo por frame proxy (1600x1066): {elapsed_ms:.2f} ms ({1000.0/elapsed_ms:.0f} FPS)")
    assert elapsed_ms < 16.6, f"Pipeline proxy demasiado lento: {elapsed_ms:.2f} ms"
    assert out.shape == (h, w, 3)
    assert out.dtype == np.float32


def test_pipeline_integration_scnr_and_proxy():
    """Verifica que DeveloperState y apply_developer_pipeline integren SCNR Verde y el proxy Rust sin errores."""
    state_noscnr = DeveloperState()
    state_noscnr.scnr_green_val = 0

    state_scnr = DeveloperState()
    state_scnr.scnr_green_val = 100

    img = np.full((120, 160, 3), 0.20, dtype=np.float32)
    img[..., 1] = 0.45  # Dominante verde

    out_noscnr = apply_developer_pipeline(img, state_noscnr, is_preview=True, is_scrubbing=True)
    out_scnr = apply_developer_pipeline(img, state_scnr, is_preview=True, is_scrubbing=True)

    # Con SCNR al 100%, el verde debe ser significativamente menor que sin SCNR
    assert np.mean(out_scnr[..., 1]) < np.mean(out_noscnr[..., 1])
    # Y los canales rojo y azul deben haber sido preservados
    assert np.mean(out_scnr[..., 0]) >= np.mean(out_noscnr[..., 0])

    # Ejecución con is_preview=False (renderizado maestro completo)
    out_full = apply_developer_pipeline(img, state_scnr, is_preview=False, is_scrubbing=False)
    assert out_full.shape == img.shape
    assert out_full.dtype == np.float32


def test_stacker_blink_dialog_launch(qapp, tmp_path):
    """Verifica que el StackerTab pueda abrir el diálogo interactivo Blink y sincronizar inclusiones sin errores."""
    from PySide6.QtCore import QTimer
    from gui.tab_stacker import StackerTab
    import cv2

    p1 = str(tmp_path / "light_01.png")
    p2 = str(tmp_path / "light_02.png")
    cv2.imwrite(p1, np.full((120, 160, 3), 40, dtype=np.uint8))
    cv2.imwrite(p2, np.full((120, 160, 3), 80, dtype=np.uint8))

    tab = StackerTab()
    tab.lights_list = [p1, p2]
    tab._refresh_list_view("Lights")

    # Programar el cierre del diálogo Blink una vez abierto
    QTimer.singleShot(100, lambda: qapp.closeAllWindows())
    tab.open_blink_viewer()

    # Comprobar que open_blink_viewer se ejecutó limpiamente y la lista sigue intacta
    assert len(tab.lights_list) == 2
    assert p1 in tab.lights_list

