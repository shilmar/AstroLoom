# tests/test_wavelet_frequency_separation.py
"""
Suite de Pruebas Unitarias para la Tarea 10 (Separación de Frecuencias / Wavelet Decomposition):
- Descomposición de ondículas à-trous con núcleo B3-spline separable (descomponer_ondiculas).
- Propiedad matemática de reconstrucción perfecta (suma de planos de detalle + residual = imagen).
- Aislamiento espacial de frecuencias por dilatación de escala diádica (2^j).
- Realce multiescala de estructuras de gas/polvo y atenuación de cúpula residual (realce_multiescala_ondiculas).
- Preservación cromática y modulación espacial guiada por máscara de cielo (sky_mask).
"""

import os
import sys
import pytest
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.stretch import descomponer_ondiculas, realce_multiescala_ondiculas


# =============================================================================
# 1. DESCOMPOSICIÓN À-TROUS Y RECONSTRUCCIÓN EXACTA (PERFECT RECONSTRUCTION)
# =============================================================================

def test_wavelet_perfect_reconstruction_property():
    """
    Verifica la propiedad fundamental de la transformada à-trous con B3-spline:
    La suma de todos los planos de detalle (alta y media frecuencia) más la capa
    residual (baja frecuencia) debe reconstruir exactamente la imagen original
    dentro de la tolerancia numérica float32 (|error| < 1e-5).
    """
    rng = np.random.RandomState(42)
    h, w = 128, 128
    # Imagen sintética con gradientes suaves y detalles finos de alta frecuencia
    img = rng.uniform(0.1, 0.9, (h, w)).astype(np.float32)

    for niveles in [1, 3, 5, 6]:
        planos_detalle, residual = descomponer_ondiculas(img, niveles=niveles)

        assert len(planos_detalle) == niveles
        assert residual.shape == (h, w)
        assert residual.dtype == np.float32

        # Reconstrucción: I = sum(W_j) + Residual
        reconstruccion = np.zeros_like(img)
        for plano in planos_detalle:
            assert plano.shape == (h, w)
            assert plano.dtype == np.float32
            reconstruccion += plano
        reconstruccion += residual

        np.testing.assert_allclose(
            reconstruccion,
            img,
            atol=1e-5,
            err_msg=f"Fallo de reconstrucción perfecta para {niveles} niveles de ondículas."
        )


def test_wavelet_scale_expansion_spatial_support():
    """
    Verifica que la dilatación del núcleo (salto = 2^j) aísla progresivamente
    estructuras de frecuencias cada vez más bajas (mayor radio espacial).
    Al introducir un impulso Dirac delta en el centro, el soporte espacial
    del plano de detalle crece geométricamente con cada escala:
    - Escala 0: salto 1 -> kernel 5x5
    - Escala 1: salto 2 -> kernel 9x9
    - Escala 2: salto 4 -> kernel 17x17
    """
    h, w = 129, 129
    cx, cy = 64, 64
    dirac = np.zeros((h, w), dtype=np.float32)
    dirac[cy, cx] = 1.0

    planos_detalle, residual = descomponer_ondiculas(dirac, niveles=4)

    # El plano 0 debe tener energía fuertemente concentrada en radio <= 2 píxeles
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # Escala 0 (alta frecuencia: estrellas diminutas / ruido)
    e_escala_0_cerca = np.sum(np.abs(planos_detalle[0][dist <= 2]))
    e_escala_0_lejos = np.sum(np.abs(planos_detalle[0][dist > 4]))
    assert e_escala_0_cerca > 10.0 * e_escala_0_lejos

    # Escalas superiores deben propagar energía más lejos que la escala 0
    radio_medio_0 = np.average(dist, weights=np.abs(planos_detalle[0]))
    radio_medio_1 = np.average(dist, weights=np.abs(planos_detalle[1]))
    radio_medio_2 = np.average(dist, weights=np.abs(planos_detalle[2]))

    assert radio_medio_0 < radio_medio_1 < radio_medio_2, (
        f"Las escalas no muestran expansión espacial monótona: {radio_medio_0:.2f}, {radio_medio_1:.2f}, {radio_medio_2:.2f}"
    )


def test_wavelet_residual_smoothness():
    """
    Verifica que la capa residual tras 5 niveles de descomposición contiene únicamente
    la componente continua (DC) y gradientes de frecuencia ultrabaja (cúpula de fondo),
    habiéndose eliminado los detalles de alta frecuencia (gradiente local reducido).
    """
    rng = np.random.RandomState(123)
    h, w = 100, 100
    # Imagen con fondo suave más ruido de alta frecuencia
    y, x = np.ogrid[:h, :w]
    bg = 0.20 + 0.10 * (x / float(w)) + 0.05 * (y / float(h))
    ruido = rng.normal(0.0, 0.05, (h, w)).astype(np.float32)
    img = np.clip(bg + ruido, 0.0, 1.0).astype(np.float32)

    planos_detalle, residual = descomponer_ondiculas(img, niveles=5)

    # La varianza del gradiente espacial del residual debe ser significativamente menor
    grad_orig_x = np.abs(np.diff(img, axis=1))
    grad_res_x = np.abs(np.diff(residual, axis=1))

    assert np.mean(grad_res_x) < 0.20 * np.mean(grad_orig_x), (
        "El residual conserva demasiada variación de alta frecuencia."
    )


# =============================================================================
# 2. REALCE MULTIESCALA DE ESTRUCTURAS (REALCE_MULTIESCALA_ONDICULAS)
# =============================================================================

def test_realce_multiescala_neutral_identity():
    """
    Verifica que con fuerza_estructura = 0.0 y reduccion_fondo = 0.0,
    la función devuelve la imagen original sin alteración alguna (identidad).
    """
    rng = np.random.RandomState(99)
    img_rgb = rng.uniform(0.05, 0.95, (80, 80, 3)).astype(np.float32)

    out = realce_multiescala_ondiculas(img_rgb, fuerza_estructura=0.0, reduccion_fondo=0.0)
    np.testing.assert_allclose(out, img_rgb, atol=1e-6)


def test_realce_multiescala_structure_boost():
    """
    Verifica que fuerza_estructura > 0 realza las escalas intermedias (gas y polvo)
    aumentando el contraste local de estructuras sin quemar ni invertir valores.
    """
    h, w = 120, 120
    # Imagen sintética con una nebulosa difusa simulada con un parche gaussiano
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - 60) ** 2 + (y - 60) ** 2)
    nebulosa = 0.25 * np.exp(-(dist ** 2) / (2.0 * (15.0 ** 2))).astype(np.float32)
    fondo = 0.15 * np.ones((h, w), dtype=np.float32)
    img_rgb = np.repeat((fondo + nebulosa)[..., np.newaxis], 3, axis=2)

    out_boost = realce_multiescala_ondiculas(img_rgb, fuerza_estructura=0.8, reduccion_fondo=0.0)

    assert out_boost.shape == img_rgb.shape
    assert out_boost.dtype == np.float32
    assert 0.0 <= np.min(out_boost) <= np.max(out_boost) <= 1.0

    # El contraste local (diferencia entre el pico de la nebulosa y el fondo circundante)
    # debe ser estrictamente mayor tras el realce multiescala
    delta_orig = float(img_rgb[60, 60, 0] - img_rgb[10, 10, 0])
    delta_boost = float(out_boost[60, 60, 0] - out_boost[10, 10, 0])
    assert delta_boost > delta_orig, f"El realce ({delta_boost:.4f}) no superó al original ({delta_orig:.4f})"


def test_realce_multiescala_background_pedestal_reduction():
    """
    Verifica que reduccion_fondo > 0 disminuye el pedestal de la capa residual,
    profundizando los negros del cielo sin recortar información de detalle.
    """
    h, w = 100, 100
    base = np.full((h, w, 3), 0.30, dtype=np.float32)

    # Detalle sinusoidal de media frecuencia en el centro
    y, x = np.ogrid[:h, :w]
    onda = 0.05 * np.sin(x * 0.3).astype(np.float32)
    base[..., 0] += onda
    base[..., 1] += onda
    base[..., 2] += onda
    img = np.clip(base, 0.0, 1.0)

    out_red = realce_multiescala_ondiculas(img, fuerza_estructura=0.0, reduccion_fondo=0.50)

    # El nivel medio debe haber disminuido debido a la atenuación del residual
    assert np.mean(out_red) < np.mean(img)
    # Los detalles oscilatorios no deben haber desaparecido
    std_orig = float(np.std(img))
    std_out = float(np.std(out_red))
    assert std_out > 0.5 * std_orig


def test_realce_multiescala_sky_mask_spatial_gating():
    """
    Verifica que cuando se suministra una máscara de cielo (sky_mask):
    - El área del cielo (sky_mask = 1.0) recibe el realce multiescala.
    - El área del suelo terrestre (sky_mask = 0.0) permanece estrictamente intacta (|diff| < 1e-6).
    """
    h, w = 100, 100
    rng = np.random.RandomState(456)
    img_rgb = rng.uniform(0.1, 0.8, (h, w, 3)).astype(np.float32)

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:50, :] = 1.0  # Mitad superior: Cielo; Mitad inferior: Terreno

    out = realce_multiescala_ondiculas(
        img_rgb,
        fuerza_estructura=0.75,
        reduccion_fondo=0.30,
        sky_mask=sky_mask
    )

    # La mitad inferior (suelo, máscara = 0.0) debe ser idéntica al original salvo por
    # el término de estabilidad numérica (1e-6) en la razón de luminancia (atol=1e-5)
    np.testing.assert_allclose(
        out[50:, :, :],
        img_rgb[50:, :, :],
        atol=1e-5,
        err_msg="La máscara de cielo no protegió el terreno terrestre en el procesado multiescala."
    )

    # La mitad superior (cielo, máscara = 1.0) debe haber recibido la modulación
    diff_cielo = np.mean(np.abs(out[:50, :, :] - img_rgb[:50, :, :]))
    assert diff_cielo > 1e-4, "El cielo no recibió el realce multiescala esperado."


def test_realce_multiescala_color_preservation():
    """
    Verifica que el realce multiescala preserva estrictamente el balance cromático
    (ratios R:G:B) al aplicar las modulaciones en el canal de luminancia Rec.709.
    """
    h, w = 64, 64
    # Píxeles de prueba con tonos ricos y distintos: rojo, amarillo, cian, magenta
    img_rgb = np.zeros((h, w, 3), dtype=np.float32)
    img_rgb[:32, :32] = [0.60, 0.20, 0.10]   # Rojizo
    img_rgb[:32, 32:] = [0.50, 0.50, 0.10]   # Amarillento
    img_rgb[32:, :32] = [0.10, 0.40, 0.40]   # Cian
    img_rgb[32:, 32:] = [0.40, 0.10, 0.40]   # Magenta

    out = realce_multiescala_ondiculas(img_rgb, fuerza_estructura=0.5, reduccion_fondo=0.2)

    # Comprobamos que los ratios de cromaticidad R/G y B/G se preservan en zonas donde G > 0
    for quad_slice in [
        (slice(0, 32), slice(0, 32)),
        (slice(0, 32), slice(32, 64)),
        (slice(32, 64), slice(0, 32)),
        (slice(32, 64), slice(32, 64))
    ]:
        rg_orig = img_rgb[quad_slice][..., 0] / np.maximum(img_rgb[quad_slice][..., 1], 1e-6)
        rg_out = out[quad_slice][..., 0] / np.maximum(out[quad_slice][..., 1], 1e-6)
        bg_orig = img_rgb[quad_slice][..., 2] / np.maximum(img_rgb[quad_slice][..., 1], 1e-6)
        bg_out = out[quad_slice][..., 2] / np.maximum(out[quad_slice][..., 1], 1e-6)
        np.testing.assert_allclose(rg_out, rg_orig, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(bg_out, bg_orig, rtol=1e-3, atol=1e-4)


def test_wavelet_grayscale_2d_and_boundary_cases():
    """
    Verifica la robustez de descomponer_ondiculas y realce_multiescala_ondiculas
    en imágenes monocanal 2D, imágenes negras (ceros), imágenes blancas (unos)
    y dimensiones no múltiplos de potencias de 2.
    """
    # 1. Imagen monocanal 2D con dimensiones arbitrarias (no cuadradas)
    img_2d = np.full((73, 117), 0.45, dtype=np.float32)
    planos, res = descomponer_ondiculas(img_2d, niveles=3)
    assert len(planos) == 3
    assert res.shape == (73, 117)

    # 2. Imagen monocanal en realce_multiescala
    out_2d = realce_multiescala_ondiculas(img_2d, fuerza_estructura=0.4, reduccion_fondo=0.1)
    assert out_2d.shape == (73, 117)
    assert out_2d.dtype == np.float32

    # 3. Imagen completamente negra (todos ceros)
    black = np.zeros((64, 64, 3), dtype=np.float32)
    out_black = realce_multiescala_ondiculas(black, fuerza_estructura=1.0, reduccion_fondo=1.0)
    np.testing.assert_allclose(out_black, 0.0, atol=1e-6)

    # 4. Imagen completamente saturada (todos unos)
    white = np.ones((64, 64, 3), dtype=np.float32)
    out_white = realce_multiescala_ondiculas(white, fuerza_estructura=1.0, reduccion_fondo=0.0)
    np.testing.assert_allclose(out_white, 1.0, atol=1e-5)
