# tests/test_gradient_masks.py
"""
Tests unitarios exhaustivos para máscaras espaciales vectoriales analíticas (Etapa 3):
1. Filtro Graduado Lineal (Rust SIMD vs Python fallback, perfiles, midpoint, crop)
2. Filtro Graduado Radial (Rust SIMD vs Python fallback, elipses rotadas, feather, crop)
3. Integración en el Pipeline de Capas (compute_layer_mask, limit_mask cielo/suelo, inversión)
4. Persistencia y Huella de Almacenamiento (to_dict, from_dict, 0 bytes ráster)
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import astroloom_rs
from core.mask_layers import (
    MaskLayer,
    compute_layer_mask,
    compute_effective_layer_mask,
    compute_linear_gradient_py,
    compute_radial_gradient_py,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_GRADIENT_RADIAL,
    MASK_TYPE_SKY,
    LIMIT_MASK_NONE,
    LIMIT_MASK_SKY,
    LIMIT_MASK_GROUND,
)


def test_rust_linear_gradient_properties():
    """Verifica que el kernel en Rust de gradiente lineal genere valores válidos y suaves."""
    h, w = 120, 160
    # Gradiente vertical de abajo (0.8) a arriba (0.2)
    m = astroloom_rs.compute_linear_gradient_rs(h, w, 0.5, 0.8, 0.5, 0.2, 0.5, "smoothstep", 1.0, None, None)
    
    assert m.shape == (h, w)
    assert m.dtype == np.float32
    assert m.min() >= 0.0
    assert m.max() <= 1.0

    # Cerca de P0 (y=0.8, fila ~96), el peso debe ser cercano a 1.0
    assert m[int(h * 0.8), int(w * 0.5)] >= 0.99
    # Cerca de P1 (y=0.2, fila ~24), el peso debe ser cercano a 0.0
    assert m[int(h * 0.2), int(w * 0.5)] <= 0.01

    # Monotonía a lo largo del eje central entre P1 y P0
    profile = m[int(h * 0.2):int(h * 0.8), int(w * 0.5)]
    diffs = np.diff(profile)
    assert np.all(diffs >= -1e-5), "El gradiente debe ser monótonamente creciente de P1 a P0."


def test_rust_vs_py_linear_gradient_parity():
    """Comprueba paridad numérica entre Rust SIMD y el fallback en NumPy para gradiente lineal."""
    h, w = 100, 100
    m_rs = astroloom_rs.compute_linear_gradient_rs(h, w, 0.2, 0.3, 0.7, 0.8, 0.4, "smoothstep", 1.0, None, None)
    m_py = compute_linear_gradient_py(h, w, 0.2, 0.3, 0.7, 0.8, 0.4, "smoothstep", 1.0, None, None)

    # Coincidencia matemática con tolerancia mínima de flotantes
    np.testing.assert_allclose(m_rs, m_py, atol=1e-3, err_msg="Rust y Python deben coincidir en el gradiente lineal.")


def test_linear_gradient_profiles():
    """Verifica el comportamiento de los perfiles lineal, exponencial y smoothstep."""
    h, w = 100, 100
    m_smooth = astroloom_rs.compute_linear_gradient_rs(h, w, 0.5, 1.0, 0.5, 0.0, 0.5, "smoothstep", 1.0, None, None)
    m_linear = astroloom_rs.compute_linear_gradient_rs(h, w, 0.5, 1.0, 0.5, 0.0, 0.5, "linear", 1.0, None, None)
    m_exp = astroloom_rs.compute_linear_gradient_rs(h, w, 0.5, 1.0, 0.5, 0.0, 0.5, "exponential", 1.0, None, None)

    # En el punto medio t=0.5 (fila 50), el perfil exponencial cae más rápido que el lineal
    val_smooth = m_smooth[50, 50]
    val_linear = m_linear[50, 50]
    val_exp = m_exp[50, 50]

    assert abs(val_smooth - 0.5) < 0.05
    assert abs(val_linear - 0.5) < 0.05
    assert val_exp < val_linear, "El perfil exponencial debe caer con mayor rapidez en medios tonos."


def test_rust_radial_gradient_properties():
    """Verifica que el kernel en Rust de gradiente radial elíptico genere transiciones correctas."""
    h, w = 150, 150
    # Centro en 0.5, semiejes 0.3 x 0.3, feather 0.5
    m = astroloom_rs.compute_radial_gradient_rs(h, w, 0.5, 0.5, 0.3, 0.3, 0.0, 0.5, None, None)

    assert m.shape == (h, w)
    assert m.min() >= 0.0
    assert m.max() <= 1.0

    # En el centro exacto el peso debe ser 1.0
    assert abs(m[75, 75] - 1.0) < 1e-4

    # En las esquinas lejanas (d > 1.0) el peso debe ser 0.0
    assert m[0, 0] == 0.0
    assert m[149, 149] == 0.0


def test_rust_vs_py_radial_gradient_parity():
    """Comprueba paridad numérica entre Rust SIMD y el fallback NumPy para gradientes radiales elípticos."""
    h, w = 120, 140
    m_rs = astroloom_rs.compute_radial_gradient_rs(h, w, 0.45, 0.55, 0.25, 0.35, 35.0, 0.6, None, None)
    m_py = compute_radial_gradient_py(h, w, 0.45, 0.55, 0.25, 0.35, 35.0, 0.6, None, None)

    np.testing.assert_allclose(m_rs, m_py, atol=1e-3, err_msg="Rust y Python deben coincidir en el gradiente radial.")


def test_gradient_zoom_crop_consistency():
    """Verifica que renderizar un recorte de zoom 1:1 coincida exactamente con la submatriz del lienzo completo."""
    fh, fw = 400, 600
    crop = (100, 80, 250, 200) # x1, y1, x2, y2
    cw = crop[2] - crop[0]
    ch = crop[3] - crop[1]

    # Full frame
    full_m = astroloom_rs.compute_linear_gradient_rs(fh, fw, 0.3, 0.2, 0.7, 0.8, 0.5, "smoothstep", 1.0, None, None)
    expected_sub = full_m[crop[1]:crop[3], crop[0]:crop[2]]

    # Cropped direct rendering
    cropped_m = astroloom_rs.compute_linear_gradient_rs(ch, cw, 0.3, 0.2, 0.7, 0.8, 0.5, "smoothstep", 1.0, crop, (fh, fw))

    np.testing.assert_allclose(cropped_m, expected_sub, atol=1e-3, err_msg="El renderizado con crop_rect debe ser idéntico al sub-recorte de sensor completo.")


def test_compute_layer_mask_edge_snapping():
    """Verifica la imantación al horizonte (limit_mask = sky o ground) mediante compute_layer_mask."""
    h, w = 100, 100
    base_rgb = np.zeros((h, w, 3), dtype=np.float32)

    # Máscara de cielo donde la mitad superior es cielo (1.0) y la inferior es suelo (0.0)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:50, :] = 1.0

    # Capa de gradiente lineal
    layer = MaskLayer(
        mask_type=MASK_TYPE_GRADIENT_LINEAR,
        linear_p0=(0.5, 0.8),
        linear_p1=(0.5, 0.2),
        limit_mask=LIMIT_MASK_SKY
    )

    m_sky_limited = compute_layer_mask(layer, base_rgb, master_sky_mask=sky_mask)
    # Toda la zona inferior (suelo) debe ser estrictamente 0.0
    assert np.all(m_sky_limited[50:, :] == 0.0), "La zona de suelo debe estar totalmente protegida al limitar a cielo."
    # La zona superior de cielo debe contener valores del gradiente
    assert np.any(m_sky_limited[:50, :] > 0.0)

    # Ahora limitar a suelo
    layer.limit_mask = LIMIT_MASK_GROUND
    m_gnd_limited = compute_layer_mask(layer, base_rgb, master_sky_mask=sky_mask)
    assert np.all(m_gnd_limited[:50, :] == 0.0), "La zona de cielo debe estar totalmente protegida al limitar a suelo."
    assert np.any(m_gnd_limited[50:, :] > 0.0)


def test_gradient_mask_serialization_and_footprint():
    """Verifica que las capas de gradiente se serialicen limpiamente en JSON ocupando cero bytes de ráster."""
    layer = MaskLayer(
        name="Polución Lumínica",
        mask_type=MASK_TYPE_GRADIENT_LINEAR,
        linear_p0=(0.4, 0.85),
        linear_p1=(0.4, 0.30),
        linear_midpoint=0.6,
        linear_profile="exponential",
        limit_mask=LIMIT_MASK_SKY,
        inverted=True
    )

    # Admite máscara de capa opcional bajo demanda, pero parte con 0 bytes ráster
    assert layer.supports_layer_mask and layer.supports_brush
    assert not layer.has_brush_mask
    assert layer.brush_mask is None

    # Serializar a dict
    d = layer.to_dict()
    assert "brush_mask_b64" not in d, "Una máscara vectorial no debe almacenar datos ráster en Base64."
    assert d["linear_p0"] == (0.4, 0.85) or d["linear_p0"] == [0.4, 0.85]
    assert d["limit_mask"] == LIMIT_MASK_SKY

    # Reconstruir desde dict
    restored = MaskLayer.from_dict(d)
    assert restored.mask_type == MASK_TYPE_GRADIENT_LINEAR
    assert restored.linear_p0 == (0.4, 0.85)
    assert restored.linear_p1 == (0.4, 0.30)
    assert restored.linear_midpoint == 0.6
    assert restored.linear_profile == "exponential"
    assert restored.limit_mask == LIMIT_MASK_SKY
    assert restored.inverted is True
    assert restored.is_gradient is True


def test_reflected_gradient_band_profile():
    """Verifica el perfil reflejado (0 -> 1 -> 0) de banda simétrica en Rust y Python."""
    h, w = 100, 100
    # Centro / cresta en y=0.5 (fila 50), borde A en y=0.2 (fila 20)
    # Por simetría (span_b=1.0), borde B debe estar en y=0.8 (fila 80)
    m_rs = astroloom_rs.compute_linear_gradient_rs(h, w, 0.5, 0.5, 0.5, 0.2, 0.5, "reflected", 1.0, None, None)
    m_py = compute_linear_gradient_py(h, w, 0.5, 0.5, 0.5, 0.2, 0.5, "reflected", 1.0, None, None)

    # Paridad numérica
    np.testing.assert_allclose(m_rs, m_py, atol=1e-3, err_msg="Rust y Python deben coincidir en el gradiente reflejado.")

    # En el centro (y=0.5), el valor debe ser 1.0 (cresta)
    assert abs(m_rs[50, 50] - 1.0) < 1e-3, "El centro debe ser el pico máximo (1.0)."
    # En borde A (y=0.2), el valor debe ser 0.0
    assert m_rs[20, 50] <= 0.01, "El borde A debe caer a 0.0."
    # En borde B simétrico (y=0.8), el valor debe ser 0.0
    assert m_rs[80, 50] <= 0.01, "El borde B simétrico debe caer a 0.0."
    # Más allá de los bordes, debe ser 0.0
    assert m_rs[5, 50] == 0.0
    assert m_rs[95, 50] == 0.0


def test_reflected_gradient_asymmetric_span_b():
    """Verifica banda asimétrica donde el lado B es el doble de ancho que el lado A (span_b = 2.0)."""
    h, w = 120, 120
    # Centro en y=0.4 (fila 48), borde A en y=0.2 (fila 24, distancia = 0.2)
    # Con span_b = 2.0, borde B debe estar a distancia 0.4: y = 0.4 + 0.4 = 0.8 (fila 96)
    m_rs = astroloom_rs.compute_linear_gradient_rs(h, w, 0.5, 0.4, 0.5, 0.2, 0.5, "reflected", 2.0, None, None)
    m_py = compute_linear_gradient_py(h, w, 0.5, 0.4, 0.5, 0.2, 0.5, "reflected", 2.0, None, None)

    np.testing.assert_allclose(m_rs, m_py, atol=1e-3)

    # Centro = 1.0
    assert abs(m_rs[48, 60] - 1.0) < 1e-3
    # Borde A (y=0.2, fila 24) = 0.0
    assert m_rs[24, 60] <= 0.01
    # A distancia 0.2 en lado B (y=0.6, fila 72), el valor NO debe ser 0.0 sino ~0.5 debido a span_b=2.0
    assert m_rs[72, 60] > 0.35, "Con span_b=2.0, el lado B se desvanece más lentamente."
    # Borde B (y=0.8, fila 96) = 0.0
    assert m_rs[96, 60] <= 0.02


def test_reflected_gradient_inverted_in_layer():
    """Verifica que invertir una capa con perfil reflejado produzca un canal 1 -> 0 -> 1."""
    h, w = 60, 60
    base_rgb = np.zeros((h, w, 3), dtype=np.float32)
    layer = MaskLayer(
        mask_type=MASK_TYPE_GRADIENT_LINEAR,
        linear_p0=(0.5, 0.5),
        linear_p1=(0.5, 0.2),
        linear_profile="reflected",
        linear_symmetric=True,
        inverted=True
    )
    m = compute_layer_mask(layer, base_rgb)

    # Centro invertido: 1.0 - 1.0 = 0.0
    assert m[30, 30] <= 0.01, "El centro invertido debe ser 0.0."
    # Bordes invertidos: 1.0 - 0.0 = 1.0
    assert m[10, 30] >= 0.99, "Los extremos invertidos deben ser 1.0."
    assert m[50, 30] >= 0.99


def test_sky_mask_layer():
    """Verifica la generación directa de capa de máscara de cielo (MASK_TYPE_SKY)."""
    h, w = 80, 80
    base_rgb = np.zeros((h, w, 3), dtype=np.float32)
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:40, :] = 1.0  # Mitad superior es cielo

    layer = MaskLayer(
        name="Cielo Directo",
        mask_type=MASK_TYPE_SKY
    )

    m = compute_layer_mask(layer, base_rgb, master_sky_mask=sky_mask)
    assert m.shape == (h, w)
    assert np.all(m[:40, :] == 1.0), "La zona de cielo debe ser 1.0."
    assert np.all(m[40:, :] == 0.0), "La zona de suelo debe ser 0.0."


def test_reflected_gradient_serialization():
    """Verifica que linear_symmetric y linear_span_b persistan correctamente en to_dict/from_dict."""
    layer = MaskLayer(
        name="Banda Asimétrica",
        mask_type=MASK_TYPE_GRADIENT_LINEAR,
        linear_profile="reflected",
        linear_symmetric=False,
        linear_span_b=1.75
    )
    d = layer.to_dict()
    assert d["linear_profile"] == "reflected"
    assert d["linear_symmetric"] is False
    assert d["linear_span_b"] == 1.75

    restored = MaskLayer.from_dict(d)
    assert restored.linear_profile == "reflected"
    assert restored.linear_symmetric is False
    assert restored.linear_span_b == 1.75


def test_aspect_ratio_perpendicularity():
    """
    Verifica que en imágenes no cuadradas (w != h) las líneas de gradiente sean
    estrictamente perpendiculares al vector eje en el espacio métrico de píxeles de pantalla.
    """
    w, h = 160, 90  # Proporción panorámica 16:9
    p0 = (0.5, 0.5)
    p1 = (0.6, 0.3)

    # En Rust y Python fallback
    m_rs = astroloom_rs.compute_linear_gradient_rs(h, w, p0[0], p0[1], p1[0], p1[1], 0.5, "smoothstep", 1.0, None, None)
    m_py = compute_linear_gradient_py(h, w, p0[0], p0[1], p1[0], p1[1], 0.5, "smoothstep", 1.0, None, None)

    np.testing.assert_allclose(m_rs, m_py, atol=1e-3)

    # El vector P0 -> P1 en píxeles de pantalla es (0.1 * 160, -0.2 * 90) = (16, -18) px
    # Un vector perpendicular a (16, -18) en píxeles es (18, 16) px
    # Partiendo de P0=(80, 45) px, desplazarse a lo largo del vector perpendicular llega a (98, 61) px
    # Como este desplazamiento es puramente perpendicular a la dirección del gradiente,
    # el valor del gradiente en (80, 45) y en (98, 61) debe ser idéntico (cresta / inicio = 1.0)
    val_center = m_rs[45, 80]
    val_perp = m_rs[61, 98]

    assert abs(val_center - 1.0) < 1e-2, f"P0 debe tener valor 1.0, obtuvo {val_center}"
    assert abs(val_perp - val_center) < 0.02, f"Puntos a lo largo de la línea perpendicular deben tener el mismo valor. Centro: {val_center}, Perp: {val_perp}"


def test_radial_gradient_zoom_draft_crop_consistency():
    """Verifica que un borrador 0.5x de un crop_rect 1:1 coincida con el recorte submuestreado."""
    fh, fw = 400, 600
    crop = (100, 80, 300, 240)  # 200x160 full-res
    dh, dw = 80, 100            # 0.5x draft

    full_m = astroloom_rs.compute_radial_gradient_rs(fh, fw, 0.35, 0.4, 0.2, 0.25, 25.0, 0.5, None, None)
    expected_draft = full_m[crop[1]:crop[3]:2, crop[0]:crop[2]:2]

    draft_rs = astroloom_rs.compute_radial_gradient_rs(dh, dw, 0.35, 0.4, 0.2, 0.25, 25.0, 0.5, crop, (fh, fw))
    draft_py = compute_radial_gradient_py(dh, dw, 0.35, 0.4, 0.2, 0.25, 25.0, 0.5, crop, (fh, fw))

    np.testing.assert_allclose(draft_rs, expected_draft, atol=1e-3)
    np.testing.assert_allclose(draft_py, expected_draft, atol=1e-3)
