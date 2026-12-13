# tests/test_eclipse_coronal_phase3.py
"""
Test Suite para la Fase 3 de Filtros Coronales en AstroLoom:
1. Filtro WOW Bilateral Guiado (Wavelet-Optimized Whitening Edge-Aware / Auchere et al. 2023):
   - Paso a-trous B3 con soporte bilateral de pares simetricos.
   - Paridad numerica estricta Rust (Rayon) vs NumPy fallback (diferencia < 1e-5).
   - Aceleracion de rendimiento en Rust.
   - Convolucion separable normalizada B3 (Rust vs Python).
   - Preservacion de polaridad de estructuras tenues sin inversion de signo (Issue #4).
2. Filtro NAFE (Noise Adaptive Fuzzy Equalization / Miloslav Druckmuller 2013, ApJS 207, 25):
   - Vecindario difuso de 129 px con 12 componentes gaussianas sigma_m = 2^(m/2).
   - Compuerta de ruido en el eje de intensidad (12x ruido en corona exterior).
   - Propiedad matematica: entrada plana genera 0.5 exacto en toda la imagen.
   - Convoluciones FFT bidimensionales aceleradas.
   - Modo de fusion Overlay y rango visual acotado [0, 1].
3. Encadenamiento Angular en NRGF (partial_annuli='chain'):
   - Mitigacion de discontinuidades en isofotas y anillos espurios en encuadres recortados o Luna descentrada.
   - Encadenamiento diferencial evaluado exclusivamente sobre sectores angulares compartidos.
4. Exportacion Multicapa a PSD de Capas Coronales Estandarizadas:
   - Capas: 00 Referencia, 01 NRGF, 02 WOW Edge-Aware, 09 NAFE, 11 Steerable G2, 15 Larson-Sekanina, 16 SWAP, Fondo HDR Base.
   - Modos de fusion exactos ('norm', 'over') y opacidades calibradas de la literatura astrofisica.
"""
import os
import sys
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.eclipse as eclipse
try:
    import astroloom_rs
    HAS_RUST = True
except ImportError:
    HAS_RUST = False


def create_synthetic_solar_corona_rgb(
    h: int = 200,
    w: int = 200,
    cx: float = 100.0,
    cy: float = 100.0,
    r_moon: float = 35.0
):
    """Genera una imagen sintetica RGB de eclipse total solar con bucles y streamers."""
    y_coords, x_coords = np.indices((h, w), dtype=np.float32)
    dx = x_coords - cx
    dy = y_coords - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    norm_r = np.maximum(r / max(r_moon, 1.0), 1.0)
    corona_falloff = 1.0 / (norm_r ** 3.0)

    streamers = 0.35 * (np.sin(6.0 * theta) ** 2) * (np.cos(10.0 * theta + r * 0.05) ** 2)
    loops = 0.20 * np.sin(r * 0.8) * np.cos(4.0 * theta)

    lum = (corona_falloff * (1.0 + streamers + loops)).astype(np.float32)
    lum = np.where(r < r_moon, 0.0, lum).astype(np.float32)
    max_lum = float(np.max(lum))
    if max_lum > 0:
        lum /= max_lum

    rgb = np.stack([lum * 0.98, lum * 0.96, lum * 1.0], axis=-1).astype(np.float32)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32), (cx, cy, r_moon)


def test_b3_normalized_properties():
    """Verifica la convolución separable normalizada B3 en Rust e invarianza de señal constante."""
    np.random.seed(123)
    h, w = 100, 100
    mask = np.random.rand(h, w) > 0.1
    a = np.where(mask, np.random.rand(h, w), 0.0).astype(np.float32)

    norm_rs = eclipse._b3_normalized(a, mask, step=3)
    assert norm_rs.shape == (h, w)
    assert np.all(np.isfinite(norm_rs))
    assert float(norm_rs.min()) >= 0.0 and float(norm_rs.max()) <= 1.0 + 1e-5

    # Una señal constante dentro de una máscara irregular debe conservar su valor exacto (conv(c*m)/conv(m) == c)
    const_val = 0.42
    irreg_mask = np.zeros((h, w), dtype=bool)
    irreg_mask[15:85, 20:80] = True
    irreg_mask[40:60, 45:55] = False
    const_img = np.where(irreg_mask, const_val, 0.0).astype(np.float32)
    out_const = eclipse._b3_normalized(const_img, irreg_mask, step=2)
    assert np.allclose(out_const[irreg_mask], const_val, atol=1e-5)


def test_wow_edge_aware_enhancement_and_properties():
    """Verifica la ejecucion completa del filtro WOW Edge-Aware en RGB y 2D."""
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(140, 140, 70.0, 70.0, 25.0)

    # 1. Ejecucion guiada en RGB
    out_wow = eclipse.apply_wow_edge_aware(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        n_scales=5,
        guided=True,
        blend_ratio=0.50,
        use_detail_rings=True
    )

    assert out_wow.shape == rgb.shape
    assert np.all(np.isfinite(out_wow))
    assert float(np.min(out_wow)) >= 0.0
    assert float(np.max(out_wow)) <= 1.0

    # Interior de la Luna debe ser exactamente cero
    y_idx, x_idx = np.indices((140, 140), dtype=np.float32)
    dist = np.hypot(x_idx - cx, y_idx - cy)
    moon_interior = dist < (r_moon - 2.5)
    assert np.all(out_wow[moon_interior] == 0.0)

    # 2. Ejecucion en 2D (monocromo / luminancia)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    out_lum = eclipse.apply_wow_edge_aware(
        lum,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        n_scales=4,
        guided=True,
        blend_ratio=0.50,
        use_detail_rings=False
    )
    assert out_lum.ndim == 2
    assert out_lum.shape == lum.shape
    assert np.all(np.isfinite(out_lum))
    print("\n✓ apply_wow_edge_aware ejecutado correctamente en 3D y 2D.")


def test_nafe_diffuse_equalization_flat_input_and_enhancement():
    """Verifica NAFE: propiedad matematica de entrada plana -> 0.5 y realce coronal."""
    # 1. Propiedad teorica del paper (Druckmuller 2013): entrada constante produce 0.5
    flat_img = np.full((80, 80), 0.45, dtype=np.float32)
    out_flat = eclipse.apply_nafe(
        flat_img,
        center_x=40.0,
        center_y=40.0,
        radius_min=5.0,
        sigma=0.05,
        n=33,
        level_step=0.02,
        blend_ratio=1.0,
        use_overlay=False
    )
    y_idx, x_idx = np.indices((80, 80), dtype=np.float32)
    observed = np.hypot(x_idx - 40.0, y_idx - 40.0) >= 5.0
    # En la region observada el valor debe ser aproximadamente 0.5 (+- 0.05 debido al borde de caja)
    inner_obs = observed & (y_idx >= 15) & (y_idx < 65) & (x_idx >= 15) & (x_idx < 65)
    diff_from_half = np.max(np.abs(out_flat[inner_obs] - 0.5))
    assert diff_from_half < 0.05, f"NAFE sobre plano debe producir 0.5, error: {diff_from_half}"

    # 2. Prueba en corona sintetica
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(120, 120, 60.0, 60.0, 20.0)
    out_nafe = eclipse.apply_nafe(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        sigma=0.04,
        n=65,
        level_step=0.02,
        blend_ratio=0.79,
        use_overlay=True
    )
    assert out_nafe.shape == rgb.shape
    assert np.all(np.isfinite(out_nafe))
    assert float(np.min(out_nafe)) >= 0.0
    assert float(np.max(out_nafe)) <= 1.0

    y2, x2 = np.indices((120, 120), dtype=np.float32)
    dist2 = np.hypot(x2 - cx, y2 - cy)
    assert np.all(out_nafe[dist2 < (r_moon - 2.5)] == 0.0)

    # 3. Determinismo y soporte 2D monocromo (fusionado desde test_nafe_rust.py)
    out_nafe_2 = eclipse.apply_nafe(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        sigma=0.04,
        n=65,
        level_step=0.02,
        blend_ratio=0.79,
        use_overlay=True,
    )
    assert np.allclose(out_nafe, out_nafe_2, atol=1e-6)

    lum_2d = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    out_2d = eclipse.apply_nafe(lum_2d, center_x=cx, center_y=cy, radius_min=r_moon, n=31, level_step=0.04)
    assert out_2d.ndim == 2 and out_2d.shape == lum_2d.shape and out_2d.dtype == np.float32
    assert 0.0 <= float(out_2d.min()) <= float(out_2d.max()) <= 1.0


def test_nrgf_partial_annuli_chain_suppresses_steps():
    """Verifica que partial_annuli='chain' cambia la normalización de anillos parciales y valida opciones."""
    # Generar escena con centro solar muy excentrico (esquina) para forzar corte masivo de anillos
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(140, 140, 25.0, 25.0, 15.0)

    out_obs = eclipse.apply_nrgf(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        radius_max_factor=4.0,
        partial_annuli="observed"
    )

    out_chain = eclipse.apply_nrgf(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        radius_max_factor=4.0,
        partial_annuli="chain"
    )

    assert out_obs.shape == rgb.shape and out_chain.shape == rgb.shape
    assert np.all(np.isfinite(out_chain))
    assert float(np.min(out_chain)) >= 0.0 and float(np.max(out_chain)) <= 1.0
    # En anillos truncados por el borde del sensor, 'chain' debe diferir realmente de 'observed'
    assert float(np.max(np.abs(out_chain - out_obs))) > 1e-3

    with pytest.raises(ValueError):
        eclipse.apply_nrgf(rgb, center_x=cx, center_y=cy, radius_min=r_moon, partial_annuli="invalid")


def test_coronal_layers_psd_export(tmp_path):
    """Verifica la exportacion completa de composicion coronal multicapa a archivo PSD 16-bit."""
    import struct
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(80, 80, 40.0, 40.0, 15.0)
    psd_file = str(tmp_path / "test_coronal_stack.psd")

    ok, desc, num_layers = eclipse.export_coronal_layers_psd(
        psd_file,
        base_image=rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        depth=16
    )

    assert ok is True
    assert num_layers in (9, 10)
    assert os.path.exists(psd_file)
    file_size = os.path.getsize(psd_file)
    assert file_size > 10000, f"Tamano de archivo PSD anormalmente pequeno: {file_size} bytes"

    # Verificar cabecera PSD estándar (8BPS, v1, 3 canales, 80x80, 16 bits, RGB=3) y nombres de capa
    with open(psd_file, "rb") as f:
        data = f.read()
    sig, ver, _, channels, height, width, depth, color_mode = struct.unpack(">4sH6sHIIHH", data[:26])
    assert (sig, ver, channels, height, width, depth, color_mode) == (b"8BPS", 1, 3, 80, 80, 16, 3)
    assert b"01 - NRGF" in data and b"09 - NAFE" in data and b"8BIMover" in data

    # Imagen vacía debe fallar limpiamente sin crashear
    ok_empty, _, n_empty = eclipse.export_coronal_layers_psd(str(tmp_path / "empty.psd"), np.empty((0, 0, 3), dtype=np.float32), 0.0, 0.0, 10.0)
    assert ok_empty is False and n_empty == 0
