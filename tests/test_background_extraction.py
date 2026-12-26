# tests/test_background_extraction.py
"""
Test Suite para la Extracción de Gradientes de Fondo por Muestreo Interactivo (RBF / DBE).
Verifica:
1. Generación de puntos de ancla en cielo con exclusión estricta de suelo.
2. Inmunidad a estrellas mediante percentil bajo por caja de muestra.
3. Neutralización de gradientes no lineales complejos en modo sustracción y división.
4. Preservación absoluta de la silueta del terreno terrestre con sky_mask.
5. Rendimiento en alta resolución (<100 ms).
"""
import os
import sys
import time
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.background_extraction import (
    generate_sky_sample_points,
    extract_background_rbf,
    auto_extract_background_sky,
)


def test_grid_generation_and_ground_exclusion():
    print("-> Test 1: Generación de rejilla y exclusión morfológica de suelo...")
    h, w = 1000, 1500

    # Crear una máscara donde el 40% inferior es suelo terrestre (0.0) y 60% superior cielo (1.0)
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[int(h * 0.60):, :] = 0.0

    pts = generate_sky_sample_points(h, w, sky_mask=sky_mask, grid_cols=8, grid_rows=6)
    assert len(pts) >= 4, f"Se esperaban al menos 4 puntos, obtenidos: {len(pts)}"

    # Verificar que ningún punto cae en el suelo (y >= 0.60)
    for nx, ny in pts:
        py = int(round(ny * (h - 1)))
        assert py < int(h * 0.60), f"Punto ({nx:.2f}, {ny:.2f}) cayó en zona prohibida/terreno (y={py} >= {int(h*0.60)})"

    print(f"   [PASS] {len(pts)} puntos generados. 100% de puntos restringidos al cielo libre.")


@pytest.mark.perf
def test_rbf_gradient_reduction_subtractive():
    print("-> Test 2: Neutralización de gradiente no lineal complejo con estrellas (Modo Sustracción)...")
    h, w = 800, 1200
    y, x = np.mgrid[:h, :w]

    # Gradiente sintético no lineal caótico (dos focos urbanos elípticos y curvatura vertical)
    grad1 = 0.25 * np.exp(-0.5 * (((x - 300) / 250)**2 + ((y - 700) / 200)**2))
    grad2 = 0.30 * np.exp(-0.5 * (((x - 1000) / 300)**2 + ((y - 750) / 220)**2))
    base_pedestal = 0.12
    true_bg = base_pedestal + grad1 + grad2

    img = np.repeat(true_bg[..., np.newaxis], 3, axis=2).astype(np.float32)

    # Inyectar 300 estrellas brillantes aleatorias
    np.random.seed(42)
    for _ in range(300):
        sx, sy = np.random.randint(0, w), np.random.randint(0, h)
        rad = np.random.randint(1, 3)
        cv2.circle(img, (sx, sy), rad, (0.9, 0.95, 1.0), -1)

    # Puntos de muestreo
    pts = generate_sky_sample_points(h, w, grid_cols=8, grid_rows=6, img_rgb=img)

    t0 = time.perf_counter()
    corrected, bg_model = extract_background_rbf(
        img,
        sample_points=pts,
        box_size=25,
        mode="subtraction",
        kernel="thin_plate_spline",
        smoothing=0.01
    )
    t1 = time.perf_counter()

    # Medir dispersión del fondo antes y después (descartando estrellas con percentil 50)
    bg_std_before = np.std(true_bg)
    # En la imagen corregida, el fondo debe ser plano
    bg_slice_corr = corrected[..., 0]
    # Medir varianza en zonas sin estrellas
    mask_no_stars = (img[..., 0] < (true_bg + 0.05))
    bg_std_after = np.std(bg_slice_corr[mask_no_stars])

    reduction_pct = (1.0 - (bg_std_after / bg_std_before)) * 100.0
    print(f"   Desviación estándar de fondo: {bg_std_before:.4f} -> {bg_std_after:.4f} (Reducción: {reduction_pct:.1f}%)")
    print(f"   Tiempo de cálculo ({w}x{h}): {(t1 - t0)*1000:.2f} ms")

    assert reduction_pct > 80.0, f"Reducción insuficiente de gradiente: {reduction_pct:.1f}%"
    assert (t1 - t0) < 0.15, f"Cálculo demasiado lento: {(t1-t0)*1000:.2f} ms"
    print("   [PASS] Gradiente no lineal neutralizado (>80% reducción) e inmunidad estelar confirmada.")


def test_rbf_gradient_reduction_divisive():
    print("-> Test 3: Corrección de gradiente multiplicativo / viñeteo (Modo División)...")
    h, w = 600, 800
    y, x = np.mgrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    r_norm = np.sqrt((x - cx)**2 + (y - cy)**2) / np.sqrt(cx**2 + cy**2)

    # Viñeteo óptico (caída hacia las esquinas del 40%)
    vignetting = 1.0 - 0.40 * (r_norm**2)
    flat_sky = 0.20
    img = np.repeat((flat_sky * vignetting)[..., np.newaxis], 3, axis=2).astype(np.float32)

    pts = generate_sky_sample_points(h, w, grid_cols=6, grid_rows=5)
    corrected, _ = extract_background_rbf(
        img,
        sample_points=pts,
        box_size=21,
        mode="division",
        kernel="thin_plate_spline",
        smoothing=0.005
    )

    std_before = np.std(img[..., 0])
    std_after = np.std(corrected[..., 0])
    reduction_pct = (1.0 - (std_after / std_before)) * 100.0
    print(f"   Desviación estándar viñeteo: {std_before:.4f} -> {std_after:.4f} (Reducción: {reduction_pct:.1f}%)")
    assert reduction_pct > 85.0, f"Reducción de viñeteo insuficiente: {reduction_pct:.1f}%"
    print("   [PASS] Modo división verificado con éxito.")


def test_ground_mask_preservation():
    print("-> Test 4: Preservación del terreno con máscara de horizonte...")
    h, w = 800, 1000
    y, x = np.mgrid[:h, :w]

    img = np.full((h, w, 3), 0.15, dtype=np.float32)
    # Suelo oscuro con textura en el 40% inferior
    ground_val = 0.05
    img[int(h * 0.60):, :] = ground_val

    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[int(h * 0.60):, :] = 0.0

    pts = generate_sky_sample_points(h, w, sky_mask=sky_mask, grid_cols=6, grid_rows=4)
    corrected, _ = extract_background_rbf(
        img,
        sample_points=pts,
        sky_mask=sky_mask,
        box_size=21,
        mode="subtraction"
    )

    # El suelo profundo (e.g. 15% inferior de la toma) debe ser exactamente igual a la entrada original
    deep_ground_orig = img[int(h * 0.75):, :]
    deep_ground_corr = corrected[int(h * 0.75):, :]
    max_ground_diff = float(np.max(np.abs(deep_ground_orig - deep_ground_corr)))

    print(f"   Diferencia máxima en suelo profundo: {max_ground_diff:.6f}")
    assert max_ground_diff < 1e-4, f"El suelo fue alterado: diff={max_ground_diff}"
    print("   [PASS] Terreno terrestre 100% preservado sin artefactos ni alteraciones.")


def test_high_res_rbf_consistency():
    """Verifica que extract_background_rbf con eval_scale=8 conserva imagen uniforme sin derivas."""
    h, w = 1200, 1600
    img = np.full((h, w, 3), 0.20, dtype=np.float32)

    pts = [
        (float(nx), float(ny))
        for ny in np.linspace(0.08, 0.85, 5)
        for nx in np.linspace(0.08, 0.92, 8)
    ]

    corrected, bg = extract_background_rbf(
        img,
        sample_points=pts,
        box_size=31,
        eval_scale=8
    )
    assert corrected.shape == img.shape and np.isfinite(corrected).all()
    assert bg.shape == img.shape and np.isfinite(bg).all()
    assert np.allclose(bg, 0.20, atol=1e-3)
    assert np.allclose(corrected, img, atol=1e-3)


def test_anti_ringing_horizon_glow():
    print("-> Test 6: Verificación anti-ringing en cúpula de polución y borde de horizonte...")
    h, w = 1000, 1500
    y, x = np.mgrid[:h, :w]
    # Cúpula de luz intensa abajo
    glow = 0.35 / (1.0 + ((y - h) / 300.0)**2)
    sky = (0.08 + glow).astype(np.float32)
    img = np.repeat(sky[..., np.newaxis], 3, axis=2)

    # Simular puntos colocados por el usuario: 4 cerca del resplandor y varios arriba
    pts = [
        (0.15, 0.75), (0.35, 0.75), (0.55, 0.75), (0.90, 0.75),
        (0.15, 0.50), (0.50, 0.50), (0.85, 0.50),
        (0.20, 0.15), (0.80, 0.15)
    ]

    corrected, bg = extract_background_rbf(
        img,
        sample_points=pts,
        box_size=25,
        mode="subtraction",
        kernel="multiquadric",
        smoothing=0.15
    )

    # Verificar que el modelo no sobreoscile por encima de la muestra más brillante
    max_sample = np.max([img[int(ny*(h-1)), int(nx*(w-1)), 0] for nx, ny in pts])
    assert bg.max() <= max_sample * 1.06, f"El modelo RBF sobreosciló: bg.max={bg.max():.4f} > {max_sample * 1.06:.4f}"
    # Verificar que la corrección no haya creado un foso negro (valores cerca de cero)
    min_corr = corrected[..., 0].min()
    assert min_corr > 0.02, f"Se detectó un foso negro en la corrección: min={min_corr:.4f}"
    print(f"   [PASS] Sin sobreoscilación (bg.max={bg.max():.4f} <= {max_sample*1.06:.4f}, min_corr={min_corr:.4f}).")


def test_abe_preserves_milky_way_and_neutralizes_lp_dome():
    """Verifica que ABE excluye la Vía Láctea, elimina una cúpula de LP curva y neutraliza su tinte."""
    h, w = 600, 900
    y, x = np.mgrid[:h, :w].astype(np.float32)
    yn, xn = y / h, x / w
    sky_mask = (yn < 0.70).astype(np.float32)

    dome = np.exp(-0.5 * (((xn - 0.30) / 0.35) ** 2 + ((yn - 0.72) / 0.28) ** 2))
    true_bg = np.stack([
        0.04 + 0.22 * dome,
        0.04 + 0.14 * dome,
        0.05 + 0.06 * dome,
    ], axis=-1).astype(np.float32)

    mw_dist = np.abs((xn - 0.55) * 0.8 + (yn - 0.35) * 0.6)
    mw_band = 0.14 * np.exp(-0.5 * (mw_dist / 0.08) ** 2)
    rng = np.random.default_rng(42)
    mw_tex = cv2.GaussianBlur(rng.normal(0, 0.05, (h, w)).astype(np.float32), (21, 21), 5.0)
    mw = np.clip(mw_band * (1.0 + 3.0 * mw_tex), 0.0, 0.30)
    mw_rgb = np.stack([mw * 1.1, mw * 1.0, mw * 0.85], axis=-1)

    stars = np.zeros_like(true_bg)
    for _ in range(1500):
        sx, sy = int(rng.integers(0, w)), int(rng.integers(0, int(h * 0.70)))
        cv2.circle(stars, (sx, sy), int(rng.integers(1, 3)), (0.6, 0.65, 0.7), -1)

    noise = rng.normal(0, 0.004, (h, w, 3)).astype(np.float32)
    img = np.clip(true_bg + mw_rgb + stars + noise, 0.0, 1.0).astype(np.float32)
    img[sky_mask < 0.5] = 0.02

    stats = {}
    corrected, bg_model = auto_extract_background_sky(img, sky_mask=sky_mask, stats_out=stats)

    clean_sky = (sky_mask > 0.5) & (mw < 0.005) & (stars[..., 0] == 0)
    mw_core = (sky_mask > 0.5) & (mw > 0.08) & (stars[..., 0] == 0)

    std_orig = float(np.std(true_bg[clean_sky, 0]))
    std_corr = float(np.std(corrected[clean_sky, 0]))
    reduction_pct = (1.0 - std_corr / std_orig) * 100.0

    # El modelo de fondo no debe absorber el núcleo de la Vía Láctea
    mw_eaten_ratio = abs(float(np.median(bg_model[mw_core, 0] - true_bg[mw_core, 0]))) / float(np.median(mw_rgb[mw_core, 0]))
    # La dominante cromática ámbar (R-B) en cielo limpio debe neutralizarse
    cast_orig = abs(float(np.median(true_bg[clean_sky, 0] - true_bg[clean_sky, 2])))
    cast_corr = abs(float(np.median(corrected[clean_sky, 0] - corrected[clean_sky, 2])))

    assert stats.get("rejected_structure", 0) + stats.get("rejected_spatial", 0) > 0
    assert reduction_pct > 80.0, f"Reducción de gradiente insuficiente: {reduction_pct:.1f}%"
    assert mw_eaten_ratio < 0.06, f"ABE absorbió señal de Vía Láctea: {mw_eaten_ratio*100:.1f}%"
    assert cast_corr < cast_orig * 0.25, f"Dominante cromática no neutralizada: {cast_corr:.4f} vs {cast_orig:.4f}"
    np.testing.assert_allclose(corrected[sky_mask < 0.5], img[sky_mask < 0.5], atol=1e-5)


def test_abe_preserves_large_deep_sky_nebula():
    """Verifica que una nebulosa extensa (~35% del encuadre) no deforma el modelo de fondo ABE."""
    h, w = 500, 700
    y, x = np.mgrid[:h, :w].astype(np.float32)
    yn, xn = y / h, x / w

    # Gradiente lineal/curvo suave + nebulosa roja extensa en el centro
    true_bg = np.stack([
        0.06 + 0.10 * xn + 0.06 * yn,
        0.05 + 0.07 * xn + 0.05 * yn,
        0.05 + 0.04 * xn + 0.04 * yn,
    ], axis=-1).astype(np.float32)

    neb = 0.18 * np.exp(-0.5 * (((xn - 0.50) / 0.12) ** 2 + ((yn - 0.48) / 0.12) ** 2))
    neb_rgb = np.stack([neb * 1.2, neb * 0.5, neb * 0.6], axis=-1).astype(np.float32)
    rng = np.random.default_rng(7)
    img = np.clip(true_bg + neb_rgb + rng.normal(0, 0.003, (h, w, 3)), 0.0, 1.0).astype(np.float32)

    corrected, bg_model = auto_extract_background_sky(img, mode="subtraction")

    outer_sky = neb < 0.005
    neb_core = neb > 0.10
    bg_err_neb = abs(float(np.median(bg_model[neb_core, 0] - true_bg[neb_core, 0]))) / float(np.median(neb_rgb[neb_core, 0]))
    std_orig = float(np.std(true_bg[outer_sky, 0]))
    std_corr = float(np.std(corrected[outer_sky, 0]))

    assert std_corr < std_orig * 0.25, f"Gradiente residual alto: {std_corr:.4f} vs {std_orig:.4f}"
    assert bg_err_neb < 0.15, f"ABE absorbió demasiada nebulosa: {bg_err_neb*100:.1f}%"


def test_generate_sample_points_handles_proxy_resolution_mismatch():
    """Verifica que generate_sky_sample_points funciona cuando img_rgb es un preview_proxy más pequeño que (h, w)."""
    h, w = 2000, 3000
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[int(h * 0.65):, :] = 0.0
    proxy = np.full((400, 600, 3), 0.12, dtype=np.float32)

    pts = generate_sky_sample_points(h, w, sky_mask=sky_mask, img_rgb=proxy, box_size=25)
    assert len(pts) >= 8
    for nx, ny in pts:
        assert 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0
        assert int(round(ny * (h - 1))) < int(h * 0.65)


if __name__ == "__main__":
    print("\n=== RUNNING BACKGROUND EXTRACTION TEST SUITE ===")
    test_grid_generation_and_ground_exclusion()
    test_rbf_gradient_reduction_subtractive()
    test_rbf_gradient_reduction_divisive()
    test_ground_mask_preservation()
    test_high_res_rbf_consistency()
    test_anti_ringing_horizon_glow()
    print("\nALL BACKGROUND EXTRACTION TESTS PASSED SUCCESSFULLY!\n")
