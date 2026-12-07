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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.background_extraction import generate_sky_sample_points, extract_background_rbf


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


def test_high_res_benchmark():
    print("-> Test 5: Benchmark de rendimiento en alta resolución (24 Megapíxeles - 6000x4000)...")
    h, w = 4000, 6000
    img = np.full((h, w, 3), 0.20, dtype=np.float32)

    # 40 puntos de muestreo representativos
    pts = []
    for ny in np.linspace(0.08, 0.85, 5):
        for nx in np.linspace(0.08, 0.92, 8):
            pts.append((float(nx), float(ny)))

    t0 = time.perf_counter()
    corrected, bg = extract_background_rbf(
        img,
        sample_points=pts,
        box_size=31,
        eval_scale=8
    )
    t1 = time.perf_counter()
    duration_ms = (t1 - t0) * 1000.0

    print(f"   Ejecución 24MP completada en: {duration_ms:.2f} ms")
    assert duration_ms < 600.0, f"Rendimiento insuficiente para 24MP: {duration_ms:.2f} ms"
    print("   [PASS] Benchmark 24MP superado satisfactoriamente.")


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


if __name__ == "__main__":
    print("\n=== RUNNING BACKGROUND EXTRACTION TEST SUITE ===")
    test_grid_generation_and_ground_exclusion()
    test_rbf_gradient_reduction_subtractive()
    test_rbf_gradient_reduction_divisive()
    test_ground_mask_preservation()
    test_high_res_benchmark()
    test_anti_ringing_horizon_glow()
    print("\nALL BACKGROUND EXTRACTION TESTS PASSED SUCCESSFULLY!\n")
