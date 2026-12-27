# tests/test_fase1_comparison.py
"""Comparative Benchmark & Validation Test for AstroLoom Phase 1 Features.

Compares Current AstroLoom baseline vs Phase 1 enhancements:
1. Registration: Planar Homography alone vs Homography + Non-rigid TPS.
2. Stellar Repair: Clipped stars & Purple halos before vs after unclip/unpurple.
3. Dual-Band Palettes: Contrast & gas unmixing (HOO, SHO, Foraxx).
4. Color Calibration: Naive Average White Balance vs PCC Gaia Theil-Sen.
"""
from __future__ import annotations

import os
import sys
import time
import cv2
import numpy as np

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.stacking import compute_tps_remap_grid
from core.dualband import (
    apply_dualband_palette,
    apply_dualband_pipeline_fused,
    unclip_stars,
    unpurple,
)
from core.pcc import (
    detect_stars_photometry,
    fit_theil_sen_pcc,
    apply_pcc_gains,
)


def test_registration_tps():
    print("\n=======================================================")
    print("  TEST 1: REGISTRO ÓPTICO - HOMOGRAFÍA vs TPS NO RÍGIDO")
    print("=======================================================")
    w, h = 1200, 1200
    np.random.seed(42)

    # 1. Generar campo de 80 estrellas
    n_stars = 80
    xs = np.random.uniform(80, w - 80, n_stars).astype(np.float32)
    ys = np.random.uniform(80, h - 80, n_stars).astype(np.float32)
    ref_pts = np.column_stack([xs, ys])

    # 2. Simular deformación de lente gran angular (14-24mm):
    # Traslación + Rotación + Curvatura de campo radial (k1) + Coma periférico
    cx, cy = w / 2.0, h / 2.0
    r = np.linalg.norm(ref_pts - [cx, cy], axis=1, keepdims=True) / (w / 2.0)
    
    angle = np.radians(2.5)
    rot_mat = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle),  np.cos(angle)]
    ], dtype=np.float32)
    
    transformed = (ref_pts - [cx, cy]) @ rot_mat.T + [cx, cy] + [12.0, -8.0]
    # Coma radial no lineal en esquinas
    k1 = 0.012
    radial_disp = (transformed - [cx, cy]) * (k1 * (r ** 2))
    curr_pts = (transformed + radial_disp).astype(np.float32)

    # 3. Alineación ACTUAL: Homografía RANSAC 3x3
    H_matrix, inliers = cv2.findHomography(curr_pts, ref_pts, cv2.RANSAC, 3.0)
    H_inv = np.linalg.inv(H_matrix)
    ref_hom = np.hstack([ref_pts, np.ones((n_stars, 1), dtype=np.float32)])
    proj_curr_H = (H_inv @ ref_hom.T).T
    proj_curr_H = proj_curr_H[:, :2] / proj_curr_H[:, 2:3]

    res_H = np.linalg.norm(curr_pts - proj_curr_H, axis=1)
    rmse_H_global = float(np.sqrt(np.mean(res_H ** 2)))
    # Error en esquinas (r > 0.70)
    corner_mask = r.ravel() > 0.70
    rmse_H_corners = float(np.sqrt(np.mean(res_H[corner_mask] ** 2)))
    max_H_corners = float(np.max(res_H[corner_mask]))

    # 4. Alineación NUEVA (Fase 1): Homografía + TPS Remap
    t0 = time.perf_counter()
    tps_maps = compute_tps_remap_grid(curr_pts, ref_pts, H_matrix, w, h, grid_size=48)
    t1 = time.perf_counter()
    assert tps_maps is not None, "Error: TPS remap grids failed to compute"

    map_x, map_y = tps_maps
    # Muestrear el mapeo denso en las posiciones de referencia con interpolación continua
    sub_x = ref_pts[:, 0].reshape(1, -1).astype(np.float32)
    sub_y = ref_pts[:, 1].reshape(1, -1).astype(np.float32)
    sx = cv2.remap(map_x, sub_x, sub_y, cv2.INTER_LINEAR).ravel()
    sy = cv2.remap(map_y, sub_x, sub_y, cv2.INTER_LINEAR).ravel()
    tps_sampled_curr = np.column_stack([sx, sy])

    res_TPS = np.linalg.norm(curr_pts - tps_sampled_curr, axis=1)
    rmse_TPS_global = float(np.sqrt(np.mean(res_TPS ** 2)))
    rmse_TPS_corners = float(np.sqrt(np.mean(res_TPS[corner_mask] ** 2)))
    max_TPS_corners = float(np.max(res_TPS[corner_mask]))

    print(f"  Tiempo de cálculo malla TPS (48x48 -> 1200x1200): {(t1 - t0)*1000:.2f} ms")
    print(f"  [ACTUAL - Homografía 3x3]:")
    print(f"    - RMSE Global:   {rmse_H_global:.3f} px")
    print(f"    - RMSE Esquinas: {rmse_H_corners:.3f} px (Máx: {max_H_corners:.3f} px -> Estrellas dobles)")
    print(f"  [FASE 1 - TPS No Rígido]:")
    print(f"    - RMSE Global:   {rmse_TPS_global:.3f} px")
    print(f"    - RMSE Esquinas: {rmse_TPS_corners:.3f} px (Máx: {max_TPS_corners:.3f} px -> Subpíxel preciso)")

    improvement = (rmse_H_corners - rmse_TPS_corners) / rmse_H_corners * 100.0
    print(f"  -> MEJORA EN ESQUINAS: {improvement:.1f}% de reducción de distorsión periférica.")
    assert rmse_TPS_corners < 1.0, f"TPS error too high: {rmse_TPS_corners}"
    assert rmse_TPS_corners < rmse_H_corners * 0.40, "TPS did not significantly improve over Homography"

    # Validar generalización TPS en puntos intermedios (held-out) no usados para el ajuste
    ho_x = np.random.default_rng(7).uniform(120, w - 120, 40).astype(np.float32)
    ho_y = np.random.default_rng(8).uniform(120, h - 120, 40).astype(np.float32)
    ho_ref = np.column_stack([ho_x, ho_y])
    ho_r = np.linalg.norm(ho_ref - [cx, cy], axis=1, keepdims=True) / (w / 2.0)
    ho_t = (ho_ref - [cx, cy]) @ rot_mat.T + [cx, cy] + [12.0, -8.0]
    ho_curr = (ho_t + (ho_t - [cx, cy]) * (k1 * (ho_r ** 2))).astype(np.float32)
    hsx = cv2.remap(map_x, ho_ref[:, 0].reshape(1, -1), ho_ref[:, 1].reshape(1, -1), cv2.INTER_LINEAR).ravel()
    hsy = cv2.remap(map_y, ho_ref[:, 0].reshape(1, -1), ho_ref[:, 1].reshape(1, -1), cv2.INTER_LINEAR).ravel()
    rmse_heldout = float(np.sqrt(np.mean(np.sum((ho_curr - np.column_stack([hsx, hsy])) ** 2, axis=1))))
    assert rmse_heldout < 1.0, f"TPS held-out error too high: {rmse_heldout:.3f} px"
    print("  [OK] Prueba de registro TPS completada exitosamente.")


def test_stellar_repair():
    print("\n=======================================================")
    print("  TEST 2: REPARACIÓN ESTELAR - UNCLIP Y UNPURPLE")
    print("=======================================================")

    patch = np.zeros((100, 100, 3), dtype=np.float32)
    # Fondo neutro tenue
    patch += 0.05

    # 1. Estrella saturada quemada:
    # Centro r<=3 quemado a 1.0 (blanco plano), alas r in [4..7] con color estelar real (naranja/amarillo R=0.7, G=0.5, B=0.2)
    yy, xx = np.ogrid[:100, :100]
    r_sq_star1 = (xx - 30)**2 + (yy - 50)**2
    # Alas
    halo_mask = (r_sq_star1 <= 49) & (r_sq_star1 > 9)
    patch[halo_mask, 0] = 0.70
    patch[halo_mask, 1] = 0.50
    patch[halo_mask, 2] = 0.25
    # Núcleo saturado quemado
    core_mask = r_sq_star1 <= 9
    patch[core_mask] = 1.0  # Plano blanco clipped

    # 2. Estrella con aberración cromática violeta/magenta (R=0.90, G=0.25, B=0.90)
    r_sq_star2 = (xx - 70)**2 + (yy - 50)**2
    fringe_mask = (r_sq_star2 <= 36)
    patch[fringe_mask, 0] = 0.90
    patch[fringe_mask, 1] = 0.25
    patch[fringe_mask, 2] = 0.90

    # 3. Región de nebulosa genuina Ha pura (R=0.60, G=0.08, B=0.08) - No debe ser afectada
    patch[80:95, 10:40, 0] = 0.60
    patch[80:95, 10:40, 1] = 0.08
    patch[80:95, 10:40, 2] = 0.08

    # --- Ejecutar unclip_stars ---
    unclipped = unclip_stars(patch, sat_threshold=0.92, inner_r=3, outer_r=7)
    core_vals_before = patch[50, 30]
    core_vals_after = unclipped[50, 30]
    luma_before = 0.2126 * core_vals_before[0] + 0.7152 * core_vals_before[1] + 0.0722 * core_vals_before[2]
    luma_after = 0.2126 * core_vals_after[0] + 0.7152 * core_vals_after[1] + 0.0722 * core_vals_after[2]

    print(f"  [UNCLIP - Núcleo saturado]:")
    print(f"    - Antes: R={core_vals_before[0]:.2f}, G={core_vals_before[1]:.2f}, B={core_vals_before[2]:.2f} (Blanco plano saturado)")
    print(f"    - Después: R={core_vals_after[0]:.2f}, G={core_vals_after[1]:.2f}, B={core_vals_after[2]:.2f} (Color físico recuperado)")
    print(f"    - Conservación de Luminancia: {luma_before:.4f} -> {luma_after:.4f} (Delta={abs(luma_before - luma_after):.4f})")
    assert core_vals_after[0] > core_vals_after[1] > core_vals_after[2], "Color hierarchy was not restored"
    assert abs(luma_before - luma_after) < 0.02, "Luminance not preserved"

    # --- Ejecutar unpurple ---
    unpurpled = unpurple(patch, amount=1.0, protect_ha=True)
    fringe_before = patch[50, 70]
    fringe_after = unpurpled[50, 70]
    nebula_before = patch[85, 20]
    nebula_after = unpurpled[85, 20]

    print(f"  [UNPURPLE - Aberración cromática magenta]:")
    print(f"    - Halo Magenta Antes:   R={fringe_before[0]:.2f}, G={fringe_before[1]:.2f}, B={fringe_before[2]:.2f}")
    print(f"    - Halo Magenta Después: R={fringe_after[0]:.2f}, G={fringe_after[1]:.2f}, B={fringe_after[2]:.2f} (Fringe suprimido)")
    print(f"    - Nebulosa Ha Antes:    R={nebula_before[0]:.2f}, G={nebula_before[1]:.2f}, B={nebula_before[2]:.2f}")
    print(f"    - Nebulosa Ha Después:  R={nebula_after[0]:.2f}, G={nebula_after[1]:.2f}, B={nebula_after[2]:.2f} (Ha 100% Protegido)")

    assert fringe_after[2] < fringe_before[2] * 0.40, "Purple fringe was not suppressed"
    assert np.allclose(nebula_before, nebula_after, atol=0.01), "Ha nebula was altered by unpurple!"
    print("  [OK] Prueba de reparación estelar completada exitosamente.")


def test_dualband_palettes():
    print("\n=======================================================")
    print("  TEST 3: PALETAS OSC DUAL-BAND (HOO, SHO, FORAXX, CANNISTRA)")
    print("=======================================================")
    img = np.zeros((100, 100, 3), dtype=np.float32)
    img += 0.02  # fondo

    # Componente Ha pura en [20:38, 20:38] (en rojo)
    img[20:60, 20:60, 0] += 0.70
    # Componente OIII pura en [62:80, 62:80] (en verde y azul)
    img[40:80, 40:80, 1] += 0.50
    img[40:80, 40:80, 2] += 0.50

    # NONE debe devolver entrada sin alterar
    none_out = apply_dualband_palette(img, palette="NONE", boost_oiii=1.5)
    assert np.array_equal(none_out, img)

    hoo = apply_dualband_palette(img, palette="HOO", boost_oiii=1.0)
    hoo_boost = apply_dualband_palette(img, palette="HOO", boost_oiii=2.0)
    sho = apply_dualband_palette(img, palette="SHO", boost_oiii=1.0)
    foraxx = apply_dualband_palette(img, palette="Foraxx", boost_oiii=1.0)
    cannistra = apply_dualband_palette(img, palette="Cannistra", boost_oiii=1.0)

    # Semántica física: zona Ha pura -> R > B; zona OIII pura -> G y B > R en HOO
    ha_patch = hoo[25:35, 25:35]
    oiii_patch = hoo[65:75, 65:75]
    assert np.mean(ha_patch[..., 0]) > np.mean(ha_patch[..., 2]) + 0.3
    assert np.mean(oiii_patch[..., 2]) > np.mean(oiii_patch[..., 0]) + 0.2
    assert np.mean(hoo_boost[65:75, 65:75, 2]) > np.mean(oiii_patch[..., 2])

    for name, out in [("SHO", sho), ("Foraxx", foraxx), ("Cannistra", cannistra)]:
        assert out.shape == img.shape and np.all(np.isfinite(out))
        assert not np.array_equal(hoo, out), f"HOO and {name} should differ"
    assert not np.array_equal(sho, cannistra)

    # Pipeline fusionado: paleta HOO con boost OIII y etapa unpurple con paleta NONE
    img_fused = img.copy()
    img_fused[80:92, 10:22] = [0.65, 0.10, 0.70]  # halo magenta fuera de nebulosa Ha
    fused_hoo = apply_dualband_pipeline_fused(
        img_fused, palette="HOO", boost_oiii=1.5, unclip_amount=0.0, unpurple_amount=0.0
    )
    assert fused_hoo.shape == img.shape
    assert float(np.mean(fused_hoo[65:75, 65:75, 2])) > float(np.mean(oiii_patch[..., 2]))

    fused_plain = apply_dualband_pipeline_fused(
        img_fused, palette="NONE", boost_oiii=1.0, unclip_amount=0.0, unpurple_amount=0.0
    )
    fused_unpurple = apply_dualband_pipeline_fused(
        img_fused, palette="NONE", boost_oiii=1.0, unclip_amount=0.0, unpurple_amount=0.8
    )
    assert float(np.mean(fused_unpurple[82:90, 12:20, 2])) < float(np.mean(fused_plain[82:90, 12:20, 2]))
    print("  [OK] Prueba de paletas dual-band completada exitosamente.")


def test_pcc_calibration():
    print("\n=======================================================")
    print("  TEST 4: CALIBRACIÓN FOTOMÉTRICA (PCC) vs WB PROMEDIO")
    print("=======================================================")
    img = np.zeros((400, 400, 3), dtype=np.float32)
    img += 0.05 # fondo neutro

    # Crear una población estelar asimétrica:
    # 70% gigantes rojas (BP - RP in [1.2, 1.6]), 30% tipo solar (BP - RP in [0.6, 0.9])
    # Con ganancia instrumental real del sensor: Rojo sensible (x1.25), Azul atenuado (x0.80)
    gain_sensor_r = 1.25
    gain_sensor_b = 0.80

    np.random.seed(123)
    stars_coords = []
    bp_rp_list = []

    for i in range(50):
        sx = int(np.random.uniform(25, 375))
        sy = int(np.random.uniform(25, 375))
        is_red = (i < 35) # 70% rojas
        bp_rp = float(np.random.uniform(1.25, 1.65)) if is_red else float(np.random.uniform(0.65, 0.90))
        bp_rp_list.append(bp_rp)
        stars_coords.append((sx, sy))

        base_g = float(np.random.uniform(0.20, 0.45))
        intrin_log_rg = 0.50 * (bp_rp - 0.82)
        intrin_log_bg = -0.40 * (bp_rp - 0.82)

        flux_r = base_g * (10.0 ** intrin_log_rg) * gain_sensor_r
        flux_g = base_g
        flux_b = base_g * (10.0 ** intrin_log_bg) * gain_sensor_b

        # Dibujar estrella con PSF Gaussiana
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                dist_sq = dx**2 + dy**2
                w_psf = np.exp(-dist_sq / 3.0)
                img[sy + dy, sx + dx, 0] += flux_r * w_psf
                img[sy + dy, sx + dx, 1] += flux_g * w_psf
                img[sy + dy, sx + dx, 2] += flux_b * w_psf

    stars_phot = detect_stars_photometry(img, max_stars=50)
    print(f"  - Estrellas válidas detectadas con fotometría de apertura: {len(stars_phot)}")

    # Emparejar cada estrella detectada con su catálogo sintético por proximidad
    catalog_bp_rp = []
    for s in stars_phot:
        dists = [np.hypot(s["x"] - cx, s["y"] - cy) for cx, cy in stars_coords]
        best_idx = int(np.argmin(dists))
        catalog_bp_rp.append(bp_rp_list[best_idx])
    catalog_bp_rp = np.array(catalog_bp_rp)

    # 1. Balance de blancos ingenuo (Promedio estelar)
    avg_r = np.mean([s["flux_r"] for s in stars_phot])
    avg_g = np.mean([s["flux_g"] for s in stars_phot])
    avg_b = np.mean([s["flux_b"] for s in stars_phot])
    wb_naive_kr = avg_g / avg_r
    wb_naive_kb = avg_g / avg_b

    # 2. Calibración Fotométrica Real PCC (Theil-Sen anclado a G2V = 0.82)
    pcc_kr, pcc_kg, pcc_kb = fit_theil_sen_pcc(stars_phot, catalog_bp_rp)

    print(f"  [BALANCE DE BLANCOS INGENUO (Promedio estelar)]:")
    print(f"    - Factor R: {wb_naive_kr:.3f} | Factor B: {wb_naive_kb:.3f}")
    print(f"    - Diagnóstico: Engañado por el exceso de gigantes rojas (aplica tinte azul falso).")

    print(f"  [CALIBRACIÓN FOTOMÉTRICA PCC (Theil-Sen Gaia G2V)]:")
    print(f"    - Factor R: {pcc_kr:.3f} (Esperado ideal: {1.0 / gain_sensor_r:.3f})")
    print(f"    - Factor B: {pcc_kb:.3f} (Esperado ideal: {1.0 / gain_sensor_b:.3f})")

    # Evaluar error fotométrico sobre una estrella solar pura (G2V: BP - RP = 0.82)
    solar_flux_r = 1.0 * gain_sensor_r
    solar_flux_g = 1.0
    solar_flux_b = 1.0 * gain_sensor_b

    naive_solar_r = solar_flux_r * wb_naive_kr
    naive_solar_b = solar_flux_b * wb_naive_kb
    error_naive = abs(naive_solar_r - 1.0) + abs(naive_solar_b - 1.0)

    pcc_solar_r = solar_flux_r * pcc_kr
    pcc_solar_b = solar_flux_b * pcc_kb
    error_pcc = abs(pcc_solar_r - 1.0) + abs(pcc_solar_b - 1.0)

    print(f"  Error cromático estrella Solar G2V:")
    print(f"    - Con WB promedio: {error_naive*100:.1f}% de desviación física")
    print(f"    - Con PCC Gaia:    {error_pcc*100:.1f}% de desviación física")

    assert error_pcc < 0.10, f"PCC error too high: {error_pcc}"
    assert error_pcc < error_naive * 0.35, "PCC did not vastly outperform naive WB on asymmetric field"

    # Aplicar ganancias reales PCC y verificar conservación de fondo neutro + corrección de sesgo R/B
    calibrated = apply_pcc_gains(img, pcc_kr, pcc_kb, preserve_neutral_bg=True)
    assert calibrated.shape == img.shape
    bg_med = np.median(calibrated, axis=(0, 1))
    assert np.allclose(bg_med, 0.05, atol=0.015), f"Fondo neutro desplazado: {bg_med}"

    # Fallback sin catálogo externo (bp_rp_catalog=None) debe devolver ganancias finitas positivas y kg=1.0
    fb_kr, fb_kg, fb_kb = fit_theil_sen_pcc(stars_phot, bp_rp_catalog=None)
    assert np.isfinite(fb_kr) and np.isfinite(fb_kb)
    assert fb_kg == 1.0 and fb_kr > 0.0 and fb_kb > 0.0
    print("  [OK] Prueba de calibración fotométrica PCC completada exitosamente.")


if __name__ == "__main__":
    t_start = time.perf_counter()
    test_registration_tps()
    test_stellar_repair()
    test_dualband_palettes()
    test_pcc_calibration()
    t_total = time.perf_counter() - t_start
    print("\n" + "=" * 55)
    print(f"  TODAS LAS PRUEBAS DE LA FASE 1 SUPERADAS EN {t_total:.2f} s")
    print("=" * 55 + "\n")
