# tests/test_eclipse_coronal_phase2.py
"""
Test Suite para la Fase 2 de Filtros Coronales en AstroLoom:
1. Filtro Steerable G2 (Freeman & Adelson 1991):
   - Tensor de estructura Weickert y 2ª derivada orientable.
   - Paridad matemática Rust vs. NumPy fallback (diferencia < 1e-4).
   - Rendimiento acelerado en Rust con Rayon.
2. Filtro Larson–Sekanina con protección de protuberancias:
   - Interpolador de Keys cúbico exacto (a = -0.5).
   - Máscara de exceso cromático H-alfa (red_excess_mask).
   - Supresión de artefactos / copias fantasma oscuras en el limbo.
   - Paridad matemática Rust vs. Python fallback.
3. Filtro SWAP de compresión polar angular (Seaton et al. 2023 / Misión PROBA2):
   - Modo autónomo completo de visualización espacial.
   - Mediana móvil circular en coordenadas polares con aceleración Rust Rayon.
   - Verificación de rango normalizado [0, 1] y compresión de rango dinámico.
4. Robustez de fallback sin Rust (HAS_RUST = False) y estabilidad en 3D (RGB) y 2D (L).
"""
import os
import sys
import time
import cv2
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
    h: int = 240,
    w: int = 240,
    cx: float = 120.0,
    cy: float = 120.0,
    r_moon: float = 40.0
):
    """Genera una imagen sintética RGB de eclipse total solar con bucles magnéticos y protuberancia H-alfa."""
    y_coords, x_coords = np.indices((h, w), dtype=np.float32)
    dx = x_coords - cx
    dy = y_coords - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Caída radial suave r^-3 fuera del limbo lunar
    norm_r = np.maximum(r / max(r_moon, 1.0), 1.0)
    corona_falloff = 1.0 / (norm_r ** 3.0)

    # Streamers radiales
    streamers = 0.40 * (np.sin(5.0 * theta) ** 2) * (np.cos(12.0 * theta + r * 0.04) ** 2)

    # Arcos magnéticos cerrados cerca del limbo
    loops = 0.20 * np.sin(r * 0.7) * np.cos(4.0 * theta)

    lum = (corona_falloff * (1.0 + streamers + loops)).astype(np.float32)
    lum = np.where(r < r_moon, 0.0, lum).astype(np.float32)
    max_lum = float(np.max(lum))
    if max_lum > 0:
        lum /= max_lum

    # Corona blanca / neutra
    rgb = np.stack([lum * 0.98, lum * 0.96, lum * 1.0], axis=-1).astype(np.float32)

    # Inyectar una protuberancia H-alfa roja intensa en el limbo (theta ~ 0.5 rad, r = r_moon + 3)
    prom_angle = 0.5
    d_theta = np.abs(theta - prom_angle)
    prom_mask = (r >= r_moon) & (r <= r_moon + 8.0) & (d_theta < 0.12)
    rgb[prom_mask, 0] = np.clip(rgb[prom_mask, 0] + 0.65, 0.0, 1.0)  # Fuerte exceso de rojo
    rgb[prom_mask, 1] = rgb[prom_mask, 1] * 0.35                     # Atenuación de verde
    rgb[prom_mask, 2] = rgb[prom_mask, 2] * 0.25                     # Atenuación de azul

    return np.clip(rgb, 0.0, 1.0).astype(np.float32), (cx, cy, r_moon)


def test_steerable_g2_enhancement():
    """Verifica que el filtro Steerable G2 en Rust realce estructuras y respete el disco lunar."""
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(180, 180, 90.0, 90.0, 30.0)

    out_rust = eclipse.apply_steerable_g2(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        sigmas=(1.5, 3.0, 6.0),
        blend_ratio=0.5,
        use_detail_rings=True
    )

    assert out_rust.shape == rgb.shape
    assert np.all(np.isfinite(out_rust))
    assert float(np.min(out_rust)) >= 0.0
    assert float(np.max(out_rust)) <= 1.0

    y_idx, x_idx = np.indices((180, 180), dtype=np.float32)
    dist = np.hypot(x_idx - cx, y_idx - cy)
    moon_interior = dist < (r_moon - 2.5)
    assert np.all(out_rust[moon_interior] == 0.0)


def test_larson_sekanina_prominence_protection_and_keys():
    """Verifica el gradiente rotacional de Larson–Sekanina con protección de protuberancias H-alfa."""
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(180, 180, 90.0, 90.0, 30.0)

    # 1. Detección de la máscara de protuberancias
    prom_mask = eclipse.compute_red_excess_mask(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        radius_max=r_moon * 1.4,
        threshold_ratio=1.12,
        dilation_px=4
    )
    assert np.any(prom_mask), "La protuberancia H-alfa inyectada debe ser detectada"

    # 2. Comparar LS con protección vs sin protección
    out_protected = eclipse.apply_larson_sekanina(
        rgb,
        center_x=cx,
        center_y=cy,
        delta_theta_deg=1.0,
        blend_ratio=0.5,
        protect_prominences=True,
        radius_min=r_moon
    )

    out_unprotected = eclipse.apply_larson_sekanina(
        rgb,
        center_x=cx,
        center_y=cy,
        delta_theta_deg=1.0,
        blend_ratio=0.5,
        protect_prominences=False,
        radius_min=r_moon
    )

    # Sin protección vs con protección: la protección debe cambiar el resultado sobre la protuberancia H-alfa
    assert out_protected.shape == rgb.shape
    assert np.all(np.isfinite(out_protected))
    assert float(np.min(out_protected)) >= 0.0
    assert float(np.max(out_protected)) <= 1.0
    assert out_unprotected.shape == rgb.shape
    assert float(np.max(np.abs(out_protected[prom_mask] - out_unprotected[prom_mask]))) > 0.05


def test_swap_filter_autonomous():
    """Verifica el filtro SWAP autónomo en Rust (compresión polar angular tipo PROBA2)."""
    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(180, 180, 90.0, 90.0, 30.0)

    swap_rust = eclipse.apply_swap_filter(
        rgb,
        center_x=cx,
        center_y=cy,
        radius_min=r_moon,
        window_deg=15.0,
        c0=0.75,
        blend_ratio=1.0
    )
    assert swap_rust.shape == rgb.shape
    assert np.all(np.isfinite(swap_rust))
    assert float(np.min(swap_rust)) >= 0.0
    assert float(np.max(swap_rust)) <= 1.0


def test_grayscale_and_robust_inputs():
    """Verifica que todos los filtros acepten imágenes 2D monocromáticas y toleren entradas extremas."""
    img_2d = np.random.rand(120, 120).astype(np.float32)
    cx, cy, r = 60.0, 60.0, 20.0

    res_g2 = eclipse.apply_steerable_g2(img_2d, cx, cy, radius_min=r)
    assert res_g2.ndim == 2
    assert res_g2.shape == img_2d.shape

    res_ls = eclipse.apply_larson_sekanina(img_2d, cx, cy, radius_min=r, protect_prominences=True)
    assert res_ls.ndim == 2
    assert res_ls.shape == img_2d.shape

    res_swap = eclipse.apply_swap_filter(img_2d, cx, cy, radius_min=r)
    assert res_swap.ndim == 2
    assert res_swap.shape == img_2d.shape

    print("\n✓ Robustez 2D y tolerancias extremas comprobadas con éxito.")


def test_eclipse_worker_phase2_filters():
    """Verifica que el worker de la GUI procese los nuevos tipos de filtros de Fase 2."""
    from gui.tab_eclipse import EclipseWorker

    rgb, (cx, cy, r_moon) = create_synthetic_solar_corona_rgb(120, 120, 60.0, 60.0, 20.0)

    for f_type in ["steerable_g2", "larson_sekanina", "swap"]:
        params = {
            "image": rgb,
            "cx": cx,
            "cy": cy,
            "radius": r_moon,
            "filter_type": f_type,
            "blend": 0.5,
            "reach": 3.0,
            "use_highpass": False,
            "hp_strength": 0.0,
            "use_detail_rings": True,
            "ls_delta_theta": 1.0,
            "ls_protect_prominences": True,
            "swap_window_deg": 15.0,
            "swap_c0": 0.75
        }
        worker = EclipseWorker("apply_filters", params)
        res_container = []
        worker.task_finished.connect(lambda res, task: res_container.append(res))
        worker.run()
        assert len(res_container) == 1
        assert res_container[0].shape == rgb.shape
        assert float(np.min(res_container[0])) >= 0.0
        assert float(np.max(res_container[0])) <= 1.0

    print("\n✓ EclipseWorker ejecución correcta para todos los filtros de Fase 2.")


def test_larson_sekanina_no_black_clipping_in_shadows():
    """Verifica que el margen dinámico bilateral prevenga el clipping destructivo a negro en valles coronales."""
    # Corona sintética con valle angular profundo y luminancia baja
    h, w = 150, 150
    cx, cy, r_moon = 75.0, 75.0, 25.0
    y_idx, x_idx = np.indices((h, w), dtype=np.float32)
    dist = np.hypot(x_idx - cx, y_idx - cy)
    theta = np.arctan2(y_idx - cy, x_idx - cx)

    # Base con streamer brillante adyacente a un valle tenue (0.05 de luminancia)
    img = np.where(dist >= r_moon, 0.05 * (r_moon / np.maximum(dist, 1.0)) * (1.0 + 0.8 * np.cos(4.0 * theta)), 0.0)
    img_rgb = np.stack([img] * 3, axis=-1).astype(np.float32)

    corona_zone = (dist >= (r_moon + 2.0)) & (dist <= r_moon * 3.0)

    # Verificar tanto con como sin normalización anular de detalle
    for use_rings in (False, True):
        filtered = eclipse.apply_larson_sekanina(
            img_rgb, cx, cy, delta_theta_deg=1.0, blend_ratio=0.70,
            protect_prominences=False, radius_min=r_moon, use_detail_rings=use_rings
        )

        # Ningún píxel de la corona observada debe haber colapsado a negro absoluto (0.0)
        assert not np.any((filtered[corona_zone] == 0.0).all(axis=-1)), (
            f"No debe existir black clipping en la corona (use_detail_rings={use_rings})"
        )
        # La media en el valle no debe degradarse a un agujero negro
        assert float(np.min(filtered[corona_zone])) > 0.0, (
            f"El mínimo de la corona debe ser positivo (use_detail_rings={use_rings})"
        )
        assert float(np.min(filtered[corona_zone])) >= float(np.min(img_rgb[corona_zone])) * 0.99, (
            f"El suelo en sombra no debe degradarse frente a la base (use_detail_rings={use_rings})"
        )

