"""Pruebas unitarias y de integración para el pipeline de reflejos de estrellas en agua (3.ª región)."""
from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.project_manager import ProjectManager
from core.stacking import (
    _is_sane_homography,
    compose_three_region_with_anti_ghosting,
    detect_reflection_stars,
    estimate_mirror_homography_prior,
)
from tests.conftest import close_widget


def _build_synthetic_water_scene(
    tmp_path,
    n_frames: int = 5,
    width: int = 420,
    height: int = 320,
):
    """Genera una secuencia sintética TIFF float32 con cielo móvil, roca fija y reflejo en agua."""
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    horizon_y = height * 0.45
    waterline_y = height * 0.50

    sky_mask = (yy < horizon_y).astype(np.float32)
    rock = (((xx - width * 0.45) / 28.0) ** 2 + ((yy - height * 0.72) / 16.0) ** 2) < 1.0
    refl_mask = np.where((yy >= waterline_y) & (~rock), 1.0, 0.0).astype(np.float32)

    # Estrellas en cielo (se reflejan en el agua con traslación/rotación especular)
    n_stars = 75
    star_xy = np.column_stack([
        rng.uniform(20, width - 20, size=n_stars),
        rng.uniform(14, horizon_y - 16, size=n_stars),
    ]).astype(np.float32)
    star_flux = rng.uniform(0.35, 0.95, size=n_stars).astype(np.float32)

    pole = (width * 0.25, -40.0)
    dtheta = math.radians(1.1)

    paths = []
    for i in range(n_frames):
        th = i * dtheta
        c, s = math.cos(th), math.sin(th)
        sky = np.full((height, width, 3), np.array([0.04, 0.05, 0.08], dtype=np.float32), dtype=np.float32)
        for sx0, sy0, fl in zip(star_xy[:, 0], star_xy[:, 1], star_flux):
            dx, dy = sx0 - pole[0], sy0 - pole[1]
            sx = pole[0] + dx * c - dy * s
            sy = pole[1] + dx * s + dy * c
            ix, iy = int(round(sx)), int(round(sy))
            x0, x1 = max(0, ix - 3), min(width, ix + 4)
            y0, y1 = max(0, iy - 3), min(height, iy + 4)
            if x0 < x1 and y0 < y1:
                psf = np.exp(-0.5 * ((xx[y0:y1, x0:x1] - sx) ** 2 + (yy[y0:y1, x0:x1] - sy) ** 2) / 1.0)
                sky[y0:y1, x0:x1] += psf[..., None] * fl

        # Reflejo especular alrededor de waterline_y con leve suavizado de agua y atenuación 0.5x
        map_x = xx
        map_y = (2.0 * waterline_y - yy).astype(np.float32)
        water = cv2.remap(sky, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        water = cv2.GaussianBlur(water, (3, 3), sigmaX=0.5, sigmaY=0.8) * 0.55

        gnd = np.full((height, width, 3), np.array([0.05, 0.045, 0.04], dtype=np.float32), dtype=np.float32)
        gnd[rock] = np.array([0.10, 0.08, 0.07], dtype=np.float32)

        frame = (
            sky * sky_mask[..., None]
            + water * refl_mask[..., None]
            + gnd * (1.0 - sky_mask - refl_mask)[..., None]
        )
        frame += rng.normal(0.0, 0.008, size=frame.shape).astype(np.float32)
        frame = np.clip(frame, 0.0, 1.0).astype(np.float32)

        p = str(tmp_path / f"frame_{i:02d}.tif")
        tifffile.imwrite(p, frame, photometric="rgb")
        paths.append(p)

    return paths, sky_mask, refl_mask, rock


def test_reflection_star_detector_and_geometry_helpers():
    rng = np.random.default_rng(7)
    h, w = 240, 320
    img = rng.normal(0.05, 0.006, size=(h, w, 3)).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[100:220, 20:300] = 1.0

    # Sin estrellas: no debe saturar con ruido
    pts_empty, _ = detect_reflection_stars(np.clip(img, 0.0, 1.0), mask)
    assert len(pts_empty) == 0, f"Falsas estrellas en ruido puro: {len(pts_empty)}"

    # Inyectar 20 estrellas tenues reflejadas
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for sx, sy in zip(np.linspace(45, 275, 20), np.linspace(120, 200, 20)):
        psf = np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / 1.2)
        img += psf[..., None] * 0.14

    pts, fluxes = detect_reflection_stars(np.clip(img, 0.0, 1.0), mask)
    assert len(pts) >= 16
    assert len(fluxes) == len(pts)

    # Prior especular invierte desplazamiento vertical dy
    H_sky = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    H_prior = estimate_mirror_homography_prior(H_sky, mask)
    assert H_prior is not None
    assert H_prior[0, 2] == pytest.approx(8.0, abs=1e-4)
    assert H_prior[1, 2] == pytest.approx(-5.0, abs=1e-4)

    assert _is_sane_homography(H_prior)
    assert not _is_sane_homography(np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32))
    assert not _is_sane_homography(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 0.0, 1.0]], dtype=np.float32))


def test_compose_three_region_preserves_obstacles():
    h, w = 120, 160
    sky = np.full((h, w, 3), [0.1, 0.2, 0.5], dtype=np.float32)
    gnd = np.full((h, w, 3), [0.4, 0.25, 0.15], dtype=np.float32)
    refl = np.full((h, w, 3), [0.05, 0.35, 0.45], dtype=np.float32)

    sky_m = np.zeros((h, w), dtype=np.float32)
    sky_m[:45, :] = 1.0
    refl_m = np.zeros((h, w), dtype=np.float32)
    refl_m[55:, :] = 1.0
    # Roca fija dentro del agua (excluida de refl_m)
    refl_m[75:95, 70:90] = 0.0

    out = compose_three_region_with_anti_ghosting(
        sky_stacked=sky,
        ground_layer=gnd,
        sky_mask=sky_m,
        refl_stacked=refl,
        refl_mask=refl_m,
        enable_anti_ghosting=True,
        boundary_radius=8,
    )
    assert out.shape == (h, w, 3)
    # Cielo conserva cielo, roca conserva suelo, agua conserva reflejo
    assert np.allclose(out[20, 80], sky[20, 80], atol=0.02)
    assert np.allclose(out[85, 80], gnd[85, 80], atol=0.02)
    assert np.allclose(out[105, 20], refl[105, 20], atol=0.02)


def test_stacking_worker_three_region_water_reflection_end_to_end(tmp_path, qapp):
    from gui.worker import StackingWorker

    paths, sky_mask, refl_mask, rock = _build_synthetic_water_scene(tmp_path)
    out_2reg = str(tmp_path / "out_2reg.tiff")
    out_3reg = str(tmp_path / "out_3reg.tiff")

    base_cfg = {
        "lights": paths,
        "reference_frame": paths[0],
        "darks": [],
        "flats": [],
        "bias": [],
        "mask": sky_mask,
        "mode": "fixed_tripod",
        "ground_mode": "dual",
        "ground_algorithm": "kappa_sigma",
        "kappa": 2.2,
        "linear_fit": True,
        "weighted_stacking": False,
        "lp_method": "standard",
        "lp_strength": 0.0,
        "anti_ghosting": True,
        "anti_ghosting_radius": 10,
        "anti_ghosting_sensitivity": 0.5,
        "use_gpu": False,
        "storage_strategy": "ram",
        "cpu_workers": 2,
    }

    w2 = StackingWorker({**base_cfg, "output_path": out_2reg, "enable_reflection": False})
    w2.run()
    assert os.path.exists(out_2reg)

    w3 = StackingWorker({
        **base_cfg,
        "output_path": out_3reg,
        "reflection_mask": refl_mask,
        "enable_reflection": True,
    })
    w3.run()
    assert os.path.exists(out_3reg)

    img2 = tifffile.imread(out_2reg)
    img3 = tifffile.imread(out_3reg)
    assert img3.dtype == np.float32
    assert img3.shape == img2.shape

    # En la zona del lago (sin roca), las estrellas reflejadas deben quedar mucho más contrastadas/nítidas en 3 regiones
    water_roi = refl_mask > 0.8
    g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)[water_roi]
    g3 = cv2.cvtColor(img3, cv2.COLOR_RGB2GRAY)[water_roi]
    contrast2 = float(np.percentile(g2, 99.5) - np.percentile(g2, 50.0))
    contrast3 = float(np.percentile(g3, 99.5) - np.percentile(g3, 50.0))
    assert contrast3 > contrast2 * 1.4

    # La roca fija dentro del agua debe conservarse sin artefactos de reflejo
    rock_diff = float(np.mean(np.abs(img3[rock] - img2[rock])))
    assert rock_diff < 0.02


def test_project_manager_reflection_mask_roundtrip(tmp_path):
    sky_mask = np.zeros((64, 80), dtype=np.float32)
    sky_mask[:24, :] = 1.0
    refl_mask = np.zeros((64, 80), dtype=np.float32)
    refl_mask[36:, 10:70] = 0.75

    proj_path = str(tmp_path / "lago.stackloom")
    mgr = ProjectManager()
    mgr.data["parameters"]["enable_reflection"] = True
    assert mgr.save(proj_path, mask_array=sky_mask, reflection_mask_array=refl_mask)

    mgr2 = ProjectManager()
    data, loaded_sky = mgr2.load(proj_path)
    loaded_refl = mgr2.loaded_reflection_mask
    assert data["parameters"]["enable_reflection"] is True
    assert loaded_sky is not None and np.allclose(loaded_sky, sky_mask, atol=1e-4)
    assert loaded_refl is not None and np.allclose(loaded_refl, refl_mask, atol=1e-4)

    # Retrocompatibilidad sin máscara de reflejo
    legacy_path = str(tmp_path / "sin_reflejo.stackloom")
    mgr3 = ProjectManager()
    assert mgr3.save(legacy_path, mask_array=sky_mask)
    _, loaded_sky2 = mgr3.load(legacy_path)
    assert loaded_sky2 is not None
    assert mgr3.loaded_reflection_mask is None


def test_stacker_tab_reflection_mask_ui_and_canvas(qapp):
    from gui.tab_stacker import StackerTab

    tab = StackerTab()
    try:
        img = np.full((80, 100, 3), 0.1, dtype=np.float32)
        tab.canvas.load_image(img)

        sky = np.zeros((80, 100), dtype=np.float32)
        sky[:30, :] = 1.0
        tab.computed_mask = sky

        assert not tab.chk_enable_reflection.isChecked()
        assert not tab.box_reflection_target.isVisibleTo(tab)

        tab.chk_enable_reflection.setChecked(True)
        tab.rb_target_reflection.setChecked(True)
        assert tab._is_editing_reflection()
        assert tab.canvas.scribble_palette == "reflection"
        assert tab.rb_sky.text() == "Agua (Cian)"
        assert tab.rb_ground.text() == "Excluir / Orilla (Magenta)"
        assert tab.btn_tb_brush_sky.text() == "● Agua"
        assert tab.btn_tb_brush_gnd.text() == "● Orilla"
        assert tab.btn_refine.text() == "Refinar Reflejo"
        assert tab.btn_direct_brush.text() == "Aplicar al Reflejo"
        assert tab.btn_clear_m.text() == "Limpiar Reflejo"
        assert tab.btn_expand_gnd.text() == "Contraer Agua (-2px)"
        assert tab.btn_shrink_gnd.text() == "Expandir Agua (+2px)"

        # Pintar un trazo cian (agua) y uno magenta (excluir) usando la paleta del canvas
        from PySide6.QtGui import QColor, QPainter, QPen
        tab.canvas._ensure_scribble_pixmap()
        p = QPainter(tab.canvas.scribble_pixmap)
        p.setPen(QPen(QColor(25, 215, 245, 220), 10))  # Cian -> clase 2
        p.drawLine(20, 60, 80, 60)
        p.setPen(QPen(QColor(235, 45, 200, 220), 8))   # Magenta -> clase 1
        p.drawLine(40, 72, 60, 72)
        p.end()

        scrib = tab.canvas.get_scribbles_matrix()
        assert int(scrib[60, 50]) == 2
        assert int(scrib[72, 50]) == 1

        tab.apply_direct_brush()
        assert tab.reflection_mask is not None
        assert float(tab.reflection_mask[60, 50]) > 0.5
        assert float(tab.reflection_mask[72, 50]) < 0.1
        # La máscara de reflejo nunca debe solapar con el cielo
        assert float(np.max(tab.reflection_mask[:28, :])) < 0.05

        # Verificar overlay cyan y modo bicolor combinado
        tab.canvas.set_refined_mask(tab.reflection_mask, mode="cyan")
        assert tab.canvas._mask_overlay_buf is not None
        assert int(tab.canvas._mask_overlay_buf[60, 50, 2]) > 200  # canal azul alto (cian)

        tab.rb_target_horizon.setChecked(True)
        assert not tab._is_editing_reflection()
        assert tab.canvas.scribble_palette == "horizon"
        assert tab.rb_sky.text() == "Cielo (Verde)"
        assert tab.rb_ground.text() == "Suelo (Rojo)"
        assert tab.btn_clear_m.text() == "Limpiar"

        # En Star Tracker se deshabilitan controles de reflejo
        tab.combo_mode.setCurrentIndex(1)
        assert not tab.box_reflection_controls.isEnabled()
        tab.combo_mode.setCurrentIndex(0)
        assert tab.box_reflection_controls.isEnabled()
    finally:
        close_widget(tab, qapp)
