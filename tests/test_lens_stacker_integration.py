"""Tests de integración para Etapa 3: Stacker, bloqueo de Master Flat, máscara y trazabilidad."""

from pathlib import Path

import numpy as np
import pytest

from core.lens_profiles import (
    LensCorrectionProfile,
    apply_lens_correction_to_frame,
    apply_lens_correction_to_mask,
    get_or_build_lens_grid,
    lens_config_signature,
    profile_to_grid_config,
)
from core.project_io import load_devloom_project, save_devloom_project
from core.project_manager import ProjectManager
from core.stacking import calibrate_light


def _sample_profile() -> LensCorrectionProfile:
    return LensCorrectionProfile(
        source="lcp_local",
        lens_name="Irix 21 mm f/1.4",
        focal_length_mm=21.0,
        aperture_f=2.0,
        focus_distance_m=10000.0,
        focal_length_norm_x=0.62,
        focal_length_norm_y=0.62,
        k1=-0.068,
        k2=0.045,
        tca_red=(-0.0007, 0.0003, 0.0),
        tca_blue=(0.0012, -0.0008, 0.0),
        vignette_coeffs=(-0.45, 0.10, 0.0),
    )


def test_master_flat_forces_profile_vignette_off():
    prof = _sample_profile()

    cfg_with_flat = profile_to_grid_config(prof, has_master_flat=True, apply_vignette=True)
    assert cfg_with_flat["apply_vignette"] is False

    cfg_no_flat = profile_to_grid_config(prof, has_master_flat=False, apply_vignette=True)
    assert cfg_no_flat["apply_vignette"] is True


def test_calibrate_flat_then_lens_correction_no_overcorrection():
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2.0) / max(w, h)) ** 2 + ((yy - h / 2.0) / max(w, h)) ** 2
    flat = np.clip(1.0 - 0.35 * r2, 0.4, 1.0).astype(np.float32)
    flat_rgb = np.stack([flat, flat, flat], axis=-1)

    # Light real con caída física de luz igual al flat sobre fondo 0.5
    light = (0.5 * flat_rgb).astype(np.float32)
    calibrated = calibrate_light(light, master_flat=flat_rgb)

    prof = _sample_profile()
    cfg = profile_to_grid_config(prof, has_master_flat=True, apply_vignette=True)
    rectified = apply_lens_correction_to_frame(calibrated, cfg)

    # Con Master Flat activo, el viñeteo del perfil está bloqueado -> esquinas se mantienen en ~0.5
    assert rectified[h // 2, w // 2, 0] == pytest.approx(0.5, abs=1e-2)
    assert rectified[4, 4, 0] == pytest.approx(0.5, abs=2e-2)

    # Sin Master Flat y apply_vignette=True, las esquinas SÍ deben recibir ganancia de compensación
    flat_img = np.full((h, w, 3), 0.5, dtype=np.float32)
    cfg_vig = profile_to_grid_config(prof, has_master_flat=False, apply_vignette=True)
    rect_vig = apply_lens_correction_to_frame(flat_img, cfg_vig)
    assert rect_vig[h // 2, w // 2, 0] == pytest.approx(0.5, abs=1e-2)
    assert rect_vig[4, 4, 0] > rect_vig[h // 2, w // 2, 0] + 0.03


def test_grid_cache_reuses_instance_and_mask_stays_synced():
    prof = _sample_profile()
    cfg = profile_to_grid_config(prof, has_master_flat=False)

    g1 = get_or_build_lens_grid(128, 96, cfg)
    g2 = get_or_build_lens_grid(128, 96, cfg)
    assert g1 is g2

    mask = np.zeros((96, 128), dtype=np.float32)
    mask[:48, :] = 1.0
    warped_mask = apply_lens_correction_to_mask(mask, cfg)
    assert warped_mask.shape == (96, 128)
    assert warped_mask.dtype == np.float32
    assert float(warped_mask.min()) >= 0.0
    assert float(warped_mask.max()) <= 1.0


def test_stackloom_and_devloom_traceability(tmp_path: Path):
    mw_path = tmp_path / "session.stackloom"
    proj = ProjectManager()
    proj.data["parameters"]["geometry_corrected"] = True
    proj.data["parameters"]["lens_profile_name"] = "Irix 21 mm f/1.4"
    assert proj.save(str(mw_path))

    proj_loaded = ProjectManager()
    data, _ = proj_loaded.load(str(mw_path))
    assert data["parameters"]["geometry_corrected"] is True
    assert data["parameters"]["lens_profile_name"] == "Irix 21 mm f/1.4"

    dev_path = tmp_path / "session.devloom"
    ok = save_devloom_project(
        file_path=str(dev_path),
        developer_state={"geometry_corrected": True, "lens_profile_name": "Irix 21 mm f/1.4"},
        mask_layers=[],
        master_sky_mask=None,
        source_image_path=None,
    )
    assert ok is True
    loaded = load_devloom_project(str(dev_path))
    assert loaded["geometry_corrected"] is True
    assert loaded["lens_profile_name"] == "Irix 21 mm f/1.4"


def test_lens_config_signature_for_mask_sync():
    prof = _sample_profile()
    cfg_a = profile_to_grid_config(prof, has_master_flat=False, apply_vignette=True)
    cfg_b = profile_to_grid_config(prof, has_master_flat=True, apply_vignette=False)
    # La firma geométrica no depende del viñeteo
    assert lens_config_signature(cfg_a) == lens_config_signature(cfg_b)

    cfg_c = dict(cfg_a)
    cfg_c["k1"] = -0.15
    assert lens_config_signature(cfg_a) != lens_config_signature(cfg_c)
