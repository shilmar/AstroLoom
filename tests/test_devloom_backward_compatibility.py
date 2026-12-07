import os
import sys
import tempfile
import json
import zipfile
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.project_io import save_devloom_project, load_devloom_project
from core.mask_layers import MaskLayer, MASK_TYPE_BRUSH
from gui.developer.developer_state import DeveloperState


def test_devloom_roundtrip_all_parameters():
    """Verifica que todos los parámetros modernos se serializan y deserializan fielmente."""
    with tempfile.TemporaryDirectory() as tmpdir:
        devloom_path = os.path.join(tmpdir, "test_session.devloom")
        
        # Estado con parámetros representativos de todos los paneles
        dev_state = DeveloperState(
            stretch_mode="ghs",
            ghs_sp_val=0.035,
            contrast_val=15,
            temp_val=250,
            tint_val=-120,
            sat_sky_val=125,
            sat_gnd_val=90,
            vibrance_val=18,
            pcc_kr=1.045,
            pcc_kb=0.982,
            dualband_mode="ho",
            dualband_oiii_boost=140,
            scnr_green_val=35,
            unpurple_val=20,
            unclip_stars_val=15,
            lp_val=45,
            lp_cx=0.48,
            lp_cy=0.92,
            lp_w=0.65,
            lp_h=0.50,
            stars_val=85,
            contrast_starless_val=12,
            texture_clarity_val=30,
            dehaze_val=15,
            ond_est_val=10,
            ond_bg_val=5,
            denoise_val=40,
            denoise_color_val=60,
            denoise_mask_val=45,
            banding_val=25,
            banding_dir_idx=1,
            starless_is_stretched=True,
            orton_strength=20,
            orton_radius=35,
            star_diff_strength=15,
            deconv_iterations=10,
            deconv_fwhm=28,
            sharp_amount=40,
            sharp_radius=12,
            gnd_ev_val=25,
            gnd_sh_val=-10,
            dust_spots=[{"x": 100, "y": 200, "r": 15}],
            dust_sensitivity=65,
            dust_mode="inpaint",
        ).to_dict()

        # Capa de ajuste sintética
        mask_arr = np.ones((64, 64), dtype=np.float32) * 0.5
        layer = MaskLayer(name="Test Layer", mask_type=MASK_TYPE_BRUSH, brush_mask=mask_arr)

        ok = save_devloom_project(
            file_path=devloom_path,
            developer_state=dev_state,
            mask_layers=[layer],
            source_image_path=os.path.join(tmpdir, "fake_raw.fits"),
        )
        assert ok is True
        assert os.path.exists(devloom_path)

        loaded = load_devloom_project(devloom_path)
        assert loaded is not None
        loaded_state = loaded.get("developer_state", {})
        
        # Verificar integridad de parámetros
        assert loaded_state.get("stretch_mode") == "ghs"
        assert abs(loaded_state.get("ghs_sp_val") - 0.035) < 1e-4
        assert loaded_state.get("contrast_val") == 15
        assert loaded_state.get("dualband_mode") == "ho"
        assert loaded_state.get("dualband_oiii_boost") == 140
        assert loaded_state.get("scnr_green_val") == 35
        assert loaded_state.get("banding_val") == 25
        assert loaded_state.get("sharp_amount") == 40
        assert loaded_state.get("gnd_ev_val") == 25
        assert len(loaded_state.get("dust_spots", [])) == 1
        assert len(loaded.get("mask_layers", [])) == 1
        assert loaded.get("mask_layers")[0]["brush_mask"] is not None

        # Verificar que claves obsoletas de claridad gaussiana se ignoran al cargar y se limpian al guardar
        legacy_state = DeveloperState.from_dict({"clarity_val": 25, "texture_clarity_val": 30})
        assert not hasattr(legacy_state, "clarity_val")
        assert "clarity_val" not in legacy_state.to_dict()
        assert legacy_state.texture_clarity_val == 30

        legacy_layer = MaskLayer.from_dict({"name": "Legacy", "clarity": 0.5, "texture_clarity": 0.2})
        assert not hasattr(legacy_layer, "clarity")
        assert "clarity" not in legacy_layer.to_dict()
        assert legacy_layer.texture_clarity == 0.2


def test_devloom_backward_compatibility_old_format():
    """Simula un proyecto .devloom antiguo (versión 0.9 sin parámetros nuevos)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        old_devloom_path = os.path.join(tmpdir, "legacy_project.devloom")
        
        # Manifiesto antiguo con solo parámetros básicos de stretch y saturación
        legacy_manifest = {
            "version": "0.9",
            "app": "AstroLoom",
            "source_image": {"filename": "m42_linear.fits", "relative_path": "m42_linear.fits"},
            "developer_state": {
                "stretch_mode": "mtf",
                "mtf_val": 0.12,
                "bp_val": 0.01,
                "temp_val": 0,
                "tint_val": 0,
                # Sin banding, sin sharp, sin dust, sin dualband, sin starless_is_stretched
            },
            "mask_layers": [
                {
                    "name": "Capa Vieja",
                    "mask_type": "brush",
                    "opacity": 0.8,
                    "enabled": True,
                    # Faltan propiedades modernas de gradientes y raster
                }
            ]
        }

        with zipfile.ZipFile(old_devloom_path, "w") as zf:
            zf.writestr("project.json", json.dumps(legacy_manifest))

        loaded = load_devloom_project(old_devloom_path)
        assert loaded is not None
        
        dev_state = loaded.get("developer_state", {})
        assert dev_state.get("stretch_mode") == "mtf"
        assert dev_state.get("banding_val") is None  # Debe ser None sin lanzar KeyError
        
        # Probar instanciación de DeveloperState desde dict antiguo
        restored_ds = DeveloperState.from_dict(dev_state)
        assert restored_ds.stretch_mode == "mtf"
        assert restored_ds.mtf_val == 0.12
        # Los nuevos campos deben adoptar sus valores por defecto
        assert restored_ds.banding_val == 0
        assert restored_ds.sharp_amount == 0
        assert restored_ds.dualband_mode == "none"
        assert restored_ds.dust_spots == []
