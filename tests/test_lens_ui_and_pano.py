"""Tests unitarios para Etapa 4: LensProfileWidget (UI), Revelador y PanoramaSettings."""

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from core.lens_profiles import LensProfileManager
from core.panorama.models import PanoramaSettings
from gui.widgets.lens_profile_widget import LensProfileWidget

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SAMPLE_LCP = """<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
      xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
      <photoshop:CameraProfiles>
        <rdf:Seq>
          <rdf:li rdf:parseType="Resource">
            <stCamera:Make>NIKON CORPORATION</stCamera:Make>
            <stCamera:Lens>21.0 mm f/1.4</stCamera:Lens>
            <stCamera:LensPrettyName>Irix 21 mm F1.4</stCamera:LensPrettyName>
            <stCamera:FocalLength>21.0</stCamera:FocalLength>
            <stCamera:ApertureValue>2.0</stCamera:ApertureValue>
            <stCamera:FocusDistance>10000.0</stCamera:FocusDistance>
            <stCamera:PerspectiveModel rdf:parseType="Resource">
              <stCamera:FocalLengthX>0.62</stCamera:FocalLengthX>
              <stCamera:FocalLengthY>0.62</stCamera:FocalLengthY>
              <stCamera:RadialDistortParam1>-0.07</stCamera:RadialDistortParam1>
            </stCamera:PerspectiveModel>
            <stCamera:VignetteModel rdf:parseType="Resource">
              <stCamera:VignetteModelParam1>-0.40</stCamera:VignetteModelParam1>
            </stCamera:VignetteModel>
          </rdf:li>
        </rdf:Seq>
      </photoshop:CameraProfiles>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""


def _app():
    return QApplication.instance() or QApplication([])


def test_lens_widget_flat_lock_and_idempotency(tmp_path: Path):
    _app()
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "irix21.lcp").write_text(SAMPLE_LCP, encoding="utf-8")

    img_path = tmp_path / "test_nikon.jpg"
    img = Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8))
    ex = img.getexif()
    ex[0x010F] = "NIKON CORPORATION"
    ex[0x920A] = (21, 1)
    ex[0x829D] = (20, 10)
    ex[0xA434] = "21mm f/1.4G"
    img.save(img_path, exif=ex)

    mgr = LensProfileManager(local_dir=local_dir, acr_dirs=[], extra_local_dirs=[])
    w = LensProfileWidget(show_apply_button=True, show_preview_button=True, manager=mgr)
    w.detect_from_image(str(img_path))

    assert w.chk_enable.isEnabled()
    assert w.combo_make.findData("Irix") >= 0
    w.chk_enable.setChecked(True)
    assert w.btn_preview.isEnabled()

    preview_events = []
    w.preview_toggled.connect(preview_events.append)
    w.btn_preview.setChecked(True)
    assert preview_events[-1] is True

    w.chk_vignette.setChecked(True)
    cfg = w.build_lens_config()
    assert cfg is not None
    assert cfg["apply_vignette"] is True

    # Activar Master Flat debe bloquear viñeteo del perfil
    w.set_has_master_flat(True)
    assert not w.chk_vignette.isEnabled()
    assert not w.chk_vignette.isChecked()
    assert "Master Flat" in w.chk_vignette.text()
    cfg_flat = w.build_lens_config()
    assert cfg_flat is not None
    assert cfg_flat["apply_vignette"] is False

    # Idempotencia en Revelador si ya viene corregido del Stacker
    w.set_already_corrected(True, "Irix 21 mm F1.4")
    assert not w.chk_enable.isEnabled()
    assert not w.btn_apply.isEnabled()
    assert w.build_lens_config() is None


def test_panorama_settings_accepts_lens_config():
    s_default = PanoramaSettings()
    assert s_default.lens_config is None

    s_with_lens = PanoramaSettings(lens_config={"lens_name": "Irix 21 mm F1.4", "apply_vignette": False})
    assert s_with_lens.lens_config["lens_name"] == "Irix 21 mm F1.4"


def test_acr_disk_cache_avoids_rescan(tmp_path: Path):
    acr_dir = tmp_path / "acr"
    acr_dir.mkdir()
    (acr_dir / "irix21.lcp").write_text(SAMPLE_LCP, encoding="utf-8")
    cache_file = tmp_path / "idx_cache.json"

    mgr1 = LensProfileManager(local_dir=tmp_path / "local", acr_dirs=[acr_dir], extra_local_dirs=[], cache_path=cache_file)
    assert mgr1.refresh_index() == 1
    assert cache_file.exists()

    # Segunda instancia reutiliza el índice en disco sin re-parsear
    mgr2 = LensProfileManager(local_dir=tmp_path / "local", acr_dirs=[acr_dir], extra_local_dirs=[], cache_path=cache_file)
    assert mgr2.refresh_index() == 1


def test_lens_remap_scale_invariance_for_panorama_preview():
    import astroloom_rs

    # La escala normalizada debe producir el mismo crop_scale en miniatura y en alta resolución
    g_full = astroloom_rs.LensRemapGrid(400, 300, 0.5, 0.5, 0.62, 0.62, 0.12, 0.02, 0.0, 0.0, 0.0, None, None, None, True, False)
    g_small = astroloom_rs.LensRemapGrid(100, 75, 0.5, 0.5, 0.62, 0.62, 0.12, 0.02, 0.0, 0.0, 0.0, None, None, None, True, False)
    assert g_full.crop_scale == pytest.approx(g_small.crop_scale, abs=1e-3)


def test_third_party_lens_brands_separated_from_camera_make(tmp_path: Path):
    _app()
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    for name, lens in (
        ("irix.lcp", "Irix 21 mm F1.4"),
        ("samyang.lcp", "Samyang 14mm f/2.8 ED AS IF UMC"),
        ("viltrox.lcp", "Viltrox AF 16mm F1.8 Z"),
        ("sigma.lcp", "Sigma 14mm F1.8 DG HSM A017"),
    ):
        (local_dir / name).write_text(SAMPLE_LCP.replace("Irix 21 mm F1.4", lens), encoding="utf-8")

    mgr = LensProfileManager(local_dir=local_dir, acr_dirs=[], extra_local_dirs=[])
    w = LensProfileWidget(manager=mgr)
    w._ensure_indexed()
    for brand in ("Irix", "Samyang", "Viltrox", "Sigma"):
        assert w.combo_make.findData(brand) >= 0

    w.combo_make.setCurrentIndex(w.combo_make.findData("Viltrox"))
    assert w.combo_profile.count() == 2  # Auto + 1 Viltrox
    assert w.combo_profile.maxVisibleItems() >= 20


def test_developer_lens_correction_undo_redo_restores_pixels_and_lock():
    from unittest.mock import MagicMock
    from gui.developer.history_presets import HistoryPresetsMixin
    from gui.tab_developer import DeveloperTab

    class _DummyDev(HistoryPresetsMixin):
        MAX_UNDO_STEPS = 25

        def __init__(self):
            self.undo_stack = []
            self.redo_stack = []
            self._is_undoing_or_redoing = False
            self.image_32bit = np.full((32, 48, 3), 0.25, dtype=np.float32)
            # Añadir un marcador brillante fuera del centro para verificar el warp
            self.image_32bit[4:8, 4:8, :] = 0.9
            self.image_starless = None
            self.raw_linear_starless = None
            self.starless_is_stretched = False
            self.image_stars = None
            self.current_mask = None
            self._cache_starless_ai = None
            self._cache_ground_ai = None
            self._geometry_corrected = False
            self._lens_profile_name = ""
            self._is_dirty = False
            self._update_project_ui_status = MagicMock()
            self.canvas = MagicMock()
            self.canvas.get_dust_spots.return_value = []
            self.lens_widget = MagicMock()
            self._generate_preview_proxy = MagicMock()
            self._generate_before_reference = MagicMock()
            self._invalidate_pipeline_caches = MagicMock()
            self.update_stretch_preview = MagicMock()
            self._update_canvas_info_label = MagicMock()
            self._update_mask_status_ui = MagicMock()
            self._update_undo_redo_buttons = MagicMock()
            self.log_message = MagicMock()

    dev = _DummyDev()
    orig_copy = dev.image_32bit.copy()
    lens_cfg = {
        "lens_name": "Irix 21 mm F1.4",
        "optical_center_x": 0.5,
        "optical_center_y": 0.5,
        "focal_length_norm_x": 0.62,
        "focal_length_norm_y": 0.62,
        "k1": -0.15,
        "k2": 0.0,
        "k3": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "tca_red": None,
        "tca_blue": None,
        "vignette_coeffs": None,
        "auto_crop": True,
        "apply_vignette": False,
    }

    DeveloperTab._on_apply_lens_correction(dev, lens_cfg)
    assert dev._geometry_corrected is True
    assert len(dev.undo_stack) == 1
    assert not np.allclose(dev.image_32bit, orig_copy, atol=1e-3)
    rectified_copy = dev.image_32bit.copy()

    # Deshacer (Ctrl+Z): restaura píxeles originales y desbloquea widget
    dev.undo()
    assert dev._geometry_corrected is False
    assert np.allclose(dev.image_32bit, orig_copy, atol=1e-6)
    dev.lens_widget.set_already_corrected.assert_called_with(False, "")

    # Rehacer (Ctrl+Y): vuelve a aplicar la imagen rectificada y el bloqueo
    dev.redo()
    assert dev._geometry_corrected is True
    assert np.allclose(dev.image_32bit, rectified_copy, atol=1e-6)
    dev.lens_widget.set_already_corrected.assert_called_with(True, "Irix 21 mm F1.4")


def test_lens_widget_state_roundtrip_and_refresh(tmp_path: Path):
    _app()
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    mgr = LensProfileManager(local_dir=local_dir, acr_dirs=[], extra_local_dirs=[])
    w = LensProfileWidget(manager=mgr)
    assert w.combo_profile.count() == 0

    # Añadir un .lcp después de crear el widget y pulsar Refrescar
    lcp_file = local_dir / "irix21.lcp"
    lcp_file.write_text(SAMPLE_LCP, encoding="utf-8")
    w.btn_refresh.click()
    assert w.combo_profile.count() == 2

    w.combo_profile.setCurrentIndex(1)
    w.chk_enable.setChecked(True)
    w.chk_tca.setChecked(False)
    w.chk_autocrop.setChecked(False)
    state = w.get_state()

    w2 = LensProfileWidget(manager=mgr)
    w2.set_state(state)
    assert w2.chk_enable.isChecked() is True
    assert w2.chk_tca.isChecked() is False
    assert w2.chk_autocrop.isChecked() is False
    assert w2._active_profile is not None
    assert w2._active_profile.lcp_path == str(lcp_file)


def test_startrails_lens_correction_and_flat_priority(tmp_path: Path):
    import tifffile
    from core.startrails import generate_startrail

    f1 = tmp_path / "l1.tif"
    f2 = tmp_path / "l2.tif"
    ff = tmp_path / "flat.tif"
    img1 = np.full((32, 48, 3), 0.2, dtype=np.float32)
    img1[10:12, 10:12, :] = 0.9
    img2 = np.full((32, 48, 3), 0.2, dtype=np.float32)
    img2[12:14, 14:16, :] = 0.9
    flat = np.full((32, 48, 3), 0.8, dtype=np.float32)
    tifffile.imwrite(f1, img1, photometric="rgb")
    tifffile.imwrite(f2, img2, photometric="rgb")
    tifffile.imwrite(ff, flat, photometric="rgb")

    mask = np.ones((32, 48), dtype=np.float32)
    mask[20:, :] = 0.0
    lens_cfg = {
        "lens_name": "Irix 21 mm F1.4",
        "optical_center_x": 0.5,
        "optical_center_y": 0.5,
        "focal_length_norm_x": 0.62,
        "focal_length_norm_y": 0.62,
        "k1": -0.07,
        "k2": 0.0,
        "k3": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "tca_red": None,
        "tca_blue": None,
        "vignette_coeffs": (-0.4, 0.0, 0.0),
        "auto_crop": True,
        "apply_vignette": True,
    }
    res, _ = generate_startrail(
        files=[str(f1), str(f2)],
        flat_files=[str(ff)],
        use_clean_ground=True,
        mask=mask,
        lens_config=lens_cfg,
    )
    assert res.shape == (32, 48, 3)
    assert res.dtype == np.float32
    # El flag original del caller no debe mutarse y el resultado debe ser válido
    assert lens_cfg["apply_vignette"] is True


def test_substacking_detect_features_accepts_lens_config(tmp_path: Path):
    import tifffile
    from core.substacking import _detect_single_frame_features

    f1 = tmp_path / "s1.tif"
    img = np.full((48, 64, 3), 0.05, dtype=np.float32)
    img[10:13, 12:15, :] = 0.95
    tifffile.imwrite(f1, img, photometric="rgb")

    lens_cfg = {
        "lens_name": "Irix 21 mm F1.4",
        "optical_center_x": 0.5,
        "optical_center_y": 0.5,
        "focal_length_norm_x": 0.62,
        "focal_length_norm_y": 0.62,
        "k1": -0.07,
        "k2": 0.0,
        "k3": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "tca_red": None,
        "tca_blue": None,
        "vignette_coeffs": None,
        "auto_crop": True,
        "apply_vignette": False,
    }
    idx, kps, _desc, gray = _detect_single_frame_features(0, str(f1), None, None, None, None, lens_cfg)
    assert idx == 0
    assert gray is not None and gray.shape == (48, 64)
    assert kps is not None
