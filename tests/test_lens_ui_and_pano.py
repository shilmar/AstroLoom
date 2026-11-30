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
