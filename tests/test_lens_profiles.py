"""Tests unitarios para Etapa 1: core/lens_profiles.py."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core.lens_profiles import (
    LensProfileManager,
    OpticalExifMetadata,
    extract_optical_exif,
    parse_lcp_file,
    select_best_profile_entry,
)

SAMPLE_LCP_XML = """<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
      <stCamera:CameraProfiles>
        <rdf:Seq>
          <rdf:li>
            <rdf:Description
              stCamera:Make="Nikon"
              stCamera:CameraPrettyName="Nikon Z6"
              stCamera:LensPrettyName="Irix 15mm f/2.4"
              stCamera:FocalLength="15.0"
              stCamera:ApertureValue="2.4"
              stCamera:FocusDistance="1.5"
              stCamera:SensorFormatFactor="1.0">
              <stCamera:PerspectiveModel>
                <rdf:Description
                  stCamera:FocalLengthX="0.625"
                  stCamera:FocalLengthY="0.625"
                  stCamera:ImageXCenter="0.501"
                  stCamera:ImageYCenter="0.499"
                  stCamera:RadialDistortParam1="-0.08"
                  stCamera:RadialDistortParam2="0.012"
                  stCamera:RadialDistortParam3="-0.001"
                  stCamera:TangentialDistortParam1="0.0002"
                  stCamera:TangentialDistortParam2="-0.0001">
                  <stCamera:ChromaticRedGreenModel>
                    <rdf:Description
                      stCamera:RadialDistortParam1="0.0004"
                      stCamera:RadialDistortParam2="-0.0001"
                      stCamera:RadialDistortParam3="0.0"/>
                  </stCamera:ChromaticRedGreenModel>
                  <stCamera:ChromaticBlueGreenModel>
                    <rdf:Description
                      stCamera:RadialDistortParam1="-0.0005"
                      stCamera:RadialDistortParam2="0.0001"
                      stCamera:RadialDistortParam3="0.0"/>
                  </stCamera:ChromaticBlueGreenModel>
                </rdf:Description>
              </stCamera:PerspectiveModel>
              <stCamera:VignetteModel>
                <rdf:Description
                  stCamera:VignetteModelParam1="-0.45"
                  stCamera:VignetteModelParam2="0.12"
                  stCamera:VignetteModelParam3="-0.02"/>
              </stCamera:VignetteModel>
            </rdf:Description>
          </rdf:li>
          <rdf:li>
            <rdf:Description
              stCamera:Make="Nikon"
              stCamera:CameraPrettyName="Nikon Z6"
              stCamera:LensPrettyName="Irix 15mm f/2.4"
              stCamera:FocalLength="15.0"
              stCamera:ApertureValue="2.8"
              stCamera:FocusDistance="10000.0"
              stCamera:SensorFormatFactor="1.0">
              <stCamera:PerspectiveModel>
                <rdf:Description
                  stCamera:FocalLengthX="0.626"
                  stCamera:FocalLengthY="0.626"
                  stCamera:RadialDistortParam1="-0.085"
                  stCamera:RadialDistortParam2="0.014"
                  stCamera:RadialDistortParam3="0.0"/>
              </stCamera:PerspectiveModel>
              <stCamera:VignetteModel>
                <rdf:Description
                  stCamera:VignetteModelParam1="-0.38"
                  stCamera:VignetteModelParam2="0.10"
                  stCamera:VignetteModelParam3="0.0"/>
              </stCamera:VignetteModel>
            </rdf:Description>
          </rdf:li>
        </rdf:Seq>
      </stCamera:CameraProfiles>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""

FISHEYE_LCP_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
  <rdf:Description
    stCamera:Make="Sony"
    stCamera:LensPrettyName="Samyang 12mm f/2.8 Fisheye"
    stCamera:FocalLength="12.0"
    stCamera:ApertureValue="2.8"
    stCamera:FocusDistance="1000.0">
    <stCamera:FisheyeModel>
      <rdf:Description
        stCamera:FocalLengthX="0.5"
        stCamera:FocalLengthY="0.5"
        stCamera:RadialDistortParam1="-0.15"/>
    </stCamera:FisheyeModel>
  </rdf:Description>
</rdf:RDF>
"""


def test_parse_lcp_perspective_tca_vignette(tmp_path: Path):
    lcp = tmp_path / "irix15.lcp"
    lcp.write_text(SAMPLE_LCP_XML, encoding="utf-8")

    profiles = parse_lcp_file(str(lcp), source="lcp_local")
    assert len(profiles) == 2

    p0 = profiles[0]
    assert p0.lens_name == "Irix 15mm f/2.4"
    assert p0.model_type == "perspective"
    assert p0.k1 == pytest.approx(-0.08)
    assert p0.k2 == pytest.approx(0.012)
    assert p0.p1 == pytest.approx(0.0002)
    assert p0.tca_red == pytest.approx((1.0, 0.0004, -0.0001, 0.0))
    assert p0.tca_blue == pytest.approx((1.0, -0.0005, 0.0001, 0.0))
    assert p0.vignette_coeffs == pytest.approx((-0.45, 0.12, -0.02))


def test_parse_lcp_fisheye(tmp_path: Path):
    lcp = tmp_path / "fisheye.lcp"
    lcp.write_text(FISHEYE_LCP_XML, encoding="utf-8")

    profiles = parse_lcp_file(str(lcp))
    assert len(profiles) == 1
    assert profiles[0].model_type == "fisheye"
    assert profiles[0].k1 == pytest.approx(-0.15)


def test_select_best_entry_prefers_infinity_focus(tmp_path: Path):
    lcp = tmp_path / "irix15.lcp"
    lcp.write_text(SAMPLE_LCP_XML, encoding="utf-8")
    profiles = parse_lcp_file(str(lcp))

    exif = OpticalExifMetadata(make="Nikon", lens_model="Irix 15mm f/2.4", focal_length_mm=15.0, aperture_f=2.4)
    best = select_best_profile_entry(profiles, exif)
    assert best is not None
    # Para astrofotografía debe priorizar FocusDistance=10000.0 (infinito) sobre 1.5 m
    assert best.focus_distance_m == pytest.approx(10000.0)
    assert best.k1 == pytest.approx(-0.085)


def test_cascade_priority_local_over_acr_and_import(tmp_path: Path):
    local_dir = tmp_path / "local"
    acr_dir = tmp_path / "acr"
    acr_dir.mkdir(parents=True)

    # ACR tiene el perfil con k1=-0.085
    acr_lcp = acr_dir / "irix_acr.lcp"
    acr_lcp.write_text(SAMPLE_LCP_XML, encoding="utf-8")

    # Local tiene un override con k1=-0.099
    local_xml = SAMPLE_LCP_XML.replace("-0.085", "-0.099")
    src_import = tmp_path / "irix_custom.lcp"
    src_import.write_text(local_xml, encoding="utf-8")

    mgr = LensProfileManager(local_dir=local_dir, acr_dirs=[acr_dir])
    exif = OpticalExifMetadata(make="Nikon", lens_model="Irix 15mm f/2.4", focal_length_mm=15.0, aperture_f=2.8)

    # Sin importar aún, resuelve desde Nivel 3 (ACR)
    prof_acr = mgr.resolve_for_exif(exif)
    assert prof_acr is not None
    assert prof_acr.source == "lcp_acr"
    assert prof_acr.k1 == pytest.approx(-0.085)

    # Al importar al directorio local, Nivel 2 prevalece sobre Nivel 3
    imported_path = mgr.import_lcp(str(src_import))
    assert imported_path.exists()
    prof_local = mgr.resolve_for_exif(exif)
    assert prof_local is not None
    assert prof_local.source == "lcp_local"
    assert prof_local.k1 == pytest.approx(-0.099)

    summary = mgr.list_available_profiles()
    assert len(summary) == 2


def test_import_invalid_lcp_raises(tmp_path: Path):
    bad = tmp_path / "empty.lcp"
    bad.write_text("<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>", encoding="utf-8")
    mgr = LensProfileManager(local_dir=tmp_path / "local", acr_dirs=[])
    with pytest.raises(ValueError):
        mgr.import_lcp(str(bad))


def test_extract_exif_and_resolve_from_image(tmp_path: Path):
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    (local_dir / "irix15.lcp").write_text(SAMPLE_LCP_XML, encoding="utf-8")

    img_path = tmp_path / "sky_test.jpg"
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    exif_obj = img.getexif()
    exif_obj[0x010F] = "NIKON CORPORATION"  # Make
    exif_obj[0x0110] = "NIKON Z 6"          # Model
    exif_obj[0x920A] = (15, 1)              # FocalLength
    exif_obj[0x829D] = (28, 10)             # FNumber
    exif_obj[0xA434] = "Irix 15mm f/2.4"    # LensModel
    img.save(img_path, exif=exif_obj)

    meta = extract_optical_exif(str(img_path))
    assert "NIKON" in meta.make.upper()
    assert meta.lens_model == "Irix 15mm f/2.4"
    assert meta.focal_length_mm == pytest.approx(15.0)
    assert meta.aperture_f == pytest.approx(2.8)

    mgr = LensProfileManager(local_dir=local_dir, acr_dirs=[])
    prof, _ = mgr.resolve_for_image(str(img_path))
    assert prof is not None
    assert prof.source == "lcp_local"
    assert prof.k1 == pytest.approx(-0.085)


def test_no_false_positive_across_camera_makes(tmp_path: Path):
    acr_dir = tmp_path / "acr"
    acr_dir.mkdir()
    leica_lcp = SAMPLE_LCP_XML.replace('stCamera:Make="Nikon"', 'stCamera:Make="Leica"').replace(
        'Irix 15mm f/2.4', "Voigtlander VM 21mm f/1.4 Nokton Aspherical"
    )
    (acr_dir / "voigtlander.lcp").write_text(leica_lcp, encoding="utf-8")

    mgr = LensProfileManager(local_dir=tmp_path / "local", acr_dirs=[acr_dir])
    exif = OpticalExifMetadata(
        make="NIKON CORPORATION",
        model="NIKON Z5_2",
        lens_model="21mm f/1.4G",
        focal_length_mm=21.0,
        aperture_f=2.0,
    )
    # No debe confundir un Irix 21mm f/1.4G en Nikon con un Voigtlander de Leica
    assert mgr.resolve_for_exif(exif) is None


def test_parse_lcp_rdf_li_resource_and_match_nikon_exif(tmp_path: Path):
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    irix_xml = """<?xml version="1.0" encoding="UTF-8"?>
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
              <stCamera:FocalLengthX>0.62267</stCamera:FocalLengthX>
              <stCamera:FocalLengthY>0.62267</stCamera:FocalLengthY>
              <stCamera:RadialDistortParam1>-0.071968</stCamera:RadialDistortParam1>
              <stCamera:RadialDistortParam2>0.042750</stCamera:RadialDistortParam2>
            </stCamera:PerspectiveModel>
          </rdf:li>
        </rdf:Seq>
      </photoshop:CameraProfiles>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""
    (local_dir / "NIKON (Irix 21mm f1.4) - RAW.lcp").write_text(irix_xml, encoding="utf-8")

    mgr = LensProfileManager(local_dir=local_dir, acr_dirs=[])
    exif = OpticalExifMetadata(
        make="NIKON CORPORATION",
        model="NIKON Z5_2",
        lens_model="21mm f/1.4G",
        focal_length_mm=21.0,
        aperture_f=2.0,
    )
    prof = mgr.resolve_for_exif(exif)
    assert prof is not None
    assert prof.source == "lcp_local"
    assert prof.lens_name == "Irix 21 mm F1.4"
    assert prof.k1 == pytest.approx(-0.071968)


