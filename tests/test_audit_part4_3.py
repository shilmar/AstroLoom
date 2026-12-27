"""
Tests de contrato y no-regresión para la Parte 4.3 (Evaluación del Stack Técnico):
- Lote 0 (línea base): perfiles ICC, metadatos raster EXIF, puente PyO3/rust-numpy y WGPU.
- Lote 4.3a: parser binario ICC v2/v4 sin PIL.ImageCms y acotado de Pillow.
- Lote 4.3b: consistencia de constraints.txt con requirements.txt y marcadores multiplataforma.
"""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import astroloom_rs
from core.exif_utils import read_fast_exif
from core.icc_manager import (
    convert_colorspace,
    extract_icc_profile,
    get_icc_profile_bytes,
    get_profile_description,
    identify_colorspace_from_icc,
    save_tiff_with_icc,
)
from core.stretch import realce_multiescala_ondiculas
from core.viewer_io import extract_file_metadata


def test_icc_bundled_profiles_descriptions_and_identification():
    expected = {
        "srgb": ("sRGB IEC61966-2.1", "srgb"),
        "adobe": ("Adobe RGB (1998)", "adobe"),
        "prophoto": ("ProPhoto RGB", "prophoto"),
    }
    for key, (exp_desc, exp_space) in expected.items():
        raw = get_icc_profile_bytes(key)
        assert isinstance(raw, bytes) and len(raw) > 128
        assert get_profile_description(raw) == exp_desc
        assert identify_colorspace_from_icc(raw) == exp_space

    assert get_profile_description(b"") == "Sin perfil incrustado"
    assert get_profile_description(b"not-an-icc-profile") == "Perfil ICC Binario"
    assert identify_colorspace_from_icc(b"") == "srgb"


@pytest.mark.parametrize("space", ["srgb", "adobe", "prophoto"])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_icc_tiff_roundtrip_and_bradford_conversion(tmp_path: Path, space: str, dtype):
    rng = np.random.default_rng(42)
    if dtype == np.float32:
        img = rng.uniform(0.05, 0.95, size=(24, 32, 3)).astype(np.float32)
    else:
        img = rng.integers(2000, 60000, size=(24, 32, 3), dtype=np.uint16)

    out_tif = tmp_path / f"sample_{space}_{dtype.__name__}.tif"
    save_tiff_with_icc(
        str(out_tif),
        img,
        color_space=space,
        source_color_space="srgb",
        convert_color=True,
    )
    embedded = extract_icc_profile(str(out_tif))
    assert embedded is not None and len(embedded) > 128
    assert identify_colorspace_from_icc(embedded) == space

    # Ida y vuelta Bradford en Rust (PyO3 + rust-numpy)
    fwd = convert_colorspace(img, src_space="srgb", dst_space=space)
    back = convert_colorspace(fwd, src_space=space, dst_space="srgb")
    assert fwd.dtype == dtype and back.dtype == dtype
    if dtype == np.float32:
        np.testing.assert_allclose(back, img, rtol=1e-4, atol=1e-4)
    else:
        np.testing.assert_allclose(back.astype(np.float32), img.astype(np.float32), atol=20.0)


def test_raster_metadata_jpeg_png_and_unknown_file(tmp_path: Path):
    jpg_path = tmp_path / "astro.jpg"
    img = Image.fromarray(np.zeros((16, 20, 3), dtype=np.uint8), mode="RGB")
    exif = img.getexif()
    exif[0x010F] = "Nikon"
    exif[0x0110] = "NIKON Z 6"
    img.save(jpg_path, format="JPEG", exif=exif.tobytes())

    rows = extract_file_metadata(str(jpg_path))
    flat = {(cat, k): v for cat, k, v in rows}
    assert flat.get(("Imagen", "Dimensiones")) == "20 x 16"
    assert flat.get(("EXIF", "Make")) == "Nikon"

    fast = read_fast_exif(str(jpg_path), require=("model",))
    assert "Z 6" in (fast.get("model") or "")

    # Un fichero desconocido no debe abrir PIL.Image.open ni lanzar excepción
    unknown = tmp_path / "notes.txt"
    unknown.write_text("hola mundo", encoding="utf-8")
    with patch("PIL.Image.open", side_effect=AssertionError("Pillow should not open .txt")):
        unk_rows = extract_file_metadata(str(unknown))
    assert any(cat == "Archivo" and k == "Nombre" for cat, k, _ in unk_rows)
    assert not any(cat == "Metadatos" and k == "Aviso" for cat, k, _ in unk_rows)


def test_icc_v4_mluc_and_no_imagecms_dependency():
    import ast
    import core.icc_manager as icc_mod

    targets = [Path("core/icc_manager.py"), *sorted(Path("core/meteors").glob("*.py"))]
    for p in targets:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        if p == Path("core/icc_manager.py"):
            assert "ImageCms" not in imported
        else:
            assert "Image" not in imported and "ExifTags" not in imported

    # Construir un perfil binario ICC v4 mínimo con tag 'desc' tipo 'mluc' (esES + enUS)
    s_es = "ProPhoto Español".encode("utf-16-be")
    s_en = "ROMM RGB (ISO 22028-2)".encode("utf-16-be")
    off_es = 16 + 2 * 12
    off_en = off_es + len(s_es)
    mluc = (
        b"mluc\x00\x00\x00\x00"
        + struct.pack(">II", 2, 12)
        + b"esES" + struct.pack(">II", len(s_es), off_es)
        + b"enUS" + struct.pack(">II", len(s_en), off_en)
        + s_es
        + s_en
    )
    tag_offset = 132 + 12
    total_size = tag_offset + len(mluc)
    header = bytearray(128)
    struct.pack_into(">I", header, 0, total_size)
    header[36:40] = b"acsp"
    icc_v4 = bytes(header) + struct.pack(">I", 1) + struct.pack(">4sII", b"desc", tag_offset, len(mluc)) + mluc

    assert get_profile_description(icc_v4) == "ROMM RGB (ISO 22028-2)"
    assert identify_colorspace_from_icc(icc_v4) == "prophoto"

    # Si falta físicamente sRGB.icc, get_icc_profile_bytes falla explícitamente
    with patch.object(icc_mod, "ICC_PROFILES_DIR", "/nonexistent_icc_dir"):
        with pytest.raises(FileNotFoundError):
            get_icc_profile_bytes("srgb")


def test_reproducibility_constraints_and_ci_python_alignment():
    import re

    def _pkg_names(path: str) -> set[str]:
        names: set[str] = set()
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.match(r"^([A-Za-z0-9_.-]+)", line)
            if m:
                names.add(m.group(1).lower())
        return names

    req_pkgs = _pkg_names("requirements.txt")
    con_pkgs = _pkg_names("constraints.txt")
    assert req_pkgs.issubset(con_pkgs), f"Faltan paquetes en constraints.txt: {req_pkgs - con_pkgs}"

    for wf in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
        txt = Path(wf).read_text(encoding="utf-8")
        assert "python-version: '3.13'" in txt
        assert "python-version: '3.11'" not in txt
        assert "-c constraints.txt" in txt
        assert "--no-build-isolation ./astroloom_rs" in txt

    cargo_toml = Path("astroloom_rs/Cargo.toml").read_text(encoding="utf-8")
    assert 'pyo3 = { version = "0.24"' in cargo_toml
    assert 'numpy = "0.24"' in cargo_toml
    assert 'wgpu = "25.0.2"' in cargo_toml
    assert 'naga = { version = "25.0.1"' in cargo_toml


@pytest.mark.gpu
def test_wgpu_full_pipeline_parity_on_active_hardware_backend(tmp_path: Path):
    """Verifica paridad GPU vs CPU de todos los kernels wgpu 25 en el backend hardware activo."""
    import os
    import subprocess
    import sys

    adapters = astroloom_rs.probe_wgpu_adapters_rs()
    has_hw = any(a.get("device_type") != "Cpu" for a in adapters)
    if not has_hw:
        pytest.skip("Sin adaptador hardware wgpu disponible en este entorno")

    worker_code = r"""
import sys
import numpy as np
import astroloom_rs
import core.gpu_backend as gpu_be
from core.deconvolution import generate_moffat_psf, richardson_lucy_deconvolve
from core.denoise import apply_astro_denoise
from core.mask_layers import MaskLayer, MASK_TYPE_SKY, apply_all_mask_layers
from core.mask_layers.composer import compose_layers_gpu_if_eligible

assert gpu_be.is_wgpu_available(), "wgpu not available on hardware adapter"
info = gpu_be.get_wgpu_info()
assert info.get("name") and info.get("max_storage_buffer_binding_size", 0) > 0

rng = np.random.default_rng(4301)
img = rng.uniform(0.05, 0.85, (520, 520, 3)).astype(np.float32)
mask = np.linspace(0.0, 1.0, 520 * 520, dtype=np.float32).reshape(520, 520)

# 1. Atrous wavelets
w_gpu = astroloom_rs.atrous_wavelets_enhance_wgpu_rs(
    img, fuerza_estructura=0.55, reduccion_fondo=0.18, sky_mask=mask, global_pedestal=0.03, step_scale=2
)
w_cpu = astroloom_rs.atrous_wavelets_enhance_rs(
    img, fuerza_estructura=0.55, reduccion_fondo=0.18, sky_mask=mask, global_pedestal=0.03, step_scale=2
)
assert float(np.max(np.abs(w_gpu - w_cpu))) < 1e-4

# 2. Astro denoise
dn_gpu = apply_astro_denoise(img, strength=0.6, color_strength=0.4, masking=0.5, sky_mask=mask, use_gpu=True)
dn_cpu = apply_astro_denoise(img, strength=0.6, color_strength=0.4, masking=0.5, sky_mask=mask, use_gpu=False)
assert float(np.max(np.abs(dn_gpu - dn_cpu))) < 3e-3

# 3. Richardson-Lucy deconvolution
psf = generate_moffat_psf(fwhm=2.8)
rl_gpu = richardson_lucy_deconvolve(img, psf, iterations=5, deringing=0.02, damping=0.2, luminance_only=True, use_gpu=True)
rl_cpu = richardson_lucy_deconvolve(img, psf, iterations=5, deringing=0.02, damping=0.2, luminance_only=True, use_gpu=False)
assert float(np.max(np.abs(rl_gpu - rl_cpu))) < 1e-4

# 4. Resident chain (preview + full)
sess = gpu_be.get_wgpu_session()
assert sess is not None
img_id = sess.upload_rgb(img, mask)
try:
    chain_full = sess.run_developer_chain(
        img_id,
        temp_val=0.08,
        tint_val=-0.04,
        sat_sky=1.15,
        black_point=0.015,
        midtone=0.22,
        clarity_strength=0.35,
        atrous_structure=0.45,
        atrous_step_scale=2,
        preview_max_dim=None,
    )
    chain_prev = sess.run_developer_chain(
        img_id,
        temp_val=0.08,
        tint_val=-0.04,
        sat_sky=1.15,
        black_point=0.015,
        midtone=0.22,
        clarity_strength=0.35,
        atrous_structure=0.45,
        atrous_step_scale=2,
        preview_max_dim=260,
    )
finally:
    assert sess.release_image(img_id)

assert chain_full.shape == img.shape and np.isfinite(chain_full).all()
assert max(chain_prev.shape[:2]) == 260 and np.isfinite(chain_prev).all()
# Paridad con línea base wgpu 22.1 (mean ~0.63785)
assert abs(float(chain_full.mean()) - 0.6378548) < 1e-4

# 5. Compose layers GPU vs CPU
layer = MaskLayer(
    name="GPU Test Layer",
    mask_type=MASK_TYPE_SKY,
    exposure=0.35,
    contrast=0.15,
    saturation=1.2,
    opacity=0.85,
)
comp_gpu = compose_layers_gpu_if_eligible(img, [layer], master_sky_mask=mask)
assert comp_gpu is not None
gpu_be.disable_wgpu_runtime("cpu_ref")
comp_cpu = apply_all_mask_layers(img, [layer], master_sky_mask=mask, use_cache=False)
assert comp_cpu is not None
assert float(np.max(np.abs(comp_gpu - comp_cpu))) < 2e-3
"""

    env = os.environ.copy()
    env.pop("ASTROLOOM_DISABLE_WGPU", None)
    env.pop("ASTROLOOM_WGPU_BACKEND", None)
    proc = subprocess.run(
        [sys.executable, "-c", worker_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"WGPU hardware parity failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_pyo3_numpy_inplace_and_wgpu_wavelets_contract():
    rng = np.random.default_rng(123)
    img = rng.uniform(0.05, 0.85, size=(48, 64, 3)).astype(np.float32)
    mask = np.linspace(0.0, 1.0, 48 * 64, dtype=np.float32).reshape(48, 64)

    # 1. Mutación in-place zero-copy sobre Bound<PyArray3<f32>> + [f32; 3] en Rust
    work = img.copy()
    scale = [1.1, 1.05, 0.95]
    offset = [-0.02, 0.01, -0.01]
    astroloom_rs.apply_affine_clamp_inplace_rs(work, scale, offset)
    expected_affine = np.clip(
        img * np.array(scale, dtype=np.float32) + np.array(offset, dtype=np.float32),
        0.0,
        1.0,
    )
    np.testing.assert_allclose(work, expected_affine, rtol=1e-6, atol=1e-6)

    # 2. Clase nativa PyO3 (TiledMask256Rs) + exportación NumPy
    tmask = astroloom_rs.TiledMask256Rs(48, 64, 0.25)
    dense = tmask.to_dense()
    assert dense.shape == (48, 64) and dense.dtype == np.float32
    np.testing.assert_allclose(dense, 0.25, rtol=1e-6, atol=1e-6)

    # 3. Paridad de ondículas à trous (ruta WGPU si disponible vs CPU Rust)
    out = realce_multiescala_ondiculas(
        img,
        fuerza_estructura=0.35,
        reduccion_fondo=0.15,
        sky_mask=mask,
    )
    assert out.shape == img.shape and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(np.abs(out - img).mean()) > 1e-4
