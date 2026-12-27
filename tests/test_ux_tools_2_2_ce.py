"""Tests de verificación para Punto 2.2 (c: CLI headless + Overwrite if changed, e: NRGF Hermite/PCHIP)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import numpy as np
import pytest


# =============================================================================
# (c) Exportación Overwrite if changed y CLI headless
# =============================================================================


def test_atomic_write_if_changed_preserves_mtime_when_identical(tmp_path):
    from core.headless_cli import atomic_write_if_changed

    dst = tmp_path / "out.bin"
    tmp1 = tmp_path / "tmp1.bin"
    tmp1.write_bytes(b"astroloom-data-v1")
    assert atomic_write_if_changed(str(tmp1), str(dst), overwrite_if_changed=True) is True
    assert dst.exists() and not tmp1.exists()

    # Forzar mtime antiguo para verificar preservación inequívoca
    old_t = time.time() - 120.0
    os.utime(dst, (old_t, old_t))
    mtime_before = os.stat(dst).st_mtime_ns

    tmp2 = tmp_path / "tmp2.bin"
    tmp2.write_bytes(b"astroloom-data-v1")
    assert atomic_write_if_changed(str(tmp2), str(dst), overwrite_if_changed=True) is False
    assert not tmp2.exists()
    assert os.stat(dst).st_mtime_ns == mtime_before

    # Con contenido distinto sí debe sobrescribir
    tmp3 = tmp_path / "tmp3.bin"
    tmp3.write_bytes(b"astroloom-data-v2")
    assert atomic_write_if_changed(str(tmp3), str(dst), overwrite_if_changed=True) is True
    assert dst.read_bytes() == b"astroloom-data-v2"


def test_headless_cli_devloom_and_preset_overwrite_if_changed(tmp_path, capsys):
    from core.headless_cli import run_cli
    from core.icc_manager import save_tiff_with_icc
    from core.project_io import save_devloom_project

    # 1. Crear imagen TIFF 16-bit de entrada y proyecto .devloom
    img = np.full((64, 64, 3), 0.15, dtype=np.float32)
    img[24:40, 24:40, :] = 0.75
    src_tif = str(tmp_path / "sample.tif")
    save_tiff_with_icc(src_tif, (img * 65535.0).astype(np.uint16), source_color_space="srgb")

    proj_path = str(tmp_path / "sample.devloom")
    save_devloom_project(
        proj_path,
        developer_state={"stretch_mode": "mtf", "mtf_val": 0.25, "bp_val": 0.0, "contrast_val": 10},
        mask_layers=[],
        master_sky_mask=None,
        source_image_path=src_tif,
    )

    out_dir = tmp_path / "exports"
    rc1 = run_cli(["export", proj_path, "-o", str(out_dir), "--format", "png", "--overwrite-if-changed"])
    assert rc1 == 0
    out_png = out_dir / "sample.png"
    assert out_png.exists()

    old_t = time.time() - 60.0
    os.utime(out_png, (old_t, old_t))
    # Actualizar cache con el nuevo mtime no hace falta; probamos skip real tras guardar normal
    rc2 = run_cli(["export", proj_path, "-o", str(out_dir), "--format", "png", "--overwrite-if-changed"])
    assert rc2 == 0
    captured = capsys.readouterr().out
    assert "[SKIP]" in captured
    assert os.stat(out_png).st_mtime_ns == int(old_t * 1e9) or abs(os.stat(out_png).st_mtime - old_t) < 1.0

    # 2. Exportación con preset JSON -> JPG y re-exportación al modificar preset
    preset_path = tmp_path / "my_preset.json"
    preset_data = {
        "id": "test_cli_preset",
        "name": "Test CLI",
        "version": "1.2",
        "auto_mtf": False,
        "params": {"stretch_mode": "mtf", "mtf_val": 0.25, "contrast_val": 15},
    }
    preset_path.write_text(json.dumps(preset_data), encoding="utf-8")

    out_jpg_dir = tmp_path / "jpg_out"
    assert run_cli([
        "export", src_tif, "-o", str(out_jpg_dir), "--format", "jpg",
        "--preset", str(preset_path), "--overwrite-if-changed",
    ]) == 0
    out_jpg = out_jpg_dir / "sample.jpg"
    assert out_jpg.exists()
    bytes_v1 = out_jpg.read_bytes()

    # Segunda ejecución idéntica -> skip por caché sin renderizar
    assert run_cli([
        "export", src_tif, "-o", str(out_jpg_dir), "--format", "jpg",
        "--preset", str(preset_path), "--overwrite-if-changed",
    ]) == 0
    assert "[SKIP]" in capsys.readouterr().out

    # Modificar preset -> debe re-exportar con distinto contenido
    preset_data["params"]["mtf_val"] = 0.08
    preset_path.write_text(json.dumps(preset_data), encoding="utf-8")
    assert run_cli([
        "export", src_tif, "-o", str(out_jpg_dir), "--format", "jpg",
        "--preset", str(preset_path), "--overwrite-if-changed",
    ]) == 0
    assert out_jpg.read_bytes() != bytes_v1


def test_run_app_cli_subprocess_headless(tmp_path):
    """Verifica que `python run_app.py export ...` funciona en subproceso sin levantar Qt."""
    from core.icc_manager import save_tiff_with_icc

    img = np.full((32, 32, 3), 0.3, dtype=np.float32)
    src_tif = str(tmp_path / "sub.tif")
    save_tiff_with_icc(src_tif, (img * 65535.0).astype(np.uint16), source_color_space="srgb")
    out_png = str(tmp_path / "sub_out.png")

    env = dict(os.environ)
    env.pop("DISPLAY", None)
    proc = subprocess.run(
        [sys.executable, "run_app.py", "export", src_tif, "-o", out_png, "--format", "png", "--overwrite-if-changed"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert os.path.isfile(out_png)


# =============================================================================
# (e) NRGF sin sesgo de perfil (Hermite / PCHIP)
# =============================================================================


def test_nrgf_hermite_pchip_low_ripple_on_steep_r3_corona():
    import astroloom_rs
    from core.eclipse.coronal_filters import apply_nrgf

    h, w = 200, 200
    cx, cy, r_min = 100.0, 100.0, 22.0
    yy, xx = np.indices((h, w), dtype=np.float32)
    r = np.hypot(xx - cx, yy - cy)
    theta = np.arctan2(yy - cy, xx - cx)

    # 1. Corona isotrópica pura r^-3: sin estructuras azimutales -> raw_detail ~ 0 sin anillos concéntricos
    iso = np.where(r >= r_min, (r_min / np.maximum(r, 1.0)) ** 3, 0.0).astype(np.float32)
    raw_detail, sigma_prof, sky_noise = astroloom_rs.compute_nrgf_profiles_and_detail_rs(
        iso, cx, cy, radius_min=r_min, radius_max_factor=3.5, robust=True, partial_annuli="observed"
    )
    assert np.all(np.isfinite(raw_detail))
    assert np.all(np.isfinite(sigma_prof)) and np.all(sigma_prof > 0.0)

    ring_means = []
    for rad in range(int(r_min) + 2, 75, 2):
        sel = (r >= rad) & (r < rad + 2)
        if np.any(sel):
            ring_means.append(float(np.mean(raw_detail[sel])))
    assert max(abs(m) for m in ring_means) < 0.15

    # 2. Corona r^-3 con streamers azimutales: realza filamentos limpiamente en RGB
    streamers = iso * (1.0 + 0.25 * np.cos(2.0 * theta) + 0.08 * np.sin(12.0 * theta))
    rgb = np.stack([streamers, streamers * 0.96, streamers * 0.92], axis=-1).astype(np.float32)
    rgb = np.clip(rgb, 0.0, 1.0)
    out = apply_nrgf(rgb, cx, cy, radius_min=r_min, radius_max_factor=3.5, partial_annuli="observed")
    assert out.shape == rgb.shape and np.all(np.isfinite(out))
    assert float(np.min(out)) >= 0.0 and float(np.max(out)) <= 1.0
    # Streamers ecuatoriales (theta ~ 0) más brillantes que polos (theta ~ pi/2) a igual radio
    eq_val = float(np.mean(out[int(cy) - 2 : int(cy) + 3, int(cx) + 38 : int(cx) + 43]))
    pol_val = float(np.mean(out[int(cy) + 38 : int(cy) + 43, int(cx) - 2 : int(cx) + 3]))
    assert eq_val > pol_val + 0.02
