"""Tests de regresión P1 (#5, #6, #9, #10, #12, #13)."""
from __future__ import annotations

import io
import os
import struct
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import astroloom_rs


def _make_high_contrast_sky(h: int = 256, w: int = 256) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = 0.08 + 0.12 * y + 0.05 * x
    img[..., 1] = 0.09 + 0.10 * y + 0.04 * np.sin(x * 18.0)
    img[..., 2] = 0.14 + 0.08 * y
    # Borde duro para disparar Sobel > 1.0 cuando fit_scale > 1.0
    img[h // 4 : h // 2, w // 4 : w // 2, :] = 0.92
    img += rng.uniform(0.0, 0.015, size=img.shape).astype(np.float32)
    np.clip(img, 0.0, 1.0, out=img)
    mask = (y > 0.6).astype(np.float32)
    mask = np.broadcast_to(mask, (h, w)).copy()
    return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.float32)


@pytest.mark.gpu
def test_p1_05_gpu_cpu_usm_and_clarity_parity():
    """#5: USM con sobel > 1.0, Claridad con fit_scale > 1.25 y ground_tone clamp en GPU vs CPU."""
    from core.gpu_backend import clear_wgpu_pool, get_wgpu_session, is_wgpu_available

    if not is_wgpu_available():
        pytest.skip("Adaptador hardware WGPU no disponible")

    from gui.developer.developer_state import DeveloperState
    from gui.developer.pipeline import apply_developer_pipeline

    img, sky = _make_high_contrast_sky(256, 256)
    mask3 = np.repeat(sky[..., None], 3, axis=2)

    state = DeveloperState()
    state.mtf_val = 0.35
    state.sharp_amount = 85
    state.sharp_radius = 18
    state.sharp_masking = 70
    state.clarity_log_val = 45
    state.texture_log_val = 35
    state.gnd_ev_val = 200

    cpu_out = apply_developer_pipeline(
        target_img=img,
        state=state,
        precomputed_mask=mask3,
        is_preview=False,
        is_full_res=True,
    )

    sess = get_wgpu_session()
    assert sess is not None
    img_id = sess.upload_rgb(img, sky)
    try:
        gpu_out = sess.run_developer_chain(
            img_id,
            midtone=state.mtf_val,
            sharp_amount=float(state.sharp_amount),
            sharp_radius=state.sharp_radius / 10.0,
            sharp_masking=float(state.sharp_masking),
            clarity_log=0.45,
            texture_log=0.35,
            gnd_ev=2.0,
            fit_scale=3.0,
        )
        assert gpu_out is not None and np.isfinite(gpu_out).all()
        assert gpu_out.min() >= -1e-5 and gpu_out.max() <= 1.0 + 1e-5
        mae = float(np.mean(np.abs(cpu_out - gpu_out)))
        assert mae < 0.04, f"Divergencia GPU vs CPU (#5): MAE={mae:.5f}"

        # También comprobar ground_tone clamping con gnd_ev alto y mtf activo
        gpu_1x = sess.run_developer_chain(
            img_id,
            midtone=state.mtf_val,
            sharp_amount=float(state.sharp_amount),
            sharp_radius=state.sharp_radius / 10.0,
            sharp_masking=float(state.sharp_masking),
            clarity_log=0.45,
            texture_log=0.35,
            gnd_ev=2.0,
            fit_scale=1.0,
        )
        assert float(np.mean(np.abs(gpu_1x - gpu_out))) < 0.03
    finally:
        sess.release_image(img_id)
        clear_wgpu_pool()


@pytest.mark.gpu
def test_p1_06_prefix_cache_detects_middle_lut_mutation_and_empty_ghs():
    """#6: PrefixCache hashea toda la LUT (>256 elementos) y ghs_lut vacío no corrompe/crashea."""
    from core.gpu_backend import clear_wgpu_pool, get_wgpu_session, is_wgpu_available

    if not is_wgpu_available():
        pytest.skip("Adaptador hardware WGPU no disponible")

    img = np.full((64, 64, 3), 2005.0 / 4095.0, dtype=np.float32)
    sky = np.ones((64, 64), dtype=np.float32)
    lut_a = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    lut_b = lut_a.copy()
    # Mutación únicamente en índice 2005 (entre múltiplos de 4096/256=16) con midtone=0.5 (identidad)
    lut_b[2005] = 0.90

    sess = get_wgpu_session()
    assert sess is not None
    img_id = sess.upload_rgb(img, sky)
    try:
        with pytest.raises(RuntimeError, match="at least 2"):
            sess.run_developer_chain(
                img_id,
                midtone=0.5,
                use_ghs=True,
                ghs_lut=np.zeros((0,), dtype=np.float32),
            )

        out_a = sess.run_developer_chain(img_id, midtone=0.5, curve_rgb_lut=lut_a)
        out_b = sess.run_developer_chain(img_id, midtone=0.5, curve_rgb_lut=lut_b)
        diff = float(np.max(np.abs(out_a - out_b)))
        assert diff > 0.25, f"PrefixCache no invalidó tras mutar índice 2005 de curve_rgb_lut (diff={diff})"
    finally:
        sess.release_image(img_id)
        clear_wgpu_pool()


def test_p1_10_devloom_zip_and_png_bounds_reject_bomb(tmp_path: Path):
    """#10: Cabecera PNG gigante se rechaza sin OOM."""
    bad_zip = tmp_path / "bomb.devloom"
    # PNG falsificado de 1_000_000 x 1_000_000 RGBA -> 4e12 muestras (debe rechazarse antes de asignar)
    ihdr_data = struct.pack(">IIBBBBB", 1_000_000, 1_000_000, 8, 6, 0, 0, 0)
    ihdr_crc = struct.pack(">I", 0)
    fake_png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr_data + ihdr_crc
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("project.json", '{"version": 1}')
        zf.writestr("master.png", fake_png)

    with pytest.raises((ValueError, RuntimeError)):
        astroloom_rs.read_devloom_project_rs(str(bad_zip))


def test_p1_10_alcat_malformed_header_rejected(tmp_path: Path):
    """#10: ALCAT001 con grid_nside=0/hash_bins=0/offsets corruptos retorna error sin panic."""
    bad_cat = tmp_path / "bad_catalog.bin"
    hdr = bytearray(64)
    hdr[0:8] = b"ALCAT001"
    struct.pack_into("<I", hdr, 8, 1)  # version = 1
    # grid_nside=0, hash_bins=0 en bytes 14..18
    bad_cat.write_bytes(bytes(hdr))

    stars_xy = np.array(
        [[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [35.0, 35.0], [50.0, 20.0], [20.0, 50.0]],
        dtype=np.float32,
    )
    with pytest.raises((ValueError, RuntimeError)):
        astroloom_rs.plate_solve_stars_rs(
            stars_xy,
            100,
            100,
            str(bad_cat),
            None,
            0.1,
            0.05,
        )


def test_p1_10_path_traversal_and_xml_hardening(tmp_path: Path):
    """#10: Path traversal en i18n/project_io/eclipse_collage y XML <!ENTITY bloqueados."""
    from core.eclipse_collage import load_eclipse_collage_session
    from core.i18n import I18nManager
    from core.lens_profiles import parse_lcp_file, parse_lensfun_file
    from core.project_io import resolve_source_image_path

    # 1. i18n: path traversal siempre debe rechazarse (incluso con un JSON real fuera de locales/)
    mgr = I18nManager()
    assert mgr.load_language("../manifest") is False
    outside_tmp = Path(mgr._locales_dir).parent / "_tmp_traversal_probe.json"
    outside_tmp.write_text('{"probe": "ok"}', encoding="utf-8")
    try:
        assert mgr.load_language("../_tmp_traversal_probe") is False
    finally:
        outside_tmp.unlink(missing_ok=True)

    # 2. project_io
    secret = tmp_path / "outside.tif"
    secret.write_bytes(b"SECRET")
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    devloom = proj_dir / "work.devloom"
    devloom.write_bytes(b"")
    assert resolve_source_image_path({"relative_path": "../outside.tif", "filename": "../outside.tif"}, str(devloom)) is None

    # 3. eclipse_collage
    sess = proj_dir / "sess.ecl"
    sess.write_text(
        '{"frames": [{"filepath": "", "rel_filepath": "../outside.tif", "filename": "../outside.tif"}]}',
        encoding="utf-8",
    )
    frames, _settings, _mode = load_eclipse_collage_session(str(sess))
    assert frames[0].filepath == ""

    # 4. XML XXE / Billion Laughs
    evil_xml = tmp_path / "evil.xml"
    evil_xml.write_text('<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY a "x">]><lensdatabase/>', encoding="utf-8")
    with pytest.raises(ValueError, match="DTD/ENTITY"):
        parse_lensfun_file(str(evil_xml))
    with pytest.raises(ValueError, match="DTD/ENTITY"):
        parse_lcp_file(str(evil_xml))


def test_p1_10_starnet_download_enforces_timeout(tmp_path: Path):
    """#10: download_starnet_model pasa timeout=30 a urllib.request.urlopen."""
    from core import starnet_onnx

    target = tmp_path / "StarNet2_weights.onnx"
    seen_timeouts = []
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("StarNet2_weights.onnx", b"ONNXDATA")
    zip_bytes = zip_buf.getvalue()

    class _FakeResp:
        def __init__(self):
            self._pos = 0
            self.headers = {"Content-Length": str(len(zip_bytes))}

        def read(self, n: int):
            blk = zip_bytes[self._pos : self._pos + n]
            self._pos += len(blk)
            return blk

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        seen_timeouts.append(timeout)
        return _FakeResp()

    with patch("os.path.isfile", return_value=False), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = starnet_onnx.download_starnet_model(target_path=str(target))
    assert seen_timeouts == [30]
    assert Path(out).read_bytes() == b"ONNXDATA"
