# tests/test_audit_part5_4.py
"""
Verificación de la Parte 5.4 mínima:
- Unificación de calibración Dark/Flat de Startrails sobre core/stacking.py (mediana + soporte CFA + cancelación/progreso).
- Propagación de promoción automática .psd -> .psb en exportadores PSD (Eclipse Coronal, Meteoros, Eclipse Collage, Startrails UI).
"""
import os
import time
import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QApplication


def test_startrails_master_dark_uses_median_and_rejects_outlier(tmp_path):
    """Verifica que build_master_dark usa mediana (rechaza rayos cósmicos) y no promedio RGB."""
    from core.startrails import build_master_dark

    h, w = 24, 24
    darks = []
    for idx, val in enumerate((0.05, 0.05, 0.95)):
        p = tmp_path / f"dark_{idx}.tif"
        tifffile.imwrite(str(p), np.full((h, w, 3), val, dtype=np.float32), photometric="rgb")
        darks.append(str(p))

    master_dark = build_master_dark(darks)
    assert master_dark is not None
    assert master_dark.shape == (h, w, 3)
    # Con mediana: ~0.05; con el promedio antiguo habría dado ~0.35
    assert np.allclose(master_dark, 0.05, atol=1e-3)


def test_startrails_master_dark_flat_abort_and_progress_cleanup(tmp_path):
    """Verifica progress_callback, cancelación abort_flag y limpieza de binarios temporales."""
    from core.stacking import create_master_dark
    from core.startrails import build_master_flat

    h, w = 20, 20
    files = []
    for i in range(3):
        p = tmp_path / f"f_{i}.tif"
        tifffile.imwrite(str(p), np.full((h, w, 3), 0.3, dtype=np.float32), photometric="rgb")
        files.append(str(p))

    progress_events = []
    master = build_master_flat(files, progress_callback=lambda pct, msg: progress_events.append((pct, msg)))
    assert master is not None
    assert len(progress_events) >= len(files)
    assert any("flat" in msg.lower() for _, msg in progress_events)

    work_dir = tmp_path / "calib_tmp"
    work_dir.mkdir()
    with pytest.raises(InterruptedError):
        create_master_dark(files, temp_dir=str(work_dir), abort_flag=lambda: True)

    leftovers = list(work_dir.glob("calib_tmp_*.bin"))
    assert leftovers == []


def test_startrails_generate_passes_cfa_masters_without_double_calibration(tmp_path, monkeypatch):
    """Verifica que maestros 2D CFA se pasan a load_image_as_float32 y no se reaplican en 3D."""
    import core.startrails as st

    h, w = 24, 24
    light_files = []
    for i in range(2):
        p = tmp_path / f"light_{i}.tif"
        tifffile.imwrite(str(p), np.full((h, w, 3), 0.4, dtype=np.float32), photometric="rgb")
        light_files.append(str(p))

    fake_dark_cfa = np.full((h, w), 512.0, dtype=np.float32)
    fake_flat_cfa = np.full((h, w), 1.0, dtype=np.float32)
    monkeypatch.setattr(st, "build_master_dark", lambda *a, **k: fake_dark_cfa)
    monkeypatch.setattr(st, "build_master_flat", lambda *a, **k: fake_flat_cfa)

    received_masters = []
    orig_loader = st.load_image_as_float32

    def _spy_loader(filepath, *args, **kwargs):
        received_masters.append((kwargs.get("master_dark"), kwargs.get("master_flat")))
        return orig_loader(filepath, demosaic_algorithm=kwargs.get("demosaic_algorithm"))

    monkeypatch.setattr(st, "load_image_as_float32", _spy_loader)

    result, _video_path = st.generate_startrail(
        files=light_files,
        mode="lighten",
        dark_files=["dummy_dark.nef"],
        flat_files=["dummy_flat.nef"],
    )
    assert result.shape == (h, w, 3)
    assert len(received_masters) == 2
    for md, mf in received_masters:
        assert md is fake_dark_cfa
        assert mf is fake_flat_cfa
    # No se restó 512.0 sobre la imagen 3D RGB (valor permanece ~0.4)
    assert float(np.mean(result)) == pytest.approx(0.4, abs=1e-2)


def test_coronal_psd_export_handles_psb_promotion(tmp_path, monkeypatch):
    """Verifica que export_coronal_layers_psd no falla con FileNotFoundError si write_psd_layers promueve a .psb."""
    import core.psd_export as psd_mod
    from core.eclipse.psd_export import export_coronal_layers_psd

    orig_write = psd_mod.write_psd_layers

    def _force_psb(filepath, width, height, depth, composite_rgb, layers, icc_profile_bytes=None):
        psb_path = filepath[:-4] + ".psb" if filepath.lower().endswith(".psd") else filepath
        return orig_write(psb_path, width, height, depth, composite_rgb, layers, icc_profile_bytes=icc_profile_bytes)

    monkeypatch.setattr(psd_mod, "write_psd_layers", _force_psb)

    rgb = np.full((48, 48, 3), 0.25, dtype=np.float32)
    req_psd = str(tmp_path / "corona.psd")
    ok, desc, n_layers = export_coronal_layers_psd(
        req_psd,
        base_image=rgb,
        center_x=24.0,
        center_y=24.0,
        radius_min=8.0,
        depth=16,
    )
    assert ok is True
    assert n_layers >= 2
    assert "PSB" in desc
    assert "corona.psb" in desc
    assert os.path.isfile(str(tmp_path / "corona.psb"))
    assert not os.path.exists(req_psd)


def test_meteor_and_eclipse_collage_psd_return_path_and_compat(tmp_path, monkeypatch):
    """Verifica compatibilidad bool por defecto y retorno de ruta promovida .psb con return_path=True."""
    import core.psd_export as psd_mod
    from core.meteors import MeteorCandidate, export_meteor_layered_psd
    from core.eclipse_collage import EclipseFrameMetadata, LayerPlacement, export_layered_psd

    orig_write = psd_mod.write_psd_layers

    def _force_psb(filepath, width, height, depth, composite_rgb, layers, icc_profile_bytes=None):
        psb_path = filepath[:-4] + ".psb" if filepath.lower().endswith(".psd") else filepath
        return orig_write(psb_path, width, height, depth, composite_rgb, layers, icc_profile_bytes=icc_profile_bytes)

    monkeypatch.setattr(psd_mod, "write_psd_layers", _force_psb)

    # 1. Meteoros
    base = np.full((64, 64, 3), 0.1, dtype=np.float32)
    cand = MeteorCandidate(
        id=1, frame_index=0, filename="m.tif", filepath="m.tif",
        start_pt=(10, 10), end_pt=(40, 40), bbox=(8, 8, 42, 42),
        length_px=42.4, angle_deg=45.0, thickness_px=2.0, peak_flux=0.8, mean_flux=0.4,
        line_continuity=1.0, is_meteor=True, reprojected_start=(10, 10), reprojected_end=(40, 40),
    )
    m_req = str(tmp_path / "meteors_compat.psd")
    res_bool = export_meteor_layered_psd(m_req, base, [cand], {0: np.eye(3, dtype=np.float32)})
    assert res_bool is True

    m_req2 = str(tmp_path / "meteors_path.psd")
    res_path = export_meteor_layered_psd(m_req2, base, [cand], {0: np.eye(3, dtype=np.float32)}, return_path=True)
    assert res_path == str(tmp_path / "meteors_path.psb")
    assert os.path.isfile(res_path)

    # 2. Eclipse Collage
    meta = EclipseFrameMetadata(
        filepath="e.tif", filename="e.tif", timestamp=0.0, time_str="12:00:00",
        exp_time=0.01, iso=100, center_x=10.0, center_y=10.0, radius=8.0,
        sharpness_score=1.0, is_trepidated=False, obscuration_pct=50.0,
        is_ingress=True, phase_label="Parcial",
    )
    tile_rgb = np.full((20, 20, 3), 0.5, dtype=np.float32)
    tile_alpha = np.ones((20, 20), dtype=np.float32)
    placement = LayerPlacement(
        frame_meta=meta, top=22, left=22, width=20, height=20, scale=1.0,
        rgb_tile=tile_rgb, alpha_tile=tile_alpha,
    )

    c_req = str(tmp_path / "collage_compat.psd")
    c_bool = export_layered_psd(c_req, 64, 64, [placement], include_captions=False)
    assert c_bool is True

    c_req2 = str(tmp_path / "collage_path.psd")
    c_path = export_layered_psd(c_req2, 64, 64, [placement], include_captions=False, return_path=True)
    assert c_path == str(tmp_path / "collage_path.psb")
    assert os.path.isfile(c_path)


def test_startrails_tab_do_save_psd_reports_promoted_psb_ui(qapp, tmp_path, monkeypatch):
    """Prueba UI headless: StartrailsTab._do_save_psd informa PSB y la ruta promovida."""
    import core.psd_export as psd_mod
    from gui.tab_startrails import StartrailsTab

    orig_write = psd_mod.write_psd_layers

    def _force_psb(filepath, width, height, depth, composite_rgb, layers, icc_profile_bytes=None):
        psb_path = filepath[:-4] + ".psb" if filepath.lower().endswith(".psd") else filepath
        return orig_write(psb_path, width, height, depth, composite_rgb, layers, icc_profile_bytes=icc_profile_bytes)

    monkeypatch.setattr(psd_mod, "write_psd_layers", _force_psb)

    tab = StartrailsTab()
    logged = []
    monkeypatch.setattr(tab, "log", lambda msg: logged.append(msg))
    try:
        req = str(tmp_path / "trails.psd")
        img = np.full((32, 32, 3), 0.2, dtype=np.float32)
        tab._do_save_psd(req, img)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            QApplication.processEvents()
            if any("trails.psb" in m for m in logged):
                break
            time.sleep(0.02)

        assert any("PSB" in m and "trails.psb" in m for m in logged), f"Logs inesperados: {logged}"
        assert os.path.isfile(str(tmp_path / "trails.psb"))
    finally:
        tab.shutdown()
        tab.deleteLater()
        QApplication.processEvents()
