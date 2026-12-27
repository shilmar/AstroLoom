import json
import os
import tempfile
import threading

import cv2
import numpy as np
import pytest
import tifffile

from core.meteors import (
    MeteorCandidate,
    build_meteor_proxy_cache,
    compose_meteor_shower_image,
    export_meteor_layered_psd,
    load_meteor_session,
    render_meteor_proxy_at_time,
    save_meteor_session,
)
from core.startrails import (
    compute_comet_weights,
    generate_startrail,
)
from gui.tab_meteors import MeteorTab
from gui.tab_startrails import StartrailsTab
from tests.conftest import close_widget


def _make_gradient_meteor_frame(
    shape=(160, 200, 3),
    bg=0.05,
    start=(30, 40),
    end=(110, 40),
    peak=0.35,
):
    """Genera un fotograma sintético con una traza de meteoro con gradiente longitudinal."""
    img = np.full(shape, bg, dtype=np.float32)
    n_steps = 80
    for s in range(n_steps):
        t = s / float(n_steps - 1)  # 0.0 (cola tenue) -> 1.0 (cabeza brillante)
        x = int(round(start[0] + t * (end[0] - start[0])))
        y = int(round(start[1] + t * (end[1] - start[1])))
        val = bg + peak * (0.25 + 0.75 * t)
        cv2.circle(img, (x, y), 2, (val, val, val), -1)
    return img


# =============================================================================
# 1.3 — BRILLO INDIVIDUAL POR METEORO
# =============================================================================


def test_per_meteor_flux_boost_preserves_gradient_and_scales_independently():
    with tempfile.TemporaryDirectory() as tmp:
        base = np.full((160, 200, 3), 0.05, dtype=np.float32)
        f1 = os.path.join(tmp, "m1.tif")
        f2 = os.path.join(tmp, "m2.tif")
        img1 = _make_gradient_meteor_frame(start=(30, 40), end=(110, 40), peak=0.25)
        img2 = _make_gradient_meteor_frame(start=(30, 110), end=(110, 110), peak=0.25)
        tifffile.imwrite(f1, img1, photometric="rgb")
        tifffile.imwrite(f2, img2, photometric="rgb")

        c1 = MeteorCandidate(
            id=1, frame_index=0, filepath=f1, filename="m1.tif",
            bbox=(25, 35, 115, 45), start_pt=(30.0, 40.0), end_pt=(110.0, 40.0),
            length_px=80.0, thickness_px=3.0, peak_flux=0.25, flux_boost=0.5,
        )
        c2 = MeteorCandidate(
            id=2, frame_index=1, filepath=f2, filename="m2.tif",
            bbox=(25, 105, 115, 115), start_pt=(30.0, 110.0), end_pt=(110.0, 110.0),
            length_px=80.0, thickness_px=3.0, peak_flux=0.25, flux_boost=2.0,
        )

        hmap = {0: np.eye(3, dtype=np.float32), 1: np.eye(3, dtype=np.float32)}
        out = compose_meteor_shower_image(
            base_image=base,
            candidates=[c1, c2],
            homographies_map=hmap,
            boost_flux=1.0,
            feather_px=4,
        )

        # Medir flujo neto sobre fondo (0.05) en cola (x=40), medio (x=70) y cabeza (x=105)
        prof1 = np.array([out[40, x, 0] - 0.05 for x in (40, 70, 105)], dtype=np.float32)
        prof2 = np.array([out[110, x, 0] - 0.05 for x in (40, 70, 105)], dtype=np.float32)

        # El meteoro #2 (2.0x) debe ser notablemente más brillante que el #1 (0.5x)
        assert prof2[2] > prof1[2] * 3.0
        # Ambos deben conservar gradiente longitudinal creciente (cola < medio < cabeza)
        assert prof1[0] < prof1[1] < prof1[2]
        assert prof2[0] < prof2[1] < prof2[2]
        # Perfil normalizado idéntico (gradiente preservado)
        np.testing.assert_allclose(prof1 / prof1[2], prof2 / prof2[2], atol=0.06)

        # Verificar override explícito mediante flux_boost_map
        out_override = compose_meteor_shower_image(
            base_image=base,
            candidates=[c1, c2],
            homographies_map=hmap,
            boost_flux=1.0,
            feather_px=4,
            flux_boost_map={1: 2.0, 2: 0.5},
        )
        assert out_override[40, 105, 0] > out_override[110, 105, 0] * 2.5

        # Verificar exportación PSD multicapa con flux_boost_map
        psd_path = os.path.join(tmp, "meteors_boost.psd")
        ok = export_meteor_layered_psd(
            psd_path, base, [c1, c2], hmap,
            boost_flux=1.0, flux_boost_map={1: 0.5, 2: 2.0},
        )
        assert ok is True
        assert os.path.exists(psd_path) and os.path.getsize(psd_path) > 0


def test_meteor_proxy_reapplies_individual_flux_boost_in_ram():
    with tempfile.TemporaryDirectory() as tmp:
        base = np.full((160, 200, 3), 0.05, dtype=np.float32)
        f1 = os.path.join(tmp, "m1.tif")
        f2 = os.path.join(tmp, "m2.tif")
        tifffile.imwrite(f1, _make_gradient_meteor_frame(start=(30, 40), end=(110, 40), peak=0.25), photometric="rgb")
        tifffile.imwrite(f2, _make_gradient_meteor_frame(start=(30, 110), end=(110, 110), peak=0.25), photometric="rgb")

        c1 = MeteorCandidate(
            id=1, frame_index=0, filepath=f1, filename="m1.tif",
            bbox=(25, 35, 115, 45), start_pt=(30.0, 40.0), end_pt=(110.0, 40.0),
            length_px=80.0, thickness_px=3.0, peak_flux=0.25, flux_boost=1.0,
        )
        c2 = MeteorCandidate(
            id=2, frame_index=1, filepath=f2, filename="m2.tif",
            bbox=(25, 105, 115, 115), start_pt=(30.0, 110.0), end_pt=(110.0, 110.0),
            length_px=80.0, thickness_px=3.0, peak_flux=0.25, flux_boost=1.0,
        )
        hmap = {0: np.eye(3, dtype=np.float32), 1: np.eye(3, dtype=np.float32)}
        cache = build_meteor_proxy_cache(base, [c1, c2], hmap, size_full=(200, 160), feather_px=4)

        img_a = render_meteor_proxy_at_time(cache, None, boost_flux=1.0, flux_boost_map={1: 0.5, 2: 2.0})
        img_b = render_meteor_proxy_at_time(cache, None, boost_flux=1.0, flux_boost_map={1: 2.0, 2: 0.5})

        assert img_a[110, 105, 0] > img_a[40, 105, 0] * 2.0
        assert img_b[40, 105, 0] > img_b[110, 105, 0] * 2.0


def test_meteor_session_persists_flux_boost_and_loads_legacy():
    with tempfile.TemporaryDirectory() as tmp:
        c1 = MeteorCandidate(id=1, frame_index=0, filepath="a.tif", filename="a.tif", flux_boost=1.75)
        c2 = MeteorCandidate(id=2, frame_index=1, filepath="b.tif", filename="b.tif", flux_boost=0.6)
        sess_path = os.path.join(tmp, "sesion.meteorloom")
        assert save_meteor_session(sess_path, {"files": [], "candidates": [c1, c2]})

        loaded, _, _ = load_meteor_session(sess_path)
        assert len(loaded["candidates"]) == 2
        assert loaded["candidates"][0].flux_boost == pytest.approx(1.75)
        assert loaded["candidates"][1].flux_boost == pytest.approx(0.6)

        # Sesión JSON legacy sin el campo flux_boost
        legacy_path = os.path.join(tmp, "legacy.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump({
                "session_type": "meteors",
                "files": [],
                "candidates": [{"id": 7, "frame_index": 0, "filepath": "x.tif", "filename": "x.tif"}],
            }, f)
        legacy_data, _, _ = load_meteor_session(legacy_path)
        assert legacy_data["candidates"][0].flux_boost == pytest.approx(1.0)


def test_meteors_tab_individual_boost_ui(qapp):
    tab = MeteorTab()
    try:
        c1 = MeteorCandidate(id=1, frame_index=0, filepath="a.tif", filename="a.tif", length_px=50.0, peak_flux=0.3, flux_boost=1.0)
        c2 = MeteorCandidate(id=2, frame_index=1, filepath="b.tif", filename="b.tif", length_px=60.0, peak_flux=0.4, flux_boost=1.5)
        tab.candidates = [c1, c2]
        tab._refresh_cull_table()

        assert tab.table_cull.columnCount() == 9
        assert not tab.slider_cand_boost.isEnabled()

        tab.table_cull.selectRow(0)
        assert tab.slider_cand_boost.isEnabled()
        assert tab.lbl_cand_boost_id.text() == "Traza #01"
        assert tab.slider_cand_boost.float_value() == pytest.approx(1.0)

        tab.slider_cand_boost.setValue(185)
        assert c1.flux_boost == pytest.approx(1.85)
        assert tab.table_cull.item(0, 7).text() == "1.85x"

        tab.table_cull.selectRow(1)
        assert tab.lbl_cand_boost_id.text() == "Traza #02"
        assert tab.slider_cand_boost.float_value() == pytest.approx(1.5)

        tab.toggle_cull_panel(False)
        assert tab.cand_boost_bar.isHidden()
        tab.toggle_cull_panel(True)
        assert not tab.cand_boost_bar.isHidden()
    finally:
        close_widget(tab, qapp)


# =============================================================================
# 1.4 — MODOS CREATIVOS DE TRAZAS EN STARTRAILS
# =============================================================================


@pytest.mark.parametrize("decay", ["linear", "smooth", "exponential"])
def test_compute_comet_weights_creative_profiles(decay):
    n = 10
    tail = 4

    w_in = compute_comet_weights(n, tail, decay_type=decay, direction="fade_in", min_floor=0.1)
    w_out = compute_comet_weights(n, tail, decay_type=decay, direction="fade_out", min_floor=0.1)
    assert w_in.shape == (n,)
    assert w_in[0] == pytest.approx(0.1, abs=1e-5)
    assert w_in[-1] == pytest.approx(1.0, abs=1e-5)
    assert np.all(np.diff(w_in) >= -1e-6)  # Monótona creciente
    assert np.allclose(w_in[tail - 1:], 1.0, atol=1e-5)
    np.testing.assert_allclose(w_out, w_in[::-1], atol=1e-6)

    w_fl_in = compute_comet_weights(n, tail, decay_type=decay, direction="flash_in", min_floor=0.0)
    w_fl_out = compute_comet_weights(n, tail, decay_type=decay, direction="flash_out", min_floor=0.0)
    assert w_fl_in[0] == pytest.approx(1.0, abs=1e-5)
    assert w_fl_in[-1] == pytest.approx(0.35, abs=1e-5)
    assert np.all(np.diff(w_fl_in) <= 1e-6)  # Monótona decreciente desde el destello inicial
    np.testing.assert_allclose(w_fl_out, w_fl_in[::-1], atol=1e-6)

    # Si min_floor > 0.35, flash respeta min_floor
    w_fl_high = compute_comet_weights(n, tail, decay_type=decay, direction="flash_in", min_floor=0.45)
    assert w_fl_high[-1] == pytest.approx(0.45, abs=1e-5)

    # Casos borde n=1 y n=2
    assert compute_comet_weights(1, 2, decay_type=decay, direction="fade_in").tolist() == [1.0]
    w2 = compute_comet_weights(2, 2, decay_type=decay, direction="fade_in", min_floor=0.2)
    assert w2[0] < w2[1] and w2[1] == pytest.approx(1.0, abs=1e-5)


def test_startrails_creative_modes_end_to_end():
    h, w = 80, 80
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i in range(5):
            img = np.full((h, w, 3), 0.02, dtype=np.float32)
            # Estrella desplazándose horizontalmente en cada frame
            cv2.circle(img, (15 + i * 12, 30), 2, (1.0, 1.0, 1.0), -1)
            fp = os.path.join(tmp, f"st_{i}.tif")
            tifffile.imwrite(fp, img, photometric="rgb")
            files.append(fp)

        out_fade_in, _ = generate_startrail(
            files=files,
            mode="comet",
            comet_params={"tail_pct": 80, "decay": "linear", "direction": "fade_in", "min_floor": 0.1},
        )
        # Primer frame más tenue que el último en fade_in
        assert out_fade_in[30, 15, 0] < out_fade_in[30, 63, 0]

        out_flash_out, _ = generate_startrail(
            files=files,
            mode="comet",
            comet_params={"tail_pct": 40, "decay": "smooth", "direction": "flash_out", "min_floor": 0.0},
        )
        # Base visible (~0.35) al inicio y destello brillante (~1.0) al final
        assert 0.25 < out_flash_out[30, 15, 0] < 0.5
        assert out_flash_out[30, 63, 0] > 0.9


def test_startrails_tab_creative_modes_ui(qapp):
    tab = StartrailsTab()
    try:
        assert tab.container_comet.isHidden()
        assert not hasattr(tab, "chk_vortex")

        tab.rb_comet.setChecked(True)
        assert not tab.container_comet.isHidden()

        dir_values = [tab.combo_dir.itemData(i) for i in range(tab.combo_dir.count())]
        for expected in ("backward", "forward", "bidirectional", "fade_in", "fade_out", "flash_in", "flash_out"):
            assert expected in dir_values
    finally:
        close_widget(tab, qapp)


def test_meteor_fuse_worker_and_tab_ui_cancellation(qapp, monkeypatch):
    """Verifica que la fusión de lluvia de meteoros es cancelable desde el botón de la UI."""
    import gui.tab_meteors as meteors_mod

    started = threading.Event()

    def fake_compose(*args, cancel_check=None, **kwargs):
        assert cancel_check is not None, "compose_meteor_shower_image debe recibir cancel_check"
        started.set()
        deadline = threading.Event()
        while not cancel_check():
            deadline.wait(0.01)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(meteors_mod, "compose_meteor_shower_image", fake_compose)

    tab = MeteorTab()
    try:
        tab.base_reference_img = np.zeros((32, 32, 3), dtype=np.float32)
        tab._base_ref_is_fast_preview = False
        tab._base_ref_path = "ref.tif"
        tab.files_list = ["ref.tif"]
        tab.ref_idx = 0
        tab.candidates = [
            MeteorCandidate(id=1, frame_index=0, filepath="ref.tif", filename="ref.tif", is_meteor=True)
        ]

        tab._on_fuse_clicked()
        assert tab.btn_fuse.isEnabled()
        assert tab.btn_fuse.text() == "DETENER FUSIÓN"
        assert not tab.btn_scan.isEnabled()
        assert started.wait(timeout=3.0), "La fusión de meteoros no arrancó a tiempo"

        tab._on_fuse_clicked()
        assert tab.btn_fuse.text() == "Cancelando..."
        assert tab.worker.wait(3000), "MeteorWorker(fuse_meteors) no terminó tras cancelar"
        qapp.processEvents()

        assert tab.btn_fuse.isEnabled()
        assert tab.btn_fuse.text() == "FUSIONAR LLUVIA DE METEOROS"
        assert tab.btn_scan.isEnabled()
        assert tab.composite_result is None
    finally:
        close_widget(tab, qapp)
