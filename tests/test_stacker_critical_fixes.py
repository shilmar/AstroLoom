"""Tests de regresión para los bugs críticos 1.1–1.4 del apilador (docs/AUDITORIA_APILADOR.md)."""
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from core.stacking.alignment import align_single_light_task, detect_sky_stars
from core.stacking.compositing import compose_three_region_with_anti_ghosting
from core.substacking import run_rolling_substack
from gui.worker import StackingWorker


def _make_starfield(h=256, w=256, bg=0.50, seed=42):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), bg, dtype=np.float32)
    for _ in range(90):
        x = int(rng.integers(15, w - 15))
        y = int(rng.integers(15, h - 15))
        cv2.circle(img, (x, y), 2, (0.95, 0.95, 0.95), -1)
    return img


def test_1_1_no_double_calibration_on_non_raw_reference(tmp_path):
    """En tomas no-RAW (TIFF 3D RGB), StackingWorker debe calibrar la referencia UNA sola vez."""
    h, w = 256, 256
    base = _make_starfield(h, w, bg=0.50, seed=7)
    dark = np.full((h, w, 3), 0.10, dtype=np.float32)
    flat = np.full((h, w, 3), 1.0, dtype=np.float32)
    flat[:, : w // 2, :] = 0.60
    flat[:, w // 2 :, :] = 1.00

    p0 = str(tmp_path / "l0.tif")
    p1 = str(tmp_path / "l1.tif")
    pd = str(tmp_path / "d0.tif")
    pf = str(tmp_path / "f0.tif")
    out = str(tmp_path / "out.tif")

    tifffile.imwrite(p0, base, photometric="rgb")
    tifffile.imwrite(p1, base, photometric="rgb")
    tifffile.imwrite(pd, dark, photometric="rgb")
    tifffile.imwrite(pf, flat, photometric="rgb")

    errors = []
    done = []
    worker = StackingWorker(
        {
            "lights": [p0, p1],
            "darks": [pd],
            "flats": [pf],
            "mode": "star_tracker",
            "linear_fit": False,
            "weighted_stacking": False,
            "lp_method": "standard",
            "storage_strategy": "ram",
            "output_path": out,
        }
    )
    worker.error_occurred.connect(errors.append)
    worker.finished_success.connect(done.append)
    worker.run()

    assert not errors, errors
    assert done == [out]
    stacked = tifffile.imread(out)

    # Flat - dark = [0.50, 0.90], media = 0.70 -> flat_norm = [5/7, 9/7]
    # Fondo esperado tras calibración única: (0.50 - 0.10) / flat_norm
    exp_left = (0.50 - 0.10) / (0.50 / 0.70)   # 0.5600
    exp_right = (0.50 - 0.10) / (0.90 / 0.70)  # 0.3111
    # Con doble calibración la mitad derecha habría promediado (0.3111 + 0.1642) / 2 = 0.2377
    med_left = float(np.median(stacked[:, : w // 2, 0]))
    med_right = float(np.median(stacked[:, w // 2 :, 0]))
    assert abs(med_left - exp_left) < 0.005
    assert abs(med_right - exp_right) < 0.005


def test_1_2_align_skips_ground_data_when_not_needed(tmp_path):
    """align_single_light_task no debe guardar gnd_data cuando need_stack_ground=False ni sin máscaras."""
    h, w = 256, 256
    ref_img = _make_starfield(h, w, bg=0.10, seed=1)
    p1 = str(tmp_path / "l1.tif")
    tifffile.imwrite(p1, ref_img, photometric="rgb")

    kp, desc, norm_type = detect_sky_stars(ref_img)
    ref_gray = (np.clip(cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY), 0, 1) * 255).astype(np.uint8)
    p_ref_gray = str(tmp_path / "ref_gray.bin")
    ref_gray.tofile(p_ref_gray)

    base_task = (
        2, p1, 2, str(tmp_path), "fixed_tripod",
        None, None, None, None, p_ref_gray,
        [(k.pt[0], k.pt[1]) for k in kp], desc, norm_type,
        w, h, "standard", 0.5, {"median": np.array([0.1, 0.1, 0.1], dtype=np.float32)},
        True, None, None, None, None, None,
    )

    # Compatibilidad con tupla de 24 elementos sin máscara ni reflejo
    res_default = align_single_light_task(base_task)
    assert res_default["success"] is True
    assert res_default["gnd_data"] is None

    # Bandera explícita False (p. ej. ground_mode="reference"/"external"/"focus_stack") incluso con p_mask
    p_mask = str(tmp_path / "mask.bin")
    np.ones((h, w), dtype=np.float32).tofile(p_mask)
    task_false = list(base_task)
    task_false[8] = p_mask
    task_false.append(False)
    res_false = align_single_light_task(tuple(task_false))
    assert res_false["success"] is True
    assert res_false["gnd_data"] is None

    # Bandera explícita True sí guarda gnd_data
    task_true = list(base_task)
    task_true[8] = p_mask
    task_true.append(True)
    res_true = align_single_light_task(tuple(task_true))
    assert res_true["success"] is True
    assert res_true["gnd_data"] is not None
    assert res_true["gnd_data"].shape == (h, w, 3)


def test_1_3_reflection_without_sky_mask_skips_ground_stack_and_composes(tmp_path):
    """Con enable_reflection=True y sky_mask=None, no se apila suelo y el reflejo se compone sobre el cielo."""
    h, w = 256, 256
    base = _make_starfield(h, w, bg=0.15, seed=3)
    p0 = str(tmp_path / "l0.tif")
    p1 = str(tmp_path / "l1.tif")
    out = str(tmp_path / "out.tif")
    tifffile.imwrite(p0, base, photometric="rgb")
    tifffile.imwrite(p1, base, photometric="rgb")

    refl_mask = np.zeros((h, w), dtype=np.float32)
    refl_mask[h // 2 :, :] = 1.0

    # Llamada directa a compose_three_region_with_anti_ghosting admite ground_layer=None con sky_mask=None
    comp = compose_three_region_with_anti_ghosting(
        sky_stacked=np.full((32, 32, 3), 0.2, dtype=np.float32),
        ground_layer=None,
        sky_mask=None,
        refl_stacked=np.full((32, 32, 3), 0.8, dtype=np.float32),
        refl_mask=np.ones((32, 32), dtype=np.float32),
    )
    assert float(np.mean(comp[16, 16])) > 0.7

    stack_calls = []
    from core.stacking import compositing as comp_mod
    real_stack = comp_mod.stream_stack_auto

    def _spy_stack(*args, **kwargs):
        stack_calls.append(kwargs.get("stack_method", "kappa_sigma"))
        return real_stack(*args, **kwargs)

    errors = []
    done = []
    with patch("gui.worker.stream_stack_auto", side_effect=_spy_stack):
        worker = StackingWorker(
            {
                "lights": [p0, p1],
                "mask": None,
                "reflection_mask": refl_mask,
                "enable_reflection": True,
                "mode": "fixed_tripod",
                "ground_mode": "dual",
                "storage_strategy": "ram",
                "output_path": out,
            }
        )
        worker.error_occurred.connect(errors.append)
        worker.finished_success.connect(done.append)
        worker.run()

    assert not errors, errors
    assert done == [out]
    # Solo cielo + reflejo (NO se invoca un 3.er stream_stack_auto para suelo descartado)
    assert len(stack_calls) == 2


def test_1_4_substacking_creates_bias_before_flat_and_passes_it(tmp_path):
    """run_rolling_substack debe crear master_bias antes que master_flat y pasarlo a create_master_flat."""
    h, w = 64, 64
    p0 = str(tmp_path / "l0.tif")
    p1 = str(tmp_path / "l1.tif")
    pb = str(tmp_path / "b0.tif")
    pf = str(tmp_path / "f0.tif")
    out_mp4 = str(tmp_path / "out.mp4")

    tifffile.imwrite(p0, np.full((h, w, 3), 0.5, dtype=np.float32), photometric="rgb")
    tifffile.imwrite(p1, np.full((h, w, 3), 0.5, dtype=np.float32), photometric="rgb")
    tifffile.imwrite(pb, np.full((h, w, 3), 0.05, dtype=np.float32), photometric="rgb")
    tifffile.imwrite(pf, np.full((h, w, 3), 0.8, dtype=np.float32), photometric="rgb")

    order = []
    captured_flat_kwargs = {}
    bias_sentinel = np.full((h, w, 3), 0.05, dtype=np.float32)

    def _fake_bias(paths, **_kw):
        order.append("bias")
        return bias_sentinel

    def _fake_dark(paths, **_kw):
        order.append("dark")
        return np.full((h, w, 3), 0.1, dtype=np.float32)

    def _fake_flat(paths, master_dark=None, master_bias=None, **_kw):
        order.append("flat")
        captured_flat_kwargs["master_bias"] = master_bias
        captured_flat_kwargs["master_dark"] = master_dark
        return np.ones((h, w, 3), dtype=np.float32)

    with (
        patch("core.substacking.create_master_bias", side_effect=_fake_bias),
        patch("core.substacking.create_master_dark", side_effect=_fake_dark),
        patch("core.substacking.create_master_flat", side_effect=_fake_flat),
    ):
        run_rolling_substack(
            files=[p0, p1],
            output_video_path=out_mp4,
            window_size=2,
            bias_files=[pb],
            flat_files=[pf],
            video_resolution="original",
        )

    assert order == ["bias", "flat"]
    assert captured_flat_kwargs["master_bias"] is bias_sentinel


def test_1_5_shutdown_cancels_all_five_table_scans(qapp):
    """StackerTab.shutdown debe invocar cancel_scan() en las 5 tablas table_widget_*."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        called = []
        attrs = (
            "table_widget_lights",
            "table_widget_darks",
            "table_widget_flats",
            "table_widget_bias",
            "table_widget_ground",
        )
        for attr in attrs:
            tbl = getattr(tab, attr)
            original = tbl.cancel_scan
            tbl.cancel_scan = lambda a=attr, orig=original: (called.append(a), orig())

        tab.shutdown()
        assert set(called) == set(attrs)
    finally:
        close_widget(tab, qapp)


def test_1_6_start_substacking_uses_committed_mask_lens_signature(qapp, tmp_path):
    """start_substacking debe leer _mask_lens_signature y no dejar que _pending_ai_lens_sig lo sobrescriba."""
    from gui.tab_stacker import StackerTab
    from core.lens_profiles import lens_config_signature
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        p0 = str(tmp_path / "l0.tif")
        p1 = str(tmp_path / "l1.tif")
        out_mp4 = str(tmp_path / "out.mp4")
        tifffile.imwrite(p0, np.full((32, 32, 3), 0.2, dtype=np.float32), photometric="rgb")
        tifffile.imwrite(p1, np.full((32, 32, 3), 0.2, dtype=np.float32), photometric="rgb")
        tab.table_widget_lights.set_files([p0, p1])

        fake_lens_cfg = {"lens_name": "Test 20mm", "k1": -0.1, "k2": 0.0, "k3": 0.0}
        sig = lens_config_signature(fake_lens_cfg)
        captured_cfgs = []

        class _FakeWorker:
            def __init__(self, cfg):
                captured_cfgs.append(cfg)
                self.progress_changed = type("S", (), {"connect": lambda *_: None})()
                self.status_changed = type("S", (), {"connect": lambda *_: None})()
                self.frame_rendered = type("S", (), {"connect": lambda *_: None})()
                self.finished_success = type("S", (), {"connect": lambda *_: None})()
                self.error_occurred = type("S", (), {"connect": lambda *_: None})()
                self.cancelled = type("S", (), {"connect": lambda *_: None})()

            def start(self):
                pass

            def isRunning(self):
                return False

        with (
            patch.object(tab.lens_widget, "build_lens_config", return_value=fake_lens_cfg),
            patch("gui.stacker.execution.QFileDialog.getSaveFileName", return_value=(out_mp4, "")),
            patch("gui.stacker.execution.SubstackingWorker", _FakeWorker),
        ):
            # Caso A: máscara confirmada coincide, pero _pending_ai_lens_sig quedó obsoleta
            tab._mask_lens_signature = sig
            tab._pending_ai_lens_sig = "stale-sig"
            tab.start_substacking()
            assert captured_cfgs[-1]["mask_already_lens_corrected"] is True

            # Caso B: máscara NO rectificada, pero _pending_ai_lens_sig coincide tras un fallo de IA
            tab._mask_lens_signature = None
            tab._pending_ai_lens_sig = sig
            tab.start_substacking()
            assert captured_cfgs[-1]["mask_already_lens_corrected"] is False
    finally:
        tab.worker = None
        close_widget(tab, qapp)


def test_1_7_run_horizon_worker_forwards_force_algorithmic(qapp):
    """_run_horizon_worker debe reenviar force_algorithmic a AIHorizonWorker."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        tab._ref_canvas_raw = np.zeros((32, 32, 3), dtype=np.float32)
        calls = []

        class _FakeAIWorker:
            def __init__(self, image_rgb, feather_radius=7, threshold=0.5, force_algorithmic=False, parent=None):
                calls.append(force_algorithmic)
                self.finished_success = type("S", (), {"connect": lambda *_: None})()
                self.error_occurred = type("S", (), {"connect": lambda *_: None})()

            def start(self):
                pass

            def isRunning(self):
                return False

        with (
            patch.object(tab.lens_widget, "build_lens_config", return_value=None),
            patch("gui.stacker.mask_and_project.AIHorizonWorker", _FakeAIWorker),
        ):
            tab._run_horizon_worker(force_algorithmic=True)
            tab._run_horizon_worker(force_algorithmic=False)

        assert calls == [True, False]
    finally:
        tab.ai_worker = None
        close_widget(tab, qapp)


def test_1_8_anti_ghosting_checkbox_toggles_both_controls(qapp):
    """Desmarcar chk_anti_ghosting debe deshabilitar tanto spin_ag_radius como combo_ag_sens."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        tab.chk_anti_ghosting.setChecked(True)
        assert tab.spin_ag_radius.isEnabled() is True
        assert tab.combo_ag_sens.isEnabled() is True

        tab.chk_anti_ghosting.setChecked(False)
        assert tab.spin_ag_radius.isEnabled() is False
        assert tab.combo_ag_sens.isEnabled() is False

        tab.chk_anti_ghosting.setChecked(True)
        assert tab.spin_ag_radius.isEnabled() is True
        assert tab.combo_ag_sens.isEnabled() is True
    finally:
        close_widget(tab, qapp)


def test_2_1_warped_valid_sky_never_dips_below_sentinel(tmp_path):
    """Tras nivelación a -0.45 + warp cúbico/Lanczos4, los píxeles válidos no deben cruzar -0.5."""
    h, w = 256, 256
    ref_img = _make_starfield(h, w, bg=0.10, seed=11)
    # Desplazar 0.5 px para forzar interpolación subpíxel con lóbulos negativos
    M = np.float32([[1, 0, 1.5], [0, 1, 0.5]])
    mov_img = cv2.warpAffine(ref_img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    # Añadir un gradiente fuerte en la toma móvil para que apply_sky_gradient_offset toque -0.45
    grad = np.linspace(0.0, 0.65, w, dtype=np.float32)[None, :, None]
    mov_img = np.clip(mov_img + grad, 0.0, 1.0)

    p1 = str(tmp_path / "mov.tif")
    tifffile.imwrite(p1, mov_img, photometric="rgb")
    p_mask = str(tmp_path / "mask.bin")
    p_safe = str(tmp_path / "safe.bin")
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask.tofile(p_mask)
    np.ones((h, w), dtype=np.uint8).tofile(p_safe)

    kp, desc, norm_type = detect_sky_stars(ref_img)
    ref_gray = (np.clip(cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY), 0, 1) * 255).astype(np.uint8)
    p_ref_gray = str(tmp_path / "ref_gray.bin")
    ref_gray.tofile(p_ref_gray)

    ref_anchor = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    task = (
        2, p1, 2, str(tmp_path), "fixed_tripod",
        None, None, None, p_mask, p_ref_gray,
        [(k.pt[0], k.pt[1]) for k in kp], desc, norm_type,
        w, h, "standard", 0.5, {"median": ref_anchor, "linear_fit": False},
        True, None, p_safe, ref_anchor, None, None, False,
    )
    res = align_single_light_task(task)
    assert res["success"] is True
    warped = res["sky_data"]
    # Los píxeles fuera de encuadre son exactamente -1.0; ningún píxel válido cae en (-1.0, -0.45)
    interior = warped[10 : h - 10, 10 : w - 10, :]
    assert float(np.min(interior)) >= -0.45
    assert not np.any((warped > -1.0) & (warped < -0.45))
    assert np.any(warped == -1.0)


def test_2_2_sky_alignment_rejects_degenerate_homography(tmp_path):
    """Si findHomography devuelve una homografía degenerada, se recurre a afín parcial y se valida."""
    h, w = 256, 256
    ref_img = _make_starfield(h, w, bg=0.10, seed=19)
    p1 = str(tmp_path / "l1.tif")
    tifffile.imwrite(p1, ref_img, photometric="rgb")
    kp, desc, norm_type = detect_sky_stars(ref_img)
    ref_gray = (np.clip(cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY), 0, 1) * 255).astype(np.uint8)
    p_ref_gray = str(tmp_path / "ref_gray.bin")
    ref_gray.tofile(p_ref_gray)

    task = (
        2, p1, 2, str(tmp_path), "star_tracker",
        None, None, None, None, p_ref_gray,
        [(k.pt[0], k.pt[1]) for k in kp], desc, norm_type,
        w, h, "standard", 0.5, {"median": np.array([0.1, 0.1, 0.1], dtype=np.float32)},
        True, None, None, None, None, None, False,
    )

    bad_H = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    bad_aff = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float64)
    inliers = np.ones((len(kp), 1), dtype=np.uint8)

    # Caso 1: findHomography degenerada + fallback afín sano -> éxito con escala ~1.0
    with patch("core.stacking.alignment.cv2.findHomography", return_value=(bad_H, inliers)):
        res_fb = align_single_light_task(task)
    assert res_fb["success"] is True

    # Caso 2: ambos degenerados -> descarte limpio con error
    with (
        patch("core.stacking.alignment.cv2.findHomography", return_value=(bad_H, inliers)),
        patch("core.stacking.alignment.cv2.estimateAffinePartial2D", return_value=(bad_aff, inliers)),
    ):
        res_bad = align_single_light_task(task)
    assert res_bad["success"] is False
    assert "degenerada" in res_bad["error"].lower()


def test_2_3_local_norm_reference_uses_sky_mask_only(tmp_path):
    """local_norm no debe contaminar la mediana inicial de la referencia con los píxeles de suelo."""
    h, w = 256, 256
    base = _make_starfield(h, w, bg=0.50, seed=23)
    # Mitad inferior muy oscura (suelo)
    base[h // 2 :, :, :] = 0.02
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[: h // 2, :] = 1.0

    p0 = str(tmp_path / "l0.tif")
    p1 = str(tmp_path / "l1.tif")
    out = str(tmp_path / "out.tif")
    tifffile.imwrite(p0, base, photometric="rgb")
    tifffile.imwrite(p1, base, photometric="rgb")

    errors = []
    done = []
    worker = StackingWorker(
        {
            "lights": [p0, p1],
            "mask": sky_mask,
            "mode": "fixed_tripod",
            "ground_mode": "reference",
            "lp_method": "local_norm",
            "lp_strength": 1.0,
            "linear_fit": False,
            "weighted_stacking": False,
            "storage_strategy": "ram",
            "output_path": out,
        }
    )
    worker.error_occurred.connect(errors.append)
    worker.finished_success.connect(done.append)
    worker.run()

    assert not errors, errors
    assert done == [out]
    stacked = tifffile.imread(out)
    sky_med = float(np.median(stacked[: h // 2 - 20, :, 0]))
    # Si se hubiera contaminado con el suelo (0.02), habría bajado notablemente hacia ~0.26
    assert abs(sky_med - 0.50) < 0.03


def test_2_4_rgba_and_single_channel_tiff_normalized_to_rgb(tmp_path):
    """load_image_as_float32 debe normalizar TIFF RGBA y mono-canal 3D a (H, W, 3) contiguo."""
    from core.stacking.io import load_image_as_float32

    p_rgba = str(tmp_path / "rgba.tif")
    tifffile.imwrite(p_rgba, np.full((32, 32, 4), 128, dtype=np.uint8))
    loaded_rgba = load_image_as_float32(p_rgba)
    assert loaded_rgba.shape == (32, 32, 3)
    assert loaded_rgba.flags["C_CONTIGUOUS"]

    p_mono3d = str(tmp_path / "mono3d.tif")
    tifffile.imwrite(p_mono3d, np.full((32, 32, 1), 64, dtype=np.uint8))
    loaded_mono = load_image_as_float32(p_mono3d)
    assert loaded_mono.shape == (32, 32, 3)
    assert np.allclose(loaded_mono[..., 0], loaded_mono[..., 2])


def test_2_5_stackloom_persists_mask_lens_signature(qapp, tmp_path):
    """Guardar y reabrir .stackloom debe preservar _mask_lens_signature."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        proj_path = str(tmp_path / "session.stackloom")
        tab.computed_mask = np.ones((32, 32), dtype=np.float32)
        tab._mask_lens_signature = "lens-sig-abc123"
        tab._do_save(proj_path)

        tab.reset_session()
        assert tab._mask_lens_signature is None

        with (
            patch("gui.stacker.mask_and_project.QFileDialog.getOpenFileName", return_value=(proj_path, "")),
        ):
            tab.open_project()

        assert tab.computed_mask is not None
        assert tab._mask_lens_signature == "lens-sig-abc123"
    finally:
        close_widget(tab, qapp)


def test_2_6_set_ui_busy_locks_lens_and_mask_toolbar(qapp):
    """_set_ui_busy(True) debe bloquear grp_lens y los botones/controles de máscara de la toolbar."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        attrs = (
            "grp_lens",
            "btn_tb_brush_sky",
            "btn_tb_brush_gnd",
            "slider_tb_brush",
            "spin_tb_feather",
            "spin_tb_iter",
            "btn_tb_ai_mask",
            "btn_tb_generate_mask",
            "btn_tb_load_mask",
            "btn_tb_clear_scribbles",
            "btn_tb_delete_mask",
        )
        tab._set_ui_busy(True)
        for attr in attrs:
            assert getattr(tab, attr).isEnabled() is False, f"{attr} should be disabled while busy"

        tab._set_ui_busy(False)
        for attr in attrs:
            assert getattr(tab, attr).isEnabled() is True, f"{attr} should be re-enabled when idle"
    finally:
        close_widget(tab, qapp)


def test_2_7_save_mask_clips_and_load_mask_handles_corrupt(qapp, tmp_path):
    """save_mask debe recortar/redondear a uint16 y load_mask no debe fallar si imread_unicode devuelve None."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        tab.canvas.load_image(np.zeros((4, 4, 3), dtype=np.float32))
        tab.computed_mask = np.array(
            [[-0.2, 0.5, 1.3, 0.0]] * 4,
            dtype=np.float32,
        )
        mask_path = str(tmp_path / "mask.png")
        with patch("gui.stacker.mask_and_project.QFileDialog.getSaveFileName", return_value=(mask_path, "")):
            tab.save_mask()

        saved = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        assert saved is not None
        assert saved.dtype == np.uint16
        assert int(saved[0, 0]) == 0
        assert int(saved[0, 1]) == 32768
        assert int(saved[0, 2]) == 65535

        corrupt_path = str(tmp_path / "corrupt.png")
        with open(corrupt_path, "wb") as f:
            f.write(b"not-a-png")
        prev_mask = tab.computed_mask.copy()
        warnings = []
        with (
            patch("gui.stacker.mask_and_project.QFileDialog.getOpenFileName", return_value=(corrupt_path, "")),
            patch("gui.stacker.mask_and_project.QMessageBox.warning", side_effect=lambda *a: warnings.append(a)),
        ):
            tab.load_mask()

        assert len(warnings) == 1
        assert np.array_equal(tab.computed_mask, prev_mask)

        # expand_ground debe ejecutarse fuera del hilo UI y erosionar/dilatar correctamente
        import threading
        ui_tid = threading.get_ident()
        morph_tids = []
        orig_erode = cv2.erode

        def _spy_erode(*args, **kwargs):
            morph_tids.append(threading.get_ident())
            return orig_erode(*args, **kwargs)

        tab.computed_mask = np.zeros((16, 16), dtype=np.float32)
        tab.computed_mask[:8, :] = 1.0
        with patch("gui.stacker.mask_and_project.cv2.erode", side_effect=_spy_erode):
            tab.expand_ground(2)
        assert morph_tids and morph_tids[0] != ui_tid
        assert float(tab.computed_mask[7, 8]) == 0.0
    finally:
        close_widget(tab, qapp)


def test_2_8_reset_session_restores_default_ag_radius(qapp):
    """reset_session debe restaurar spin_ag_radius al valor inicial por defecto (25)."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        default_val = tab.spin_ag_radius.value()
        assert default_val == 25
        tab.spin_ag_radius.setValue(40)
        tab.reset_session()
        assert tab.spin_ag_radius.value() == default_val
    finally:
        close_widget(tab, qapp)


def test_2_9_add_duplicate_lights_logs_zero(qapp, tmp_path):
    """Al añadir únicamente Lights duplicados, el log debe indicar 0 añadidos."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        p0 = str(tmp_path / "l0.tif")
        tifffile.imwrite(p0, np.full((32, 32, 3), 0.2, dtype=np.float32), photometric="rgb")
        logs = []
        tab.log_message = logs.append
        tab.add_files_to_tab("Lights", [p0])
        logs.clear()
        tab.add_files_to_tab("Lights", [p0])
        assert any("Añadidos 0 Lights" in msg for msg in logs), logs
    finally:
        close_widget(tab, qapp)


def test_2_10_worker_passes_temp_dir_progress_and_abort_to_masters(tmp_path):
    """StackingWorker debe pasar temp_dir, progress_callback y abort_flag a los creadores de maestros."""
    h, w = 64, 64
    p0 = str(tmp_path / "l0.tif")
    p1 = str(tmp_path / "l1.tif")
    pb = str(tmp_path / "b0.tif")
    pd = str(tmp_path / "d0.tif")
    pf = str(tmp_path / "f0.tif")
    out = str(tmp_path / "out.tif")
    for p in (p0, p1, pb, pd, pf):
        tifffile.imwrite(p, np.full((h, w, 3), 0.3, dtype=np.float32), photometric="rgb")

    seen = {}
    cancelled = []

    def _spy(name):
        def _fn(*args, **kwargs):
            seen[name] = kwargs
            if name == "bias":
                # Simular cancelación durante la fase 1
                worker.cancel()
                assert kwargs["abort_flag"]() is True
                raise InterruptedError("cancelled")
            return np.full((h, w, 3), 0.1, dtype=np.float32)
        return _fn

    worker = StackingWorker(
        {
            "lights": [p0, p1],
            "bias": [pb],
            "darks": [pd],
            "flats": [pf],
            "output_path": out,
        }
    )
    worker.cancelled.connect(lambda: cancelled.append(True))

    with (
        patch("gui.worker.create_master_bias", side_effect=_spy("bias")),
        patch("gui.worker.create_master_dark", side_effect=_spy("dark")),
        patch("gui.worker.create_master_flat", side_effect=_spy("flat")),
    ):
        worker.run()

    assert cancelled == [True]
    assert seen["bias"]["temp_dir"] is not None
    assert callable(seen["bias"]["progress_callback"])
    assert callable(seen["bias"]["abort_flag"])
    assert "dark" not in seen
    assert "flat" not in seen

    # Comprobar también los 3 maestros cuando no se cancela
    seen2 = {}

    def _spy_ok(name):
        def _fn(*args, **kwargs):
            seen2[name] = kwargs
            return np.full((h, w, 3), 0.1 if name != "flat" else 1.0, dtype=np.float32)
        return _fn

    worker2 = StackingWorker(
        {
            "lights": [p0, p1],
            "bias": [pb],
            "darks": [pd],
            "flats": [pf],
            "output_path": out,
        }
    )
    with (
        patch("gui.worker.create_master_bias", side_effect=_spy_ok("bias")),
        patch("gui.worker.create_master_dark", side_effect=_spy_ok("dark")),
        patch("gui.worker.create_master_flat", side_effect=_spy_ok("flat")),
    ):
        worker2.run()

    for name in ("bias", "dark", "flat"):
        assert seen2[name]["temp_dir"] is not None
        assert callable(seen2[name]["progress_callback"])
        assert callable(seen2[name]["abort_flag"])


def test_2_11_start_stacking_reads_storage_from_config_and_worker_uses_cpu_workers(qapp, tmp_path):
    """start_stacking debe leer storage_strategy desde config y StackingWorker respetar cpu_workers."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        p0 = str(tmp_path / "l0.tif")
        p1 = str(tmp_path / "l1.tif")
        out = str(tmp_path / "out.tif")
        tifffile.imwrite(p0, _make_starfield(128, 128, bg=0.1, seed=5), photometric="rgb")
        tifffile.imwrite(p1, _make_starfield(128, 128, bg=0.1, seed=5), photometric="rgb")
        tab.table_widget_lights.set_files([p0, p1])

        captured = []

        class _FakeWorker:
            def __init__(self, cfg):
                captured.append(cfg)
                self.progress_changed = type("S", (), {"connect": lambda *_: None})()
                self.status_changed = type("S", (), {"connect": lambda *_: None})()
                self.finished_success = type("S", (), {"connect": lambda *_: None})()
                self.error_occurred = type("S", (), {"connect": lambda *_: None})()
                self.cancelled = type("S", (), {"connect": lambda *_: None})()

            def start(self):
                pass

            def isRunning(self):
                return False

        with (
            patch("gui.stacker.execution.load_config", return_value={"storage_strategy": "disk", "cpu_workers": 2}),
            patch("gui.stacker.execution.QFileDialog.getSaveFileName", return_value=(out, "")),
            patch("gui.stacker.execution.StackingWorker", _FakeWorker),
        ):
            tab.start_stacking()

        assert len(captured) == 1
        assert captured[0]["storage_strategy"] == "disk"
        assert "use_gpu" not in captured[0]
        assert captured[0]["cpu_workers"] == 2
    finally:
        tab.worker = None
        close_widget(tab, qapp)

    # Verificar que StackingWorker pasa max_workers=cpu_workers al ThreadPoolExecutor
    seen_workers = []
    from concurrent.futures import ThreadPoolExecutor as _RealTPE

    def _spy_tpe(max_workers=None, *args, **kwargs):
        seen_workers.append(max_workers)
        return _RealTPE(max_workers=max_workers, *args, **kwargs)

    w = StackingWorker(
        {
            "lights": [p0, p1],
            "mode": "star_tracker",
            "cpu_workers": 1,
            "storage_strategy": "ram",
            "output_path": out,
        }
    )
    with patch("gui.worker.ThreadPoolExecutor", side_effect=_spy_tpe):
        w.run()
    assert 1 in seen_workers


def test_2_12_evaluate_storage_mode_reserves_outputs_and_chunks():
    """evaluate_storage_mode debe incluir arrays de salida y franjas de trabajo (prefetch)."""
    from core.stacking.io import evaluate_storage_mode

    num_frames, h, w, c = 10, 400, 400, 3
    bytes_per_frame = h * w * c * 4
    collection_bytes = num_frames * bytes_per_frame
    # Simular RAM libre donde solo la colección (< 70%) cabría, pero colección+salida+2 chunks (> 70%) no
    avail_bytes = int(collection_bytes / 0.65)
    fake_mem = type("Mem", (), {"available": avail_bytes})()

    with patch("core.system_info.get_system_memory", return_value=fake_mem):
        decision = evaluate_storage_mode("auto", num_frames, h, w, c, has_ground=False)

    assert decision.use_ram is False


def test_2_13_create_master_flat_uses_per_channel_black_level():
    """create_master_flat sin bias/dark debe restar el black_level por canal Bayer."""
    from core.stacking.calibration import create_master_flat

    cfa = np.zeros((4, 4), dtype=np.float32)
    cfa[0::2, 0::2] = 1100.0  # bl=100 -> 1000
    cfa[0::2, 1::2] = 1200.0  # bl=200 -> 1000
    cfa[1::2, 0::2] = 1300.0  # bl=300 -> 1000
    cfa[1::2, 1::2] = 1400.0  # bl=400 -> 1000

    class _FakeRaw:
        black_level_per_channel = [100.0, 200.0, 300.0, 400.0]
        raw_colors = np.array([[0, 1], [2, 3]], dtype=np.uint8)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    with (
        patch("core.stacking.calibration._is_raw_file", return_value=True),
        patch("core.stacking.calibration._median_stack_chunked", return_value=cfa.copy()),
        patch("core.stacking.calibration.rawpy.imread", return_value=_FakeRaw()),
    ):
        mf = create_master_flat(["fake.nef"])

    assert np.allclose(mf, 1.0, atol=1e-5)


def test_2_14_evaluate_session_quality_allows_profile_reevaluation():
    """Descartes relativos previos pueden recuperarse al cambiar de perfil; los fallos físicos no."""
    from core.frame_culling import FrameQualityResult, evaluate_session_quality

    base = [
        FrameQualityResult(
            filepath=f"ok_{i}.tif", filename=f"ok_{i}.tif", fwhm=2.8, eccentricity=0.25,
            star_count=100, score=90.0, status="EXCELLENT", status_label="",
            defect_reason="", is_recommended=True, center_ecc=0.25, corner_ecc=0.30,
        )
        for i in range(6)
    ]
    borderline = FrameQualityResult(
        filepath="border.tif", filename="border.tif", fwhm=2.8, eccentricity=0.55,
        star_count=100, score=70.0, status="ACCEPTABLE", status_label="",
        defect_reason="", is_recommended=True, center_ecc=0.55, corner_ecc=0.58,
    )
    physical_bad = FrameQualityResult(
        filepath="cloud.tif", filename="cloud.tif", fwhm=3.0, eccentricity=0.30,
        star_count=2, score=10.0, status="DEFECTIVE", status_label="",
        defect_reason="Nubes", is_recommended=False, center_ecc=0.30, corner_ecc=0.35,
    )

    frames = base + [borderline, physical_bad]
    evaluate_session_quality(frames, profile_mode="strict")
    assert borderline.status == "DEFECTIVE"
    assert physical_bad.status == "DEFECTIVE"

    evaluate_session_quality(frames, profile_mode="wide_angle")
    assert borderline.status in ("EXCELLENT", "ACCEPTABLE")
    assert borderline.is_recommended is True
    assert physical_bad.status == "DEFECTIVE"
    assert physical_bad.is_recommended is False


def test_2_15_compose_in_place_does_not_mutate_sky_mask():
    """compose_sky_ground_with_anti_ghosting(in_place=True) no debe mutar sky_mask."""
    from core.stacking.compositing import compose_sky_ground_with_anti_ghosting

    sky = np.full((32, 32, 3), 0.3, dtype=np.float32)
    gnd = np.full((32, 32, 3), 0.7, dtype=np.float32)
    mask = np.full((32, 32), 0.5, dtype=np.float32)
    mask[0, 0] = -0.2
    mask[-1, -1] = 1.3
    orig = mask.copy()

    compose_sky_ground_with_anti_ghosting(sky, gnd, mask, in_place=True)
    assert np.array_equal(mask, orig)


def test_4_1_and_4_2_substacking_single_decode_pedestals_and_cached_clean_sky(tmp_path):
    """run_rolling_substack debe decodificar cada frame 1 sola vez, pasar pedestales y cachear clean_sky_j."""
    h, w = 64, 64
    paths = []
    for i in range(4):
        p = str(tmp_path / f"f{i}.tif")
        tifffile.imwrite(p, _make_starfield(h, w, bg=0.2, seed=100 + i), photometric="rgb")
        paths.append(p)
    out_mp4 = str(tmp_path / "out.mp4")
    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[: h // 2, :] = 1.0

    from core.stacking import load_image_as_float32 as _real_load
    load_calls = []
    pedestal_seen = []

    def _spy_load(path, *args, **kwargs):
        load_calls.append(path)
        pedestal_seen.append(kwargs.get("dark_pedestal"))
        return _real_load(path, *args, **kwargs)

    median_calls = []
    _real_median = np.median

    def _spy_median(*args, **kwargs):
        median_calls.append(1)
        return _real_median(*args, **kwargs)

    fake_dark_2d = np.full((h, w), 0.05, dtype=np.float32)
    with (
        patch("core.substacking.create_master_dark", return_value=fake_dark_2d),
        patch("core.substacking.load_image_as_float32", side_effect=_spy_load),
        patch("core.substacking.np.median", side_effect=_spy_median),
    ):
        run_rolling_substack(
            files=paths,
            output_video_path=out_mp4,
            window_size=3,
            stride=1,
            mask=sky_mask,
            dark_files=[paths[0]],
            video_resolution="original",
            cpu_workers=2,
        )

    # 4.1: exactamente 1 carga por fotograma (4 en total, no 8) + pedestal 2D precalculado
    assert len(load_calls) == 4
    assert all(p is not None and abs(p - 0.05) < 1e-5 for p in pedestal_seen)
    # 4.2: 1 mediana de dark_pedestal + 1 mediana de sky_bg por cada uno de los 4 frames (5 en total, no 11+)
    assert len(median_calls) == 5


def test_4_3_compute_adjacent_homographies_uses_wait_first_completed():
    """compute_adjacent_homographies debe usar wait(..., FIRST_COMPLETED) en lugar de as_completed."""
    import inspect
    import core.substacking as sub_mod

    src = inspect.getsource(sub_mod.compute_adjacent_homographies)
    assert "FIRST_COMPLETED" in src
    assert "as_completed" not in src


def test_4_5_calibrate_light_skips_median_with_precomputed_pedestals():
    """calibrate_light no debe recalcular np.median cuando recibe dark_pedestal y bias_pedestal."""
    from core.stacking.calibration import calibrate_light

    light = np.full((32, 32, 3), 0.5, dtype=np.float32)
    dark = np.full((32, 32, 3), 0.01, dtype=np.float32)
    bias = np.full((32, 32, 3), 0.10, dtype=np.float32)

    with patch("core.stacking.calibration.np.median", side_effect=AssertionError("No debe llamar np.median")):
        out = calibrate_light(
            light,
            master_dark=dark,
            master_bias=bias,
            dark_pedestal=0.01,
            bias_pedestal=0.10,
        )

    assert np.allclose(out, 0.39, atol=1e-5)


def test_4_6_detect_sky_stars_lut_and_pre_eroded_mask():
    """detect_sky_stars debe aceptar pre_eroded_mask y funcionar en >=512px usando erosión reducida y LUT."""
    h, w = 512, 512
    img = _make_starfield(h, w, bg=0.08, seed=77)
    sky_mask = np.ones((h, w), dtype=np.float32)
    sky_mask[h - 60 :, :] = 0.0

    # Camino con máscara grande (>=512px) sin pre_eroded_mask
    kp1, desc1, _ = detect_sky_stars(img, sky_mask=sky_mask)
    assert desc1 is not None and len(kp1) >= 20

    # Camino con pre_eroded_mask no debe llamar a cv2.erode
    pre = np.ones((h, w), dtype=np.uint8) * 255
    with patch("core.stacking.alignment.cv2.erode", side_effect=AssertionError("No debe erosionar")):
        kp2, desc2, _ = detect_sky_stars(img, sky_mask=sky_mask, pre_eroded_mask=pre)
    assert desc2 is not None and len(kp2) >= 20


def test_4_7_add_files_to_tab_deduplicates_without_blocking_ui(qapp, tmp_path):
    """add_files_to_tab debe deduplicar con set (incluyendo duplicados internos) y escanear fuera del hilo UI."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        p0 = str(tmp_path / "l0.tif")
        p1 = str(tmp_path / "l1.tif")
        tifffile.imwrite(p0, np.full((16, 16, 3), 0.2, dtype=np.float32), photometric="rgb")
        tifffile.imwrite(p1, np.full((16, 16, 3), 0.2, dtype=np.float32), photometric="rgb")

        async_jobs = []
        with (
            patch(
                "gui.stacker.files_culling.scan_raw_batch_metadata",
                side_effect=AssertionError("No debe bloquear el hilo UI"),
            ),
            patch("gui.base_worker.run_latest_wins", side_effect=lambda *a, **kw: async_jobs.append(a[1])),
        ):
            tab.add_files_to_tab("Lights", [p0, p0, p1, p1])

        assert tab.lights_list == [p0, p1]
        assert any(name.startswith("ingest_meta_Lights") for name in async_jobs)
    finally:
        close_widget(tab, qapp)


def test_4_8_display_ref_image_clamps_in_place(qapp):
    """_display_ref_image debe recortar negativos in-place sin usar np.where."""
    from gui.tab_stacker import StackerTab
    from tests.conftest import close_widget

    tab = StackerTab()
    try:
        raw = np.full((32, 32, 3), 0.2, dtype=np.float32)
        rectified = np.full((32, 32, 3), -0.1, dtype=np.float32)
        rectified[16:, :, :] = 0.4
        shown = []
        tab.canvas.load_image = shown.append

        with (
            patch.object(tab, "_is_lens_preview_active", return_value=True),
            patch.object(tab.lens_widget, "build_lens_config", return_value={"lens_name": "Test"}),
            patch("core.lens_profiles.apply_lens_correction_to_frame", return_value=rectified),
        ):
            tab._display_ref_image(raw)

        # In-place sobre rectified: el mismo buffer fue acotado a >= 0.0
        assert shown[0] is rectified
        assert float(np.min(rectified)) == 0.0
        assert np.isclose(float(np.max(rectified)), 0.4, atol=1e-5)
    finally:
        close_widget(tab, qapp)


def test_4_4_kappa_sigma_kernel_single_pass_parity():
    """Verifica paridad exacta de kappa_sigma_kernel (1 sola lectura strided) en rutas stack y heap."""
    import astroloom_rs

    def _ref_pixel(col, weights, kappa=2.2):
        v = col[col > -0.5].copy()
        if v.size == 0:
            return 0.0
        med, low, high = 0.0, -np.inf, np.inf
        for it in range(3):
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            sigma = 1.4826 * mad + 1e-6
            low = med - kappa * sigma
            high = med + kappa * sigma
            if it < 2 and v.size >= 5:
                nxt = v[(v >= low) & (v <= high)]
                if nxt.size == v.size or nxt.size < 3:
                    break
                v = nxt
            else:
                break
        ok = (col > -0.5) & (col >= low) & (col <= high)
        w_sum = float(np.sum(weights[ok].astype(np.float64)))
        if w_sum > 0.0:
            return float(np.sum(col[ok].astype(np.float64) * weights[ok].astype(np.float64)) / w_sum)
        return med

    rng = np.random.default_rng(123)
    for n_frames in (12, 150):  # stack (<=128) y heap (>128)
        data = rng.normal(0.25, 0.02, (n_frames, 32)).astype(np.float32)
        data[0, ::3] = 0.95       # outlier
        data[1, ::4] = -1.0       # centinela inválido
        data[:, 0] = -1.0         # columna completamente inválida -> 0.0
        weights = rng.uniform(0.2, 1.5, n_frames).astype(np.float32)

        got = np.asarray(astroloom_rs.kappa_sigma_kernel(np.ascontiguousarray(data), 2.2, weights))
        exp = np.array([_ref_pixel(data[:, p], weights, 2.2) for p in range(data.shape[1])], dtype=np.float32)
        assert np.allclose(got, exp, atol=1e-6), f"mismatch for n={n_frames}: max={np.max(np.abs(got - exp))}"
        assert got[0] == 0.0
