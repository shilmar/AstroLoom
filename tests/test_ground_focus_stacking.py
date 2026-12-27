import os
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from core.stacking import focus_stack_ground_frames


def _laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F).var())


def test_focus_stack_ground_combines_near_and_far_sharp_regions():
    """Fusiona zonas nítidas distintas dentro de 1 - sky_mask preservando detalles en ambas mitades."""
    h, w = 128, 160
    rng = np.random.default_rng(42)

    base = np.full((h, w, 3), 0.15, dtype=np.float32)
    # Textura de alta frecuencia en suelo izquierdo y suelo derecho
    yy, xx = np.mgrid[0:h, 0:w]
    left_tex = (0.35 + 0.25 * np.sin(xx * 0.9) * np.cos(yy * 0.9)).astype(np.float32)
    right_tex = (0.35 + 0.25 * np.sin(xx * 1.1 + yy * 0.6) + 0.08 * rng.normal(size=(h, w))).astype(np.float32)
    left_tex = np.clip(left_tex, 0.05, 0.95)
    right_tex = np.clip(right_tex, 0.05, 0.95)

    # Frame 0: izquierda en foco, derecha desenfocada
    f0 = base.copy()
    f0[48:, :80] = left_tex[48:, :80, None]
    f0[48:, 80:] = cv2.GaussianBlur(right_tex, (15, 15), 4.0)[48:, 80:, None]

    # Frame 1: izquierda desenfocada, derecha en foco (+ estrellas en cielo que deben ignorarse)
    f1 = base.copy()
    f1[48:, :80] = cv2.GaussianBlur(left_tex, (15, 15), 4.0)[48:, :80, None]
    f1[48:, 80:] = right_tex[48:, 80:, None]
    f1[10:20, 30:40] = 0.95

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:40, :] = 1.0

    fused = focus_stack_ground_frames(
        [f0, f1],
        sky_mask=sky_mask,
        align_frames=False,
        pyramid_levels=4,
    )

    assert fused.shape == (h, w, 3)
    assert fused.dtype == np.float32
    assert float(fused.min()) >= 0.0 and float(fused.max()) <= 1.0

    # La mitad izquierda del suelo debe tener mucha más nitidez que f1 (desenfocada ahí)
    assert _laplacian_var(fused[55:, 10:70, 0]) > _laplacian_var(f1[55:, 10:70, 0]) * 2.0
    # La mitad derecha del suelo debe tener mucha más nitidez que f0 (desenfocada ahí)
    assert _laplacian_var(fused[55:, 90:150, 0]) > _laplacian_var(f0[55:, 90:150, 0]) * 2.0


def test_focus_stack_ground_compensates_focus_breathing_shift():
    """Compensa micro-escala/traslación (focus breathing) con alineación ECC antes de fusionar."""
    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = (0.35 + 0.28 * np.sin(xx * 0.45) * np.cos(yy * 0.45)).astype(np.float32)
    pattern[:42, :] = 0.08  # cielo oscuro

    ref = np.repeat(pattern[..., None], 3, axis=2)
    # Simular focus breathing 2% + desplazamiento 1.5 px en el frame móvil
    m_scale = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.02)
    m_scale[0, 2] += 1.5
    m_scale[1, 2] += 1.0
    mov = cv2.warpAffine(ref, m_scale, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # Hacer la mitad derecha más nítida en ref y la izquierda más nítida al revés no hace falta;
    # verificamos que tras alinear y fusionar el error respecto al patrón real sea bajo
    ref_blur_left = ref.copy()
    ref_blur_left[48:, :80] = cv2.GaussianBlur(ref[48:, :80], (11, 11), 3.0)
    mov_sharp = mov.copy()
    mov_sharp[48:, 80:] = cv2.GaussianBlur(mov[48:, 80:], (11, 11), 3.0)

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:40, :] = 1.0

    fused_unaligned = focus_stack_ground_frames(
        [ref_blur_left, mov_sharp],
        sky_mask=sky_mask,
        align_frames=False,
        pyramid_levels=4,
    )
    fused_aligned = focus_stack_ground_frames(
        [ref_blur_left, mov_sharp],
        sky_mask=sky_mask,
        align_frames=True,
        pyramid_levels=4,
    )
    mae_unaligned = float(np.mean(np.abs(fused_unaligned[52:118, 12:148] - ref[52:118, 12:148])))
    mae_aligned = float(np.mean(np.abs(fused_aligned[52:118, 12:148] - ref[52:118, 12:148])))
    assert mae_aligned < 0.05
    assert mae_aligned < mae_unaligned * 0.6, f"ECC alignment did not improve MAE: {mae_aligned:.4f} vs {mae_unaligned:.4f}"


def test_stacker_ui_focus_stack_selection_and_star_tracker_disabled(qapp, tmp_path):
    """Pestaña Suelo permite seleccionar tomas para Focus Stack; Star Tracker lo mantiene deshabilitado."""
    from PySide6.QtCore import Qt
    from gui.tab_stacker import StackerTab

    tab = StackerTab()
    try:
        lights = []
        grounds = []
        for idx in range(2):
            lp = str(tmp_path / f"light_{idx}.png")
            cv2.imwrite(lp, np.full((32, 48, 3), 40, dtype=np.uint8))
            lights.append(lp)
        for idx in range(3):
            gp = str(tmp_path / f"gnd_{idx}.png")
            cv2.imwrite(gp, np.full((32, 48, 3), 80 + idx * 10, dtype=np.uint8))
            grounds.append(gp)

        tab.add_files_to_tab("Lights", lights)
        tab.add_files_to_tab("Suelo", grounds)

        # Con >=2 tomas en Suelo, auto-selecciona Focus Stack de Suelo (índice 3)
        assert tab.combo_ground.currentIndex() == 3
        assert tab.table_widget_ground.col_use == 0

        # Desmarcar la toma intermedia en la tabla Suelo
        item_chk = tab.table_widget_ground.table.item(1, 0)
        assert item_chk is not None
        item_chk.setCheckState(Qt.Unchecked)
        assert grounds[1] in tab.table_widget_ground.excluded_files

        captured_cfg = {}

        class _FakeWorker:
            class _Sig:
                def connect(self, *_a, **_kw):
                    pass

            def __init__(self, cfg):
                captured_cfg["cfg"] = cfg
                self.progress_changed = self._Sig()
                self.status_changed = self._Sig()
                self.finished_success = self._Sig()
                self.error_occurred = self._Sig()
                self.cancelled = self._Sig()

            def start(self):
                pass

            def isRunning(self):
                return False

        out_tiff = str(tmp_path / "out_fs.tiff")
        with (
            patch("gui.stacker.execution.QFileDialog.getSaveFileName", return_value=(out_tiff, "TIFF (*.tiff)")),
            patch("gui.stacker.execution.StackingWorker", _FakeWorker),
        ):
            tab.start_stacking()

        cfg = captured_cfg["cfg"]
        assert cfg["ground_mode"] == "focus_stack"
        assert cfg["external_ground_paths"] == [grounds[0], grounds[2]]

        # Guardar y recargar proyecto .stackloom conserva modo focus_stack y exclusiones de suelo
        proj_path = str(tmp_path / "fs_session.stackloom")
        tab._do_save(proj_path)
        tab.combo_ground.setCurrentIndex(0)
        tab.table_widget_ground.set_excluded_files(set())
        with patch("gui.stacker.mask_and_project.QFileDialog.getOpenFileName", return_value=(proj_path, "Astro Session (*.stackloom)")):
            tab.open_project()
        assert tab.combo_ground.currentIndex() == 3
        assert grounds[1] in tab.table_widget_ground.excluded_files

        # En modo Star Tracker, combo_ground queda deshabilitado
        tab.combo_mode.setCurrentIndex(1)
        assert tab.combo_ground.isEnabled() is False
    finally:
        tab.close()
        tab.deleteLater()
        qapp.processEvents()


def test_stacking_worker_focus_stack_end_to_end(tmp_path):
    """StackingWorker ejecuta ground_mode='focus_stack' end-to-end y compone cielo + suelo enfocado."""
    from gui.worker import StackingWorker

    h, w = 96, 128
    rng = np.random.default_rng(7)

    # 2 tomas Light con >= 20 estrellas en la parte superior (y < 40)
    sky_base = np.full((h, w, 3), 0.04, dtype=np.float32)
    star_ys = [8, 12, 16, 22, 28, 33, 10, 18, 25, 31, 14, 26, 9, 21, 30, 15, 24, 34, 11, 20, 29, 13, 27, 19]
    star_xs = [12, 24, 36, 48, 60, 72, 84, 96, 108, 118, 18, 42, 54, 66, 78, 90, 102, 114, 30, 50, 70, 88, 106, 120]
    for sy, sx in zip(star_ys, star_xs):
        cv2.circle(sky_base, (sx, sy), 1, (0.95, 0.95, 0.95), -1)
        sky_base[sy, sx] = (1.0, 1.0, 1.0)
    sky_base = cv2.GaussianBlur(sky_base, (3, 3), 0.7)

    light_paths = []
    for i in range(2):
        p = str(tmp_path / f"light_{i}.tif")
        arr = np.clip(sky_base + rng.normal(0.0, 0.002, sky_base.shape), 0.0, 1.0).astype(np.float32)
        tifffile.imwrite(p, (arr * 65535.0).astype(np.uint16))
        light_paths.append(p)

    # 2 tomas de suelo con detalle nítido distinto en cada mitad
    yy, xx = np.mgrid[0:h, 0:w]
    sharp_l = np.clip(0.35 + 0.25 * np.sin(xx * 0.85) * np.cos(yy * 0.85), 0.05, 0.95).astype(np.float32)
    sharp_r = np.clip(0.35 + 0.25 * np.sin(xx * 0.95 + yy * 0.5), 0.05, 0.95).astype(np.float32)

    g0 = np.full((h, w, 3), 0.15, dtype=np.float32)
    g0[48:, :64] = sharp_l[48:, :64, None]
    g0[48:, 64:] = cv2.GaussianBlur(sharp_r, (13, 13), 3.5)[48:, 64:, None]

    g1 = np.full((h, w, 3), 0.15, dtype=np.float32)
    g1[48:, :64] = cv2.GaussianBlur(sharp_l, (13, 13), 3.5)[48:, :64, None]
    g1[48:, 64:] = sharp_r[48:, 64:, None]

    gp0 = str(tmp_path / "gnd_0.tif")
    gp1 = str(tmp_path / "gnd_1.tif")
    tifffile.imwrite(gp0, (g0 * 65535.0).astype(np.uint16))
    tifffile.imwrite(gp1, (g1 * 65535.0).astype(np.uint16))

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:42, :] = 1.0

    out_path = str(tmp_path / "stacked_focus.tiff")
    errors = []
    done_paths = []
    worker = StackingWorker({
        "lights": light_paths,
        "reference_frame": light_paths[0],
        "darks": [],
        "flats": [],
        "bias": [],
        "mask": sky_mask,
        "mode": "fixed_tripod",
        "ground_mode": "focus_stack",
        "external_ground_path": gp0,
        "external_ground_paths": [gp0, gp1],
        "kappa": 2.2,
        "linear_fit": False,
        "weighted_stacking": False,
        "output_path": out_path,
        "anti_ghosting": False,
        "use_gpu": False,
        "storage_strategy": "ram",
    })
    worker.error_occurred.connect(errors.append)
    worker.finished_success.connect(done_paths.append)
    worker.run()

    assert not errors, f"Error inesperado en StackingWorker: {errors}"
    assert done_paths == [out_path]
    res = tifffile.imread(out_path)
    assert res.shape == (h, w, 3)
    assert _laplacian_var(res[56:, 8:56, 0]) > _laplacian_var(g1[56:, 8:56, 0]) * 1.8
    assert _laplacian_var(res[56:, 72:120, 0]) > _laplacian_var(g0[56:, 72:120, 0]) * 1.8


def test_focus_stack_ground_python_fallback_parity():
    """El fallback Python/OpenCV produce un resultado coherente si HAS_RUST está desactivado."""
    import core.stacking as st

    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w]
    tex_l = np.clip(0.35 + 0.25 * np.sin(xx * 0.85) * np.cos(yy * 0.85), 0.05, 0.95).astype(np.float32)
    tex_r = np.clip(0.35 + 0.25 * np.sin(xx * 0.95 + yy * 0.5), 0.05, 0.95).astype(np.float32)

    f0 = np.full((h, w, 3), 0.15, dtype=np.float32)
    f0[40:, :64] = tex_l[40:, :64, None]
    f0[40:, 64:] = cv2.GaussianBlur(tex_r, (13, 13), 3.5)[40:, 64:, None]

    f1 = np.full((h, w, 3), 0.15, dtype=np.float32)
    f1[40:, :64] = cv2.GaussianBlur(tex_l, (13, 13), 3.5)[40:, :64, None]
    f1[40:, 64:] = tex_r[40:, 64:, None]

    sky_mask = np.zeros((h, w), dtype=np.float32)
    sky_mask[:32, :] = 1.0

    out_rs = st.focus_stack_ground_frames([f0, f1], sky_mask=sky_mask, align_frames=False, pyramid_levels=4)
    with patch.object(st, "HAS_RUST", False):
        out_py = st.focus_stack_ground_frames([f0, f1], sky_mask=sky_mask, align_frames=False, pyramid_levels=4)

    assert out_py.shape == out_rs.shape == (h, w, 3)
    assert float(np.mean(np.abs(out_rs - out_py))) < 0.02
