"""Tests de regresión para apilado previo en modo ráfaga y cableado UI."""

import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import tifffile
from PySide6.QtWidgets import QApplication

from core.panorama.models import PanoramaSettings
from core.panorama.session import stack_panel_group
from core.panorama.stitcher import stack_and_stitch_nightscape_panorama

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_synthetic_nightscape(h: int = 640, w: int = 800):
    rng = np.random.RandomState(7)
    sky_y_end = int(h * 0.72)

    # Cielo base con estrellas gaussianas
    sky0 = np.full((h, w, 3), 0.04, dtype=np.float32)
    xs = rng.uniform(30, w - 30, size=60)
    ys = rng.uniform(25, sky_y_end - 35, size=60)
    yy, xx = np.mgrid[:h, :w]
    for x, y in zip(xs, ys):
        amp = float(rng.uniform(0.45, 0.95))
        spot = amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * 1.4 ** 2))
        sky0 += spot[..., None]

    # Suelo estático con textura y picos cerca del horizonte para probar separación cielo/suelo
    ground = np.zeros((h, w, 3), dtype=np.float32)
    ground[sky_y_end:, :] = 0.08
    for gx in range(20, w - 20, 35):
        cv2.circle(ground, (gx, sky_y_end + 18), 4, (0.55, 0.45, 0.35), -1)

    # Homografía proyectiva no rígida (simulando rotación celeste en gran angular)
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([[14.0, 6.0], [w + 11.0, 15.0], [w + 8.0, h + 13.0], [16.0, h + 4.0]])
    H_ref_to_nxt = cv2.getPerspectiveTransform(src_pts, dst_pts)
    sky1 = cv2.warpPerspective(sky0, H_ref_to_nxt, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    mask = np.zeros((h, w), dtype=np.float32)
    mask[:sky_y_end, :] = 1.0

    def _compose(sky, gnd):
        m3 = mask[..., None]
        return np.clip(sky * m3 + gnd * (1.0 - m3), 0.0, 1.0)

    im0 = _compose(sky0, ground)
    im1 = _compose(sky1, ground)
    return im0, im1, sky0, sky1, mask, xs, ys, sky_y_end


def test_stack_panel_group_tripod_aligns_wide_sky_without_doubling(tmp_path: Path):
    im0, im1, sky0, sky1, mask, star_xs, star_ys, sky_y_end = _make_synthetic_nightscape()
    p0 = str(tmp_path / "shot0.tif")
    p1 = str(tmp_path / "shot1.tif")
    tifffile.imwrite(p0, im0, photometric="rgb")
    tifffile.imwrite(p1, im1, photometric="rgb")

    with patch("core.ai_horizon.auto_detect_sky_mask", return_value=(mask.copy(), None)):
        res_mask = stack_panel_group([p0, p1], mount_mode="tripod", use_mask=True)

    # Las estrellas alineadas conservan un pico nítido (>0.38) sin duplicarse en la posición desplazada
    peak_hits = 0
    for x, y in zip(star_xs, star_ys):
        ix, iy = int(round(x)), int(round(y))
        local_max = float(np.max(res_mask[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3]))
        if local_max > 0.38:
            peak_hits += 1
    assert peak_hits >= int(0.85 * len(star_xs)), f"Solo {peak_hits}/{len(star_xs)} estrellas quedaron alineadas"
    # Comprobar ausencia de estrellas fantasma duplicadas en las coordenadas desplazadas de shot1
    ghost_hits = 0
    for x, y in zip(star_xs, star_ys):
        gx, gy = int(round(x + 14.0)), int(round(y + 10.0))
        if 3 <= gx < res_mask.shape[1] - 3 and 3 <= gy < sky_y_end - 3:
            if float(np.max(res_mask[gy - 1:gy + 2, gx - 1:gx + 2])) > 0.38:
                ghost_hits += 1
    assert ghost_hits <= 1, f"Se detectaron {ghost_hits} estrellas duplicadas (fantasma) en posición desplazada"

    # El suelo estático no debe haberse desplazado ni borrado
    gnd_err = float(np.mean(np.abs(res_mask[sky_y_end + 8:, :] - im0[sky_y_end + 8:, :])))
    assert gnd_err < 0.02

    # También en modo trípode sin máscara (cielo puro) debe alinear estrellas sin promediar en crudo
    s0 = str(tmp_path / "sky0.tif")
    s1 = str(tmp_path / "sky1.tif")
    tifffile.imwrite(s0, sky0, photometric="rgb")
    tifffile.imwrite(s1, sky1, photometric="rgb")
    res_nomask = stack_panel_group([s0, s1], mount_mode="tripod", use_mask=False)
    peak_hits_nm = sum(
        1 for x, y in zip(star_xs, star_ys)
        if float(np.max(res_nomask[max(0, int(round(y)) - 2):int(round(y)) + 3, max(0, int(round(x)) - 2):int(round(x)) + 3])) > 0.38
    )
    assert peak_hits_nm >= int(0.85 * len(star_xs))


def test_burst_mask_wiring_and_session_roundtrip(tmp_path: Path, qapp):
    from gui.tab_panorama import PanoramaTab
    from tests.conftest import close_widget

    tab = PanoramaTab()
    try:
        tab.chk_auto_mask.setChecked(False)
        tab.chk_auto_mask_pano.setChecked(True)

        f1 = tmp_path / "a.tif"
        f2 = tmp_path / "b.tif"
        f3 = tmp_path / "c.tif"
        f4 = tmp_path / "d.tif"
        dummy = np.zeros((32, 32, 3), dtype=np.float32)
        for f in (f1, f2, f3, f4):
            tifffile.imwrite(str(f), dummy, photometric="rgb")

        tab.load_filepaths([str(f1), str(f2), str(f3), str(f4)])
        tab.box_burst.setChecked(True)

        captured = {}

        class _FakeWorker:
            def __init__(self, paths, settings, grouped_panels=None):
                captured["settings"] = settings
                captured["grouped"] = grouped_panels
                self.progress = type("Sig", (), {"connect": lambda *a: None})()
                self.task_finished = type("Sig", (), {"connect": lambda *a: None})()
                self.cancelled = type("Sig", (), {"connect": lambda *a: None})()
                self.error = type("Sig", (), {"connect": lambda *a: None})()

            def start(self):
                pass

        with patch("gui.tab_panorama.PanoramaStitchWorker", _FakeWorker):
            tab._start_stitching(is_preview=False)

        assert captured["settings"].burst_use_mask is False
        assert captured["settings"].use_auto_mask is True
    finally:
        close_widget(tab, qapp)

    # Verificar que stack_and_stitch_nightscape_panorama respeta burst_use_mask
    seen_use_masks = []

    def _fake_stack(group, mount_mode="tripod", use_mask=False, abort_flag=None):
        seen_use_masks.append(use_mask)
        return dummy.copy()

    with patch("core.panorama.stitcher.stack_panel_group", side_effect=_fake_stack), \
         patch("core.panorama.stitcher.stitch_nightscape_panorama", return_value="OK"):
        res = stack_and_stitch_nightscape_panorama(
            [[str(f1), str(f2)], [str(f3), str(f4)]],
            settings=PanoramaSettings(use_auto_mask=True, burst_use_mask=False),
        )
    assert res == "OK"
    assert seen_use_masks == [False, False]
