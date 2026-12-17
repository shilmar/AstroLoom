import os
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.masking import estimate_horizon_angle
from tests.conftest import close_widget


def _make_tilted_sky_mask(h: int, w: int, tilt_deg: float) -> np.ndarray:
    """Genera una máscara cielo (1.0) / suelo (0.0) cuya frontera cae con ángulo `tilt_deg`."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    slope = np.tan(np.deg2rad(tilt_deg))
    horizon_y = (h * 0.55) + slope * (xx - w * 0.5)
    # Transición suave de ~2 px para simular borde guiado
    return np.clip(0.5 + (horizon_y - yy) * 0.5, 0.0, 1.0).astype(np.float32)


@pytest.mark.parametrize("tilt_deg", [4.2, -6.8, 12.5])
def test_estimate_horizon_angle_from_sky_mask_and_sign_consistency(tilt_deg):
    h, w = 240, 400
    mask = _make_tilted_sky_mask(h, w, tilt_deg)

    corr_angle = estimate_horizon_angle(sky_mask=mask)
    assert corr_angle is not None
    # Si el horizonte cae (+tilt_deg), la rotación para nivelar debe ser -tilt_deg
    assert abs(corr_angle - (-tilt_deg)) < 0.25

    # Verificar la misma convención que _apply_crop: cv2.getRotationMatrix2D(center, -angle, 1.0)
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -corr_angle, 1.0)
    leveled = cv2.warpAffine(mask, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = estimate_horizon_angle(sky_mask=leveled[:, 40:-40])
    assert residual is not None and abs(residual) < 0.25


def test_estimate_horizon_angle_ignores_mountain_peak_with_ransac():
    h, w = 240, 400
    tilt_deg = 5.0
    mask = _make_tilted_sky_mask(h, w, tilt_deg)
    # Añadir un pico montañoso pronunciado en el tercio central
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    peak = 55.0 * np.exp(-((xx - w * 0.5) / 28.0) ** 2)
    horizon_y = (h * 0.55) + np.tan(np.deg2rad(tilt_deg)) * (xx - w * 0.5) - peak
    mask_with_peak = np.clip(0.5 + (horizon_y - yy) * 0.5, 0.0, 1.0).astype(np.float32)

    corr_angle = estimate_horizon_angle(sky_mask=mask_with_peak)
    assert corr_angle is not None
    assert abs(corr_angle - (-tilt_deg)) < 0.5


@pytest.mark.parametrize("tilt_deg", [-4.5, 6.0])
def test_estimate_horizon_angle_fallback_from_image_with_stars(tilt_deg):
    h, w = 240, 400
    mask = _make_tilted_sky_mask(h, w, tilt_deg)
    sky_col = np.array([0.32, 0.36, 0.44], dtype=np.float32)
    gnd_col = np.array([0.04, 0.05, 0.04], dtype=np.float32)
    img = mask[..., None] * sky_col + (1.0 - mask[..., None]) * gnd_col

    # Estrellas puntuales en el cielo que no deben sesgar Hough
    rng = np.random.default_rng(42)
    for _ in range(120):
        sy = int(rng.integers(2, int(h * 0.4)))
        sx = int(rng.integers(2, w - 2))
        if mask[sy, sx] > 0.9:
            img[sy - 1:sy + 2, sx - 1:sx + 2] = 0.95

    corr_angle = estimate_horizon_angle(sky_mask=None, image_rgb=img)
    assert corr_angle is not None
    assert abs(corr_angle - (-tilt_deg)) < 0.6


def test_estimate_horizon_angle_returns_none_without_horizon():
    uniform_sky = np.ones((160, 240), dtype=np.float32)
    flat_img = np.full((160, 240, 3), 0.2, dtype=np.float32)
    assert estimate_horizon_angle(sky_mask=uniform_sky, image_rgb=flat_img) is None


def test_crop_toolbar_auto_level_updates_slider_and_canvas(qapp):
    from gui.tab_developer import DeveloperTab

    tab = DeveloperTab()
    try:
        h, w = 160, 320
        tilt_deg = 5.4
        mask = _make_tilted_sky_mask(h, w, tilt_deg)
        tab.image_32bit = np.broadcast_to(mask[..., None], (h, w, 3)).copy() * 0.4 + 0.05
        tab.current_mask = mask
        tab.proxy_mask = mask

        tab.btn_crop.setChecked(True)
        tab.btn_crop_auto_level.click()

        assert abs(tab.canvas.crop_angle - (-tilt_deg)) < 0.35
        assert tab.slider_crop_angle.value() == int(round(tab.canvas.crop_angle * 10.0))
    finally:
        close_widget(tab, qapp)
