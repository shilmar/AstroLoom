"""Tests para la función Stamp Visible (Ctrl+Alt+Shift+E) del Revelador."""
import numpy as np

from core.mask_layers import (
    BLEND_MODE_NORMAL,
    LAYER_KIND_IMAGE,
    MASK_TYPE_GRADIENT_LINEAR,
    MASK_TYPE_IMAGE_RASTER,
    MaskLayer,
)
from gui.developer.developer_state import DeveloperState
from gui.developer.io_project_manager import (
    ProjectIOController,
    _prepare_export_sky_mask,
    compute_stamp_visible_image,
)
from gui.developer.pipeline import apply_developer_pipeline


def _make_job(img: np.ndarray, mask: np.ndarray, layers: list, state: DeveloperState) -> dict:
    return {
        "image_32bit": img,
        "image_starless": None,
        "image_stars": None,
        "current_mask": mask,
        "view_layer_mode": 0,
        "star_intensity": 1.0,
        "starless_params": {},
        "cached_starless_ai": None,
        "starless_ai_enabled": False,
        "cached_ground_ai": None,
        "state": state,
        "curve_luts": {},
        "psf_kernel": None,
        "mask_layers": layers,
        "has_image_layers": any(l.layer_kind == LAYER_KIND_IMAGE for l in layers),
    }


def test_stamp_visible_is_pixel_identical_without_double_post_layer_fx():
    rng = np.random.default_rng(7)
    img = np.clip(rng.uniform(0.05, 0.35, size=(64, 80, 3)), 0.0, 1.0).astype(np.float32)
    mask = np.zeros((64, 80), dtype=np.float32)
    mask[:32, :] = 1.0

    state = DeveloperState(
        bp_val=0.0,
        mtf_val=0.25,
        contrast_val=15,
        sat_sky_val=120,
        sharp_amount=60,
        clarity_log_val=25,
        ond_est_val=20,
        gnd_antihalo_val=40,
    )
    orig_layers = [
        MaskLayer(
            name="Grad",
            mask_type=MASK_TYPE_GRADIENT_LINEAR,
            exposure=0.35,
            saturation=1.25,
            opacity=0.8,
        )
    ]

    _, full_mask = _prepare_export_sky_mask(mask, img.shape[:2])

    before = apply_developer_pipeline(
        target_img=img,
        state=state,
        precomputed_mask=full_mask,
        mask_layers=orig_layers,
        is_preview=False,
        is_scrubbing=False,
        full_shape=img.shape[:2],
    )

    stamped = compute_stamp_visible_image(_make_job(img, mask, orig_layers, state))
    assert stamped.dtype == np.float32
    assert stamped.shape == img.shape
    assert float(stamped.min()) >= 0.0 and float(stamped.max()) <= 1.0

    stamp_layer = MaskLayer(
        name="Sello visible",
        layer_kind=LAYER_KIND_IMAGE,
        mask_type=MASK_TYPE_IMAGE_RASTER,
        image_data=stamped,
        blend_mode=BLEND_MODE_NORMAL,
        opacity=1.0,
    )
    after = apply_developer_pipeline(
        target_img=img,
        state=state,
        precomputed_mask=full_mask,
        mask_layers=[stamp_layer] + orig_layers,
        is_preview=False,
        is_scrubbing=False,
        full_shape=img.shape[:2],
    )
    assert np.allclose(after, before, atol=1e-4)

    # Al desactivar la capa sellada se recupera exactamente la pila original
    stamp_layer.enabled = False
    reverted = apply_developer_pipeline(
        target_img=img,
        state=state,
        precomputed_mask=full_mask,
        mask_layers=[stamp_layer] + orig_layers,
        is_preview=False,
        is_scrubbing=False,
        full_shape=img.shape[:2],
    )
    assert np.allclose(reverted, before, atol=1e-5)


def test_stamp_visible_without_image_shows_notice():
    class _DummyHost:
        image_32bit = None

        def __init__(self):
            self.notices = []

        def show_canvas_notice(self, text: str) -> None:
            self.notices.append(text)

    host = _DummyHost()
    ctrl = ProjectIOController(host)
    ctrl.stamp_visible_layer()
    assert host.notices
    assert getattr(host, "_stamp_worker", None) is None
