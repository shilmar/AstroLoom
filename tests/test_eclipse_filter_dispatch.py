"""Tests del despacho unificado de filtros coronales y NRGF partial_annuli='chain' en Rust."""
import numpy as np
import pytest

from core.eclipse import apply_nrgf
from gui.tab_eclipse import _dispatch_coronal_filter


def _synthetic_eclipse_rgb(h=96, w=96, cx=48.0, cy=48.0, r=18.0):
    y, x = np.indices((h, w), dtype=np.float32)
    dist = np.hypot(x - cx, y - cy)
    corona = np.where(dist >= r, 0.35 / np.maximum(dist - r + 2.0, 1.0), 0.0).astype(np.float32)
    return np.stack([corona * 1.05, corona, corona * 0.92], axis=-1)


@pytest.mark.parametrize("filter_id", [
    "steerable_g2",
    "larson_sekanina",
    "swap",
    "mgn",
    "nafe",
    "wow",
    "fnrgf",
    "dark_structure",
    "nrgf",
])
@pytest.mark.parametrize("per_filter_keys", [False, True])
def test_dispatch_all_coronal_filters(filter_id, per_filter_keys):
    img = _synthetic_eclipse_rgb()
    out = _dispatch_coronal_filter(
        filter_id,
        img,
        cx=48.0,
        cy=48.0,
        mask_r=18.0,
        params={"use_detail_rings": False},
        per_filter_keys=per_filter_keys,
    )
    assert out is not None
    assert out.shape == img.shape
    assert np.isfinite(out).all()


def test_nrgf_partial_annuli_validation_and_modes():
    img = _synthetic_eclipse_rgb(100, 100, 20.0, 20.0, 14.0)
    out_obs = apply_nrgf(img, 20.0, 20.0, radius_min=14.0, partial_annuli="observed")
    out_chain = apply_nrgf(img, 20.0, 20.0, radius_min=14.0, partial_annuli="chain")
    assert out_obs.shape == img.shape and np.isfinite(out_obs).all()
    assert out_chain.shape == img.shape and np.isfinite(out_chain).all()

    with pytest.raises(ValueError):
        apply_nrgf(img, 20.0, 20.0, radius_min=14.0, partial_annuli="invalid")
