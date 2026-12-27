"""Tests del despacho unificado de filtros coronales y NRGF partial_annuli='chain' en Rust."""
import numpy as np
import pytest

from core.eclipse import apply_larson_sekanina, apply_nafe, apply_nrgf, apply_wow_edge_aware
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
    assert float(np.max(np.abs(out_obs - out_chain))) > 1e-4, "partial_annuli='chain' debe diferir de 'observed' en encuadre descentrado"

    with pytest.raises(ValueError):
        apply_nrgf(img, 20.0, 20.0, radius_min=14.0, partial_annuli="invalid")


@pytest.mark.parametrize("filter_fn", [
    apply_larson_sekanina,
    apply_wow_edge_aware,
    apply_nafe,
])
def test_valid_mask_excludes_region_and_validates_shape(filter_fn):
    img_clean = _synthetic_eclipse_rgb(96, 96, 48.0, 48.0, 18.0)
    img_spike = img_clean.copy()
    valid_mask = np.ones((96, 96), dtype=bool)
    # Región anómala fuera del soporte válido
    valid_mask[20:32, 20:32] = False
    img_spike[20:32, 20:32] = 10.0

    kwargs = dict(center_x=48.0, center_y=48.0, radius_min=18.0, valid_mask=valid_mask)
    if filter_fn is apply_nafe:
        kwargs["sigma"] = 0.035

    out_clean = filter_fn(img_clean, **kwargs)
    out_spike = filter_fn(img_spike, **kwargs)
    assert np.isfinite(out_spike).all()
    # Los píxeles válidos lejos del parche no deben verse alterados por el pico enmascarado
    assert np.allclose(out_clean[60:80, 60:80], out_spike[60:80, 60:80], atol=1e-4)

    with pytest.raises(ValueError):
        filter_fn(img_clean, center_x=48.0, center_y=48.0, radius_min=18.0, valid_mask=np.ones((10, 10), dtype=bool))


def test_eclipse_table_outlier_warning_and_clear(qapp):
    from unittest.mock import patch
    from PySide6.QtCore import Qt
    from gui.tab_eclipse import EclipseTab
    from gui.theme import STATUS_WARNING
    from tests.conftest import close_widget

    tab = EclipseTab()
    try:
        tab.bracketing_files = [
            {"filepath": "ref.tif", "filename": "ref.tif", "exposure_s": 0.1, "shutter_str": "1/10s", "iso": 100, "cx": 100.0, "cy": 100.0, "radius": 50.0, "is_ref": True, "shift_x": 0.0, "shift_y": 0.0, "is_included": True},
            {"filepath": "bad.tif", "filename": "bad.tif", "exposure_s": 0.1, "shutter_str": "1/10s", "iso": 100, "cx": 100.0, "cy": 100.0, "radius": 50.0, "is_ref": False, "shift_x": 0.0, "shift_y": 0.0, "is_included": True},
        ]
        tab.ref_file_idx = 0
        with patch("gui.base_worker.run_latest_wins", lambda *args, **kwargs: None):
            tab._on_worker_finished([(100.0, 100.0, 50.0), (100.0, 100.0, 60.0)], "batch_detect")
        assert tab.bracketing_files[1]["is_included"] is False
        assert "outlier_warning" in tab.bracketing_files[1]
        assert tab.table_brack.item(1, 1).text().startswith("⚠ ")
        assert tab.table_brack.item(1, 1).toolTip() == tab.bracketing_files[1]["outlier_warning"]
        assert tab.table_brack.item(1, 1).foreground().color().name().lower() == STATUS_WARNING.lower()
        assert tab.table_brack.item(1, 6).checkState() == Qt.Unchecked

        # Re-detección correcta limpia la advertencia visual
        with patch("gui.base_worker.run_latest_wins", lambda *args, **kwargs: None):
            tab._on_worker_finished([(100.0, 100.0, 50.0), (100.5, 99.5, 50.1)], "batch_detect")
        assert "outlier_warning" not in tab.bracketing_files[1]
        assert not tab.table_brack.item(1, 1).text().startswith("⚠ ")
        assert tab.table_brack.item(1, 1).toolTip() == ""
    finally:
        close_widget(tab)
