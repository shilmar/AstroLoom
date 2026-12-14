"""Tests unitarios para orden de secciones en Startrails/Meteoros e integración de perfiles de lente en Meteoros."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _sample_lens_cfg() -> dict:
    return {
        "lens_name": "Test 14mm F1.8",
        "optical_center_x": 0.5,
        "optical_center_y": 0.5,
        "focal_length_norm_x": 0.5,
        "focal_length_norm_y": 0.5,
        "k1": -0.12,
        "k2": 0.0,
        "k3": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "tca_red": None,
        "tca_blue": None,
        "vignette_coeffs": None,
        "auto_crop": True,
        "apply_vignette": False,
    }


def _collapsible_titles(widget) -> list[str]:
    from PySide6.QtWidgets import QScrollArea
    from gui.widgets.collapsible_section import CollapsibleSection

    scroll = widget.findChild(QScrollArea)
    assert scroll is not None
    content = scroll.widget()
    layout = content.layout()
    titles = []
    for i in range(layout.count()):
        w = layout.itemAt(i).widget()
        if isinstance(w, CollapsibleSection):
            titles.append(w._raw_title if hasattr(w, "_raw_title") else w.lbl_title.text())
    return titles


def test_startrails_section_order_mask_before_algorithm(qapp):
    from gui.tab_startrails import StartrailsTab

    tab = StartrailsTab()
    titles = _collapsible_titles(tab)
    assert titles[:6] == [
        "1. Calibración y Tomas",
        "Corrección Óptica de Lente (.lcp)",
        "2. Fusión de Suelo Limpio (Separación Cielo / Suelo)",
        "3. Algoritmo de Trazas (Cielo)",
        "4. Vídeo Time-Lapse de la Circumpolar (Opcional)",
        "5. Exportación y Acabado",
    ]


def test_meteors_section_order_includes_lens_profile(qapp):
    from gui.tab_meteors import MeteorTab

    tab = MeteorTab()
    assert hasattr(tab, "lens_widget")
    titles = _collapsible_titles(tab)
    assert titles == [
        "1. Ingesta de Serie Temporal",
        "2. Corrección Óptica de Lente (.lcp)",
        "3. Máscara de Horizonte y Suelo",
        "4. Detector de Meteoros y Trazas",
        "5. Radiante Celeste y Clasificación",
        "6. Fusión Fotométrica y Acabado",
        "7. Exportación y Acabado",
    ]


def test_meteor_frame_cache_and_compose_apply_lens_config(tmp_path: Path):
    from core.lens_profiles import apply_lens_correction_to_frame
    from core.meteors import MeteorCandidate, ThreadSafeFrameCache, compose_meteor_shower_image

    f1 = tmp_path / "m1.tif"
    img = np.full((64, 96, 3), 0.05, dtype=np.float32)
    img[10:14, 15:45, :] = 0.9
    tifffile.imwrite(f1, img, photometric="rgb")

    lens_cfg = _sample_lens_cfg()
    cache = ThreadSafeFrameCache(max_items=4, lens_config=lens_cfg)
    loaded, scale = cache.get_or_load(str(f1))
    assert scale == 1.0
    expected = apply_lens_correction_to_frame(img, lens_cfg)
    assert np.allclose(loaded, expected, atol=1e-5)

    base = np.full((64, 96, 3), 0.05, dtype=np.float32)
    cand = MeteorCandidate(
        id=1,
        frame_index=0,
        filepath=str(f1),
        filename="m1.tif",
        bbox=(12, 8, 48, 16),
        start_pt=(15.0, 12.0),
        end_pt=(45.0, 12.0),
        length_px=30.0,
        thickness_px=3.0,
        is_meteor=True,
    )
    out = compose_meteor_shower_image(
        base_image=base,
        candidates=[cand],
        homographies_map={0: np.eye(3, dtype=np.float32)},
        lens_config=lens_cfg,
    )
    assert out.shape == (64, 96, 3)
    assert out.dtype == np.float32


def test_meteor_worker_scan_respects_mask_already_lens_corrected(qapp, tmp_path: Path):
    from gui.tab_meteors import MeteorWorker

    files = [str(tmp_path / "a.tif"), str(tmp_path / "b.tif")]
    fake_img = np.zeros((32, 48, 3), dtype=np.float32)
    mask = np.ones((32, 48), dtype=np.float32)
    lens_cfg = _sample_lens_cfg()

    worker = MeteorWorker(
        "scan_meteors",
        {
            "files": files,
            "ref_idx": 0,
            "mount_mode": "star_tracker",
            "ground_mask": mask,
            "lens_config": lens_cfg,
            "mask_already_lens_corrected": True,
        },
    )
    with (
        patch("gui.tab_meteors.load_fast_meteor_frame", return_value=(fake_img, 1.0)),
        patch("core.meteors.load_fast_meteor_frame", return_value=(fake_img, 1.0)),
        patch("core.lens_profiles.apply_lens_correction_to_frame", return_value=fake_img) as mock_rect_frame,
        patch("core.lens_profiles.apply_lens_correction_to_mask") as mock_rect_mask,
        patch("gui.tab_meteors.detect_streaks_in_frame", return_value=[]),
    ):
        worker._run_scan()

    assert mock_rect_frame.call_count >= 2
    mock_rect_mask.assert_not_called()
