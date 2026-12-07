import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from PySide6.QtWidgets import QApplication

# Ensure QApplication exists for GUI component testing
app = QApplication.instance() or QApplication([])

from gui.tab_eclipse import EclipseWorker, EclipseTab

def test_hdr_fusion_worker_caching():
    """Verify that EclipseWorker reuses cached aligned images when provided."""
    dummy_img1 = np.ones((50, 50, 3), dtype=np.float32) * 0.1
    dummy_img2 = np.ones((50, 50, 3), dtype=np.float32) * 0.2
    cached_aligned = [dummy_img1, dummy_img2]
    cached_centers = [(25.0, 25.0, 10.0), (25.0, 25.0, 10.0)]
    cached_shifts = [(0.0, 0.0), (0.0, 0.0)]

    params = {
        "files": ["file1.tif", "file2.tif"],
        "exposures": [1.0, 2.0],
        "cached_aligned_images": cached_aligned,
        "cached_final_centers": cached_centers,
        "cached_shifts": cached_shifts,
        "sat_thresh": 0.9,
        "asinh_factor": 0.0,
        "mode": "solar",
        "subtract_sky": False,
        "auto_wb_corona": False,
        "gradual_handover": False
    }

    worker = EclipseWorker("hdr_fusion", params)
    
    # Track finished signal
    result_box = []
    worker.finished.connect(lambda res, task: result_box.append((res, task)))
    
    # Run synchronously in test
    worker.run()

    assert len(result_box) == 1
    result, task_type = result_box[0]
    assert task_type == "hdr_fusion"
    assert result["was_cached"] is True
    assert result["aligned_images"] is cached_aligned
    assert result["centers"] == cached_centers
    assert result["shifts"] == cached_shifts
    assert result["hdr_raw"] is not None

def test_hdr_cache_key_matching():
    """Verify cache key generation logic in EclipseTab."""
    tab = EclipseTab()
    
    # Set dummy files
    tab.bracketing_files = [
        {"filepath": "f1.nef", "filename": "f1.nef", "exposure_s": 0.01, "shutter_str": "1/100s", "iso": 100, "cx": 100.0, "cy": 100.0, "radius": 50.0, "is_ref": True, "shift_x": 0.0, "shift_y": 0.0},
        {"filepath": "f2.nef", "filename": "f2.nef", "exposure_s": 0.1, "shutter_str": "1/10s", "iso": 100, "cx": 102.5, "cy": 99.0, "radius": 50.0, "is_ref": False, "shift_x": -2.5, "shift_y": 1.0},
    ]
    tab._refresh_table()

    # Pre-populate cache
    active_files = ("f1.nef", "f2.nef")
    active_centers = ((100.0, 100.0, 50.0), (102.5, 99.0, 50.0))
    key = (active_files, active_centers, 0, True, False, 3000)
    
    tab.cached_aligned_data = {
        "key": key,
        "aligned_images": [np.zeros((10, 10, 3), dtype=np.float32)],
        "final_centers": active_centers,
        "shifts": [(0.0, 0.0), (-2.5, 1.0)]
    }

    # If we clear files, cache must be invalidated
    tab._on_clear_bracketing_clicked()
    assert tab.cached_aligned_data is None
    assert tab._current_hdr_cache_key is None

def test_tab_fuse_hdr_flow_caching():
    """Verify consecutive fuse_hdr calls in EclipseTab populate and use the cache."""
    tab = EclipseTab()
    tab.bracketing_files = [
        {"filepath": "f1.nef", "filename": "f1.nef", "exposure_s": 0.01, "shutter_str": "1/100s", "iso": 100, "cx": 100.0, "cy": 100.0, "radius": 50.0, "is_ref": True, "shift_x": 0.0, "shift_y": 0.0},
        {"filepath": "f2.nef", "filename": "f2.nef", "exposure_s": 0.1, "shutter_str": "1/10s", "iso": 100, "cx": 102.5, "cy": 99.0, "radius": 50.0, "is_ref": False, "shift_x": -2.5, "shift_y": 1.0},
    ]
    tab._refresh_table()

    # First call: cache is empty
    assert tab.cached_aligned_data is None
    with patch.object(EclipseWorker, 'start', lambda self: None):
        tab._on_fuse_hdr_clicked()
        assert tab.worker is not None
        assert "cached_aligned_images" not in tab.worker.params

        # Simulate worker finishing
        mock_aligned = [np.ones((20, 20, 3), dtype=np.float32), np.ones((20, 20, 3), dtype=np.float32)]
        mock_result = {
            "hdr_raw": np.ones((20, 20, 3), dtype=np.float32),
            "hdr_image": np.ones((20, 20, 3), dtype=np.float32),
            "centers": [(100.0, 100.0, 50.0), (102.5, 99.0, 50.0)],
            "shifts": [(0.0, 0.0), (-2.5, 1.0)],
            "ref_idx": 0,
            "aligned_images": mock_aligned,
            "was_cached": False
        }
        tab._on_worker_finished(mock_result, "hdr_fusion")

        # Cache should now be stored
        assert tab.cached_aligned_data is not None
        assert tab.cached_aligned_data["aligned_images"] is mock_aligned

        # Second call with same files: should use cached images
        tab._on_fuse_hdr_clicked()
        assert tab.worker is not None
        assert "cached_aligned_images" in tab.worker.params
        assert tab.worker.params["cached_aligned_images"] is mock_aligned

        # Modify geometry spin box -> cache should be invalidated
        tab.table_brack.selectRow(0)
        tab.spin_cx.setValue(120.0)
        assert tab.cached_aligned_data is None


def test_hdr_fusion_crop_roi_preserves_raw_bracketing_centers():
    """Verify that when crop_roi is enabled, raw bracketing centers are preserved in table and cache hits on second run."""
    tab = EclipseTab()
    tab.chk_crop_roi.setChecked(True)
    raw_c1 = (4000.0, 2000.0, 380.0)
    raw_c2 = (4005.0, 1995.0, 380.0)
    tab.bracketing_files = [
        {"filepath": "f1.nef", "filename": "f1.nef", "exposure_s": 0.01, "shutter_str": "1/100s", "iso": 100, "cx": raw_c1[0], "cy": raw_c1[1], "radius": raw_c1[2], "is_ref": True, "shift_x": 0.0, "shift_y": 0.0},
        {"filepath": "f2.nef", "filename": "f2.nef", "exposure_s": 0.1, "shutter_str": "1/10s", "iso": 100, "cx": raw_c2[0], "cy": raw_c2[1], "radius": raw_c2[2], "is_ref": False, "shift_x": -5.0, "shift_y": 5.0},
    ]
    tab._refresh_table()

    with patch.object(EclipseWorker, 'start', lambda self: None):
        tab._on_fuse_hdr_clicked()
        assert tab.worker is not None
        assert tab.worker.params["centers"] == [raw_c1, raw_c2]
        assert "cached_aligned_images" not in tab.worker.params

        # Simulate worker with crop_roi returning cropped centers (1500, 1500) and raw_centers (4000, 2000)
        cropped_c1 = (1500.0, 1500.0, 380.0)
        cropped_c2 = (1495.0, 1505.0, 380.0)
        mock_aligned = [np.ones((20, 20, 3), dtype=np.float32), np.ones((20, 20, 3), dtype=np.float32)]
        mock_result = {
            "hdr_raw": np.ones((20, 20, 3), dtype=np.float32),
            "hdr_image": np.ones((20, 20, 3), dtype=np.float32),
            "centers": [cropped_c1, cropped_c2],
            "raw_centers": [raw_c1, raw_c2],
            "shifts": [(0.0, 0.0), (-5.0, 5.0)],
            "ref_idx": 0,
            "aligned_images": mock_aligned,
            "fused_geom": cropped_c1,
            "was_cached": False
        }
        tab._on_worker_finished(mock_result, "hdr_fusion")

        # Crucial check: bracketing_files MUST retain the original RAW centers, NOT the cropped ones!
        assert tab.bracketing_files[0]["cx"] == 4000.0
        assert tab.bracketing_files[0]["cy"] == 2000.0
        assert tab.bracketing_files[1]["cx"] == 4005.0
        assert tab.bracketing_files[1]["cy"] == 1995.0

        # Fused geometry for filters/canvas should be the cropped geometry
        assert tab.fused_hdr_geom == (1500.0, 1500.0, 380.0)
        active_geom = tab._get_active_geometry_for_image(tab.fused_hdr_img)
        assert active_geom == (1500.0, 1500.0, 380.0)

        # Second call to fuse HDR: MUST match cache key and reuse cached aligned images!
        tab._on_fuse_hdr_clicked()
        assert tab.worker is not None
        assert "cached_aligned_images" in tab.worker.params
        assert tab.worker.params["cached_aligned_images"] is mock_aligned
        assert tab.worker.params["cached_final_centers"] == [cropped_c1, cropped_c2]
