"""Test suite for 3x3 Optical Field Diagnostics.
Verifies that:
1. Flat, well-corrected fields are classified as 'OK'.
2. Symmetrical corner degradation is classified as 'FIELD_CURVATURE'.
3. Asymmetric lateral degradation is classified as 'SENSOR_TILT'.
4. Landscape nightscapes (bottom row with zero stars / NaNs) are evaluated safely without errors.
5. Session-level aggregation correctly isolates systematic hardware tilt/curvature across frames.
6. Backward compatibility of extract_star_metrics (both 6-tuple and 7-tuple unpacking).
"""

import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.frame_culling import (
    FrameQualityResult,
    compute_3x3_optical_diagnosis,
    diagnose_session_optics,
    extract_star_metrics,
)


def test_flat_optical_field():
    """Verify that a uniform optical field is classified as OK."""
    h, w = 3000, 3000
    stars = []
    # Place 4 stars in each of the 9 cells, all with FWHM ~ 2.5 and ECC ~ 0.25
    for r in range(3):
        for c in range(3):
            base_y = r * 1000 + 200
            base_x = c * 1000 + 200
            for i in range(4):
                sy = base_y + i * 150
                sx = base_x + i * 150
                stars.append((float(sx), float(sy), 2.5 + 0.05 * (i % 2), 0.25))

    diag = compute_3x3_optical_diagnosis(stars, h, w)
    assert diag["defect_type"] == "OK", f"Expected OK, got {diag['defect_type']}"
    assert diag["total_tilt"] < 0.10, f"Unexpected tilt: {diag['total_tilt']}"
    assert diag["curvature_ratio"] < 0.10, f"Unexpected curvature: {diag['curvature_ratio']}"
    print("[PASS] Test 1: Flat optical field correctly classified as OK.")


def test_field_curvature():
    """Verify that symmetrical corner degradation is classified as FIELD_CURVATURE."""
    h, w = 3000, 3000
    stars = []
    # Center (1, 1): FWHM ~ 2.2
    # 4 Corners (0,0), (0,2), (2,0), (2,2): FWHM ~ 3.4 (+55% curvature, symmetrical)
    # Edge centers (0,1), (1,0), (1,2), (2,1): FWHM ~ 2.6
    for r in range(3):
        for c in range(3):
            base_y = r * 1000 + 200
            base_x = c * 1000 + 200
            if (r, c) == (1, 1):
                fwhm = 2.2
            elif (r, c) in [(0, 0), (0, 2), (2, 0), (2, 2)]:
                fwhm = 3.4
            else:
                fwhm = 2.6

            for i in range(4):
                sy = base_y + i * 150
                sx = base_x + i * 150
                stars.append((float(sx), float(sy), fwhm, 0.30))

    diag = compute_3x3_optical_diagnosis(stars, h, w)
    assert diag["defect_type"] == "FIELD_CURVATURE", f"Expected FIELD_CURVATURE, got {diag['defect_type']}"
    assert diag["curvature_ratio"] >= 0.35, f"Curvature ratio too low: {diag['curvature_ratio']}"
    assert diag["total_tilt"] < 0.12, f"Unexpected tilt detected in symmetric field: {diag['total_tilt']}"
    print(f"  Curvature ratio: +{diag['curvature_ratio']*100:.1f}%")
    print("[PASS] Test 2: Symmetric corner degradation classified as FIELD_CURVATURE.")


def test_sensor_tilt_horizontal():
    """Verify that horizontal asymmetry (left vs right) is classified as SENSOR_TILT."""
    h, w = 3000, 3000
    stars = []
    # Left column (c=0): FWHM ~ 3.8 px (defocused/tilted)
    # Center column (c=1): FWHM ~ 2.8 px
    # Right column (c=2): FWHM ~ 2.1 px (in focus)
    for r in range(3):
        for c in range(3):
            base_y = r * 1000 + 200
            base_x = c * 1000 + 200
            fwhm = 3.8 if c == 0 else (2.8 if c == 1 else 2.1)
            for i in range(4):
                sy = base_y + i * 150
                sx = base_x + i * 150
                stars.append((float(sx), float(sy), fwhm, 0.25))

    diag = compute_3x3_optical_diagnosis(stars, h, w)
    assert diag["defect_type"] == "SENSOR_TILT", f"Expected SENSOR_TILT, got {diag['defect_type']}"
    assert diag["tilt_x"] >= 0.50, f"Horizontal tilt too low: {diag['tilt_x']}"
    assert "horizontal" in diag["diagnosis_msg"]
    print(f"  Horizontal Tilt: {diag['tilt_x']*100:.1f}%")
    print("[PASS] Test 3: Horizontal asymmetry classified as SENSOR_TILT.")


def test_nightscape_with_dark_ground():
    """Verify that nightscapes with dark foreground (empty bottom row) evaluate safely."""
    h, w = 3000, 3000
    stars = []
    # Top two rows (r=0 and r=1) have stars with good focus (FWHM 2.4)
    # Bottom row (r=2) has NO stars (landscape ground)
    for r in range(2):
        for c in range(3):
            base_y = r * 1000 + 200
            base_x = c * 1000 + 200
            for i in range(4):
                sy = base_y + i * 150
                sx = base_x + i * 150
                stars.append((float(sx), float(sy), 2.4, 0.20))

    diag = compute_3x3_optical_diagnosis(stars, h, w)
    # Bottom row should be all NaNs
    for c in range(3):
        assert math.isnan(diag["grid_fwhm"][2][c]), f"Expected NaN at [2][{c}], got {diag['grid_fwhm'][2][c]}"
    # Should evaluate as OK for the visible sky without raising exceptions
    assert diag["defect_type"] == "OK", f"Expected OK, got {diag['defect_type']}"
    print("[PASS] Test 4: Nightscape with dark ground evaluated safely with NaNs in ground cells.")


def test_session_level_diagnostics():
    """Verify that session aggregation correctly detects systematic optical tilt across multiple frames."""
    frames = []
    # Create 8 frames with systematic sensor tilt (tilt_ratio ~ 0.28)
    for i in range(8):
        f = FrameQualityResult(
            filepath=f"frame_{i}.tif",
            filename=f"frame_{i}.tif",
            fwhm=2.8,
            eccentricity=0.35,
            star_count=350,
            score=78.0,
            status="ACCEPTABLE",
            status_label="🟡 Aceptable",
            defect_reason="",
            is_recommended=True,
            bg_noise=0.01,
            center_ecc=0.28,
            corner_ecc=0.45,
            grid_3x3_fwhm=[[3.8, 2.8, 2.1], [3.7, 2.7, 2.0], [3.9, 2.9, 2.2]],
            grid_3x3_ecc=[[0.4, 0.3, 0.2], [0.4, 0.3, 0.2], [0.4, 0.3, 0.2]],
            optical_tilt_ratio=0.28,
            optical_curvature_ratio=0.08,
            optical_defect="SENSOR_TILT",
            optical_diagnosis_msg="Inclinación/Tilt mecánico horizontal (28%)"
        )
        frames.append(f)

    # Plus 2 frames with transient cloud
    for i in range(2):
        f = FrameQualityResult(
            filepath=f"frame_cloud_{i}.tif",
            filename=f"frame_cloud_{i}.tif",
            fwhm=4.5,
            eccentricity=0.55,
            star_count=50,
            score=30.0,
            status="DEFECTIVE",
            status_label="🔴 Nubes",
            defect_reason="Nubes",
            is_recommended=False,
            bg_noise=0.02,
            center_ecc=0.45,
            corner_ecc=0.60
        )
        frames.append(f)

    session_diag = diagnose_session_optics(frames)
    assert session_diag["has_systematic_defect"] is True
    assert session_diag["defect_type"] == "SENSOR_TILT"
    assert "Inclinación sistemática" in session_diag["summary"]
    assert session_diag["session_grid_fwhm"] is not None
    assert session_diag["session_grid_fwhm"][0][0] > session_diag["session_grid_fwhm"][0][2]
    print(f"  Session summary: {session_diag['summary']}")
    print("[PASS] Test 5: Session optical diagnosis correctly identified systematic sensor tilt.")


def test_backward_compatibility():
    """Verify that extract_star_metrics supports both 6-tuple and 7-tuple unpacking with real 3x3 data."""
    h, w = 450, 450
    img = np.full((h, w), 0.05, dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    # Add 2 stars in each of the 3x3 cells (18 stars total) with Gaussian profiles
    for r in range(3):
        for c in range(3):
            for k in range(2):
                cy = r * 150 + 45 + k * 55
                cx = c * 150 + 45 + k * 55
                img += 0.8 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 1.6 ** 2)).astype(np.float32)

    # 1. Unpacking 6 items (legacy signature)
    ret6 = extract_star_metrics(img, max_stars_to_profile=30, return_optical_grid=False)
    assert len(ret6) == 6, f"Expected 6 items, got {len(ret6)}"
    fwhm, ecc, stars, bg_noise, c_ecc, cor_ecc = ret6
    assert stars >= 12

    # 2. Unpacking 7 items (extended signature)
    ret7 = extract_star_metrics(img, max_stars_to_profile=30, return_optical_grid=True)
    assert len(ret7) == 7, f"Expected 7 items, got {len(ret7)}"
    fwhm, ecc, stars, bg_noise, c_ecc, cor_ecc, opt_diag = ret7
    assert isinstance(opt_diag, dict)
    assert opt_diag.get("defect_type") == "OK"
    print("[PASS] Test 6: extract_star_metrics backward compatibility verified successfully.")


if __name__ == "__main__":
    print("\n=== RUNNING 3X3 OPTICAL DIAGNOSTICS TEST SUITE ===")
    test_flat_optical_field()
    test_field_curvature()
    test_sensor_tilt_horizontal()
    test_nightscape_with_dark_ground()
    test_session_level_diagnostics()
    test_backward_compatibility()
    print("\nALL 3X3 OPTICAL DIAGNOSTICS TESTS PASSED SUCCESSFULLY!")
