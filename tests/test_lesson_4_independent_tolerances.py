"""Test suite for Independent Tolerance Thresholds:
Independencia en Umbrales de Tolerancia:
Ningún algoritmo de verificación debe derivar su umbral de tolerancia a partir de la
magnitud de la variable analizada, para evitar que una anomalía extrema incremente
su propio margen de aceptación.
"""
import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.frame_culling import (
    FrameQualityResult,
    evaluate_session_quality,
    pick_best_reference_frame,
)


def test_degraded_session_does_not_inflate_eccentricity_threshold():
    """Principle 5.4 (Anti-Pattern B): A session where tracking failed and median eccentricity
    is high (e.g. 0.72) must NOT raise ecc_outlier_thresh to 0.94 and auto-validate defective frames.
    The hard ceiling MAX_USABLE_ECC (0.70) must strictly reject them.
    """
    # Create 8 frames with severe trailing (c_ecc ~ 0.72 - 0.76)
    bad_session = [
        FrameQualityResult(
            filepath=f"windy_frame_{i}.tif",
            filename=f"windy_frame_{i}.tif",
            fwhm=3.5,
            eccentricity=0.74,
            star_count=400,
            score=50.0,
            status="ACCEPTABLE",
            status_label="🟡 Aceptable",
            defect_reason="",
            is_recommended=True,
            bg_noise=0.01,
            center_ecc=0.72 + 0.01 * (i % 4),  # 0.72 - 0.75
            corner_ecc=0.78
        )
        for i in range(8)
    ]

    # Evaluate session quality
    evaluated = evaluate_session_quality(bad_session, profile_mode="wide_angle")

    # In wide_angle, without hard clamp: ecc_outlier_thresh was max(0.66, 0.73 + 0.22) = 0.95!
    # With Principle 5.4 hard clamp: ecc_outlier_thresh is clamped to <= 0.70.
    # Therefore, all frames with center_ecc >= 0.71 must be classified as DEFECTIVE.
    defective_count = sum(1 for r in evaluated if r.status == "DEFECTIVE" and not r.is_recommended)
    assert defective_count == len(bad_session), (
        f"Expected all {len(bad_session)} severely trailed frames to be DEFECTIVE, "
        f"but got {defective_count} defective."
    )
    for r in evaluated:
        assert not r.is_recommended
        assert "Trepidación" in r.defect_reason or "anómala" in r.defect_reason
    print("[PASS] Test 1: Degraded session does not inflate eccentricity acceptance threshold.")


def test_single_frame_fatal_defect_cannot_be_pardoned_by_batch():
    """Principle 5.4: A frame flagged with an individual fatal physical defect
    (e.g. c_ecc >= 0.75 or stars < 6) in analyze_single_frame must never be
    pardoned or reclassified as ACCEPTABLE/EXCELLENT by batch evaluation.
    """
    # 5 good frames
    good_frames = [
        FrameQualityResult(
            filepath=f"good_{i}.tif",
            filename=f"good_{i}.tif",
            fwhm=2.8,
            eccentricity=0.30,
            star_count=600,
            score=90.0,
            status="EXCELLENT",
            status_label="🟢 Excelente",
            defect_reason="",
            is_recommended=True,
            bg_noise=0.01,
            center_ecc=0.28,
            corner_ecc=0.34
        )
        for i in range(5)
    ]

    # 1 critically trailed frame already flagged as DEFECTIVE
    fatally_trailed = FrameQualityResult(
        filepath="shaken.tif",
        filename="shaken.tif",
        fwhm=3.0,
        eccentricity=0.76,
        star_count=580,
        score=25.0,
        status="DEFECTIVE",
        status_label="🔴 Movida (Viento / Deriva)",
        defect_reason="Trepidación central severa (0.76 >= 0.75)",
        is_recommended=False,
        bg_noise=0.01,
        center_ecc=0.76,
        corner_ecc=0.82
    )

    all_frames = good_frames + [fatally_trailed]
    evaluated = evaluate_session_quality(all_frames, profile_mode="wide_angle")

    shaken_res = [r for r in evaluated if r.filename == "shaken.tif"][0]
    assert shaken_res.status == "DEFECTIVE", f"Expected DEFECTIVE, got {shaken_res.status}"
    assert not shaken_res.is_recommended, "Fatal defect frame must NOT be recommended"
    assert "Trepidación central severa" in shaken_res.defect_reason
    print("[PASS] Test 2: Single frame fatal defect is strictly preserved and cannot be pardoned.")


def test_cloudy_session_minimum_stars_floor():
    """Principle 5.4: When clouds obscure the sky and session_median_stars collapses to ~8,
    the clouds rejection threshold must NOT drop below the independent physical floor (6 stars).
    A frame with only 2 stars must be rejected regardless of session median.
    """
    # 6 frames in heavily clouded night (median stars = 8)
    clouded_session = [
        FrameQualityResult(
            filepath=f"cloud_{i}.tif",
            filename=f"cloud_{i}.tif",
            fwhm=3.2,
            eccentricity=0.35,
            star_count=8,
            score=45.0,
            status="ACCEPTABLE",
            status_label="🟡 Aceptable",
            defect_reason="",
            is_recommended=True,
            bg_noise=0.01,
            center_ecc=0.32,
            corner_ecc=0.38
        )
        for i in range(6)
    ]

    # Frame with 2 stars and no pre-set DEFECTIVE flag so batch culling (clouds floor) is exercised
    overcast_frame = FrameQualityResult(
        filepath="overcast.tif",
        filename="overcast.tif",
        fwhm=3.2,
        eccentricity=0.35,
        star_count=2,
        score=60.0,
        status="ACCEPTABLE",
        status_label="🟡 Aceptable",
        defect_reason="",
        is_recommended=True,
        bg_noise=0.01,
        center_ecc=0.32,
        corner_ecc=0.38
    )

    all_frames = clouded_session + [overcast_frame]
    evaluated = evaluate_session_quality(all_frames, profile_mode="wide_angle")

    overcast_res = [r for r in evaluated if r.filename == "overcast.tif"][0]
    assert overcast_res.status == "DEFECTIVE", "Overcast frame must be DEFECTIVE"
    assert not overcast_res.is_recommended, "Overcast frame must not be recommended"
    assert "Caída de estrellas" in overcast_res.defect_reason

    # Test strict and balanced modes enforce tighter thresholds than wide_angle (median_ecc ~0.32 -> strict~0.50, balanced~0.58)
    strict_res = evaluate_session_quality(
        clouded_session + [FrameQualityResult(
            filepath="borderline.tif", filename="borderline.tif", fwhm=3.2, eccentricity=0.55,
            star_count=6, score=70.0, status="ACCEPTABLE", status_label="🟡 Aceptable",
            defect_reason="", is_recommended=True, bg_noise=0.01, center_ecc=0.55, corner_ecc=0.58,
        )],
        profile_mode="strict",
    )
    border_strict = [r for r in strict_res if r.filename == "borderline.tif"][0]
    assert border_strict.status == "DEFECTIVE"
    balanced_res = evaluate_session_quality(
        clouded_session + [FrameQualityResult(
            filepath="borderline.tif", filename="borderline.tif", fwhm=3.2, eccentricity=0.55,
            star_count=6, score=70.0, status="ACCEPTABLE", status_label="🟡 Aceptable",
            defect_reason="", is_recommended=True, bg_noise=0.01, center_ecc=0.55, corner_ecc=0.58,
        )],
        profile_mode="balanced",
    )
    border_balanced = [r for r in balanced_res if r.filename == "borderline.tif"][0]
    assert border_balanced.status in ("EXCELLENT", "ACCEPTABLE")
    print("[PASS] Test 3: Cloudy session preserves independent minimum physical star count floor.")


def test_extreme_fwhm_anomaly_does_not_inflate_fwhm_baseline():
    """Principle 5.4 (Anti-Pattern A): An extreme FWHM anomaly (e.g. FWHM = 50 px or 20 px blob)
    must NOT inflate the baseline best_fwhm or cause itself to be accepted.
    """
    good_frames = [
        FrameQualityResult(
            filepath=f"fwhm_ok_{i}.tif",
            filename=f"fwhm_ok_{i}.tif",
            fwhm=2.6 + 0.1 * i,  # 2.6, 2.7, 2.8, 2.9, 3.0
            eccentricity=0.25,
            star_count=500,
            score=92.0,
            status="EXCELLENT",
            status_label="🟢 Excelente",
            defect_reason="",
            is_recommended=True,
            bg_noise=0.01,
            center_ecc=0.22,
            corner_ecc=0.28
        )
        for i in range(5)
    ]

    # Extreme defocus anomaly
    defocused_frame = FrameQualityResult(
        filepath="defocused.tif",
        filename="defocused.tif",
        fwhm=35.0,  # Huge blurred disk
        eccentricity=0.25,
        star_count=450,
        score=70.0,
        status="ACCEPTABLE",
        status_label="🟡 Aceptable",
        defect_reason="",
        is_recommended=True,
        bg_noise=0.01,
        center_ecc=0.22,
        corner_ecc=0.28
    )

    all_frames = good_frames + [defocused_frame]
    evaluated = evaluate_session_quality(all_frames, profile_mode="wide_angle")

    defocused_res = [r for r in evaluated if r.filename == "defocused.tif"][0]
    assert defocused_res.status == "DEFECTIVE", f"Expected DEFECTIVE, got {defocused_res.status}"
    assert not defocused_res.is_recommended, "Defocus anomaly must be rejected"
    assert "FWHM inflado" in defocused_res.defect_reason

    # Verify best reference selection is not confused by the anomaly
    best = pick_best_reference_frame(evaluated)
    assert best is not None
    assert best.filename == "fwhm_ok_0.tif"
    assert best.fwhm < 3.0
    print("[PASS] Test 4: Extreme FWHM anomaly does not inflate baseline and is rejected.")


if __name__ == "__main__":
    test_degraded_session_does_not_inflate_eccentricity_threshold()
    test_single_frame_fatal_defect_cannot_be_pardoned_by_batch()
    test_cloudy_session_minimum_stars_floor()
    test_extreme_fwhm_anomaly_does_not_inflate_fwhm_baseline()
    print("\nALL LESSON 4 (INDEPENDENT TOLERANCES) VERIFICATION CHECKS PASSED!")
