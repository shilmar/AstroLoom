"""Test suite for Quality Statistics and Negative Noise Preservation:
1. Zero Placeholders in Quality Statistics (NaNs instead of 0.0 or 99.0).
2. Preserving Negative Noise Values during Calibration & Stacking.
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
from core.stacking import (
    calibrate_light,
    stream_stack_auto,
)


def test_zero_placeholders_statistics():
    """Verify that failed/clouded frames with NaNs do not pollute session medians or sorting."""
    # 5 good frames with FWHM ~ 3.0 px, eccentricity ~ 0.30
    good_frames = [
        FrameQualityResult(
            filepath=f"frame_{i}.tif",
            filename=f"frame_{i}.tif",
            fwhm=3.0 + 0.1 * i,
            eccentricity=0.30 + 0.02 * i,
            star_count=500 + i * 20,
            score=85.0,
            status="EXCELLENT",
            status_label="🟢 Excelente",
            defect_reason="",
            is_recommended=True,
            bg_noise=0.01,
            center_ecc=0.28 + 0.01 * i,
            corner_ecc=0.35
        )
        for i in range(5)
    ]

    # 2 failed / clouded frames where stars were undetectable (fwhm=NaN, ecc=NaN)
    failed_frames = [
        FrameQualityResult(
            filepath="frame_cloud_1.tif",
            filename="frame_cloud_1.tif",
            fwhm=float("nan"),
            eccentricity=float("nan"),
            star_count=0,
            score=0.0,
            status="DEFECTIVE",
            status_label="🔴 Sin estrellas",
            defect_reason="No stars detected",
            is_recommended=False,
            bg_noise=float("nan"),
            center_ecc=float("nan"),
            corner_ecc=float("nan")
        ),
        FrameQualityResult(
            filepath="frame_cloud_2.tif",
            filename="frame_cloud_2.tif",
            fwhm=float("nan"),
            eccentricity=float("nan"),
            star_count=0,
            score=0.0,
            status="DEFECTIVE",
            status_label="🔴 Error al leer",
            defect_reason="Corrupt frame",
            is_recommended=False,
            bg_noise=float("nan"),
            center_ecc=float("nan"),
            corner_ecc=float("nan")
        )
    ]

    all_frames = good_frames + failed_frames

    # Batch evaluation must calculate clean session medians without NaNs corrupting them
    evaluated = evaluate_session_quality(all_frames, profile_mode="balanced")
    assert len(evaluated) == 7

    # Ensure best reference selection picks frame_0 (lowest FWHM ~3.0, high score)
    best = pick_best_reference_frame(evaluated)
    assert best is not None
    assert best.filename == "frame_0.tif"
    assert not math.isnan(best.fwhm)
    assert 2.8 <= best.fwhm <= 3.2
    print("[PASS] Test 1: Zero placeholders in statistics verified successfully.")


def test_preserve_negatives_calibration_and_stack():
    """Verify that negative noise fluctuations are preserved during calibration and cancel symmetrically."""
    np.random.seed(42)
    h, w, c = 50, 50, 3
    true_pedestal = 0.0050
    noise_sigma = 0.0080

    # 1. Verify calibrate_light does not truncate at 0.0
    light = np.full((h, w, c), 0.010, dtype=np.float32)
    dark = np.full((h, w, c), 0.015, dtype=np.float32)  # dark > light -> result is -0.005
    calibrated = calibrate_light(light, master_dark=dark)
    
    assert np.allclose(calibrated, -0.005, atol=1e-5), "calibrate_light must allow negative values"
    print(f"  Calibrate light with dark > light: {np.mean(calibrated):.4f} (preserved signed float32)")

    # 2. Simulate 20 frames with true pedestal + zero-mean Gaussian noise
    n_frames = 20
    frames = []
    for _ in range(n_frames):
        noise = np.random.normal(0, noise_sigma, (h, w, c)).astype(np.float32)
        frame = true_pedestal + noise
        frames.append(frame)

    # Some pixels must naturally fluctuate below 0.0 in individual frames
    negative_pixels = [np.sum(f < 0.0) for f in frames]
    assert sum(negative_pixels) > 0, "Gaussian noise must fluctuate below zero"

    # Stack with stream_stack_auto (which integrates using Kappa-Sigma allowing signed noise > -0.5)
    stacked = stream_stack_auto(frames, (h, w, c), chunk_rows=50, kappa=2.2)

    # Measured stacked background must closely match true physical pedestal
    stacked_mean = float(np.mean(stacked))
    error_pct = abs(stacked_mean - true_pedestal) / true_pedestal * 100.0

    print(f"  True pedestal:    {true_pedestal:.6f}")
    print(f"  Stacked pedestal: {stacked_mean:.6f} (Error: {error_pct:.2f}%)")
    assert error_pct < 10.0, f"Pedestal error ({error_pct:.2f}%) exceeded 10% tolerance"
    assert np.all(stacked >= 0.0), "Final stacked image must be non-negative"
    print("[PASS] Test 2: Negative noise preservation and symmetrical cancellation verified successfully.")


if __name__ == "__main__":
    test_zero_placeholders_statistics()
    test_preserve_negatives_calibration_and_stack()
    print("\nALL LESSONS 1 & 2 VERIFICATION CHECKS PASSED!")
