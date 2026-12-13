"""Tests for foliage recovery, ground-drift streak prevention, and iterative kappa-sigma."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ai_horizon import _recover_fine_foliage
from core.stacking import (
    compose_sky_ground_with_anti_ghosting,
    stream_stack_auto,
)


def test_recover_fine_foliage_local_gradient_and_connectivity():
    """Recover thin connected twigs >60px from ground under gradient while ignoring isolated sky noise."""
    h, w = 240, 320
    # Sky gradient from 0.10 (left) to 0.30 (right); ground at bottom 40 rows = 0.02
    x_grad = np.linspace(0.10, 0.30, w, dtype=np.float32)[np.newaxis, :]
    gray = np.broadcast_to(x_grad, (h, w)).copy()
    gray[200:, :] = 0.02

    # Coarse mask misses twigs sticking 80 px above ground (y=120..200)
    mask = np.ones((h, w), dtype=np.float32)
    mask[200:, :] = 0.0

    # Add two 2px-wide dark twigs connected to ground: one on dark left, one on bright right
    gray[120:201, 59:61] = 0.03
    gray[120:201, 259:261] = 0.04

    # Add an isolated dark noise speck in upper sky (not connected to ground)
    gray[140, 160] = 0.01

    out = _recover_fine_foliage(mask, gray, max_reach=90)
    assert out[130, 60] < 0.25, "Left twig should be recovered as ground"
    assert out[130, 260] < 0.25, "Right twig under bright sky should be recovered as ground"
    assert out[140, 160] > 0.9, "Disconnected dark sky pixel must stay sky"


def test_iterative_kappa_sigma_rejects_skewed_dark_outliers():
    """Iterative kappa-sigma must reject a 35% dark outlier cluster (e.g. moving branches)."""
    rng = np.random.RandomState(7)
    n_frames, h, w, c = 40, 8, 8, 3
    frames = []
    # 26 clean sky frames ~0.22 ± 0.008
    for _ in range(26):
        frames.append(np.full((h, w, c), 0.22, dtype=np.float32) + rng.normal(0, 0.008, (h, w, c)).astype(np.float32))
    # 14 dark branch outlier frames ~0.03 ± 0.005 (35%)
    for _ in range(14):
        frames.append(np.full((h, w, c), 0.03, dtype=np.float32) + rng.normal(0, 0.005, (h, w, c)).astype(np.float32))

    stacked = stream_stack_auto(frames, (h, w, c), chunk_rows=8, kappa=2.2)
    assert float(np.median(stacked)) > 0.20, f"Expected clean sky ~0.22, got {np.median(stacked):.4f}"


def test_compose_sky_ground_suppresses_isolated_speckles_and_adapts_gradient():
    """Anti-ghosting should not create floating 1-pixel speckles from dark noise in ground layer."""
    h, w = 80, 160
    x_grad = np.linspace(0.08, 0.28, w, dtype=np.float32)[np.newaxis, :, np.newaxis]
    sky = np.broadcast_to(x_grad, (h, w, 3)).copy()
    gnd = sky.copy()
    gnd[50:, :, :] = 0.02

    mask = np.ones((h, w), dtype=np.float32)
    mask[50:, :] = 0.0

    # Isolated 1-pixel dark noise spike in ground_layer 10px above horizon
    gnd[40, 80, :] = 0.01
    # Real 2px-tall branch connected at horizon (y=46..50)
    gnd[46:51, 120:122, :] = 0.02

    out = compose_sky_ground_with_anti_ghosting(
        sky, gnd, mask, enable_anti_ghosting=True, boundary_radius=20, tree_sensitivity=0.8
    )
    assert out[40, 80, 0] > 0.15, "Isolated 1-px noise dot should be suppressed"
    assert out[48, 120, 0] < 0.08, "Real connected branch should remain opaque"
