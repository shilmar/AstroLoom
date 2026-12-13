"""Tests for foliage recovery, ground-drift streak prevention, and iterative kappa-sigma."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ai_horizon import _recover_fine_foliage
from core.stacking import (
    apply_sky_gradient_offset,
    build_sky_exclusion_mask,
    compose_sky_ground_with_anti_ghosting,
    estimate_smooth_sky_background,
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


def test_build_sky_exclusion_mask_closes_porous_bush_gaps():
    """Closed exclusion envelope must seal narrow gaps between twigs while keeping open sky."""
    h, w = 320, 400
    mask = np.ones((h, w), dtype=np.float32)
    mask[260:, :] = 0.0
    # Two vertical twigs 8 px apart sticking 40 px above ground (porous gap at x=202..208)
    mask[220:260, 198:202] = 0.0
    mask[220:260, 208:212] = 0.0

    safe = build_sky_exclusion_mask(mask)
    assert safe.dtype == np.uint8
    assert safe[240, 205] == 0, "Narrow gap trapped between twigs should be closed in safe_sky"
    assert safe[100, 205] == 1, "Open sky well above horizon must remain valid"


def test_gradient_leveling_eliminates_partial_coverage_step():
    """Pre-warp 2D gradient leveling removes brightness steps when shifted frames have uneven coverage."""
    h, w = 200, 240
    # Strong vertical sky dome gradient (0.10 at top -> 0.30 at bottom) + dark ground at bottom 40 rows
    y_grad = np.linspace(0.10, 0.30, h, dtype=np.float32)[:, np.newaxis, np.newaxis]
    ref_sky = np.broadcast_to(y_grad, (h, w, 3)).copy()
    mask = np.ones((h, w), dtype=np.float32)
    mask[160:, :] = 0.0
    ref_sky[160:, :, :] = 0.02

    safe = build_sky_exclusion_mask(mask)
    bg_low = estimate_smooth_sky_background(ref_sky, safe)
    assert bg_low is not None

    anchor = np.array([0.20, 0.20, 0.20], dtype=np.float32)
    leveled = ref_sky.copy()
    apply_sky_gradient_offset(leveled, bg_low, anchor, sign=-1.0, min_val=-0.45)

    # After leveling, open sky across top and near-horizon rows should be nearly flat (~0.20)
    top_val = float(np.median(leveled[30:50, 40:200, 0]))
    low_val = float(np.median(leveled[120:140, 40:200, 0]))
    assert abs(top_val - low_val) < 0.015, f"Gradient not leveled: top={top_val:.4f}, low={low_val:.4f}"

    # Restoring with sign=+1.0 recovers the original gradient accurately
    restored = leveled.copy()
    apply_sky_gradient_offset(restored, bg_low, anchor, sign=1.0, min_val=None)
    np.testing.assert_allclose(restored[30:140, 40:200], ref_sky[30:140, 40:200], atol=1e-4)


def test_recover_fine_foliage_opens_trapped_sky_valley_without_touching_lit_rock():
    """Bright sky pockets connected to open sky must be recovered without punching holes in isolated lit ground."""
    h, w = 240, 320
    gray = np.full((h, w), 0.22, dtype=np.float32)
    gray[180:, :] = 0.02
    # Narrow bright sky valley descending to y=225 between dark tree (left) and dark rock (right)
    gray[180:225, 145:165] = 0.21
    # Isolated bright rock highlight inside solid ground (not connected to open sky)
    gray[205:220, 240:260] = 0.20

    # Coarse AI mask erroneously painted the sky valley as ground (0.2)
    mask = np.ones((h, w), dtype=np.float32)
    mask[180:, :] = 0.20
    mask[200:, :] = 0.0

    out = _recover_fine_foliage(mask, gray, max_reach=80)
    assert out[210, 155] > 0.85, "Trapped bright sky valley should be recovered as sky"
    assert out[212, 250] < 0.25, "Disconnected bright rock highlight must stay ground"


def test_compose_sky_ground_luminance_matting_eliminates_leaf_halo_under_lp_subtraction():
    """Luminance-guided matting prevents bright ground-sky halos outside leaves and gray wash-out inside leaves."""
    h, w = 80, 160
    # sky_stacked had heavy LP subtraction (darker sky 0.08); ground_layer keeps bright sky (0.26) & dark leaves (0.02)
    sky = np.full((h, w, 3), 0.08, dtype=np.float32)
    gnd = np.full((h, w, 3), 0.26, dtype=np.float32)
    gnd[50:, :, :] = 0.02
    # Crisp 2px-wide dark leaf at y=49..50
    mask = np.ones((h, w), dtype=np.float32)
    mask[50:, :] = 0.0

    out = compose_sky_ground_with_anti_ghosting(
        sky, gnd, mask, enable_anti_ghosting=True, boundary_radius=20, tree_sensitivity=0.5
    )
    # 1px outside horizon (y=49, pure sky in ground_layer): must stay sky_stacked (0.08), NO bright halo (>0.12)
    assert out[49, 80, 0] < 0.10, f"Bright halo leaked from ground_layer: {out[49, 80, 0]:.4f}"
    # 1px inside horizon (y=50, pure dark leaf in ground_layer): must stay opaque dark leaf (~0.02), NO sky wash-out
    assert out[50, 80, 0] < 0.03, f"Dark leaf washed out by sky: {out[50, 80, 0]:.4f}"
