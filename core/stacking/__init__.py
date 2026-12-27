"""Paquete de carga, calibración, registro y apilado astronómico (AstroLoom)."""
from core.io_utils import RAW_EXTENSIONS, imread_unicode, is_raw_file as _is_raw_file
from core.stacking.io import (
    HAS_RUST,
    StorageModeDecision,
    _load_memmap_master,
    evaluate_storage_mode,
    get_image_dimensions,
    get_raw_cfa_dimensions,
    load_image_as_float32,
    save_frame_float32,
    scan_raw_batch_metadata,
)
from core.stacking.calibration import (
    _median_stack_chunked,
    apply_linear_fit_normalization,
    calibrate_light,
    compute_sky_background_stats,
    create_master_bias,
    create_master_dark,
    create_master_flat,
    preprocess_subframe_lp,
)
from core.stacking.alignment import (
    _align_reflection_region,
    _is_sane_homography,
    _match_reflection_stars,
    align_single_light_task,
    apply_sky_gradient_offset,
    build_sky_exclusion_mask,
    compute_tps_remap_grid,
    detect_reflection_stars,
    detect_sky_stars,
    estimate_mirror_homography_prior,
    estimate_smooth_sky_background,
    refine_star_centroids,
)
from core.stacking.compositing import (
    _compute_ground_focus_energy,
    _estimate_ground_ecc_affine,
    _load_chunk_flat,
    _process_single_chunk_cpu,
    _run_chunk_kernel,
    compose_sky_ground_with_anti_ghosting,
    compose_three_region_with_anti_ghosting,
    focus_stack_ground_frames,
    stream_stack_auto,
)
