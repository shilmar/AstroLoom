"""Paquete de composición panorámica y mosaicos nocturnos (Nightscape Stitcher)."""

from core.panorama.models import (
    HAS_RUST,
    PanoramaPanelMetadata,
    PanoramaResult,
    PanoramaSettings,
    _get_system_ram_gb,
    extract_panel_metadata,
    find_maximum_inscribed_rectangle,
    logger,
    resolve_max_canvas_limits,
)
from core.panorama.geometry import (
    _apply_view_orientation,
    _build_overlap_graph,
    _compute_global_homographies,
    _find_reachable_nodes,
    _level_and_center_rotations,
    _refine_astro_camera_rig,
    _unproject_radtan_rays,
    _warp_panel_with_distortion,
    apply_arch_curvature_deformation,
    build_star_asterisms,
    estimate_camera_rotation_from_stars,
    extract_bright_stars,
    match_star_asterisms,
)
from core.panorama.session import (
    estimate_series_vignetting,
    group_panel_paths,
    load_panorama_session,
    save_panorama_session,
    stack_panel_group,
)
from core.panorama.photometry import (
    apply_photometric_vignette,
    build_normalized_r2_map,
    solve_joint_photometry,
)
from core.panorama.blending import (
    _spill_panel_layer,
    apply_auto_crop_inscribed,
    blend_3d_warped_panels,
    blend_homography_fallback,
    compute_voronoi_partition,
)
from core.panorama.stitcher import (
    stack_and_stitch_nightscape_panorama,
    stitch_nightscape_panorama,
)
