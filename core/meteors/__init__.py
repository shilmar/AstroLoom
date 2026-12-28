"""Paquete del motor de lluvias de meteoros (detección, astrometría, fusión y sesiones)."""
from core.meteors.models import (
    HAS_PYTOSHOP,
    MeteorCandidate,
    ThreadSafeFrameCache,
    extract_frame_timestamp,
    load_fast_meteor_frame,
    logger,
)
from core.meteors.detection import (
    detect_streaks_in_frame,
    extract_sky_mask,
    merge_collinear_segments,
)
from core.meteors.astrometry import (
    _is_suspicious_static_homography,
    _rotation_from_homography,
    build_astrometry_from_homographies,
    classify_sporadics,
    compute_frame_homography_to_ref,
    compute_virtual_time_homographies,
    estimate_radiant_intersection,
    homography_from_so3,
    predict_so3_at_timestamp,
    predict_so3_from_timestamps,
    rebase_meteor_homographies,
    refine_satellite_classifications,
    reproject_candidate_to_ref,
    resolve_meteor_homographies,
)
from core.meteors.compositing import (
    _load_meteor_source_frame,
    build_meteor_proxy_cache,
    compose_meteor_shower_image,
    export_meteor_layered_psd,
    render_meteor_proxy_at_time,
    warp_sky_to_time,
)
from core.meteors.session import (
    load_meteor_session,
    save_meteor_session,
)
