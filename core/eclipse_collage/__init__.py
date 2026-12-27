"""Paquete científico y de composición para secuencias y collages de eclipses."""
from core.eclipse_collage.models import (
    EclipseFrameMetadata,
    HAS_PYTOSHOP,
    LAYOUT_ARC,
    LAYOUT_DIAMOND,
    LAYOUT_GRID,
    LAYOUT_HORIZONTAL,
    LayerPlacement,
)
from core.eclipse_collage.analysis import (
    _refine_and_classify_frame,
    analyze_eclipse_frame,
    batch_analyze_eclipse_series,
    calculate_solar_obscuration_pct,
    classify_contact_phenomenon,
    measure_limb_sharpness_and_shake,
    recommend_key_frames,
)
from core.eclipse_collage.layout import (
    _extract_single_tile_item,
    compute_collage_layout,
    extract_normalized_disk,
    render_flat_collage,
)
from core.eclipse_collage.io import (
    export_layered_psd,
    load_eclipse_collage_session,
    save_eclipse_collage_session,
)
