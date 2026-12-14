"""
core/eclipse - Motor matemático y algoritmos especializados para eclipses solares y lunares.
"""
import astroloom_rs

HAS_RUST = True

from core.eclipse.disk_align import (
    _fit_circle_algebraic,
    _prestretch_limb_luminance,
    _radial_limb_scan,
    align_eclipse_bracketing,
    compute_common_valid_mask,
    crop_frame_roi,
    detect_eclipse_disk,
    extract_exposure_info,
    fit_circular_arc_convex_hull,
    limb_signal_status,
    optimize_center_circular_flux,
    refine_disk_subpixel,
    register_frame_to_center,
    select_shared_lunar_radius,
)
from core.eclipse.hdr import (
    _smoothstep,
    apply_asinh_stretch,
    balance_coronal_thermal_dual,
    balance_coronal_white_balance,
    compute_frame_gain_fields,
    fuse_hdr_bracketing,
    subtract_twilight_gradient,
)
from core.eclipse.coronal_filters import (
    apply_coronal_highpass,
    apply_fnrgf,
    apply_larson_sekanina,
    apply_mgn,
    apply_nafe,
    apply_nrgf,
    apply_steerable_g2,
    apply_swap_filter,
    apply_wow_edge_aware,
    compute_inner_limit_map,
    compute_red_excess_mask,
    display_detail_rings,
)
from core.eclipse.dark_structures import (
    _b3_normalized,
    apply_dark_structure_enhancement,
    compute_dark_structure_mask,
)
from core.eclipse.psd_export import export_coronal_layers_psd
