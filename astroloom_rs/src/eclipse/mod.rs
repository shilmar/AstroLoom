mod detail;
mod hdr;
mod mgn;
mod nafe;
mod nrgf;
mod wow;

pub use detail::{
    accumulate_steerable_g2_rs, compute_larson_sekanina_rs, compute_red_excess_mask_rs,
    display_detail_rings_rs, polar_circular_median_filter_rs,
};
pub use hdr::{
    apply_asinh_stretch_rs, balance_coronal_white_balance_rs, fuse_hdr_bracketing_solar_rs,
    optimize_center_circular_flux_rs,
};
pub use mgn::{
    blend_mgn_prominences_and_mask_rs, combine_mgn_scales_rs, compute_mgn_diff_sq_rs,
    compute_mgn_prominence_mask_rs, compute_mgn_scaled_and_chroma_rs, create_lunar_mask_rs,
    finalize_mgn_lum_rs, local_fit_mean_order2_rs,
};
pub use nafe::apply_nafe_rs;
pub use nrgf::{
    apply_nrgf_continuous_rs, compute_fnrgf_detail_rs, compute_nrgf_profiles_and_detail_rs,
    compute_rim_and_bead_medians_rs,
};
pub use wow::{apply_wow_edge_aware_rs, b3_normalized_rs};

// ============================================================================
// FILTROS CORONALES DE ECLIPSES HDR (core/eclipse.py) — PRIORIDAD 5
// ============================================================================

pub(super) use crate::common::{
    gaussian_blur_1d_reflect as gaussian_blur_1d, median_f32,
};

#[inline(always)]
pub(super) fn reflect101(idx: isize, len: isize) -> usize {
    if len <= 1 { 0 } else { crate::common::reflect_101(idx, len as usize) }
}

