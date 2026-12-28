pub mod ai_preprocessing;
pub mod astrometry;
pub mod background;
pub mod blend;
pub mod common;
pub mod deconv;
pub mod developer;
pub mod eclipse;
pub mod fits_io;
pub mod gpu;
pub mod lens_correction;
pub mod meteors;
pub mod nonlocal;
pub mod panorama;
pub mod photometry;
pub mod plate_solver;
pub mod project_codec;
pub mod psd_writer;
pub mod rank;
pub mod renderer;
pub mod rust_log;
pub mod scratch;
pub mod spatial_filters;
pub mod stacking;
pub mod streaming_io;
pub mod system_info;
pub mod tiled_mask;

use pyo3::prelude::*;

#[pymodule]
fn astroloom_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // 1. Kernels de Apilado Estadístico y TPS (core/stacking.py)
    m.add_function(wrap_pyfunction!(stacking::kappa_sigma_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::percentile_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::median_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::median_kernel_u16, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::subframe_bg_offset_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::apply_affine_clamp_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::prepare_star_detection_u8_rs, m)?)?;
    m.add_function(wrap_pyfunction!(stacking::accumulate_weighted_window_inplace_rs, m)?)?;

    // 2. Motor RBF y Neutralización de Fondo (core/background_extraction.py)
    m.add_function(wrap_pyfunction!(background::fit_and_eval_rbf_proxy, m)?)?;
    m.add_function(wrap_pyfunction!(background::apply_bg_model_fused, m)?)?;

    // 3. Motor del Revelador y Capas de Ajuste - Prioridad 1 (core/mask_layers.py y core/stretch.py)
    m.add_function(wrap_pyfunction!(developer::apply_layer_adjustments_fused, m)?)?;
    m.add_function(wrap_pyfunction!(developer::apply_curve_lut_f32_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::screen_blend, m)?)?;
    m.add_function(wrap_pyfunction!(developer::auto_stretch_adaptive_starless_rs, m)?)?;
    m.add_function(wrap_pyfunction!(blend::apply_blend_mode_rs, m)?)?;
    m.add_function(wrap_pyfunction!(blend::luminosity_blend_rs, m)?)?;
    m.add_function(wrap_pyfunction!(blend::soft_light_blend_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::compute_linear_gradient_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::compute_radial_gradient_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::generate_luminance_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::generate_color_range_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::apply_hue_luma_curves_fused_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::stamp_brush_stroke_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::eval_developer_proxy_fused_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::apply_parametric_light_pollution_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::masked_median_f32_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::compose_layers_fused_rs, m)?)?;

    // 4. Estirado Hiperbólico Generalizado y Efectos Ópticos - Prioridad 2 (core/ghs.py, core/orton.py, core/star_diffusion.py)
    m.add_function(wrap_pyfunction!(developer::compute_ghs_lut_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::apply_ghs_stretch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::compute_orton_glow_source_rs, m)?)?;
    m.add_function(wrap_pyfunction!(developer::blend_orton_and_diffusion_rs, m)?)?;

    // 5. Deconvolución Óptica Regularizada y Modelado PSF - Prioridad 3 (core/deconvolution.py)
    m.add_function(wrap_pyfunction!(deconv::generate_moffat_psf_rs, m)?)?;
    m.add_function(wrap_pyfunction!(deconv::generate_gaussian_psf_rs, m)?)?;
    m.add_function(wrap_pyfunction!(deconv::richardson_lucy_deconv_rs, m)?)?;
    m.add_function(wrap_pyfunction!(deconv::richardson_lucy_deconv_rgb_rs, m)?)?;
    m.add_function(wrap_pyfunction!(deconv::reconstruct_deconv_color_rs, m)?)?;

    // 6. Detección y Fusión de Lluvias de Meteoros - Prioridad 4 (core/meteors.py)
    m.add_function(wrap_pyfunction!(meteors::meteor_positive_diff_and_stats_rs, m)?)?;
    m.add_function(wrap_pyfunction!(meteors::meteor_detect_preprocess_rs, m)?)?;
    m.add_function(wrap_pyfunction!(meteors::compute_meteor_capsule_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(meteors::estimate_channel_percentile_rs, m)?)?;
    m.add_function(wrap_pyfunction!(meteors::extract_meteor_net_patch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(meteors::blend_meteor_capsule_lighten_rs, m)?)?;
    m.add_function(wrap_pyfunction!(meteors::merge_collinear_segments_rs, m)?)?;

    // 7. Filtros Coronales de Eclipses HDR - Prioridad 5 (core/eclipse.py)
    m.add_function(wrap_pyfunction!(eclipse::compute_nrgf_profiles_and_detail_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::apply_nrgf_continuous_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_fnrgf_detail_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_rim_and_bead_medians_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::create_lunar_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::local_fit_mean_order2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_mgn_diff_sq_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::combine_mgn_scales_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::finalize_mgn_lum_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_mgn_scaled_and_chroma_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_mgn_prominence_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::blend_mgn_prominences_and_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::display_detail_rings_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::accumulate_steerable_g2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_larson_sekanina_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::polar_circular_median_filter_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::compute_red_excess_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::b3_normalized_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::apply_wow_edge_aware_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::apply_nafe_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::apply_asinh_stretch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::balance_coronal_white_balance_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::optimize_center_circular_flux_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eclipse::fuse_hdr_bracketing_solar_rs, m)?)?;

    // 8. Alineación por Asterismos, Viñeteo y Curvatura de Panorámicas (core/panorama.py)
    m.add_function(wrap_pyfunction!(panorama::build_star_asterisms_rs, m)?)?;
    m.add_function(wrap_pyfunction!(panorama::match_star_asterisms_rs, m)?)?;
    m.add_function(wrap_pyfunction!(panorama::apply_vignette_and_gain_rs, m)?)?;
    m.add_function(wrap_pyfunction!(panorama::apply_arch_curvature_rgb_rs, m)?)?;
    m.add_function(wrap_pyfunction!(panorama::apply_arch_curvature_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(panorama::scatter_voronoi_panel_rs, m)?)?;
    m.add_function(wrap_pyfunction!(panorama::refine_astro_camera_rig_rs, m)?)?;
    m.add_class::<panorama::MultiBandBlenderRs>()?;

    // 9. Fotometría Gaia (PCC), Paletas Dual-Band y Reparación Estelar - Prioridad 7 (core/dualband.py y core/pcc.py)
    m.add_function(wrap_pyfunction!(photometry::fit_theil_sen_pcc_rs, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::estimate_background_median_mad_rs, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::apply_pcc_gains_rs, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::apply_dualband_palette_rs, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::unpurple_rs, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::unclip_stars_rs, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::apply_dualband_pipeline_fused, m)?)?;
    m.add_function(wrap_pyfunction!(photometry::apply_scnr_green_rs, m)?)?;

    // 10. Supresión Banding CMOS, SDF Anti-Ghosting, Anti-Halo y Filtros Espaciales Fase 2
    m.add_function(wrap_pyfunction!(spatial_filters::suppress_cmos_banding_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::compose_sky_ground_sdf_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::compose_sky_ground_sdf_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::suppress_horizon_halos_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::atrous_wavelets_enhance_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::apply_clarity_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::compute_log_luma_detail_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::apply_log_luma_detail_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::apply_dehaze_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::adjust_contrast_masked_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::self_guided_filter_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::apply_texture_clarity_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::apply_guided_log_clarity_texture_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::compute_edge_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::apply_unsharp_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::manual_stretch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::astro_denoise_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_filters::prepare_star_diffusion_seed_rs, m)?)?;

    // 11. Astrometría por Triángulos, Cribado 3x3 y Mallas TPS - Prioridad 9 (core/panorama.py, core/frame_culling.py y core/stacking.py)
    m.add_function(wrap_pyfunction!(astrometry::find_max_inscribed_rect_rs, m)?)?;
    m.add_function(wrap_pyfunction!(astrometry::compute_tps_remap_grid_rs, m)?)?;
    m.add_function(wrap_pyfunction!(astrometry::compute_3x3_optical_diagnosis_rs, m)?)?;
    m.add_function(wrap_pyfunction!(astrometry::analyze_frame_quality_3x3_rs, m)?)?;

    // 12. Calibración CFA uint16, Startrails e ICC Bradford - Prioridad 10 (core/stacking.py, core/startrails.py y core/icc_manager.py)
    m.add_function(wrap_pyfunction!(streaming_io::calibrate_raw_cfa_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::accumulate_startrail_step_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::blend_sky_ground_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::extract_dilated_stars_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::replace_streaks_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::recover_star_trail_colors_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::convert_colorspace_bradford_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::convert_colorspace_u16_bradford_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::convert_colorspace_u8_bradford_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::scan_raw_batch_metadata_rs, m)?)?;
    m.add_function(wrap_pyfunction!(streaming_io::scan_raw_metadata_rs, m)?)?;

    // 13. Poda de Librerías: FITS I/O, Escritor PSD Multicapa y Monitor de RAM - Prioridad 11
    m.add_function(wrap_pyfunction!(system_info::get_system_memory, m)?)?;
    m.add_function(wrap_pyfunction!(fits_io::read_fits_f32, m)?)?;
    m.add_function(wrap_pyfunction!(fits_io::read_fits_with_bitpix_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fits_io::get_fits_dimensions_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fits_io::get_fits_bitpix_rs, m)?)?;
    m.add_function(wrap_pyfunction!(psd_writer::write_psd_file, m)?)?;

    // 14. Puente de Renderizado Directo a Qt - Prioridad 12 (gui/canvas.py)
    m.add_function(wrap_pyfunction!(renderer::render_canvas_frame_rs, m)?)?;
    m.add_function(wrap_pyfunction!(renderer::apply_display_lut16_rs, m)?)?;

    // 15. Tiling ONNX y Filtro Guiado - Prioridad 13 / Fase 16 (core/starnet_onnx.py, core/ai_horizon.py, core/ai_denoise.py)
    m.add_function(wrap_pyfunction!(ai_preprocessing::fast_guided_filter_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::refine_mask_guided_cross_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::compute_hann_2d_window_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::get_tile_coords_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::accumulate_tile_hann_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::reconstruct_hann_tiling_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::prepare_starnet_tiles_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::prepare_starnet_stream_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::extract_starnet_tile_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::write_starnet_tile_batch_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::assemble_starnet_tiles_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::gaussian_approx_box3_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::nafnet_pre_mtf_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::nafnet_fuse_ycrcb_inplace_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ai_preprocessing::nafnet_postprocess_inplace_rs, m)?)?;

    // 16. Serialización Paralela de Proyectos .devloom - Prioridad 14 (core/project_io.py)
    m.add_function(wrap_pyfunction!(project_codec::write_devloom_project_rs, m)?)?;
    m.add_function(wrap_pyfunction!(project_codec::read_devloom_project_rs, m)?)?;

    // 17. Corrección Óptica de Lente (Geometría, TCA, Viñeteo) - Etapa 2 (core/lens_profiles.py)
    m.add_class::<lens_correction::LensRemapGrid>()?;

    // 17. Plate Solving Local Offline (Quads 4D + ALCAT001)
    m.add_function(wrap_pyfunction!(plate_solver::detect_plate_stars_rs, m)?)?;
    m.add_function(wrap_pyfunction!(plate_solver::plate_solve_stars_rs, m)?)?;

    // 18. Máscaras CoW por Tiles 256x256
    m.add_class::<tiled_mask::TiledMask256Rs>()?;

    // 19. Compute Kernels wgpu + Pool VRAM Reciclado
    m.add_function(wrap_pyfunction!(scratch::scratch_pool_stats_rs, m)?)?;
    m.add_function(wrap_pyfunction!(scratch::clear_scratch_pool_rs, m)?)?;
    m.add_function(wrap_pyfunction!(scratch::set_scratch_budget_mb_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::probe_wgpu_adapters_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::init_wgpu_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::wgpu_pool_stats_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::wgpu_clear_pool_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::wgpu_set_budget_mb_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::richardson_lucy_deconv_wgpu_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::richardson_lucy_deconv_rgb_wgpu_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::atrous_wavelets_enhance_wgpu_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gpu::astro_denoise_wgpu_rs, m)?)?;
    m.add_class::<gpu::WgpuChainConfig>()?;
    m.add_class::<gpu::WgpuSessionRs>()?;

    // 20. Inpainting No-Local + Membrana Poisson y Rank Filter Fenwick (core/dust.py)
    m.add_function(wrap_pyfunction!(nonlocal::poisson_heal_donor_rs, m)?)?;
    m.add_function(wrap_pyfunction!(nonlocal::inpaint_nonlocal_poisson_rs, m)?)?;
    m.add_function(wrap_pyfunction!(nonlocal::pick_donor_source_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rank::rank_filter_fenwick_2d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rank::rank_filter_fenwick_rgb_rs, m)?)?;

    // 21. Reenvío de trazas nativas a core/log_hub.py (astroloom.log)
    m.add_function(wrap_pyfunction!(rust_log::drain_rust_logs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rust_log::wait_rust_logs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rust_log::emit_rust_log_rs, m)?)?;

    Ok(())
}
