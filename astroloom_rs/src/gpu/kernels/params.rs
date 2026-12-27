use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ProxyParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub has_mtf: u32,
    pub temp_val: f32,
    pub tint_val: f32,
    pub r_gain: f32,
    pub g_gain: f32,
    pub b_gain: f32,
    pub amt_scnr: f32,
    pub amt_unpurple: f32,
    pub sat_sky: f32,
    pub sat_gnd: f32,
    pub vibrance: f32,
    pub contrast: f32,
    pub contrast_pivot: f32,
    pub mtf_mid: f32,
    pub mtf_bp: f32,
    pub pcc_kr: f32,
    pub pcc_kb: f32,
    pub pcc_bg_r: f32,
    pub pcc_bg_g: f32,
    pub pcc_bg_b: f32,
    pub pcc_bg_t: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct AtrousParams {
    pub w: u32,
    pub h: u32,
    pub step_s: i32,
    pub has_mask: u32,
    pub w_delta: f32,
    pub bg_scale: f32,
    pub pedestal: f32,
    pub apply_bg: u32,
    pub row_offset: u32,
    pub row_end: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ClarityParams {
    pub w: u32,
    pub h: u32,
    pub radius: i32,
    pub _pad0: u32,
    pub factor: f32,
    pub _pad1: f32,
    pub _pad2: f32,
    pub _pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct StretchParams {
    pub w: u32,
    pub h: u32,
    pub use_hp: u32,
    pub _pad0: u32,
    pub bp: f32,
    pub inv_span: f32,
    pub m: f32,
    pub m_minus_1: f32,
    pub two_m_minus_1: f32,
    pub knee: f32,
    pub scale: f32,
    pub inv_scale: f32,
    pub c_hp: f32,
    pub _pad1: f32,
    pub _pad2: f32,
    pub _pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ResampleParams {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RlParams {
    pub w: u32,
    pub h: u32,
    pub ksize: u32,
    pub rad: i32,
    pub noise_threshold_sq: f32,
    pub has_deringing: u32,
    pub row_offset: u32,
    pub row_end: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct QuantileParams {
    pub w: u32,
    pub h: u32,
    pub stride: u32,
    pub quantile: f32,
    pub has_mask: u32,
    pub scale_max: f32,
    pub empty_fallback: f32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ToneParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub flags: u32,
    pub lut_a_len: u32,
    pub ghs_luma_mode: u32,
    pub has_hue_lut: u32,
    pub has_luma_lut: u32,
    pub gnd_ev_mul: f32,
    pub gnd_sh: f32,
    pub gnd_bp: f32,
    pub contrast_starless: f32,
    pub contrast_global: f32,
    pub use_q_pivot: u32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FxParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub scope: u32,
    pub radius: i32,
    pub blend_mode: u32,
    pub preview_mask: u32,
    pub flags: u32,
    pub sigma: f32,
    pub param0: f32,
    pub param1: f32,
    pub param2: f32,
    pub tint_r: f32,
    pub tint_g: f32,
    pub tint_b: f32,
    pub strength: f32,
    pub row_offset: u32,
    pub row_end: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LayerComposeParams {
    pub w: u32,
    pub h: u32,
    pub has_mask: u32,
    pub has_top: u32,
    pub blend_mode: u32,
    pub lut_len: u32,
    pub has_bif: u32,
    pub bif_ch: u32,
    pub opacity: f32,
    pub g_r: f32,
    pub g_g: f32,
    pub g_b: f32,
    pub shadows: f32,
    pub highlights: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub u_sh_lo: f32,
    pub u_sh_f: f32,
    pub u_hi_hi: f32,
    pub u_hi_f: f32,
    pub t_sh_lo: f32,
    pub t_sh_f: f32,
    pub t_hi_hi: f32,
    pub t_hi_f: f32,
    pub luma_flags: u32,
    pub luma_min: f32,
    pub luma_max: f32,
    pub luma_feather: f32,
}

pub struct LayerComposeSpec {
    pub top_rgb: Option<Vec<f32>>,
    pub top_key: Option<u64>,
    pub mask_2d: Option<Vec<f32>>,
    pub mask_key: Option<u64>,
    pub curve_lut: Option<Vec<f32>>,
    pub blend_mode: u32,
    pub opacity: f32,
    pub exposure: f32,
    pub shadows: f32,
    pub highlights: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub temp: f32,
    pub tint: f32,
    pub blend_if: Option<[f32; 9]>,
    pub luma_flags: u32,
    pub luma_min: f32,
    pub luma_max: f32,
    pub luma_feather: f32,
    pub zero_gain: bool,
}

pub struct ResidentChainParams<'a> {
    pub pcc_kr: f32,
    pub pcc_kb: f32,
    pub pcc_bg: Option<[f32; 3]>,
    pub temp_val: f32,
    pub tint_val: f32,
    pub scnr_amount: f32,
    pub unpurple_amount: f32,
    pub sat_sky: f32,
    pub sat_gnd: f32,
    pub vibrance: f32,
    pub gnd_ev: f32,
    pub gnd_sh: f32,
    pub gnd_bp: f32,
    pub use_ghs: bool,
    pub ghs_luma_mode: bool,
    pub ghs_lut: Option<&'a [f32]>,
    pub ghs_sig: Option<u64>,
    pub black_point: f32,
    pub midtone: f32,
    pub highlight_protection: f32,
    pub curve_rgb_lut: Option<&'a [f32]>,
    pub curve_hue_lut: Option<&'a [f32]>,
    pub curve_luma_lut: Option<&'a [f32]>,
    pub curve_scope: u32,
    pub contrast_starless: f32,
    pub contrast_global: f32,
    pub clarity_strength: f32,
    pub orton_strength: f32,
    pub orton_radius: f32,
    pub orton_threshold: f32,
    pub orton_tint: [f32; 3],
    pub orton_blend_mode: u32,
    pub star_diff_strength: f32,
    pub star_diff_radius: f32,
    pub star_diff_threshold: f32,
    pub star_diff_color: f32,
    pub star_diff_mode: u32,
    pub sharp_amount: f32,
    pub sharp_radius: f32,
    pub sharp_masking: f32,
    pub sharp_detail: f32,
    pub sharp_scope: u32,
    pub sharp_mask_preview: bool,
    pub atrous_structure: f32,
    pub atrous_bg: f32,
    pub atrous_step_scale: usize,
    pub atrous_scope: u32,
    pub clarity_log: f32,
    pub texture_log: f32,
    pub clarity_log_scope: u32,
    pub fit_scale: f32,
    pub ref_min_dim: Option<usize>,
    pub preview_max_dim: Option<usize>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DenoiseParams {
    pub w: u32,
    pub h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub radius: i32,
    pub factor: u32,
    pub has_mask: u32,
    pub do_luma: u32,
    pub strength: f32,
    pub blend_c: f32,
    pub eps_gf: f32,
    pub lum_exp: f32,
    pub edge_sens: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}
