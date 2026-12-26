"""Centralized parametric state for AstroLoom Developer / Editor suite."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DeveloperState:
    """Dataclass holding all develop parameters for non-destructive rendering, undo/redo, and presets."""

    # Stretch parameters
    stretch_mode: str = "mtf"
    ghs_color_mode: str = "luma"
    ghs_sp_val: float = 0.02
    ghs_d_val: float = 5.0
    ghs_b_val: float = 2.0
    ghs_hp_val: float = 0.0
    ghs_lp_val: float = 0.0
    ghs_bp_val: float = 0.0
    bp_val: float = 0.0
    mtf_val: float = 0.15
    mtf_hp_val: float = 0.50
    contrast_val: int = 0

    # Color & White Balance
    temp_val: int = 0
    tint_val: int = 0
    sat_sky_val: int = 100
    sat_gnd_val: int = 100
    vibrance_val: int = 0
    pcc_kr: float = 1.0
    pcc_kb: float = 1.0
    dualband_mode: str = "none"
    dualband_oiii_boost: int = 100
    unclip_stars_val: int = 0
    unpurple_val: int = 0
    scnr_green_val: int = 0

    # Light Pollution / Gradients
    lp_val: int = 0
    lp_cx: float = 0.50
    lp_cy: float = 0.90
    lp_w: float = 0.60
    lp_h: float = 0.45
    lp_tint_idx: int = 0
    lp_custom_tint: Tuple[float, float, float] = (1.0, 0.68, 0.22)
    lp_tint_strength: int = 50
    lp_mode_idx: int = 0
    lp_legacy_1d: bool = False

    # Starless Adjustments
    stars_val: int = 100
    contrast_starless_val: int = 0
    texture_clarity_val: int = 0
    dehaze_val: int = 0
    ond_est_val: int = 0
    ond_bg_val: int = 0
    denoise_val: int = 0
    denoise_color_val: int = 50
    denoise_mask_val: int = 50
    banding_val: int = 0
    banding_dir_idx: int = 0
    starless_is_stretched: bool = False

    # Orton Effect
    orton_strength: int = 0
    orton_radius: int = 40
    orton_threshold: int = 5
    orton_tint_idx: int = 0
    orton_custom_tint: Tuple[float, float, float] = (1.0, 0.85, 0.55)
    orton_tint_strength: float = 0.50
    orton_mode_idx: int = 0

    # Star Diffusion
    star_diff_strength: int = 0
    star_diff_radius: int = 20
    star_diff_threshold: int = 45
    star_diff_color: int = 50
    star_diff_mode_idx: int = 0

    # Physical Optical FX (Bloom / Halation / Diffusion)
    bloom_strength: int = 0
    halation_strength: int = 0
    diffusion_strength: int = 0
    optical_fx_radius: int = 30
    optical_fx_threshold: int = 45
    halation_warmth: int = 65
    optical_fx_scope_idx: int = 0  # 0: Estrellas, 1: Fondo Starless, 2: Solo Cielo, 3: Imagen Completa

    # Richardson-Lucy Deconvolution
    deconv_iterations: int = 0
    deconv_fwhm: int = 30
    deconv_deringing: int = 8
    deconv_damping: int = 25
    deconv_aspect: int = 100
    deconv_angle: int = 0
    deconv_model_idx: int = 0
    deconv_beta: float = 4.5
    deconv_scope_idx: int = 0
    deconv_luma_only: bool = True

    # Sharpening & Edge Mask 
    sharp_amount: int = 0
    sharp_radius: int = 10
    sharp_detail: int = 25
    sharp_masking: int = 0
    sharp_scope_idx: int = 0
    sharp_mask_preview: bool = False
    clarity_log_val: int = 0
    texture_log_val: int = 0

    # Ground Tone
    gnd_ev_val: int = 0
    gnd_sh_val: int = 0
    gnd_bp_val: int = 0
    gnd_dn_val: int = 0
    gnd_antihalo_val: int = 0
    gnd_edge_shift_val: int = 0
    gnd_feather_val: int = 0

    # Layer & Canvas view mode
    layer_idx: int = 0
    pipeline_version: int = 2  # 1: legado top-down sin capas de imagen, 2: bottom-up unificado

    # Complex sub-states (Curves, Mask Layers, and Sensor Dust Spots)
    curves: Optional[Dict[str, Any]] = None
    curve_scope_idx: int = 0  # 0: Global, 1: Cielo, 2: Suelo
    mask_layers: Optional[Dict[str, Any]] = None
    dust_spots: List[Dict[str, Any]] = field(default_factory=list)
    inpaint_strokes: List[Dict[str, Any]] = field(default_factory=list)
    dust_sensitivity: int = 50
    dust_visualize: bool = False
    dust_visualize_threshold: int = 50
    dust_mode: str = "heal"

    def to_dict(self) -> Dict[str, Any]:
        """Convert state into a dictionary compatible with history snapshots and presets."""
        res: Dict[str, Any] = {}
        for k in self.__dataclass_fields__:
            val = getattr(self, k)
            if k == "dust_spots" and val:
                res[k] = [dict(s) if isinstance(s, dict) else s for s in val]
            elif k == "inpaint_strokes" and val:
                res[k] = [
                    {
                        "points": [list(p) for p in (s.get("points") or [])],
                        "radius": float(s.get("radius", 0.008)),
                    }
                    for s in val
                    if isinstance(s, dict)
                ]
            elif k == "curves" and val:
                res[k] = dict(val)
            elif k == "mask_layers" and val:
                res[k] = [dict(m) if isinstance(m, dict) else m for m in val] if isinstance(val, list) else val
            elif k in ("lp_custom_tint", "orton_custom_tint") and val is not None:
                res[k] = tuple(val)
            else:
                res[k] = val
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DeveloperState:
        """Create DeveloperState instance from dictionary."""
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        for tint_key in ("lp_custom_tint", "orton_custom_tint"):
            if tint_key in filtered and isinstance(filtered[tint_key], list):
                filtered[tint_key] = tuple(filtered[tint_key])
        return cls(**filtered)

    def stage_keys(
        self,
        *,
        base_key: Any = None,
        mask_key: Any = None,
        curve_state: Tuple[Any, ...] = (),
        has_starless: bool = False,
        has_mask_layers: bool = False,
        stars_base_key: Any = None,
        gnd_ai_enabled: bool = False,
        cached_gnd_ai_id: int = 0,
        extra_linear: Tuple[Any, ...] = (),
        extra_stars: Tuple[Any, ...] = (),
    ) -> Dict[str, Tuple[Any, ...]]:
        """Deterministic milestone cache keys per pipeline stage (SSOT)."""
        dust_spots_key = tuple(
            (
                round(float(s.get("x", 0.0)), 5),
                round(float(s.get("y", 0.0)), 5),
                round(float(s.get("radius", 0.015)), 5),
                (
                    round(float(s["source_offset"][0]), 5),
                    round(float(s["source_offset"][1]), 5),
                )
                if s.get("source_offset") and len(s["source_offset"]) >= 2
                else None,
            )
            for s in (self.dust_spots or ())
            if isinstance(s, dict)
        )
        inpaint_strokes_key = tuple(
            (
                round(float(s.get("radius", 0.008)), 5),
                tuple((round(float(p[0]), 4), round(float(p[1]), 4)) for p in (s.get("points") or ())),
            )
            for s in (self.inpaint_strokes or ())
            if isinstance(s, dict)
        )
        key_pre_lp = (
            base_key,
            mask_key,
            extra_linear,
            dust_spots_key,
            inpaint_strokes_key,
            str(self.dust_mode),
            int(self.gnd_edge_shift_val),
            int(self.gnd_feather_val),
            str(self.dualband_mode),
            int(self.dualband_oiii_boost),
            int(self.unclip_stars_val),
            int(self.unpurple_val),
            int(self.scnr_green_val),
            round(float(self.pcc_kr), 4),
            round(float(self.pcc_kb), 4),
            int(self.temp_val),
            int(self.tint_val),
            int(self.sat_sky_val),
            int(self.sat_gnd_val),
            int(self.vibrance_val),
        )
        key_linear = (
            key_pre_lp,
            int(self.lp_val),
            round(float(self.lp_cx), 4),
            round(float(self.lp_cy), 4),
            round(float(self.lp_w), 4),
            round(float(self.lp_h), 4),
            int(self.lp_tint_idx),
            tuple(self.lp_custom_tint),
            int(self.lp_tint_strength),
            int(self.lp_mode_idx),
            bool(self.lp_legacy_1d),
            int(self.gnd_ev_val),
            int(self.gnd_sh_val),
            int(self.gnd_bp_val),
            bool(has_starless),
            int(self.denoise_val) if not has_starless else 0,
            int(self.denoise_color_val) if not has_starless else 50,
            int(self.denoise_mask_val) if not has_starless else 50,
            int(self.banding_val),
            int(self.banding_dir_idx),
        )
        key_stretch = (
            key_linear,
            str(self.stretch_mode),
            str(self.ghs_color_mode),
            round(float(self.ghs_sp_val), 5),
            round(float(self.ghs_d_val), 4),
            round(float(self.ghs_b_val), 4),
            round(float(self.ghs_hp_val), 4),
            round(float(self.ghs_lp_val), 4),
            round(float(self.ghs_bp_val), 5),
            round(float(self.bp_val), 5),
            round(float(self.mtf_val), 5),
            round(float(self.mtf_hp_val), 4),
            bool(self.starless_is_stretched and has_starless),
        )
        key_graded = (
            key_stretch,
            curve_state,
            int(self.curve_scope_idx),
            int(self.contrast_starless_val),
            int(self.contrast_val),
            int(self.gnd_dn_val),
            bool(gnd_ai_enabled),
            int(cached_gnd_ai_id),
        )
        has_active_starless_layers = bool(has_starless and has_mask_layers)
        key_spatial = (
            key_graded,
            int(self.deconv_iterations),
            int(self.deconv_fwhm),
            int(self.deconv_deringing),
            int(self.deconv_damping),
            int(self.deconv_aspect),
            int(self.deconv_angle),
            int(self.deconv_model_idx),
            round(float(self.deconv_beta), 3),
            int(self.deconv_scope_idx),
            bool(self.deconv_luma_only),
            (
                int(self.orton_strength),
                int(self.orton_radius),
                int(self.orton_threshold),
                int(self.orton_tint_idx),
                tuple(self.orton_custom_tint),
                round(float(self.orton_tint_strength), 4),
                int(self.orton_mode_idx),
            ) if not has_starless else (),
            (
                int(self.star_diff_strength),
                int(self.star_diff_radius),
                int(self.star_diff_threshold),
                int(self.star_diff_color),
                int(self.star_diff_mode_idx),
            ) if not has_active_starless_layers else (),
        )
        key_stars = (
            stars_base_key,
            mask_key,
            extra_stars,
            str(self.stretch_mode),
            round(float(self.ghs_sp_val), 5),
            round(float(self.ghs_d_val), 4),
            round(float(self.ghs_b_val), 4),
            round(float(self.ghs_hp_val), 4),
            round(float(self.ghs_lp_val), 4),
            round(float(self.mtf_val), 5),
            int(self.stars_val),
            int(self.star_diff_strength),
            int(self.star_diff_radius),
            int(self.star_diff_threshold),
            int(self.star_diff_color),
            int(self.star_diff_mode_idx),
            (
                int(self.bloom_strength),
                int(self.halation_strength),
                int(self.diffusion_strength),
                int(self.optical_fx_radius),
                int(self.optical_fx_threshold),
                int(self.halation_warmth),
                int(self.optical_fx_scope_idx),
            ) if int(self.optical_fx_scope_idx) == 0 else (),
            bool(has_mask_layers),
        )
        return {
            "pre_lp": key_pre_lp,
            "linear": key_linear,
            "stretch": key_stretch,
            "graded": key_graded,
            "spatial": key_spatial,
            "stars": key_stars,
        }

    def is_lut_preview_compatible(
        self,
        *,
        has_mask: bool = False,
        has_starless: bool = False,
        has_mask_layers: bool = False,
        has_curve_rgb: bool = False,
        has_curve_hue_sat: bool = False,
        has_curve_luma_sat: bool = False,
        view_layer_mode: int = 0,
    ) -> bool:
        """True only when 1D per-channel display LUT matches the full post-linear pipeline."""
        if int(view_layer_mode) == 2:
            return False
        if has_mask_layers:
            return False
        if self.stretch_mode == "ghs" and self.ghs_color_mode == "luma":
            return False
        if self.starless_is_stretched and has_starless:
            return False
        if has_curve_rgb and has_mask and int(self.curve_scope_idx) != 0:
            return False
        if has_curve_hue_sat or has_curve_luma_sat:
            return False
        if int(self.contrast_starless_val) != 0:
            return False
        if int(self.gnd_dn_val) > 0 and has_mask:
            return False
        if int(self.deconv_iterations) > 0:
            return False
        if int(self.orton_strength) > 0 and not has_starless:
            return False
        if int(self.star_diff_strength) > 0:
            return False
        if (
            int(self.bloom_strength) > 0
            or int(self.halation_strength) > 0
            or int(self.diffusion_strength) > 0
        ):
            return False
        if int(self.sharp_amount) > 0 or bool(self.sharp_mask_preview):
            return False
        if (int(self.ond_est_val) != 0 or int(self.ond_bg_val) > 0) and not has_starless:
            return False
        if int(self.clarity_log_val) != 0 or int(self.texture_log_val) != 0:
            return False
        if int(self.gnd_antihalo_val) > 0 and has_mask:
            return False
        if bool(self.dust_visualize):
            return False
        return True

