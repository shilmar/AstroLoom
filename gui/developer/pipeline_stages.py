"""Etapas puras del pipeline no destructivo de AstroLoom Developer."""
from __future__ import annotations

from typing import Optional, Dict, Tuple, Callable
import numpy as np
import cv2

from core.stretch import (
    apply_ghs_stretch,
    manual_stretch,
    apply_curve_lut,
    apply_hue_luma_curves_fused,
    adjust_contrast,
    apply_dehaze,
    realce_multiescala_ondiculas,
)
from core.light_pollution import LP_PRESET_TINTS, apply_parametric_light_pollution
from core.deconvolution import richardson_lucy_deconvolve
from core.orton import apply_astronomical_orton
from core.star_diffusion import apply_star_diffusion
from core.optical_fx import apply_physical_optical_fx
from core.mask_layers import (
    apply_all_mask_layers,
    apply_blend_mode,
    BLEND_MODE_NORMAL,
)
from core.dualband import apply_dualband_palette, unclip_stars
from core.pcc import apply_pcc_gains
from gui.developer.developer_state import DeveloperState
import astroloom_rs

HAS_RUST = True


def compute_scale_vs_1_1(
    cur_w: int,
    full_shape: Optional[Tuple[int, int]],
    crop_rect: Optional[Tuple[int, int, int, int]],
) -> float:
    """Scale factor of the current buffer relative to native 1:1 sensor pixels."""
    if crop_rect is not None:
        cw = max(1, crop_rect[2] - crop_rect[0])
        return min(1.0, float(cur_w) / float(cw))
    if full_shape is not None and full_shape[1] > 0:
        return min(1.0, float(cur_w) / float(full_shape[1]))
    return 1.0


def compute_scale_vs_fit(
    cur_w: int,
    full_shape: Optional[Tuple[int, int]],
    crop_rect: Optional[Tuple[int, int, int, int]],
) -> float:
    """Scale factor of the current buffer relative to the 1600px Fit reference view."""
    if full_shape is None or max(full_shape) <= 0:
        return 1.0
    fit_scale = min(1.0, 1600.0 / float(max(full_shape)))
    return max(0.25, compute_scale_vs_1_1(cur_w, full_shape, crop_rect) / fit_scale)


def _apply_star_diffusion_to_stars(
    st_stretched: np.ndarray,
    state: DeveloperState,
    star_diff_strength: float,
    sd_mode: str,
    precomputed_mask: Optional[np.ndarray],
    is_scrubbing: bool,
) -> np.ndarray:
    """Aplica difusión estelar sobre la capa de estrellas, usando borrador si is_scrubbing."""
    if star_diff_strength <= 1e-4:
        return st_stretched
    mask_2d = (precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask) if precomputed_mask is not None else None
    sh_s, sw_s = st_stretched.shape[:2]
    if is_scrubbing and max(sh_s, sw_s) > 800:
        sc_s = 800.0 / float(max(sh_s, sw_s))
        dw_s, dh_s = max(32, int(sw_s * sc_s)), max(32, int(sh_s * sc_s))
        in_st = cv2.resize(st_stretched, (dw_s, dh_s), interpolation=cv2.INTER_AREA)
        in_m = cv2.resize(mask_2d, (dw_s, dh_s), interpolation=cv2.INTER_AREA) if mask_2d is not None else None
        res_st = apply_star_diffusion(
            in_st,
            strength=star_diff_strength,
            radius=float(state.star_diff_radius) * sc_s,
            threshold=state.star_diff_threshold / 100.0,
            color_boost=state.star_diff_color / 100.0,
            halo_mode=sd_mode,
            sky_mask=in_m,
            stars_layer=in_st,
        )
        return cv2.resize(res_st, (sw_s, sh_s), interpolation=cv2.INTER_LINEAR)
    return apply_star_diffusion(
        st_stretched,
        strength=star_diff_strength,
        radius=float(state.star_diff_radius),
        threshold=state.star_diff_threshold / 100.0,
        color_boost=state.star_diff_color / 100.0,
        halo_mode=sd_mode,
        sky_mask=mask_2d,
        stars_layer=st_stretched,
    )


def run_linear_stage(
    target_img: np.ndarray,
    state: DeveloperState,
    precomputed_mask: Optional[np.ndarray],
    image_starless: Optional[np.ndarray],
    crop_rect: Optional[Tuple[int, int, int, int]],
    full_shape: Optional[Tuple[int, int]],
    precomputed_pre_lp_base: Optional[np.ndarray],
    is_scrubbing: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Etapas 0-5: curación de polvo, dual-band, PCC, Rust fused proxy, contaminación lumínica, suelo y denoise lineal."""
    if precomputed_pre_lp_base is not None:
        img = precomputed_pre_lp_base
        milestone_pre_lp = precomputed_pre_lp_base
    else:
        # 0. Curación de Manchas de Polvo de Sensor (Fase Lineal Temprana)
        if getattr(state, "dust_spots", None):
            from core.dust import apply_dust_healing
            if crop_rect is not None and full_shape is not None:
                x1, y1, x2, y2 = crop_rect
                h_f, w_f = full_shape
                cw = max(1, x2 - x1)
                ch = max(1, y2 - y1)
                max_full = max(w_f, h_f)
                max_crop = max(cw, ch)
                cropped_spots = []
                for sp in state.dust_spots:
                    sx = sp["x"] * w_f
                    sy = sp["y"] * h_f
                    r_px = sp.get("radius", 0.015) * max_full
                    if sx + r_px < x1 or sx - r_px > x2 or sy + r_px < y1 or sy - r_px > y2:
                        continue
                    sp_c = dict(sp)
                    sp_c["x"] = float(np.clip((sx - x1) / float(cw), 0.0, 1.0))
                    sp_c["y"] = float(np.clip((sy - y1) / float(ch), 0.0, 1.0))
                    sp_c["radius"] = float(r_px / float(max_crop))
                    if sp.get("source_offset") and len(sp["source_offset"]) >= 2:
                        sp_c["source_offset"] = (
                            float(sp["source_offset"][0]) * (float(w_f) / float(cw)),
                            float(sp["source_offset"][1]) * (float(h_f) / float(ch)),
                        )
                    cropped_spots.append(sp_c)
                base_img = (
                    apply_dust_healing(target_img, cropped_spots, mode=getattr(state, "dust_mode", "heal"))
                    if cropped_spots
                    else target_img
                )
            else:
                base_img = apply_dust_healing(target_img, state.dust_spots, mode=getattr(state, "dust_mode", "heal"))
        else:
            base_img = target_img

        # 0-bis. Borrado libre de trazas por PatchMatch no local + Poisson
        if getattr(state, "inpaint_strokes", None):
            from core.dust import apply_inpaint_strokes
            base_img = apply_inpaint_strokes(
                base_img,
                state.inpaint_strokes,
                crop_rect=crop_rect,
                full_shape=full_shape,
            )

        # 0a. Paletas Dual-Band OSC y Correcciones Estelares (Fase 1)
        dual_mode = getattr(state, "dualband_mode", "none")
        if dual_mode and dual_mode != "none":
            boost = getattr(state, "dualband_oiii_boost", 100) / 100.0
            img = apply_dualband_palette(base_img, palette=dual_mode, boost_oiii=boost)
        else:
            img = base_img

        unclip_amt = getattr(state, "unclip_stars_val", 0) / 100.0
        if unclip_amt > 1e-4:
            unclipped = unclip_stars(img)
            if unclip_amt >= 0.999:
                img = unclipped
            else:
                img = np.clip(img * (1.0 - unclip_amt) + unclipped * unclip_amt, 0.0, 1.0)

        unpurple_amt = getattr(state, "unpurple_val", 0) / 100.0
        scnr_amt = getattr(state, "scnr_green_val", 0) / 100.0
        temp_val = state.temp_val / 1000.0
        tint_val = state.tint_val / 1000.0
        sat_sky_val = state.sat_sky_val / 100.0
        sat_gnd_val = state.sat_gnd_val / 100.0
        vibrance_val = state.vibrance_val / 100.0

        # 0b. Ganancias Fotometricas PCC (si estan activas)
        pcc_kr = getattr(state, "pcc_kr", 1.0)
        pcc_kb = getattr(state, "pcc_kb", 1.0)
        if abs(pcc_kr - 1.0) > 1e-4 or abs(pcc_kb - 1.0) > 1e-4:
            img = apply_pcc_gains(img, pcc_kr, pcc_kb)

        # Optimización Nativa en Rust para el Grafo Fused
        if HAS_RUST and hasattr(astroloom_rs, "eval_developer_proxy_fused_rs"):
            mask_2d = precomputed_mask[..., 0] if (precomputed_mask is not None and precomputed_mask.ndim == 3) else precomputed_mask
            if mask_2d is not None:
                if mask_2d.dtype != np.float32 or not mask_2d.flags["C_CONTIGUOUS"]:
                    if mask_2d.dtype == np.uint8:
                        mask_2d = (mask_2d / 255.0).astype(np.float32)
                    else:
                        mask_2d = mask_2d.astype(np.float32)
                    mask_2d = np.ascontiguousarray(mask_2d, dtype=np.float32)
                elif mask_2d.max() > 1.05:
                    mask_2d = np.ascontiguousarray(mask_2d / 255.0, dtype=np.float32)

            if not img.flags["C_CONTIGUOUS"] or img.dtype != np.float32:
                img = np.ascontiguousarray(img, dtype=np.float32)

            img = astroloom_rs.eval_developer_proxy_fused_rs(
                img,
                temp_val=float(temp_val),
                tint_val=float(tint_val),
                scnr_amount=float(scnr_amt),
                unpurple_amount=float(unpurple_amt),
                sat_sky=float(sat_sky_val),
                sat_gnd=float(sat_gnd_val),
                vibrance=float(vibrance_val),
                contrast=0.0,
                contrast_pivot=0.20,
                mtf_mid=None,
                mtf_bp=0.0,
                sky_mask=mask_2d,
            )

        milestone_pre_lp = img

    # 4. Reducción Paramétrica 2D de Cúpula de Contaminación Lumínica
    lp_strength = state.lp_val / 100.0
    if lp_strength > 1e-4:
        mask_2d = (precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask) if precomputed_mask is not None else None
        if mask_2d is None or np.any(mask_2d > 1e-3):
            lp_tints = ["sodium", "warm_led", "cold_led", "neutral", "custom"]
            tint_key = lp_tints[state.lp_tint_idx] if 0 <= state.lp_tint_idx < len(lp_tints) else "sodium"
            tint_rgb = state.lp_custom_tint if tint_key == "custom" else LP_PRESET_TINTS.get(tint_key, (1.0, 1.0, 1.0))
            lp_modes = ["attenuate", "subtractive"]
            lp_mode = lp_modes[state.lp_mode_idx] if 0 <= state.lp_mode_idx < len(lp_modes) else "attenuate"

            img = apply_parametric_light_pollution(
                img,
                strength=lp_strength,
                center_x=state.lp_cx,
                center_y=state.lp_cy,
                width=state.lp_w,
                height=state.lp_h,
                tint_rgb=tint_rgb,
                tint_strength=state.lp_tint_strength / 100.0,
                sky_mask=mask_2d,
                mode=lp_mode,
                legacy_1d=state.lp_legacy_1d,
                crop_rect=crop_rect,
                full_shape=full_shape,
            )

    # 5. Ajuste Tonal Diferencial para el Suelo
    if precomputed_mask is not None:
        gnd_ev = state.gnd_ev_val / 100.0
        gnd_shadows = state.gnd_sh_val / 100.0
        gnd_bp = -(state.gnd_bp_val / 1000.0)
        if abs(gnd_ev) > 1e-4 or gnd_shadows > 1e-4 or abs(gnd_bp) > 1e-4:
            m2 = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
            if np.any(m2 < 0.999):
                gnd_part = img.copy()
                if abs(gnd_ev) > 1e-4:
                    gnd_part = gnd_part * (2.0 ** gnd_ev)
                if gnd_shadows > 1e-4:
                    lift_curve = (1.0 - np.clip(gnd_part, 0.0, 1.0)) ** 2
                    gnd_part = gnd_part * (1.0 + gnd_shadows * lift_curve)
                if abs(gnd_bp) > 1e-4:
                    if gnd_bp < 0.0:
                        gnd_part = np.clip(gnd_part - gnd_bp, 0.0, 1.0)
                    else:
                        gnd_part = np.clip((gnd_part - gnd_bp) / max(1e-4, 1.0 - gnd_bp), 0.0, 1.0)
                img = apply_blend_mode(gnd_part, img, BLEND_MODE_NORMAL, m2)

    # 5b. Reducción de Ruido Lineal Multietapa (cuando StarNet no está separado)
    if image_starless is None and state.denoise_val > 0:
        dn_strength = state.denoise_val / 100.0
        dn_color_ratio = getattr(state, "denoise_color_val", 50) / 50.0
        dn_color = min(1.0, dn_strength * dn_color_ratio)
        dn_mask = getattr(state, "denoise_mask_val", 50) / 100.0
        if dn_strength > 1e-4:
            from core.denoise import apply_astro_denoise
            img = apply_astro_denoise(
                img,
                strength=dn_strength,
                color_strength=dn_color,
                masking=dn_mask,
                sky_mask=precomputed_mask,
                is_draft=is_scrubbing,
            )

    # Supresión de Banding CMOS de sensor en espacio lineal
    if getattr(state, "banding_val", 0) > 0:
        from core.banding import suppress_cmos_banding
        b_dirs = ["horizontal", "vertical", "both"]
        b_idx = min(len(b_dirs) - 1, max(0, getattr(state, "banding_dir_idx", 0)))
        img = suppress_cmos_banding(
            img,
            direction=b_dirs[b_idx],
            amount=state.banding_val / 100.0,
            sky_mask=precomputed_mask,
        )

    return img, milestone_pre_lp, img


def run_stretch_stage(
    img: np.ndarray,
    state: DeveloperState,
    precomputed_mask: Optional[np.ndarray],
    image_starless: Optional[np.ndarray],
) -> np.ndarray:
    """Etapa 6: estirado tonal MTF o GHS."""
    def _stretch_fn(arr: np.ndarray) -> np.ndarray:
        if state.stretch_mode == "ghs":
            return apply_ghs_stretch(
                arr,
                sp=state.ghs_sp_val,
                d=state.ghs_d_val,
                b=state.ghs_b_val,
                hp=state.ghs_hp_val,
                lp=state.ghs_lp_val,
                bp=state.ghs_bp_val,
                color_mode=state.ghs_color_mode,
            )
        return manual_stretch(
            arr,
            black_point=state.bp_val,
            midtone=state.mtf_val,
            highlight_protection=getattr(state, "mtf_hp_val", 0.0),
        )

    if getattr(state, "starless_is_stretched", False) and image_starless is not None:
        if precomputed_mask is not None:
            stretched_base = _stretch_fn(img)
            m2 = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
            if m2.shape[:2] != img.shape[:2]:
                m2 = cv2.resize(m2, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            return apply_blend_mode(stretched_base, img, BLEND_MODE_NORMAL, m2)
        return img
    return _stretch_fn(img)


def run_tone_and_contrast_stage(
    stretched: np.ndarray,
    state: DeveloperState,
    precomputed_mask: Optional[np.ndarray],
    curve_luts: Optional[Dict[str, np.ndarray]],
    crop_rect: Optional[Tuple[int, int, int, int]],
    full_shape: Optional[Tuple[int, int]],
    cached_ground_ai: Optional[np.ndarray],
    global_stats: Optional[Dict[str, float]],
    is_scrubbing: bool,
    is_full_res: bool,
) -> np.ndarray:
    """Etapas 7-9b: curvas tonales, contraste starless/global y denoise sRGB de suelo."""
    # 7. Curvas Tonales (LUT RGB, Hue vs Sat, Luma vs Sat) con ámbito Global / Cielo / Suelo
    if curve_luts:
        curve_scope = int(getattr(state, "curve_scope_idx", 0))
        curve_mask = None
        if precomputed_mask is not None and curve_scope != 0:
            m2 = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
            curve_mask = m2 if curve_scope == 1 else np.ascontiguousarray(1.0 - np.clip(m2, 0.0, 1.0), dtype=np.float32)

        if curve_mask is None or np.any(curve_mask > 1e-3):
            if "rgb" in curve_luts and curve_luts["rgb"] is not None:
                curved = apply_curve_lut(stretched, curve_luts["rgb"])
                if curve_mask is not None:
                    stretched = apply_blend_mode(stretched, curved, BLEND_MODE_NORMAL, curve_mask)
                else:
                    stretched = curved
            has_hue_sat = "hue_sat" in curve_luts and curve_luts["hue_sat"] is not None
            has_luma_sat = "luma_sat" in curve_luts and curve_luts["luma_sat"] is not None
            if has_hue_sat or has_luma_sat:
                stretched = apply_hue_luma_curves_fused(
                    stretched,
                    lut_hue_sat=curve_luts.get("hue_sat"),
                    lut_luma_sat=curve_luts.get("luma_sat"),
                    sky_mask=curve_mask,
                )

    # 8. Contraste específico del Fondo (Starless)
    contrast_starless = state.contrast_starless_val / 100.0
    m2_cs = (precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask) if precomputed_mask is not None else None
    if abs(contrast_starless) > 1e-4 and (m2_cs is None or np.any(m2_cs > 1e-3)):
        if global_stats is not None and "sky_median" in global_stats:
            sky_median = float(global_stats["sky_median"])
        else:
            stride = 8 if is_scrubbing else 4
            m2_med = None
            if precomputed_mask is not None:
                m2_raw = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
                m2_med = np.ascontiguousarray(m2_raw, dtype=np.float32)
            if HAS_RUST and hasattr(astroloom_rs, "masked_median_f32_rs") and stretched.ndim == 3:
                sky_median = float(
                    astroloom_rs.masked_median_f32_rs(
                        np.ascontiguousarray(stretched, dtype=np.float32),
                        m2_med,
                        threshold=0.5,
                        stride=stride,
                    )
                )
            else:
                sample_s = stretched[::stride, ::stride]
                if m2_med is not None:
                    sample_m = m2_med[::stride, ::stride]
                    sky_median = (
                        float(np.median(sample_s[sample_m > 0.5]))
                        if np.any(sample_m > 0.5)
                        else float(np.median(sample_s))
                    )
                else:
                    sky_median = float(np.median(sample_s))
        if HAS_RUST and hasattr(astroloom_rs, "adjust_contrast_masked_rs") and stretched.ndim == 3 and stretched.shape[2] == 3:
            m2_c = None
            if precomputed_mask is not None:
                m2 = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
                m2_c = np.ascontiguousarray(m2, dtype=np.float32)
            stretched = astroloom_rs.adjust_contrast_masked_rs(
                np.ascontiguousarray(stretched, dtype=np.float32),
                float(contrast_starless),
                float(sky_median),
                m2_c,
            )
        else:
            sn_contrasted = adjust_contrast(stretched, contrast_starless, pivot=sky_median, fast_draft=is_scrubbing)
            if precomputed_mask is not None:
                m2 = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
                stretched = apply_blend_mode(stretched, sn_contrasted, BLEND_MODE_NORMAL, m2)
            else:
                stretched = sn_contrasted

    # 9. Contraste Global
    contrast_global = state.contrast_val / 100.0
    if abs(contrast_global) > 1e-4:
        stretched = adjust_contrast(stretched, contrast_global, pivot=None, fast_draft=is_scrubbing)

    # 9b. Reducción de Ruido en Suelo (Post-estirado sRGB, Clásico o NAFNet IA)
    gnd_dn = getattr(state, "gnd_dn_val", 0) / 100.0
    if gnd_dn > 1e-4 and precomputed_mask is not None:
        m2_gnd = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
        gnd_ai = cached_ground_ai
        if gnd_ai is not None and full_shape is not None:
            h_f, w_f = full_shape
            h_g, w_g = gnd_ai.shape[:2]
            ratio_g = w_g / float(h_g) if h_g > 0 else 1.0
            ratio_f = w_f / float(h_f) if h_f > 0 else 1.0
            if abs(ratio_g - ratio_f) > 0.05 and crop_rect is None:
                gnd_ai = None

        if gnd_ai is not None:
            if gnd_ai.shape[:2] != stretched.shape[:2]:
                if crop_rect is not None and full_shape is not None:
                    x1, y1, x2, y2 = crop_rect
                    h_f, w_f = full_shape
                    h_g, w_g = gnd_ai.shape[:2]
                    sx, sy = w_g / float(w_f), h_g / float(h_f)
                    sx1 = max(0, min(w_g, int(round(x1 * sx))))
                    sy1 = max(0, min(h_g, int(round(y1 * sy))))
                    sx2 = max(0, min(w_g, int(round(x2 * sx))))
                    sy2 = max(0, min(h_g, int(round(y2 * sy))))
                    gnd_sub = gnd_ai[sy1:sy2, sx1:sx2]
                    if gnd_sub.shape[:2] != stretched.shape[:2]:
                        gnd_ai = cv2.resize(gnd_sub, (stretched.shape[1], stretched.shape[0]), interpolation=cv2.INTER_LINEAR)
                    else:
                        gnd_ai = gnd_sub
                else:
                    gnd_ai = cv2.resize(gnd_ai, (stretched.shape[1], stretched.shape[0]), interpolation=cv2.INTER_AREA)
            denoised_gnd = cv2.addWeighted(gnd_ai, gnd_dn, stretched, 1.0 - gnd_dn, 0.0)
            stretched = apply_blend_mode(denoised_gnd, stretched, BLEND_MODE_NORMAL, m2_gnd)
        else:
            from core.denoise import apply_astro_denoise
            gnd_rows = np.flatnonzero(np.any(m2_gnd < 0.999, axis=1))
            if gnd_rows.size == 0:
                pass
            else:
                h_dn = stretched.shape[0]
                pad_dn = 32
                ry1 = max(0, int(gnd_rows[0]) - pad_dn)
                ry2 = min(h_dn, int(gnd_rows[-1]) + pad_dn + 1)
                if (ry2 - ry1) < int(0.75 * h_dn):
                    sub_dn = apply_astro_denoise(
                        np.ascontiguousarray(stretched[ry1:ry2]),
                        strength=gnd_dn,
                        color_strength=0.5,
                        is_draft=is_scrubbing,
                        is_full_res=is_full_res,
                    )
                    out_dn = stretched.copy()
                    out_dn[ry1:ry2] = apply_blend_mode(
                        sub_dn,
                        np.ascontiguousarray(stretched[ry1:ry2]),
                        BLEND_MODE_NORMAL,
                        np.ascontiguousarray(m2_gnd[ry1:ry2]),
                    )
                    stretched = out_dn
                else:
                    denoised_gnd = apply_astro_denoise(
                        stretched,
                        strength=gnd_dn,
                        color_strength=0.5,
                        is_draft=is_scrubbing,
                        is_full_res=is_full_res,
                    )
                    stretched = apply_blend_mode(denoised_gnd, stretched, BLEND_MODE_NORMAL, m2_gnd)

    return stretched


def run_spatial_stage(
    stretched: np.ndarray,
    state: DeveloperState,
    precomputed_mask: Optional[np.ndarray],
    image_stars: Optional[np.ndarray],
    image_starless: Optional[np.ndarray],
    mask_layers: Optional[list],
    psf_kernel: Optional[np.ndarray],
    is_scrubbing: bool,
    is_dragging_deconv: bool,
    abort_flag: Optional[Callable[[], bool]],
    global_stats: Optional[Dict[str, float]],
    get_psf_fn: Callable[[DeveloperState], np.ndarray],
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """Etapas 10-12: deconvolución, Orton y difusión estelar."""
    # 10. Deconvolución Óptica Regularizada (Richardson-Lucy / PSF)
    m2_sp = (precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask) if precomputed_mask is not None else None
    if state.deconv_iterations > 0 and (m2_sp is None or np.any(m2_sp > 1e-3)):
        is_draft_deconv = is_scrubbing
        deconv_iters = min(1, state.deconv_iterations) if (is_scrubbing and not is_dragging_deconv) else state.deconv_iterations
        orig_h_dec, orig_w_dec = stretched.shape[:2]
        if is_draft_deconv and max(orig_w_dec, orig_h_dec) > 800:
            scale_dec = 800.0 / float(max(orig_w_dec, orig_h_dec))
            dw_dec, dh_dec = max(32, int(orig_w_dec * scale_dec)), max(32, int(orig_h_dec * scale_dec))
            in_deconv = cv2.resize(stretched, (dw_dec, dh_dec), interpolation=cv2.INTER_AREA)
        else:
            dw_dec, dh_dec = orig_w_dec, orig_h_dec
            in_deconv = stretched

        active_psf = psf_kernel if psf_kernel is not None else get_psf_fn(state)
        # Scale native 1:1 PSF proportionally when rendering downscaled Fit/draft views
        if full_shape is not None or crop_rect is not None:
            psf_scale = compute_scale_vs_1_1(dw_dec, full_shape, crop_rect)
        elif is_draft_deconv:
            psf_scale = 0.5
        else:
            psf_scale = 1.0

        if psf_scale < 0.98:
            k_w = max(3, int(round(active_psf.shape[1] * psf_scale)) | 1)
            k_h = max(3, int(round(active_psf.shape[0] * psf_scale)) | 1)
            active_psf = cv2.resize(active_psf, (k_w, k_h), interpolation=cv2.INTER_AREA)
            active_psf = active_psf / max(1e-7, float(np.sum(active_psf)))

        deconv_scopes = ["full", "stars_only", "background_only"]
        deconv_scope = deconv_scopes[state.deconv_scope_idx] if 0 <= state.deconv_scope_idx < len(deconv_scopes) else "full"

        star_mask = None
        if deconv_scope in ["stars_only", "background_only"]:
            if image_stars is not None:
                st_ref_scaled = (
                    cv2.resize(image_stars, (dw_dec, dh_dec), interpolation=cv2.INTER_AREA)
                    if is_draft_deconv and image_stars.shape[:2] != (dh_dec, dw_dec)
                    else image_stars
                )
                star_mask = (
                    ((st_ref_scaled[..., 0] + st_ref_scaled[..., 1] + st_ref_scaled[..., 2]) > 0.15).astype(np.float32)
                    if (st_ref_scaled.ndim == 3 and st_ref_scaled.shape[2] == 3)
                    else (np.mean(st_ref_scaled, axis=2) > 0.05).astype(np.float32)
                )
            if star_mask is None:
                gray_s = (
                    cv2.cvtColor(in_deconv, cv2.COLOR_RGB2GRAY)
                    if (in_deconv.ndim == 3 and in_deconv.shape[2] == 3)
                    else in_deconv
                )
                k_th_size = max(3, int(round(5.0 * psf_scale)) | 1)
                k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_th_size, k_th_size))
                star_mask = (cv2.morphologyEx(gray_s, cv2.MORPH_TOPHAT, k_th) > 0.02).astype(np.float32)

        skip_deconv = deconv_scope == "stars_only" and star_mask is not None and not np.any(star_mask > 0.5)
        if not skip_deconv:
            try:
                deconvolved = richardson_lucy_deconvolve(
                    in_deconv,
                    psf_kernel=active_psf,
                    iterations=deconv_iters,
                    deringing=state.deconv_deringing / 1000.0,
                    damping=state.deconv_damping / 100.0,
                    luminance_only=state.deconv_luma_only,
                    star_mask=star_mask,
                    abort_flag=abort_flag,
                    target_scope=deconv_scope,
                    global_sigma_noise=(float(global_stats["sigma_noise"]) if (global_stats and "sigma_noise" in global_stats) else None),
                )
            except InterruptedError:
                return None

            if is_draft_deconv and in_deconv.shape[:2] != (orig_h_dec, orig_w_dec):
                deconvolved = cv2.resize(deconvolved, (orig_w_dec, orig_h_dec), interpolation=cv2.INTER_LINEAR)
            if m2_sp is not None:
                stretched = apply_blend_mode(stretched, deconvolved, BLEND_MODE_NORMAL, m2_sp)
            else:
                stretched = deconvolved

    if abort_flag and abort_flag():
        return None

    # 11. Efecto Orton y Resplandor de Polvo Galáctico
    # Cuando StarNet está activo (image_starless is not None), Orton ya se aplicó en
    # process_starless_base_array (evitando doble aplicación cuando mask_layers es None/vacío).
    orton_strength = state.orton_strength / 100.0
    if orton_strength > 1e-4 and image_starless is None:
        orig_h_ort, orig_w_ort = stretched.shape[:2]
        if is_scrubbing and max(orig_w_ort, orig_h_ort) > 800:
            scale_ort = 800.0 / float(max(orig_w_ort, orig_h_ort))
            dw_ort, dh_ort = max(32, int(orig_w_ort * scale_ort)), max(32, int(orig_h_ort * scale_ort))
            in_ort = cv2.resize(stretched, (dw_ort, dh_ort), interpolation=cv2.INTER_AREA)
            in_mask_ort = cv2.resize(precomputed_mask, (dw_ort, dh_ort), interpolation=cv2.INTER_AREA) if precomputed_mask is not None else None
        else:
            in_ort, in_mask_ort = stretched, precomputed_mask

        mask_2d = (in_mask_ort[..., 0] if in_mask_ort.ndim == 3 else in_mask_ort) if in_mask_ort is not None else None
        orton_tints = ["warm_gold", "neutral", "cool_blue", "halpha"]
        orton_tint = orton_tints[state.orton_tint_idx] if 0 <= state.orton_tint_idx < len(orton_tints) else "warm_gold"
        orton_modes = ["soft_light", "screen", "additive"]
        orton_mode = orton_modes[state.orton_mode_idx] if 0 <= state.orton_mode_idx < len(orton_modes) else "soft_light"

        res_ort = apply_astronomical_orton(
            in_ort,
            strength=orton_strength,
            radius=float(state.orton_radius) * (0.5 if is_scrubbing else 1.0),
            threshold=state.orton_threshold / 100.0,
            exponent=1.0,
            tint_type=orton_tint,
            custom_tint=(1.0, 0.85, 0.55),
            tint_strength=0.5,
            blend_mode=orton_mode,
            sky_mask=mask_2d,
            is_starless=False,
            ref_min_dim=(int(global_stats["ref_min_dim"]) if (global_stats and "ref_min_dim" in global_stats) else None),
        )
        if is_scrubbing and in_ort.shape[:2] != (orig_h_ort, orig_w_ort):
            res_ort_full = cv2.resize(res_ort, (orig_w_ort, orig_h_ort), interpolation=cv2.INTER_LINEAR)
            if precomputed_mask is not None:
                m_ort = precomputed_mask[..., np.newaxis] if precomputed_mask.ndim == 2 else precomputed_mask
                stretched = (res_ort_full * m_ort) + (stretched * (1.0 - m_ort))
            else:
                stretched = res_ort_full
        else:
            stretched = res_ort

    if abort_flag and abort_flag():
        return None

    # 12. Filtro Difusor y Realce de Constelaciones
    has_active_starless_layers = image_starless is not None and mask_layers is not None and len(mask_layers) > 0
    star_diff_strength = state.star_diff_strength / 100.0
    sd_modes = ["screen", "soft_light", "additive"]
    sd_mode = sd_modes[state.star_diff_mode_idx] if 0 <= state.star_diff_mode_idx < len(sd_modes) else "screen"
    if star_diff_strength > 1e-4 and not has_active_starless_layers:
        orig_h_sd, orig_w_sd = stretched.shape[:2]
        if is_scrubbing and max(orig_w_sd, orig_h_sd) > 800:
            scale_sd = 800.0 / float(max(orig_w_sd, orig_h_sd))
            dw_sd, dh_sd = max(32, int(orig_w_sd * scale_sd)), max(32, int(orig_h_sd * scale_sd))
            in_sd = cv2.resize(stretched, (dw_sd, dh_sd), interpolation=cv2.INTER_AREA)
            in_mask_sd = cv2.resize(precomputed_mask, (dw_sd, dh_sd), interpolation=cv2.INTER_AREA) if precomputed_mask is not None else None
        else:
            in_sd, in_mask_sd = stretched, precomputed_mask

        mask_2d = (in_mask_sd[..., 0] if in_mask_sd.ndim == 3 else in_mask_sd) if in_mask_sd is not None else None
        res_sd = apply_star_diffusion(
            in_sd,
            strength=star_diff_strength,
            radius=float(state.star_diff_radius) * (0.5 if is_scrubbing else 1.0),
            threshold=state.star_diff_threshold / 100.0,
            color_boost=state.star_diff_color / 100.0,
            halo_mode=sd_mode,
            sky_mask=mask_2d,
            stars_layer=None,
            ref_min_dim=(int(global_stats["ref_min_dim"]) if (global_stats and "ref_min_dim" in global_stats) else None),
        )
        if is_scrubbing and in_sd.shape[:2] != (orig_h_sd, orig_w_sd):
            res_sd_full = cv2.resize(res_sd, (orig_w_sd, orig_h_sd), interpolation=cv2.INTER_LINEAR)
            if precomputed_mask is not None:
                m_sd = precomputed_mask[..., np.newaxis] if precomputed_mask.ndim == 2 else precomputed_mask
                stretched = (res_sd_full * m_sd) + (stretched * (1.0 - m_sd))
            else:
                stretched = res_sd_full
        else:
            stretched = res_sd

    return stretched


def _run_optical_fx_on_array(
    img: np.ndarray,
    state: DeveloperState,
    *,
    sky_mask: Optional[np.ndarray] = None,
    star_isolate: bool = False,
    suppress_stars: bool = False,
    is_scrubbing: bool = False,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None,
    global_stats: Optional[Dict[str, float]] = None,
    ref_min_dim: Optional[int] = None,
    scale_vs_1_1: Optional[float] = None,
) -> np.ndarray:
    """Helper compartido para ejecutar Óptica Física con borrador rápido y escala 1:1 consistente."""
    bloom_str = getattr(state, "bloom_strength", 0) / 100.0
    hal_str = getattr(state, "halation_strength", 0) / 100.0
    diff_str = getattr(state, "diffusion_strength", 0) / 100.0
    if bloom_str <= 1e-4 and hal_str <= 1e-4 and diff_str <= 1e-4:
        return img

    orig_h, orig_w = img.shape[:2]
    m2 = (sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask) if sky_mask is not None else None
    if is_scrubbing and max(orig_w, orig_h) > 800:
        sc_d = 800.0 / float(max(orig_w, orig_h))
        dw, dh = max(32, int(orig_w * sc_d)), max(32, int(orig_h * sc_d))
        in_arr = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
        in_m = cv2.resize(m2, (dw, dh), interpolation=cv2.INTER_AREA) if m2 is not None else None
    else:
        in_arr = img
        in_m = m2

    opt_scale = (
        float(scale_vs_1_1)
        if scale_vs_1_1 is not None
        else compute_scale_vs_1_1(in_arr.shape[1], full_shape, crop_rect)
    )
    if ref_min_dim is not None:
        r_dim: Optional[int] = int(ref_min_dim)
    elif full_shape is not None:
        r_dim = int(min(full_shape))
    elif global_stats and "ref_min_dim" in global_stats:
        r_dim = int(global_stats["ref_min_dim"])
    else:
        r_dim = None

    res = apply_physical_optical_fx(
        in_arr,
        bloom_strength=bloom_str,
        halation_strength=hal_str,
        diffusion_strength=diff_str,
        radius=float(getattr(state, "optical_fx_radius", 30)),
        threshold=float(getattr(state, "optical_fx_threshold", 45)) / 100.0,
        halation_warmth=float(getattr(state, "halation_warmth", 65)) / 100.0,
        ref_min_dim=r_dim,
        scale_vs_1_1=opt_scale,
        sky_mask=in_m,
        star_isolate=star_isolate,
        suppress_stars=suppress_stars,
    )
    if in_arr.shape[:2] != (orig_h, orig_w):
        res_full = cv2.resize(res, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        if m2 is not None:
            m3 = np.clip(m2, 0.0, 1.0)[..., np.newaxis]
            return np.ascontiguousarray(res_full * m3 + img * (1.0 - m3), dtype=np.float32)
        return np.ascontiguousarray(res_full, dtype=np.float32)
    return res


def render_stars_layer(
    image_stars: np.ndarray,
    state: DeveloperState,
    *,
    precomputed_mask: Optional[np.ndarray] = None,
    apply_stretch: bool = True,
    is_scrubbing: bool = False,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None,
    global_stats: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Estirado, difusión estelar y enmascarado de la capa de estrellas (compartido por pipeline y exportación PSD)."""
    m_st = None
    if precomputed_mask is not None:
        m_st = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
        if m_st.shape[:2] != image_stars.shape[:2]:
            m_st = cv2.resize(m_st, (image_stars.shape[1], image_stars.shape[0]), interpolation=cv2.INTER_LINEAR)
        if not np.any(m_st > 1e-4):
            return np.zeros_like(image_stars, dtype=np.float32)
    star_intensity = state.stars_val / 100.0
    star_diff_strength = state.star_diff_strength / 100.0
    sd_modes = ["screen", "soft_light", "additive"]
    sd_mode = sd_modes[state.star_diff_mode_idx] if 0 <= state.star_diff_mode_idx < len(sd_modes) else "screen"
    if apply_stretch:
        if state.stretch_mode == "ghs":
            st_stretched = np.clip(
                apply_ghs_stretch(
                    image_stars,
                    sp=state.ghs_sp_val,
                    d=state.ghs_d_val,
                    b=state.ghs_b_val,
                    hp=state.ghs_hp_val,
                    lp=state.ghs_lp_val,
                    bp=0.0,
                    color_mode="rgb",
                ) * star_intensity,
                0.0,
                1.0,
            )
        else:
            st_stretched = np.clip(
                manual_stretch(image_stars, black_point=0.0, midtone=state.mtf_val) * star_intensity,
                0.0,
                1.0,
            )
    else:
        st_stretched = np.clip(image_stars * star_intensity, 0.0, 1.0)
    st_stretched = _apply_star_diffusion_to_stars(
        st_stretched, state, star_diff_strength, sd_mode, precomputed_mask, is_scrubbing
    )
    if int(getattr(state, "optical_fx_scope_idx", 0)) == 0:
        st_stretched = _run_optical_fx_on_array(
            st_stretched,
            state,
            is_scrubbing=is_scrubbing,
            crop_rect=crop_rect,
            full_shape=full_shape,
            global_stats=global_stats,
        )
    if m_st is not None:
        st_stretched = st_stretched * m_st[..., np.newaxis]
    return st_stretched


def run_composition_and_layers_stage(
    stretched: np.ndarray,
    state: DeveloperState,
    precomputed_mask: Optional[np.ndarray],
    image_stars: Optional[np.ndarray],
    image_starless: Optional[np.ndarray],
    st_stretched: Optional[np.ndarray],
    mask_layers: Optional[list],
    crop_rect: Optional[Tuple[int, int, int, int]],
    full_shape: Optional[Tuple[int, int]],
    is_scrubbing: bool,
    is_dragging_antihalo: bool,
    abort_flag: Optional[Callable[[], bool]],
    global_stats: Optional[Dict[str, float]],
    use_layer_cache: bool = True,
    *,
    base_version: Optional[int] = None,
    sky_mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    stretched_stars_version: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    """Etapas 13-16: capa de estrellas, capas/máscaras locales, USM, ondículas, anti-halo y manchas."""
    # 13. Preparación de la capa de estrellas para composición
    st_was_precomputed = st_stretched is not None
    if st_stretched is None and image_stars is not None:
        st_stretched = render_stars_layer(
            image_stars,
            state,
            precomputed_mask=precomputed_mask,
            apply_stretch=bool(mask_layers and len(mask_layers) > 0),
            is_scrubbing=is_scrubbing,
            crop_rect=crop_rect,
            full_shape=full_shape,
            global_stats=global_stats,
        )

    pre_layers_base = stretched
    pre_layers_stars = st_stretched

    if abort_flag and abort_flag():
        return None

    # 13b. Si Óptica Física está acotada a "Fondo sin Estrellas (Starless)" con StarNet+capas,
    # aplicarla únicamente sobre image_starless antes de componer las capas (sin tocar estrellas ni suelo).
    opt_scope_idx = int(getattr(state, "optical_fx_scope_idx", 0))
    opt_active = (
        getattr(state, "bloom_strength", 0) > 0
        or getattr(state, "halation_strength", 0) > 0
        or getattr(state, "diffusion_strength", 0) > 0
    )
    starless_for_layers = image_starless
    starless_ver_for_layers = starless_version
    opt_applied_on_starless = False
    if opt_active and opt_scope_idx == 1 and image_starless is not None and mask_layers and len(mask_layers) > 0:
        starless_for_layers = _run_optical_fx_on_array(
            image_starless,
            state,
            sky_mask=precomputed_mask,
            is_scrubbing=is_scrubbing,
            crop_rect=crop_rect,
            full_shape=full_shape,
            global_stats=global_stats,
        )
        starless_ver_for_layers = None
        opt_applied_on_starless = True

    # 14. Aplicación de Capas y Máscaras Locales
    if mask_layers and len(mask_layers) > 0:
        res_layers = apply_all_mask_layers(
            stretched,
            mask_layers,
            master_sky_mask=precomputed_mask,
            starless_image=starless_for_layers,
            stars_image=st_stretched,
            crop_rect=crop_rect,
            full_image_shape=full_shape,
            fast_draft=is_scrubbing,
            abort_flag=abort_flag,
            use_cache=use_layer_cache,
            base_version=base_version,
            sky_mask_version=sky_mask_version,
            starless_version=starless_ver_for_layers,
            stars_version=(
                stretched_stars_version
                if (st_was_precomputed and stretched_stars_version is not None)
                else (stars_version if (st_stretched is image_stars) else None)
            ),
            pipeline_version=int(getattr(state, "pipeline_version", 2)),
        )
        if res_layers is None:
            return None
        stretched = res_layers

    # Scale pixel-based spatial filters consistently against Fit (<=1600px) resolution
    fit_scale = compute_scale_vs_fit(stretched.shape[1], full_shape, crop_rect)

    # 14b. Máscara de Enfoque con Detección de Bordes (USM Paramétrico)
    m2_post = (precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask) if precomputed_mask is not None else None
    sharp_amt = getattr(state, "sharp_amount", 0)
    sharp_preview = getattr(state, "sharp_mask_preview", False)
    if sharp_amt > 0 or sharp_preview:
        from core.sharpening import compute_edge_mask, apply_unsharp_mask
        scope_names = ["ground", "sky_starless", "global"]
        scope_idx = getattr(state, "sharp_scope_idx", 0)
        scope = scope_names[scope_idx] if 0 <= scope_idx < len(scope_names) else "ground"
        skip_sharp = (
            not sharp_preview
            and m2_post is not None
            and (
                (scope == "ground" and not np.any(m2_post < 0.999))
                or (scope == "sky_starless" and not np.any(m2_post > 1e-3))
            )
        )
        if not skip_sharp:
            star_mask_ref = (
                (
                    ((image_stars[..., 0] + image_stars[..., 1] + image_stars[..., 2]) > 0.15).astype(np.float32)
                    if (image_stars.ndim == 3 and image_stars.shape[2] == 3)
                    else (np.mean(image_stars, axis=2) > 0.05).astype(np.float32)
                )
                if (scope == "sky_starless" and image_stars is not None)
                else None
            )
            edge_mask = compute_edge_mask(
                stretched,
                masking=float(getattr(state, "sharp_masking", 0)),
                sky_mask=precomputed_mask,
                stars_mask=star_mask_ref,
                scope=scope,
                global_p99=(float(global_stats["edge_p99"]) if (global_stats and "edge_p99" in global_stats) else None),
                fit_scale=fit_scale,
            )
            if sharp_preview:
                stretched = np.repeat(edge_mask[..., np.newaxis], 3, axis=2)
            else:
                stretched = apply_unsharp_mask(
                    stretched,
                    amount=float(sharp_amt),
                    radius=float(getattr(state, "sharp_radius", 10)) / 10.0,
                    detail=float(getattr(state, "sharp_detail", 25)),
                    edge_mask=edge_mask,
                    fit_scale=fit_scale,
                )

    # 14c. Realce Multiescala por Ondículas (À-Trous B3-Spline)
    ond_est = float(getattr(state, "ond_est_val", 0)) / 100.0
    ond_bg = float(getattr(state, "ond_bg_val", 0)) / 100.0
    if (abs(ond_est) > 1e-4 or ond_bg > 1e-4) and (image_starless is None):
        from core.stretch import realce_multiescala_ondiculas
        scope_names = ["ground", "sky_starless", "global"]
        scope_idx = getattr(state, "sharp_scope_idx", 0)
        scope = scope_names[scope_idx] if 0 <= scope_idx < len(scope_names) else "ground"
        sm_ref = None
        if precomputed_mask is not None:
            sm = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
            if scope == "ground":
                sm_ref = 1.0 - sm
            elif scope == "sky_starless":
                sm_ref = sm
        step_scale = max(1, min(3, int(round(fit_scale))))
        stretched = realce_multiescala_ondiculas(
            stretched,
            fuerza_estructura=ond_est,
            reduccion_fondo=ond_bg,
            sky_mask=sm_ref,
            global_pedestal=(float(global_stats["ond_pedestal"]) if (global_stats and "ond_pedestal" in global_stats) else None),
            step_scale=step_scale,
        )

    # 14d. Claridad Guiada + Textura Gaussiana Multiescala (log2 Y)
    clar_log = float(getattr(state, "clarity_log_val", 0)) / 100.0
    tex_log = float(getattr(state, "texture_log_val", 0)) / 100.0
    if (abs(clar_log) > 1e-4 or abs(tex_log) > 1e-4) and not sharp_preview:
        from core.sharpening import apply_guided_log_clarity_texture
        scope_names = ["ground", "sky_starless", "global"]
        scope_idx = getattr(state, "sharp_scope_idx", 0)
        scope = scope_names[scope_idx] if 0 <= scope_idx < len(scope_names) else "ground"
        skip_ct = m2_post is not None and (
            (scope == "ground" and not np.any(m2_post < 0.999))
            or (scope == "sky_starless" and not np.any(m2_post > 1e-3))
        )
        if not skip_ct:
            stretched = apply_guided_log_clarity_texture(
                stretched,
                clarity=clar_log,
                texture=tex_log,
                sky_mask=precomputed_mask,
                scope=scope,
                fit_scale=fit_scale,
            )

    # 14e. Óptica Física post-capas según ámbito seleccionado:
    # 0: Estrellas (si no hubo StarNet -> aislamiento puntual Top-Hat + máscara cielo)
    # 1: Fondo sin Estrellas (si no se aplicó ya a image_starless -> atenuación estelar + máscara cielo)
    # 2: Solo Cielo (sin suelo -> máscara cielo con relleno de frontera)
    # 3: Imagen Completa
    if opt_active and not sharp_preview:
        if opt_scope_idx == 0 and image_stars is None:
            stretched = _run_optical_fx_on_array(
                stretched,
                state,
                sky_mask=precomputed_mask,
                star_isolate=True,
                is_scrubbing=is_scrubbing,
                crop_rect=crop_rect,
                full_shape=full_shape,
                global_stats=global_stats,
            )
        elif opt_scope_idx == 1 and not opt_applied_on_starless:
            stretched = _run_optical_fx_on_array(
                stretched,
                state,
                sky_mask=precomputed_mask,
                suppress_stars=(image_starless is None),
                is_scrubbing=is_scrubbing,
                crop_rect=crop_rect,
                full_shape=full_shape,
                global_stats=global_stats,
            )
        elif opt_scope_idx == 2:
            stretched = _run_optical_fx_on_array(
                stretched,
                state,
                sky_mask=precomputed_mask,
                is_scrubbing=is_scrubbing,
                crop_rect=crop_rect,
                full_shape=full_shape,
                global_stats=global_stats,
            )
        elif opt_scope_idx == 3:
            stretched = _run_optical_fx_on_array(
                stretched,
                state,
                sky_mask=None,
                is_scrubbing=is_scrubbing,
                crop_rect=crop_rect,
                full_shape=full_shape,
                global_stats=global_stats,
            )

    # 15. Supresión de Halos en Frontera de Horizonte (Anti-Halo Clamping)
    antihalo_strength = getattr(state, "gnd_antihalo_val", 0) / 100.0
    if antihalo_strength > 1e-4 and m2_post is not None:
        if (not is_scrubbing or is_dragging_antihalo) and np.any(m2_post > 0.5) and np.any(m2_post <= 0.5):
            from core.masking import suppress_horizon_halos
            base_r = 2 if (is_scrubbing and is_dragging_antihalo) else 3
            radius = max(1, min(12, int(round(base_r * fit_scale))))
            stretched = suppress_horizon_halos(
                stretched,
                m2_post,
                radius=radius,
                strength=antihalo_strength,
                suppress_dark_halos=True,
                chroma_blend=True,
            )

    # 16. Diagnóstico de Visualización de Manchas (Visualize Spots Overlay)
    if getattr(state, "dust_visualize", False):
        from core.dust import visualize_dust_spots
        stretched = visualize_dust_spots(
            stretched,
            threshold=float(getattr(state, "dust_visualize_threshold", 50)),
        )

    return np.ascontiguousarray(stretched, dtype=np.float32), st_stretched, pre_layers_base, pre_layers_stars


def process_starless_base_array(
    starless: Optional[np.ndarray],
    mask_3d: Optional[np.ndarray] = None,
    *,
    is_full_res: bool = True,
    is_draft: bool = False,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None,
    cached_starless_ai: Optional[np.ndarray] = None,
    starless_ai_enabled: bool = False,
    denoise_strength: float = 0.0,
    denoise_color_strength: float = 0.5,
    denoise_masking: float = 0.5,
    texture_clarity_starless_val: float = 0.0,
    dehaze_starless_val: float = 0.0,
    multiescala_estructura: float = 0.0,
    multiescala_fondo: float = 0.0,
    orton_strength: float = 0.0,
    orton_radius: float = 40.0,
    orton_threshold: float = 0.05,
    orton_tint_type: str = "warm_gold",
    orton_custom_tint: Tuple[float, float, float] = (1.0, 0.85, 0.55),
    orton_tint_strength: float = 0.5,
    orton_mode: str = "screen",
    pre_starless_img: Optional[np.ndarray] = None,
    global_stats: Optional[Dict[str, float]] = None,
    return_pre_snapshot: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
    """Thread-safe linear preprocessing on Starless base (Denoise, Clarity, Dehaze, Wavelets, Orton).

    Returns (processed_starless, pre_orton_snapshot_or_None, ai_cache_ratio_invalidated).
    """
    if starless is None:
        return None, None, False

    is_neutral = (
        denoise_strength <= 1e-4
        and abs(texture_clarity_starless_val) <= 1e-4
        and abs(dehaze_starless_val) <= 1e-4
        and abs(multiescala_estructura) <= 1e-4
        and multiescala_fondo <= 1e-4
        and orton_strength <= 1e-4
    )
    if is_neutral:
        return starless, None, False

    orig_h, orig_w = starless.shape[:2]
    ai_invalidated = False
    new_pre_snapshot: Optional[np.ndarray] = None

    if pre_starless_img is not None:
        proc_starless = pre_starless_img.copy()
        proc_mask_2d = (mask_3d[..., 0] if mask_3d.ndim == 3 else mask_3d) if mask_3d is not None else None
    else:
        mask_2d = (mask_3d[..., 0] if mask_3d.ndim == 3 else mask_3d) if mask_3d is not None else None
        if is_draft and max(orig_w, orig_h) > 800:
            scale_d = 800.0 / float(max(orig_w, orig_h))
            draft_w = max(32, int(orig_w * scale_d))
            draft_h = max(32, int(orig_h * scale_d))
            proc_starless = cv2.resize(starless, (draft_w, draft_h), interpolation=cv2.INTER_AREA)
            proc_mask_2d = (
                cv2.resize(mask_2d, (draft_w, draft_h), interpolation=cv2.INTER_AREA)
                if mask_2d is not None
                else None
            )
        else:
            proc_starless = starless.copy()
            proc_mask_2d = mask_2d

        m_b = proc_mask_2d[..., np.newaxis] if proc_mask_2d is not None else None

        if denoise_strength > 1e-4:
            use_ai = bool(starless_ai_enabled) and (cached_starless_ai is not None)
            if use_ai:
                h_f, w_f = full_shape if full_shape is not None else cached_starless_ai.shape[:2]
                h_c, w_c = cached_starless_ai.shape[:2]
                ratio_c = w_c / float(h_c) if h_c > 0 else 1.0
                ratio_f = w_f / float(h_f) if h_f > 0 else 1.0
                if abs(ratio_c - ratio_f) > 0.05 and crop_rect is None:
                    ai_invalidated = True
                    use_ai = False
            if use_ai and cached_starless_ai is not None:
                h_f, w_f = full_shape if full_shape is not None else cached_starless_ai.shape[:2]
                h_c, w_c = cached_starless_ai.shape[:2]
                if crop_rect is not None:
                    x1, y1, x2, y2 = crop_rect
                    sx = w_c / float(w_f)
                    sy = h_c / float(h_f)
                    sx1 = max(0, min(w_c, int(round(x1 * sx))))
                    sy1 = max(0, min(h_c, int(round(y1 * sy))))
                    sx2 = max(0, min(w_c, int(round(x2 * sx))))
                    sy2 = max(0, min(h_c, int(round(y2 * sy))))
                    ai_sub = cached_starless_ai[sy1:sy2, sx1:sx2]
                    if ai_sub.shape[:2] != proc_starless.shape[:2]:
                        ai_aligned = cv2.resize(ai_sub, (proc_starless.shape[1], proc_starless.shape[0]), interpolation=cv2.INTER_LINEAR)
                    else:
                        ai_aligned = ai_sub
                elif cached_starless_ai.shape[:2] != proc_starless.shape[:2]:
                    ai_aligned = cv2.resize(cached_starless_ai, (proc_starless.shape[1], proc_starless.shape[0]), interpolation=cv2.INTER_AREA)
                else:
                    ai_aligned = cached_starless_ai
                k = float(np.clip(denoise_strength, 0.0, 1.0))
                denoised = cv2.addWeighted(ai_aligned, k, proc_starless, 1.0 - k, 0.0)
            else:
                dn_color_ratio = denoise_color_strength / 0.5
                dn_color = min(1.0, denoise_strength * dn_color_ratio)
                from core.denoise import apply_astro_denoise
                denoised = apply_astro_denoise(
                    proc_starless,
                    strength=denoise_strength,
                    color_strength=dn_color,
                    masking=denoise_masking,
                    sky_mask=proc_mask_2d,
                    is_draft=is_draft,
                    is_full_res=(is_full_res and not is_draft),
                )
            if proc_mask_2d is not None:
                proc_starless = apply_blend_mode(proc_starless, denoised, BLEND_MODE_NORMAL, proc_mask_2d)
            else:
                proc_starless = denoised

        sl_fit_scale = compute_scale_vs_fit(proc_starless.shape[1], full_shape, crop_rect)

        if abs(texture_clarity_starless_val) > 1e-4:
            from core.sharpening import apply_texture_clarity
            t_clarified = apply_texture_clarity(
                proc_starless,
                strength=texture_clarity_starless_val,
                sky_mask=proc_mask_2d,
                scope=("sky" if proc_mask_2d is not None else "global"),
                fit_scale=sl_fit_scale,
            )
            proc_starless = apply_blend_mode(proc_starless, t_clarified, BLEND_MODE_NORMAL, proc_mask_2d) if proc_mask_2d is not None else t_clarified

        gstats = global_stats or {}
        ref_dim = int(gstats["ref_min_dim"]) if "ref_min_dim" in gstats else None

        if abs(dehaze_starless_val) > 1e-4:
            dehazed = apply_dehaze(
                proc_starless,
                strength=dehaze_starless_val,
                ref_min_dim=ref_dim,
                global_airlight_p95=gstats.get("airlight_p95"),
                sky_mask=proc_mask_2d,
            )
            proc_starless = apply_blend_mode(proc_starless, dehazed, BLEND_MODE_NORMAL, proc_mask_2d) if proc_mask_2d is not None else dehazed

        if abs(multiescala_estructura) > 1e-4 or multiescala_fondo > 1e-4:
            sl_step_scale = max(1, min(3, int(round(sl_fit_scale))))
            proc_starless = realce_multiescala_ondiculas(
                proc_starless,
                fuerza_estructura=multiescala_estructura,
                reduccion_fondo=multiescala_fondo,
                sky_mask=proc_mask_2d,
                global_pedestal=gstats.get("ond_pedestal"),
                step_scale=sl_step_scale,
            )

        new_pre_snapshot = proc_starless.copy() if return_pre_snapshot else None

    if orton_strength > 1e-4:
        gstats = global_stats or {}
        ref_dim = int(gstats["ref_min_dim"]) if "ref_min_dim" in gstats else None
        proc_starless = apply_astronomical_orton(
            proc_starless,
            strength=orton_strength,
            radius=orton_radius * (0.5 if is_draft else 1.0),
            threshold=orton_threshold,
            exponent=1.0,
            tint_type=orton_tint_type,
            custom_tint=orton_custom_tint,
            tint_strength=orton_tint_strength,
            blend_mode=orton_mode,
            sky_mask=proc_mask_2d,
            is_starless=True,
            ref_min_dim=ref_dim,
        )

    if is_draft and proc_starless.shape[:2] != (orig_h, orig_w):
        processed_starless = cv2.resize(proc_starless, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    else:
        processed_starless = proc_starless

    return processed_starless, new_pre_snapshot, ai_invalidated


def is_state_wgpu_eligible(
    state: DeveloperState,
    *,
    has_starless: bool = False,
    view_layer_mode: int = 0,
) -> bool:
    """True cuando la cadena WGPU cubre 1:1 todos los parámetros activos del DeveloperState."""
    if has_starless or int(view_layer_mode) == 2:
        return False
    if getattr(state, "dust_spots", None) or getattr(state, "inpaint_strokes", None) or getattr(state, "dust_visualize", False):
        return False
    if getattr(state, "dualband_mode", "none") != "none" or getattr(state, "unclip_stars_val", 0) != 0:
        return False
    if (
        getattr(state, "lp_val", 0) != 0
        or getattr(state, "gnd_dn_val", 0) != 0
        or getattr(state, "gnd_antihalo_val", 0) != 0
        or getattr(state, "denoise_val", 0) != 0
        or getattr(state, "banding_val", 0) != 0
        or getattr(state, "deconv_iterations", 0) != 0
        or getattr(state, "bloom_strength", 0) != 0
        or getattr(state, "halation_strength", 0) != 0
        or getattr(state, "diffusion_strength", 0) != 0
    ):
        return False
    return True


def prepare_wgpu_sky_mask(
    sky_mask: Optional[np.ndarray],
    guide_rgb: np.ndarray,
    state: DeveloperState,
    *,
    scale: float = 1.0,
) -> Optional[np.ndarray]:
    """Normaliza y prepara la máscara de horizonte (edge_shift/feather) para los kernels WGPU."""
    if sky_mask is None:
        return None
    m2 = sky_mask[..., 0] if sky_mask.ndim == 3 else sky_mask
    if m2.shape[:2] != guide_rgb.shape[:2]:
        m2 = cv2.resize(m2.astype(np.float32), (guide_rgb.shape[1], guide_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    if m2.dtype == np.uint8:
        m2 = m2.astype(np.float32) * (1.0 / 255.0)
    elif float(m2.max()) > 1.05:
        m2 = m2.astype(np.float32) * (1.0 / 255.0)
    edge_shift = int(getattr(state, "gnd_edge_shift_val", 0))
    feather_px = int(getattr(state, "gnd_feather_val", 0))
    if edge_shift != 0 or feather_px > 0:
        from core.masking import prepare_horizon_mask
        m2 = prepare_horizon_mask(m2, guide_rgb=guide_rgb, edge_shift=edge_shift, feather_px=feather_px, scale=scale)
    return np.ascontiguousarray(m2, dtype=np.float32)


def build_wgpu_chain_config(
    state: DeveloperState,
    curve_luts: Optional[Dict[str, Optional[np.ndarray]]] = None,
    *,
    fit_scale: float = 1.0,
    ref_min_dim: Optional[int] = None,
    preview_max_dim: Optional[int] = None,
    pcc_bg: Optional[Tuple[float, float, float]] = None,
):
    """Construye un único `astroloom_rs.WgpuChainConfig` desde `DeveloperState` para Fit, Chunked y Tiles."""
    use_ghs = getattr(state, "stretch_mode", "mtf") == "ghs"
    ghs_lut = None
    ghs_sig = None
    if use_ghs:
        import hashlib
        import struct
        from core.ghs import compute_ghs_lut
        g_sp = float(getattr(state, "ghs_sp_val", 0.02))
        g_d = float(getattr(state, "ghs_d_val", 5.0))
        g_b = float(getattr(state, "ghs_b_val", 2.0))
        g_hp = float(getattr(state, "ghs_hp_val", 0.0))
        g_lp = float(getattr(state, "ghs_lp_val", 0.0))
        g_bp = float(getattr(state, "ghs_bp_val", 0.0))
        ghs_lut = np.ascontiguousarray(
            compute_ghs_lut(
                sp=g_sp,
                d=g_d,
                b=g_b,
                hp=g_hp,
                lp=g_lp,
                bp=g_bp,
                lut_size=65536,
            ),
            dtype=np.float32,
        )
        ghs_sig = int.from_bytes(
            hashlib.blake2b(struct.pack("<6dI", g_sp, g_d, g_b, g_hp, g_lp, g_bp, 65536), digest_size=8).digest(),
            "little",
        )

    c_luts = curve_luts or {}
    c_rgb = np.ascontiguousarray(c_luts["rgb"], dtype=np.float32) if c_luts.get("rgb") is not None else None
    c_hue = np.ascontiguousarray(c_luts["hue_sat"], dtype=np.float32) if c_luts.get("hue_sat") is not None else None
    c_lum = np.ascontiguousarray(c_luts["luma_sat"], dtype=np.float32) if c_luts.get("luma_sat") is not None else None

    orton_str = float(getattr(state, "orton_strength", 0)) / 100.0
    orton_tint = (1.0, 0.925, 0.775)
    if orton_str > 1e-4:
        from core.orton import ORTON_PRESET_TINTS
        t_names = ["warm_gold", "neutral", "cool_blue", "halpha"]
        t_idx = int(getattr(state, "orton_tint_idx", 0))
        t_key = t_names[t_idx] if 0 <= t_idx < len(t_names) else "warm_gold"
        t_arr = np.array(ORTON_PRESET_TINTS.get(t_key, (1.0, 0.85, 0.55)), dtype=np.float32)
        t_norm = t_arr / max(1e-4, float(np.max(t_arr)))
        c_eff = 0.5 + 0.5 * t_norm
        c_eff /= max(1e-4, float(np.max(c_eff)))
        orton_tint = (float(c_eff[0]), float(c_eff[1]), float(c_eff[2]))

    sd_mode_map = [1, 0, 2]
    sd_idx = int(getattr(state, "star_diff_mode_idx", 0))
    sd_mode = sd_mode_map[sd_idx] if 0 <= sd_idx < len(sd_mode_map) else 1

    step_scale = max(1, min(3, int(round(fit_scale))))
    scope_idx = int(getattr(state, "sharp_scope_idx", 0))

    return astroloom_rs.WgpuChainConfig(
        pcc_kr=float(getattr(state, "pcc_kr", 1.0)),
        pcc_kb=float(getattr(state, "pcc_kb", 1.0)),
        pcc_bg=(tuple(float(x) for x in pcc_bg) if pcc_bg is not None else None),
        temp_val=float(state.temp_val / 1000.0),
        tint_val=float(state.tint_val / 1000.0),
        scnr_amount=float(getattr(state, "scnr_green_val", 0) / 100.0),
        unpurple_amount=float(getattr(state, "unpurple_val", 0) / 100.0),
        sat_sky=float(state.sat_sky_val / 100.0),
        sat_gnd=float(state.sat_gnd_val / 100.0),
        vibrance=float(state.vibrance_val / 100.0),
        black_point=float(state.bp_val),
        midtone=float(state.mtf_val),
        highlight_protection=float(getattr(state, "mtf_hp_val", 0.0)),
        clarity_strength=0.0,
        atrous_structure=float(getattr(state, "ond_est_val", 0)) / 100.0,
        atrous_step_scale=int(step_scale),
        gnd_ev=float(getattr(state, "gnd_ev_val", 0)) / 100.0,
        gnd_sh=float(getattr(state, "gnd_sh_val", 0)) / 100.0,
        gnd_bp=-(float(getattr(state, "gnd_bp_val", 0)) / 1000.0),
        use_ghs=bool(use_ghs),
        ghs_luma_mode=(getattr(state, "ghs_color_mode", "luma") == "luma"),
        ghs_lut=ghs_lut,
        ghs_sig=ghs_sig,
        curve_rgb_lut=c_rgb,
        curve_hue_lut=c_hue,
        curve_luma_lut=c_lum,
        curve_scope=int(getattr(state, "curve_scope_idx", 0)),
        contrast_starless=float(getattr(state, "contrast_starless_val", 0)) / 100.0,
        contrast_global=float(getattr(state, "contrast_val", 0)) / 100.0,
        orton_strength=orton_str,
        orton_radius=float(getattr(state, "orton_radius", 24.0)),
        orton_threshold=float(getattr(state, "orton_threshold", 5)) / 100.0,
        orton_tint=orton_tint,
        orton_blend_mode=int(getattr(state, "orton_mode_idx", 0)),
        star_diff_strength=float(getattr(state, "star_diff_strength", 0)) / 100.0,
        star_diff_radius=float(getattr(state, "star_diff_radius", 16.0)),
        star_diff_threshold=float(getattr(state, "star_diff_threshold", 45)) / 100.0,
        star_diff_color=float(getattr(state, "star_diff_color", 50)) / 100.0,
        star_diff_mode=int(sd_mode),
        sharp_amount=float(getattr(state, "sharp_amount", 0)),
        sharp_radius=float(getattr(state, "sharp_radius", 10)) / 10.0,
        sharp_masking=float(getattr(state, "sharp_masking", 0)),
        sharp_detail=float(getattr(state, "sharp_detail", 25)),
        sharp_scope=int(scope_idx),
        sharp_mask_preview=bool(getattr(state, "sharp_mask_preview", False)),
        atrous_bg=float(getattr(state, "ond_bg_val", 0)) / 100.0,
        atrous_scope=int(scope_idx),
        clarity_log=float(getattr(state, "clarity_log_val", 0)) / 100.0,
        texture_log=float(getattr(state, "texture_log_val", 0)) / 100.0,
        clarity_log_scope=int(scope_idx),
        fit_scale=float(fit_scale),
        ref_min_dim=ref_min_dim,
        preview_max_dim=preview_max_dim,
    )
