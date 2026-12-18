"""Headless rendering pipeline and multi-resolution pyramid engine for AstroLoom Developer."""
from __future__ import annotations

import threading
from typing import Optional, Dict, Tuple, List, Any, Union, Callable
import numpy as np
import cv2

from core.deconvolution import (
    generate_gaussian_psf,
    generate_moffat_psf,
)
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline_stages import (
    run_composition_and_layers_stage,
    run_linear_stage,
    run_spatial_stage,
    run_stretch_stage,
    run_tone_and_contrast_stage,
)

HAS_RUST = True


class ResolutionPyramid:
    """Multi-resolution image pyramid for high-performance interactive preview rendering.

    Provides multi-scale mipmap representations:
    - Level 0: 100% scale (Native full resolution)
    - Level 1: Preview scale (max_dim <= 1600 px) for crisp interactive rendering on 1080p/1440p viewports.
    - Level 2: Draft scale (max_dim <= 800 px) for ultra-fast 60fps real-time slider scrubbing.
    - Level 3: Thumbnail scale (max_dim <= 400 px) for thumbnails & histograms.
    """

    def __init__(self, full_res_image: np.ndarray, max_preview_dim: int = 1600, max_levels: int = 3):
        if full_res_image is None:
            raise ValueError("full_res_image cannot be None")
        self.levels: List[np.ndarray] = [full_res_image]

        h, w = full_res_image.shape[:2]
        max_dim = max(h, w)

        # Level 1: Preview (clamped to max_preview_dim)
        if max_dim > max_preview_dim:
            scale_preview = max_preview_dim / float(max_dim)
            pw = (int(w * scale_preview) // 4) * 4
            ph = (int(h * scale_preview) // 4) * 4
            lvl1 = cv2.resize(full_res_image, (pw, ph), interpolation=cv2.INTER_AREA)
            self.levels.append(np.ascontiguousarray(lvl1, dtype=np.float32))
        else:
            self.levels.append(full_res_image)

        # Level 2: Draft (calibrado a max 1000 px para arrastre a 60 FPS en 4K)
        lvl1 = self.levels[1]
        h1, w1 = lvl1.shape[:2]
        max_d1 = max(h1, w1)
        max_draft_dim = 1000
        if max_d1 > max_draft_dim:
            scale_draft = max_draft_dim / float(max_d1)
            dw = (int(w1 * scale_draft) // 4) * 4
            dh = (int(h1 * scale_draft) // 4) * 4
            lvl2 = cv2.resize(lvl1, (dw, dh), interpolation=cv2.INTER_AREA)
            self.levels.append(np.ascontiguousarray(lvl2, dtype=np.float32))
        else:
            self.levels.append(lvl1)

        # Level 3+: Halved downsampling from Level 2
        current = self.levels[2]
        for _ in range(3, max_levels):
            ch, cw = current.shape[:2]
            if cw <= 200 or ch <= 150:
                break
            nw = (cw // 2 // 2) * 2
            nh = (ch // 2 // 2) * 2
            if nw == 0 or nh == 0:
                break
            current = cv2.resize(current, (nw, nh), interpolation=cv2.INTER_AREA)
            self.levels.append(np.ascontiguousarray(current, dtype=np.float32))

    @property
    def preview(self) -> np.ndarray:
        """Level 1 (max_dim <= 1600 px) for crisp interactive rendering on 1080p/1440p viewports."""
        return self.levels[1] if len(self.levels) > 1 else self.levels[0]

    @property
    def draft(self) -> np.ndarray:
        """Level 2 (max_dim <= 800 px) for ultra-fast 60fps real-time dragging of heavy filters."""
        return self.levels[2] if len(self.levels) > 2 else self.levels[-1]

def get_psf_for_state(state: DeveloperState) -> np.ndarray:
    """Generate the optical PSF kernel corresponding to state parameters."""
    fwhm = state.deconv_fwhm / 10.0
    aspect = state.deconv_aspect / 100.0
    angle = float(state.deconv_angle)
    models = ["moffat", "gaussian"]
    model = models[state.deconv_model_idx] if 0 <= state.deconv_model_idx < len(models) else "moffat"

    if model == "gaussian":
        return generate_gaussian_psf(fwhm=fwhm, aspect_ratio=aspect, angle_deg=angle)
    else:
        beta = float(getattr(state, "deconv_beta", 4.5))
        return generate_moffat_psf(fwhm=fwhm, beta=beta, aspect_ratio=aspect, angle_deg=angle)


def apply_developer_pipeline(
    target_img: np.ndarray,
    state: DeveloperState,
    precomputed_mask: Optional[np.ndarray] = None,
    image_stars: Optional[np.ndarray] = None,
    image_starless: Optional[np.ndarray] = None,
    mask_layers: Optional[list] = None,
    curve_luts: Optional[Dict[str, np.ndarray]] = None,
    psf_kernel: Optional[np.ndarray] = None,
    is_preview: bool = True,
    is_scrubbing: bool = False,
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
    full_shape: Optional[Tuple[int, int]] = None,
    precomputed_pre_lp_base: Optional[np.ndarray] = None,
    precomputed_linear_base: Optional[np.ndarray] = None,
    precomputed_stretched_base: Optional[np.ndarray] = None,
    precomputed_stretched_stars: Optional[np.ndarray] = None,
    precomputed_graded_base: Optional[np.ndarray] = None,
    precomputed_spatial_base: Optional[np.ndarray] = None,
    return_milestones: bool = False,
    return_intermediate: bool = False,
    is_dragging_deconv: bool = False,
    is_dragging_antihalo: bool = False,
    cached_ground_ai: Optional[np.ndarray] = None,
    abort_flag: Optional[Callable[[], bool]] = None,
    global_stats: Optional[Dict[str, float]] = None,
    is_full_res: Optional[bool] = None,
) -> Union[np.ndarray, Tuple[Any, ...]]:
    """Pure Python headless non-destructive photo development pipeline.

    Processes target_img through all 14 astronomical develop stages based on state.
    Executes headlessly with zero Qt dependencies.
    """
    if target_img is None:
        return None

    th, tw = target_img.shape[:2]
    if precomputed_mask is not None:
        if precomputed_mask.ndim == 3:
            precomputed_mask = precomputed_mask[..., 0]
        if precomputed_mask.shape[:2] != (th, tw):
            precomputed_mask = cv2.resize(precomputed_mask, (tw, th), interpolation=cv2.INTER_LINEAR)
    edge_shift = getattr(state, "gnd_edge_shift_val", 0)
    feather_px = getattr(state, "gnd_feather_val", 0)
    if (edge_shift != 0 or feather_px > 0) and precomputed_mask is not None:
        from core.masking import prepare_horizon_mask
        from gui.developer.pipeline_stages import compute_scale_vs_1_1
        mask_scale = compute_scale_vs_1_1(tw, full_shape, crop_rect)
        precomputed_mask = prepare_horizon_mask(
            precomputed_mask,
            guide_rgb=target_img,
            edge_shift=edge_shift,
            feather_px=feather_px,
            scale=mask_scale,
        )
    if image_starless is not None and image_starless.shape[:2] != (th, tw):
        image_starless = cv2.resize(image_starless, (tw, th), interpolation=cv2.INTER_AREA)
    if image_stars is not None and image_stars.shape[:2] != (th, tw):
        image_stars = cv2.resize(image_stars, (tw, th), interpolation=cv2.INTER_AREA)

    is_full_res = (not is_preview) if is_full_res is None else bool(is_full_res)
    st_stretched = precomputed_stretched_stars
    milestone_pre_lp = precomputed_pre_lp_base
    milestone_linear = precomputed_linear_base
    milestone_stretched = precomputed_stretched_base
    milestone_graded = precomputed_graded_base
    milestone_spatial = precomputed_spatial_base

    if precomputed_spatial_base is not None:
        stretched = precomputed_spatial_base
    elif precomputed_graded_base is not None:
        stretched = precomputed_graded_base
    elif precomputed_stretched_base is not None:
        stretched = precomputed_stretched_base
    else:
        if precomputed_linear_base is not None:
            img = precomputed_linear_base
            milestone_linear = precomputed_linear_base
        else:
            img, milestone_pre_lp, milestone_linear = run_linear_stage(
                target_img=target_img,
                state=state,
                precomputed_mask=precomputed_mask,
                image_starless=image_starless,
                crop_rect=crop_rect,
                full_shape=full_shape,
                precomputed_pre_lp_base=precomputed_pre_lp_base,
                is_scrubbing=is_scrubbing,
            )

        stretched = run_stretch_stage(
            img=img,
            state=state,
            precomputed_mask=precomputed_mask,
            image_starless=image_starless,
        )
        milestone_stretched = stretched

    if precomputed_spatial_base is None and precomputed_graded_base is None:
        stretched = run_tone_and_contrast_stage(
            stretched=stretched,
            state=state,
            precomputed_mask=precomputed_mask,
            curve_luts=curve_luts,
            crop_rect=crop_rect,
            full_shape=full_shape,
            cached_ground_ai=cached_ground_ai,
            global_stats=global_stats,
            is_scrubbing=is_scrubbing,
            is_full_res=is_full_res,
        )
        milestone_graded = stretched

    if precomputed_spatial_base is None:
        stretched = run_spatial_stage(
            stretched=stretched,
            state=state,
            precomputed_mask=precomputed_mask,
            image_stars=image_stars,
            image_starless=image_starless,
            mask_layers=mask_layers,
            psf_kernel=psf_kernel,
            is_scrubbing=is_scrubbing,
            is_dragging_deconv=is_dragging_deconv,
            abort_flag=abort_flag,
            global_stats=global_stats,
            get_psf_fn=get_psf_for_state,
            crop_rect=crop_rect,
            full_shape=full_shape,
        )
        if stretched is None:
            return None
        milestone_spatial = stretched

    comp_res = run_composition_and_layers_stage(
        stretched=stretched,
        state=state,
        precomputed_mask=precomputed_mask,
        image_stars=image_stars,
        image_starless=image_starless,
        st_stretched=st_stretched,
        mask_layers=mask_layers,
        crop_rect=crop_rect,
        full_shape=full_shape,
        is_scrubbing=is_scrubbing,
        is_dragging_antihalo=is_dragging_antihalo,
        abort_flag=abort_flag,
        global_stats=global_stats,
        use_layer_cache=(not is_full_res) or (crop_rect is not None),
    )
    if comp_res is None:
        return None
    final_result, st_stretched, pre_layers_base, pre_layers_stars = comp_res

    if return_milestones:
        return final_result, milestone_pre_lp, milestone_linear, milestone_stretched, milestone_graded, milestone_spatial, st_stretched
    if return_intermediate:
        return final_result, pre_layers_base, pre_layers_stars
    return final_result
