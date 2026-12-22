"""Headless rendering pipeline and multi-resolution pyramid engine for AstroLoom Developer."""
from __future__ import annotations

from collections import OrderedDict
import logging
import threading
import time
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
logger = logging.getLogger("AstroLoom.Pipeline")


def compute_dynamic_downsample_k(
    src_hw: Tuple[int, int],
    viewport_hw: Tuple[int, int],
    *,
    max_k: int = 16,
) -> int:
    """Largest integer factor k >= 1 keeping (src_h // k, src_w // k) >= viewport_hw."""
    sh, sw = int(src_hw[0]), int(src_hw[1])
    vh, vw = int(viewport_hw[0]), int(viewport_hw[1])
    if sh <= 0 or sw <= 0 or vh <= 0 or vw <= 0:
        return 1
    k = min(sh // vh, sw // vw)
    return max(1, min(int(max_k), int(k)))


def downsample_by_k(img: np.ndarray, k: int, *, is_mask: bool = False) -> np.ndarray:
    """Downsamples an image/mask by integer factor k (returns input unchanged if k <= 1)."""
    if k <= 1:
        return img
    h, w = img.shape[:2]
    dh = max(1, h // k)
    dw = max(1, w // k)
    interp = cv2.INTER_LINEAR if is_mask else cv2.INTER_AREA
    return np.ascontiguousarray(cv2.resize(img, (dw, dh), interpolation=interp), dtype=np.float32)


def format_stage_log(
    shape_hw: Tuple[int, int],
    kind: str,
    stages: List[Tuple[str, float, str]],
    total_ms: float,
    *,
    gpu_fallback: Optional[str] = None,
    suffix: Optional[str] = None,
) -> str:
    """Formats a single structured render/export log line separating CPU/GPU/queued/between."""
    h, w = shape_hw
    parts: List[str] = []
    if gpu_fallback:
        parts.append(gpu_fallback)
    stage_sum = 0.0
    for name, ms, mode in stages:
        stage_sum += ms
        if mode == "queued":
            parts.append(f"{name} queued on GPU in {ms:.1f} ms")
        elif mode == "gpu":
            parts.append(f"{name} {ms:.1f} ms on GPU")
        else:
            parts.append(f"{name} {ms:.1f} ms on CPU")
    between_ms = max(0.0, total_ms - stage_sum)
    body = ", ".join(parts) if parts else "no stages"
    line = f"[Render] {w}x{h} {kind} | {body} | between stages {between_ms:.1f} ms | total {total_ms:.1f} ms"
    return f"{line} ({suffix})" if suffix else line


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


_PREPARED_MASK_LOCK = threading.Lock()
_PREPARED_MASK_CACHE: "OrderedDict[Tuple, np.ndarray]" = OrderedDict()
_MAX_PREPARED_MASK_CACHE = 8


def _get_or_prepare_mask(
    precomputed_mask: np.ndarray,
    target_img: np.ndarray,
    state: DeveloperState,
    crop_rect: Optional[Tuple[int, int, int, int]],
    full_shape: Optional[Tuple[int, int]],
    use_cache: bool,
    *,
    mask_version: Optional[int] = None,
    guide_version: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[int]]:
    """Normaliza precomputed_mask a 2D (th, tw) y aplica ajuste de horizonte con caché acotada."""
    th, tw = target_img.shape[:2]
    m = precomputed_mask[..., 0] if precomputed_mask.ndim == 3 else precomputed_mask
    needs_resize = m.shape[:2] != (th, tw)
    edge_shift = getattr(state, "gnd_edge_shift_val", 0)
    feather_px = getattr(state, "gnd_feather_val", 0)
    needs_horizon = edge_shift != 0 or feather_px > 0

    if not needs_resize and not needs_horizon:
        return m, mask_version

    mask_scale = 1.0
    if needs_horizon:
        from gui.developer.pipeline_stages import compute_scale_vs_1_1
        mask_scale = compute_scale_vs_1_1(tw, full_shape, crop_rect)

    cache_key = None
    if use_cache:
        from core.mask_layers.cache import _array_cache_token, _key_is_cacheable, next_array_version
        guide_tok = _array_cache_token(target_img, guide_version) if needs_horizon else None
        cand_key = (
            _array_cache_token(m, mask_version),
            th, tw, crop_rect, full_shape, edge_shift, feather_px, round(mask_scale, 4), guide_tok,
        )
        if _key_is_cacheable(cand_key):
            cache_key = cand_key
            with _PREPARED_MASK_LOCK:
                cached = _PREPARED_MASK_CACHE.get(cache_key)
                if cached is not None:
                    _PREPARED_MASK_CACHE.move_to_end(cache_key)
                    return cached[0], cached[1]

    if needs_resize:
        m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_LINEAR)
    if needs_horizon:
        from core.masking import prepare_horizon_mask
        m = prepare_horizon_mask(
            m,
            guide_rgb=target_img,
            edge_shift=edge_shift,
            feather_px=feather_px,
            scale=mask_scale,
        )

    out_ver: Optional[int] = None
    if cache_key is not None:
        from core.mask_layers.cache import _freeze_cached_array, next_array_version
        out_ver = next_array_version()
        _freeze_cached_array(m)
        with _PREPARED_MASK_LOCK:
            _PREPARED_MASK_CACHE[cache_key] = (m, out_ver)
            _PREPARED_MASK_CACHE.move_to_end(cache_key)
            while len(_PREPARED_MASK_CACHE) > _MAX_PREPARED_MASK_CACHE:
                _PREPARED_MASK_CACHE.popitem(last=False)
    return m, out_ver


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
    *,
    base_version: Optional[int] = None,
    mask_version: Optional[int] = None,
    starless_version: Optional[int] = None,
    stars_version: Optional[int] = None,
    spatial_base_version: Optional[int] = None,
    stretched_stars_version: Optional[int] = None,
    gpu_fallback: Optional[str] = None,
) -> Union[np.ndarray, Tuple[Any, ...]]:
    """Pure Python headless non-destructive photo development pipeline.

    Processes target_img through all 14 astronomical develop stages based on state.
    Executes headlessly with zero Qt dependencies.
    """
    if target_img is None:
        return None

    t_pipe_start = time.perf_counter()
    stage_timings: List[Tuple[str, float, str]] = []
    th, tw = target_img.shape[:2]
    is_full_res = (not is_preview) if is_full_res is None else bool(is_full_res)
    log_level = logging.INFO if (is_full_res or gpu_fallback) else logging.DEBUG
    track_timing = logger.isEnabledFor(log_level)
    use_layer_cache = (not is_full_res) or (crop_rect is not None)
    eff_mask_version = mask_version
    if precomputed_mask is not None:
        precomputed_mask, eff_mask_version = _get_or_prepare_mask(
            precomputed_mask, target_img, state, crop_rect, full_shape, use_cache=use_layer_cache,
            mask_version=mask_version, guide_version=base_version,
        )
    eff_starless_version = starless_version
    if image_starless is not None and image_starless.shape[:2] != (th, tw):
        image_starless = cv2.resize(image_starless, (tw, th), interpolation=cv2.INTER_AREA)
        eff_starless_version = None
    eff_stars_version = stars_version
    if image_stars is not None and image_stars.shape[:2] != (th, tw):
        image_stars = cv2.resize(image_stars, (tw, th), interpolation=cv2.INTER_AREA)
        eff_stars_version = None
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
            t_s = time.perf_counter() if track_timing else 0.0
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
            if track_timing:
                stage_timings.append(("linear", (time.perf_counter() - t_s) * 1000.0, "cpu"))

        t_s = time.perf_counter() if track_timing else 0.0
        stretched = run_stretch_stage(
            img=img,
            state=state,
            precomputed_mask=precomputed_mask,
            image_starless=image_starless,
        )
        if track_timing:
            stage_timings.append(("stretch", (time.perf_counter() - t_s) * 1000.0, "cpu"))
        milestone_stretched = stretched

    if precomputed_spatial_base is None and precomputed_graded_base is None:
        t_s = time.perf_counter() if track_timing else 0.0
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
        if track_timing:
            stage_timings.append(("tone", (time.perf_counter() - t_s) * 1000.0, "cpu"))
        milestone_graded = stretched

    if precomputed_spatial_base is None:
        t_s = time.perf_counter() if track_timing else 0.0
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
        if track_timing:
            stage_timings.append(("spatial", (time.perf_counter() - t_s) * 1000.0, "cpu"))
        if stretched is None:
            return None
        milestone_spatial = stretched

    eff_comp_base_version = spatial_base_version if (precomputed_spatial_base is not None) else None
    t_s = time.perf_counter() if track_timing else 0.0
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
        use_layer_cache=use_layer_cache,
        base_version=eff_comp_base_version,
        sky_mask_version=eff_mask_version,
        starless_version=eff_starless_version,
        stars_version=eff_stars_version,
        stretched_stars_version=(stretched_stars_version if precomputed_stretched_stars is not None else None),
    )
    if track_timing:
        stage_timings.append(("comp", (time.perf_counter() - t_s) * 1000.0, "cpu"))
    if comp_res is None:
        return None
    final_result, st_stretched, pre_layers_base, pre_layers_stars = comp_res

    if track_timing:
        kind = "export" if is_full_res else ("scrub" if is_scrubbing else "preview")
        logger.log(
            log_level,
            format_stage_log(
                (th, tw),
                kind,
                stage_timings,
                (time.perf_counter() - t_pipe_start) * 1000.0,
                gpu_fallback=gpu_fallback,
            ),
        )

    if return_milestones:
        return final_result, milestone_pre_lp, milestone_linear, milestone_stretched, milestone_graded, milestone_spatial, st_stretched
    if return_intermediate:
        return final_result, pre_layers_base, pre_layers_stars
    return final_result
