# gui/developer/render_engine.py
from __future__ import annotations
import os
import time
import logging
import cv2
import numpy as np
from typing import Optional, Dict, Any, List, Tuple

from PySide6.QtCore import Qt, QTimer, QPoint, QEvent, QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap, QCursor, QColor
from PySide6.QtWidgets import QApplication

from core.interaction_clock import drop_async, mark_interaction
from core.log_hub import log_hub
from core.stretch import (
    calculate_mtf_params,
    calculate_sky_neutral_wb,
    calculate_sky_mtf_params,
    calculate_smart_ground_lift,
    manual_stretch,
    compute_ghs_lut,
    apply_ghs_stretch,
    estimate_ghs_params,
    apply_white_balance,
    extract_background_polynomial,
    adjust_vibrance,
    adjust_contrast,
    apply_dehaze,
    apply_curve_lut,
    realce_multiescala_ondiculas
)
from core.light_pollution import (
    compute_light_pollution_dome,
    apply_parametric_light_pollution,
    estimate_light_pollution_center,
    LP_PRESET_TINTS
)
from core.orton import (
    apply_astronomical_orton,
    ORTON_PRESET_TINTS
)
from core.star_diffusion import apply_star_diffusion
from core.deconvolution import (
    generate_moffat_psf,
    generate_gaussian_psf,
    estimate_psf_from_stars,
    richardson_lucy_deconvolve
)
from core.masking import refine_mask_guided
from core.mask_layers import (
    MaskLayer, apply_all_mask_layers,
    MASK_TYPE_IMAGE_BASE, MASK_TYPE_IMAGE_STARLESS, MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_IMAGE_GROUND, MASK_TYPE_BRUSH, MASK_TYPE_LUMA, MASK_TYPE_COLOR,
    MASK_TYPE_GROUND, MASK_TYPE_SKY, MASK_TYPE_IMAGE_RASTER,
    apply_pre_curve_adjustments, get_canvas_below_layer, compute_effective_layer_mask,
    apply_local_adjustments_to_image, clear_subcomposite_cache, _compute_subcomposite_key
)
from core.mask_layers.cache import _array_cache_token
from gui.developer.developer_state import DeveloperState
from gui.developer.pipeline import (
    ResolutionPyramid,
    apply_developer_pipeline,
    compute_dynamic_downsample_k,
    downsample_by_k,
    format_stage_log,
)
from gui.developer.pipeline_stages import process_starless_base_array
from gui.developer.async_worker import AsyncPipelineManager
from gui.developer.tile_engine import (
    TileContext,
    compute_global_pipeline_stats,
    compute_tile_pad_margin,
)
from core.buffer_cache import PipelineBufferCache
from core.display_transfer import (
    compute_combined_stf_lut,
    apply_display_lut16
)

logger = logging.getLogger(__name__)


def _prepare_zoom_draft_crops(
    image_32bit: np.ndarray,
    image_starless: Optional[np.ndarray],
    image_stars: Optional[np.ndarray],
    current_mask: Optional[np.ndarray],
    rect: Tuple[int, int, int, int],
    dw: int,
    dh: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Extrae y reescala a 0.5x los recortes activos de Zoom 1:1 (apto para hilo de fondo)."""
    from gui.developer.tile_engine import _crop_aligned_slice

    h_f, w_f = image_32bit.shape[:2]
    base_sub = _crop_aligned_slice(image_32bit, rect, (h_f, w_f))
    base_d = np.ascontiguousarray(cv2.resize(base_sub, (dw, dh), interpolation=cv2.INTER_AREA), dtype=np.float32)

    sl_sub = _crop_aligned_slice(image_starless, rect, (h_f, w_f))
    starless_d = (
        np.ascontiguousarray(cv2.resize(sl_sub, (dw, dh), interpolation=cv2.INTER_AREA), dtype=np.float32)
        if sl_sub is not None
        else None
    )

    st_sub = _crop_aligned_slice(image_stars, rect, (h_f, w_f))
    stars_d = (
        np.ascontiguousarray(cv2.resize(st_sub, (dw, dh), interpolation=cv2.INTER_AREA), dtype=np.float32)
        if st_sub is not None
        else None
    )

    mask_d = None
    if current_mask is not None:
        m_src = current_mask[..., 0] if current_mask.ndim == 3 else current_mask
        m_sub = _crop_aligned_slice(m_src, rect, (h_f, w_f))
        if m_sub is not None:
            if float(m_sub.max()) > 1.05:
                m_sub = m_sub * (1.0 / 255.0)
            m_rs = cv2.resize(m_sub, (dw, dh), interpolation=cv2.INTER_AREA)
            mask_d = np.ascontiguousarray(m_rs, dtype=np.float32)

    return base_d, starless_d, stars_d, mask_d


class _ZoomDraftCropSignals(QObject):
    ready = Signal(int, object, object)  # (gen, dc_key, crops_tuple)


class _ZoomDraftCropWorker(QRunnable):
    """Prepara el recorte 0.5x de Zoom 1:1 fuera del hilo UI para evitar micro-tirones en 45-60 MP."""

    def __init__(
        self,
        gen: int,
        dc_key: tuple,
        image_32bit: np.ndarray,
        image_starless: Optional[np.ndarray],
        image_stars: Optional[np.ndarray],
        current_mask: Optional[np.ndarray],
        rect: Tuple[int, int, int, int],
        dw: int,
        dh: int,
    ):
        super().__init__()
        self.setAutoDelete(True)
        self.gen = gen
        self.dc_key = dc_key
        self._args = (image_32bit, image_starless, image_stars, current_mask, rect, dw, dh)
        self.signals = _ZoomDraftCropSignals()

    def run(self) -> None:
        try:
            crops = _prepare_zoom_draft_crops(*self._args)
            self.signals.ready.emit(self.gen, self.dc_key, crops)
        except Exception as exc:
            logger.debug(f"[ZoomDraftCropWorker] Error preparando recorte borrador 1:1: {exc}")
            self.signals.ready.emit(self.gen, self.dc_key, None)


class RenderController:
    """Controlador que orquesta la generación de proxies de previsualización, cachés multinivel,
    pipeline asíncrono y renderizado interactivo a 60 FPS."""

    def __init__(self, tab):
        self.tab = tab

    def _release_wgpu_resident(self):
        """Libera el buffer residente en VRAM asociado a esta instancia, si existe."""
        res_id = getattr(self.tab, "_wgpu_resident_id", None)
        if res_id is not None:
            try:
                from core.gpu_backend import get_wgpu_session
                sess = get_wgpu_session()
                if sess is not None:
                    sess.release_image(res_id)
            except Exception:
                pass
        self.tab._wgpu_resident_id = None
        self.tab._wgpu_resident_key = None

    def __del__(self):
        self._release_wgpu_resident()

    def _invalidate_pipeline_caches(self):
        """Invalida todas las cachés intermedias del pipeline de procesado."""
        clear_subcomposite_cache()
        if hasattr(self.tab, 'buffer_cache'):
            self.tab.buffer_cache.clear()
        if hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.clear_cache()
        self.tab._zoom_draft_prep_key = None
        self.tab._zoom_draft_prep_gen = getattr(self.tab, "_zoom_draft_prep_gen", 0) + 1
        self._release_wgpu_resident()
        if getattr(self.tab, "image_32bit", None) is None:
            try:
                from core.gpu_backend import clear_wgpu_pool
                clear_wgpu_pool()
            except Exception:
                pass
        # Release VRAM handles on the owning thread before dropping large CPU buffers off-thread.
        discarded = [
            getattr(self.tab, attr, None)
            for attr in (
                "_cached_global_stats",
                "_cache_starless_linear",
                "_cache_starless_pre_img",
                "_cache_ms_pre_lp_img",
                "_cache_ms_linear_img",
                "_cache_ms_linear_u16",
                "_cache_ms_stars_u16",
                "_scrub_display_buf",
                "_dyn_draft_cache",
                "_scrub_before_buf",
                "_cache_ms_stretch_img",
                "_cache_ms_graded_img",
                "_cached_base_stretched",
                "_cached_stars_stretched",
                "_cached_rendered_image",
                "_last_rendered_preview",
                "_fit_view_orig_rgb",
                "_fit_view_mask_overlay",
                "_fit_view_display_u8",
                "_zoom_crop_cache",
                "_zoom_draft_crop_cache",
                "_zoom_linear_u16_cache",
            )
            if getattr(self.tab, attr, None) is not None
        ]
        self.tab._cached_global_stats_key = None
        self.tab._cached_global_stats = None
        self.tab._cache_starless_key = None
        self.tab._cache_starless_linear = None
        self.tab._cache_starless_pre_key = None
        self.tab._cache_starless_pre_img = None
        self.tab._cache_ms_pre_lp_key = None
        self.tab._cache_ms_pre_lp_img = None
        self.tab._cache_ms_linear_key = None
        self.tab._cache_ms_linear_img = None
        self.tab._cache_ms_linear_u16 = None
        self.tab._cache_ms_linear_u16_key = None
        self.tab._cache_ms_stars_u16 = None
        self.tab._scrub_display_buf = None
        self.tab._dyn_draft_cache = None
        self.tab._last_preview_was_reduced = True
        self.tab._last_full_landed_seq = -1
        self.tab._scrub_before_buf = None
        self.tab._cache_ms_stretch_key = None
        self.tab._cache_ms_stretch_img = None
        self.tab._cache_ms_stretch_sig = None
        self.tab._curve_hist_source_sig = None
        self.tab._cache_ms_graded_key = None
        self.tab._cache_ms_graded_img = None
        self.tab._cache_ms_graded_sig = None
        self.tab._cached_base_stretched = None
        self.tab._cached_stars_stretched = None
        self.tab._cached_rendered_image = None
        self.tab._last_rendered_preview = None
        self.tab._fit_view_pixmap = None
        self.tab._fit_view_orig_rgb = None
        self.tab._fit_view_mask_overlay = None
        self.tab._fit_view_display_u8 = None
        self.tab._zoom_crop_cache = None
        self.tab._zoom_draft_crop_cache = None
        self.tab._zoom_linear_u16_cache = None
        if discarded:
            drop_async(discarded)

    def _generate_preview_proxy(self):
        self._invalidate_pipeline_caches()
        if self.tab.image_32bit is None:
            self.tab.pyramid_image = None
            self.tab.pyramid_starless = None
            self.tab.pyramid_stars = None
            self.tab.preview_proxy = None
            self.tab.draft_proxy = None
            self.tab.proxy_starless = None
            self.tab.draft_starless = None
            self.tab.proxy_stars = None
            self.tab.draft_stars = None
            self.tab.proxy_mask = None
            self.tab.draft_mask = None
            return

        h, w = self.tab.image_32bit.shape[:2]

        # Pirámides de resolución multi-escala (Level 1: <=1600px Preview, Level 2: <=1000px Draft 60 FPS)
        self.tab.pyramid_image = ResolutionPyramid(self.tab.image_32bit, max_preview_dim=1600, max_levels=3)
        self.tab.preview_proxy = self.tab.pyramid_image.preview
        self.tab.draft_proxy = self.tab.pyramid_image.draft

        ph, pw = self.tab.preview_proxy.shape[:2]
        dh, dw = self.tab.draft_proxy.shape[:2]

        if self.tab.image_starless is not None:
            self.tab.pyramid_starless = ResolutionPyramid(self.tab.image_starless, max_preview_dim=1600, max_levels=3)
            p_sl = self.tab.pyramid_starless.preview
            d_sl = self.tab.pyramid_starless.draft
            if p_sl.shape[:2] != (ph, pw):
                p_sl = cv2.resize(p_sl, (pw, ph), interpolation=cv2.INTER_AREA)
            if d_sl.shape[:2] != (dh, dw):
                d_sl = cv2.resize(d_sl, (dw, dh), interpolation=cv2.INTER_AREA)
            self.tab.proxy_starless = np.ascontiguousarray(p_sl, dtype=np.float32)
            self.tab.draft_starless = np.ascontiguousarray(d_sl, dtype=np.float32)

            self.tab.pyramid_stars = ResolutionPyramid(self.tab.image_stars, max_preview_dim=1600, max_levels=3)
            p_st = self.tab.pyramid_stars.preview
            d_st = self.tab.pyramid_stars.draft
            if p_st.shape[:2] != (ph, pw):
                p_st = cv2.resize(p_st, (pw, ph), interpolation=cv2.INTER_AREA)
            if d_st.shape[:2] != (dh, dw):
                d_st = cv2.resize(d_st, (dw, dh), interpolation=cv2.INTER_AREA)
            self.tab.proxy_stars = np.ascontiguousarray(p_st, dtype=np.float32)
            self.tab.draft_stars = np.ascontiguousarray(d_st, dtype=np.float32)
        else:
            self.tab.pyramid_starless = None
            self.tab.proxy_starless = None
            self.tab.draft_starless = None
            self.tab.pyramid_stars = None
            self.tab.proxy_stars = None
            self.tab.draft_stars = None

        clean_mask = None
        if self.tab.current_mask is not None:
            clean_mask = np.squeeze(self.tab.current_mask)
            if clean_mask.ndim > 2:
                clean_mask = clean_mask[..., 0]
            clean_mask = clean_mask.astype(np.float32)
            if clean_mask.shape != (h, w):
                clean_mask = cv2.resize(clean_mask, (w, h), interpolation=cv2.INTER_LINEAR)

            # Máscara nivel Preview (Level 1)
            ph, pw = self.tab.preview_proxy.shape[:2]
            m_small = cv2.resize(clean_mask, (pw, ph), interpolation=cv2.INTER_LINEAR)
            ksize = int(max(7, (min(ph, pw) // 150) | 1))
            if ksize % 2 == 0: 
                ksize += 1
            sm = cv2.GaussianBlur(m_small, (ksize, ksize), sigmaX=ksize / 3.0)
            self.tab.proxy_mask = np.ascontiguousarray(sm, dtype=np.float32)

            # Máscara nivel Draft (Level 2)
            dh, dw = self.tab.draft_proxy.shape[:2]
            m_draft = cv2.resize(clean_mask, (dw, dh), interpolation=cv2.INTER_LINEAR)
            ksize_d = int(max(5, (min(dh, dw) // 150) | 1))
            if ksize_d % 2 == 0:
                ksize_d += 1
            sm_d = cv2.GaussianBlur(m_draft, (ksize_d, ksize_d), sigmaX=ksize_d / 3.0)
            self.tab.draft_mask = np.ascontiguousarray(sm_d, dtype=np.float32)
        else:
            self.tab.proxy_mask = None
            self.tab.draft_mask = None

        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.invalidate_layer_thumbnail(None)

    def _starless_filter_params(self) -> Dict[str, Any]:
        return {
            "denoise_strength": float(getattr(self.tab, "denoise_strength", 0.0)),
            "denoise_color_strength": float(getattr(self.tab, "denoise_color_strength", 0.5)),
            "denoise_masking": float(getattr(self.tab, "denoise_masking", 0.5)),
            "texture_clarity_starless_val": float(getattr(self.tab, "texture_clarity_starless_val", 0.0)),
            "dehaze_starless_val": float(getattr(self.tab, "dehaze_starless_val", 0.0)),
            "multiescala_estructura": float(getattr(self.tab, "multiescala_estructura", 0.0)),
            "multiescala_fondo": float(getattr(self.tab, "multiescala_fondo", 0.0)),
            "orton_strength": float(getattr(self.tab, "orton_strength", 0.0)),
            "orton_radius": float(getattr(self.tab, "orton_radius", 40.0)),
            "orton_threshold": float(getattr(self.tab, "orton_threshold", 0.05)),
            "orton_tint_type": getattr(self.tab, "orton_tint_type", "warm_gold"),
            "orton_custom_tint": tuple(getattr(self.tab, "orton_custom_tint", (1.0, 0.85, 0.55))),
            "orton_tint_strength": float(getattr(self.tab, "orton_tint_strength", 0.5)),
            "orton_mode": getattr(self.tab, "orton_mode", "screen"),
        }

    def _build_starless_cache_keys(
        self,
        starless: np.ndarray,
        mask_3d: Optional[np.ndarray],
        is_full_res: bool,
        is_draft: bool,
        crop_rect: Optional[tuple[int, int, int, int]],
        params: Dict[str, Any],
    ) -> Tuple[tuple, tuple]:
        sl_ver = (
            self.tab._buf_ver("proxy_starless")
            if starless is getattr(self.tab, "proxy_starless", None)
            else (self.tab._buf_ver("image_starless") if starless is getattr(self.tab, "image_starless", None) else id(starless))
        )
        m_ver = (
            self.tab._buf_ver("proxy_mask")
            if mask_3d is getattr(self.tab, "proxy_mask", None)
            else (self.tab._buf_ver("current_mask") if mask_3d is getattr(self.tab, "current_mask", None) else (id(mask_3d) if mask_3d is not None else None))
        )
        cache_key_pre = (
            sl_ver,
            m_ver,
            self.tab._buf_ver("_cache_starless_ai"),
            crop_rect,
            is_full_res,
            is_draft,
            round(params["denoise_strength"], 4),
            round(params["denoise_color_strength"], 4),
            round(params["denoise_masking"], 4),
            round(params["texture_clarity_starless_val"], 4),
            round(params["dehaze_starless_val"], 4),
            round(params["multiescala_estructura"], 4),
            round(params["multiescala_fondo"], 4),
        )
        cache_key_full = cache_key_pre + (
            round(params["orton_strength"], 4),
            round(params["orton_radius"], 2),
            round(params["orton_threshold"], 4),
            params["orton_tint_type"],
            params["orton_custom_tint"],
            round(params["orton_tint_strength"], 4),
            params["orton_mode"],
        )
        return cache_key_full, cache_key_pre

    def _is_starless_neutral(self, params: Dict[str, Any]) -> bool:
        return (
            params["denoise_strength"] <= 1e-4
            and abs(params["texture_clarity_starless_val"]) <= 1e-4
            and abs(params["dehaze_starless_val"]) <= 1e-4
            and abs(params["multiescala_estructura"]) <= 1e-4
            and params["multiescala_fondo"] <= 1e-4
            and params["orton_strength"] <= 1e-4
        )

    def _process_starless_base(
        self,
        starless: Optional[np.ndarray],
        mask_3d: Optional[np.ndarray] = None,
        is_full_res: bool = True,
        crop_rect: Optional[tuple[int, int, int, int]] = None,
        use_cache: Optional[bool] = None,
    ) -> Optional[np.ndarray]:
        """Aplica las mejoras lineales a la capa StarNet (Denoise, Claridad, Dehaze, Ondículas)."""
        if starless is None:
            return None

        if crop_rect is None and getattr(self.tab, "is_zoomed_100", False):
            crop_rect = getattr(self.tab, "_zoom_crop_rect", None)

        allow_cache = (not is_full_res) if use_cache is None else bool(use_cache)
        params = self._starless_filter_params()
        if self._is_starless_neutral(params):
            return starless

        is_draft = not is_full_res and getattr(self.tab, "_is_scrubbing_heavy_slider", False)
        orig_h, orig_w = starless.shape[:2]
        cache_key_full, cache_key_pre = self._build_starless_cache_keys(
            starless, mask_3d, is_full_res, is_draft, crop_rect, params
        )
        if allow_cache and self.tab._cache_starless_key == cache_key_full and self.tab._cache_starless_linear is not None:
            return self.tab._cache_starless_linear

        pre_img = None
        if allow_cache and self.tab._cache_starless_pre_key == cache_key_pre and self.tab._cache_starless_pre_img is not None:
            pre_img = self.tab._cache_starless_pre_img

        full_shape = self.tab.image_32bit.shape[:2] if self.tab.image_32bit is not None else None
        processed_starless, new_pre, ai_invalidated = process_starless_base_array(
            starless,
            mask_3d,
            is_full_res=is_full_res,
            is_draft=is_draft,
            crop_rect=crop_rect,
            full_shape=full_shape,
            cached_starless_ai=getattr(self.tab, "_cache_starless_ai", None),
            starless_ai_enabled=bool(getattr(self.tab, "starless_ai_denoise_enabled", False)),
            pre_starless_img=pre_img,
            **params,
        )
        if ai_invalidated:
            self.tab._cache_starless_ai = None

        if allow_cache and new_pre is not None:
            self.tab._cache_starless_pre_key = cache_key_pre
            self.tab._cache_starless_pre_img = new_pre

        if allow_cache and (not is_draft or max(orig_w, orig_h) <= 800):
            self.tab._cache_starless_key = cache_key_full
            self.tab._cache_starless_linear = processed_starless

        return processed_starless

    def _get_physical_viewport_hw(self) -> Tuple[int, int]:
        """Returns physical viewport dimensions (h, w) in device pixels, or (0, 0) if unavailable."""
        canvas = getattr(self.tab, "canvas", None)
        if canvas is None:
            return 0, 0
        try:
            dpr = float(canvas.devicePixelRatioF()) if hasattr(canvas, "devicePixelRatioF") else 1.0
            dpr = max(1.0, dpr)
            vw = int(round(canvas.width() * dpr))
            vh = int(round(canvas.height() * dpr))
            return (vh, vw) if (vh > 0 and vw > 0) else (0, 0)
        except Exception:
            return 0, 0

    def _get_dynamic_draft_inputs(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], bool]:
        """Selects draft inputs downsampled by largest integer factor k keeping image >= physical viewport."""
        proxy = getattr(self.tab, "preview_proxy", None)
        full_img = getattr(self.tab, "image_32bit", None)
        vp_hw = self._get_physical_viewport_hw()
        if vp_hw[0] <= 0 or vp_hw[1] <= 0 or (proxy is None and full_img is None):
            base = getattr(self.tab, "draft_proxy", None)
            if base is None:
                return proxy, getattr(self.tab, "proxy_mask", None), getattr(self.tab, "proxy_starless", None), getattr(self.tab, "proxy_stars", None), False
            if getattr(self.tab, "image_starless", None) is not None:
                return base, getattr(self.tab, "draft_mask", None), getattr(self.tab, "draft_starless", None), getattr(self.tab, "draft_stars", None), True
            return base, getattr(self.tab, "draft_mask", None), None, None, True

        # Use full image when the physical viewport exceeds preview_proxy (e.g. wide 4K panels).
        use_full = (
            full_img is not None
            and (proxy is None or vp_hw[0] > proxy.shape[0] or vp_hw[1] > proxy.shape[1])
        )
        src_base = full_img if use_full else proxy
        src_mask = getattr(self.tab, "current_mask" if use_full else "proxy_mask", None)
        has_sl = getattr(self.tab, "image_starless", None) is not None
        src_sl = getattr(self.tab, "image_starless" if use_full else "proxy_starless", None) if has_sl else None
        src_st = getattr(self.tab, "image_stars" if use_full else "proxy_stars", None) if has_sl else None

        k = compute_dynamic_downsample_k(src_base.shape[:2], vp_hw)
        is_reduced = (k > 1) or (use_full and src_base is not proxy)
        if k <= 1:
            return src_base, src_mask, src_sl, src_st, is_reduced

        cache_key = (id(src_base), id(src_mask), id(src_sl), id(src_st), k)
        cached = getattr(self.tab, "_dyn_draft_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        d_base = downsample_by_k(src_base, k)
        dh, dw = d_base.shape[:2]
        d_mask = None
        if src_mask is not None:
            m2 = src_mask[..., 0] if src_mask.ndim == 3 else src_mask
            d_mask = np.ascontiguousarray(cv2.resize(m2.astype(np.float32, copy=False), (dw, dh), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        d_sl = None
        if src_sl is not None:
            d_sl = downsample_by_k(src_sl, k)
            if d_sl.shape[:2] != (dh, dw):
                d_sl = np.ascontiguousarray(cv2.resize(d_sl, (dw, dh), interpolation=cv2.INTER_AREA), dtype=np.float32)
        d_st = None
        if src_st is not None:
            d_st = downsample_by_k(src_st, k)
            if d_st.shape[:2] != (dh, dw):
                d_st = np.ascontiguousarray(cv2.resize(d_st, (dw, dh), interpolation=cv2.INTER_AREA), dtype=np.float32)
        pack = (d_base, d_mask, d_sl, d_st, True)
        self.tab._dyn_draft_cache = (cache_key, pack)
        return pack

    def _select_base_inputs(
        self,
        for_export: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], bool]:
        if for_export:
            starless, stars, base = self.tab.image_starless, self.tab.image_stars, self.tab.image_32bit
            mask_3d = None
            if self.tab.current_mask is not None and base is not None:
                h_f, w_f = base.shape[:2]
                m_clean = self.tab.current_mask[..., 0] if self.tab.current_mask.ndim == 3 else self.tab.current_mask
                if m_clean.dtype != np.float32:
                    m_clean = (m_clean / 255.0).astype(np.float32) if m_clean.dtype == np.uint8 else m_clean.astype(np.float32)
                elif m_clean.max() > 1.05:
                    m_clean = m_clean / 255.0
                m_f = cv2.resize(m_clean, (w_f, h_f), interpolation=cv2.INTER_LINEAR) if m_clean.shape[:2] != (h_f, w_f) else m_clean
                mask_3d = np.ascontiguousarray(m_f, dtype=np.float32)
            crop_active = False
            self.tab._zoom_crop_rect = None
        elif self.tab.is_zoomed_100 and self.tab.image_32bit is not None:
            h_f, w_f = self.tab.image_32bit.shape[:2]

            # Propagación de margen dinámico (Padding) guiado por filtros espaciales activos (Orton / Difusión)
            active_radius = 0.0
            if float(getattr(self.tab, 'orton_strength', 0.0)) > 1e-4:
                active_radius = max(active_radius, float(getattr(self.tab, 'orton_radius', 40.0)))
            if float(getattr(self.tab, 'star_diff_strength', 0.0)) > 1e-4:
                active_radius = max(active_radius, float(getattr(self.tab, 'star_diff_radius', 20.0)))
            if hasattr(self.tab, 'panel_effects') and self.tab.panel_effects is not None:
                if (
                    getattr(self.tab.panel_effects, '_bloom_strength', 0.0) > 1e-4
                    or getattr(self.tab.panel_effects, '_halation_strength', 0.0) > 1e-4
                    or getattr(self.tab.panel_effects, '_diffusion_strength', 0.0) > 1e-4
                ):
                    active_radius = max(active_radius, float(getattr(self.tab.panel_effects, '_optical_fx_radius', 30.0)) * 1.5)

            # Margen perimetral: para filtros convolucionales (3-sigma). Acotado entre 64 px y 512 px
            pad_margin = int(min(512, max(64, round(3.0 * active_radius)))) if active_radius > 0 else 64
            cw = min(w_f, max(100, self.tab.canvas.width() + pad_margin * 2))
            ch = min(h_f, max(100, self.tab.canvas.height() + pad_margin * 2))

            rx, ry = self.tab.zoom_rel_coords
            cx = int(rx * w_f)
            cy = int(ry * h_f)

            x1 = max(0, min(w_f - cw, cx - cw // 2))
            y1 = max(0, min(h_f - ch, cy - ch // 2))
            x2 = x1 + cw
            y2 = y1 + ch
            crop_rect = (x1, y1, x2, y2)
            self.tab._zoom_crop_rect = crop_rect

            zc_key = (
                crop_rect,
                id(self.tab.image_32bit),
                id(self.tab.image_starless),
                id(self.tab.image_stars),
                id(self.tab.current_mask),
            )
            cached_zc = getattr(self.tab, '_zoom_crop_cache', None)
            if cached_zc is not None and cached_zc[0] == zc_key:
                base, starless, stars, mask_3d = cached_zc[1]
            else:
                base = self.tab.image_32bit[y1:y2, x1:x2].copy()
                if self.tab.image_starless is not None:
                    if self.tab.image_starless.shape[:2] == (h_f, w_f):
                        starless = self.tab.image_starless[y1:y2, x1:x2].copy()
                    else:
                        h_s, w_s = self.tab.image_starless.shape[:2]
                        sx = w_s / float(w_f)
                        sy = h_s / float(h_f)
                        sx1 = max(0, min(w_s, int(round(x1 * sx))))
                        sy1 = max(0, min(h_s, int(round(y1 * sy))))
                        sx2 = max(0, min(w_s, int(round(x2 * sx))))
                        sy2 = max(0, min(h_s, int(round(y2 * sy))))
                        sub = self.tab.image_starless[sy1:sy2, sx1:sx2]
                        starless = cv2.resize(sub, (cw, ch), interpolation=cv2.INTER_LINEAR) if sub.shape[:2] != (ch, cw) else sub.copy()
                else:
                    starless = None

                if self.tab.image_stars is not None:
                    if self.tab.image_stars.shape[:2] == (h_f, w_f):
                        stars = self.tab.image_stars[y1:y2, x1:x2].copy()
                    else:
                        h_s, w_s = self.tab.image_stars.shape[:2]
                        sx = w_s / float(w_f)
                        sy = h_s / float(h_f)
                        sx1 = max(0, min(w_s, int(round(x1 * sx))))
                        sy1 = max(0, min(h_s, int(round(y1 * sy))))
                        sx2 = max(0, min(w_s, int(round(x2 * sx))))
                        sy2 = max(0, min(h_s, int(round(y2 * sy))))
                        sub = self.tab.image_stars[sy1:sy2, sx1:sx2]
                        stars = cv2.resize(sub, (cw, ch), interpolation=cv2.INTER_LINEAR) if sub.shape[:2] != (ch, cw) else sub.copy()
                else:
                    stars = None

                if self.tab.current_mask is not None:
                    m_clean = self.tab.current_mask[..., 0] if self.tab.current_mask.ndim == 3 else self.tab.current_mask
                    if m_clean.shape[:2] == (h_f, w_f):
                        m_sub = m_clean[y1:y2, x1:x2]
                    else:
                        h_m, w_m = m_clean.shape[:2]
                        sx = w_m / float(w_f)
                        sy = h_m / float(h_f)
                        sx1 = max(0, min(w_m - 1, int(np.floor(x1 * sx))))
                        sy1 = max(0, min(h_m - 1, int(np.floor(y1 * sy))))
                        sx2 = max(sx1 + 1, min(w_m, int(np.ceil(x2 * sx))))
                        sy2 = max(sy1 + 1, min(h_m, int(np.ceil(y2 * sy))))
                        m_sub = cv2.resize(m_clean[sy1:sy2, sx1:sx2], (cw, ch), interpolation=cv2.INTER_LINEAR)
                    if m_sub.dtype != np.float32:
                        m_sub = (m_sub / 255.0).astype(np.float32) if m_sub.dtype == np.uint8 else m_sub.astype(np.float32)
                    elif float(m_sub.max()) > 1.05:
                        m_sub = m_sub / 255.0
                    mask_3d = np.ascontiguousarray(m_sub, dtype=np.float32)
                else:
                    mask_3d = None
                self.tab._zoom_crop_cache = (zc_key, (base, starless, stars, mask_3d))
            crop_active = True
        else:
            is_scrubbing = getattr(self.tab, '_is_scrubbing_heavy_slider', False)
            if is_scrubbing:
                base, mask_3d, starless, stars, is_reduced = self._get_dynamic_draft_inputs()
                self.tab._last_preview_was_reduced = bool(is_reduced)
            else:
                if self.tab.image_starless is not None:
                    starless = self.tab.proxy_starless
                    stars = self.tab.proxy_stars
                else:
                    starless = None
                    stars = None
                base = self.tab.preview_proxy
                mask_3d = self.tab.proxy_mask
            crop_active = False
            self.tab._zoom_crop_rect = None

        if base is None:
            return None, None, None, None, crop_active

        bh, bw = base.shape[:2]
        if starless is not None and starless.shape[:2] != (bh, bw):
            starless = cv2.resize(starless, (bw, bh), interpolation=cv2.INTER_AREA)
        if stars is not None and stars.shape[:2] != (bh, bw):
            stars = cv2.resize(stars, (bw, bh), interpolation=cv2.INTER_AREA)
        if mask_3d is not None:
            if mask_3d.ndim == 3:
                mask_3d = mask_3d[..., 0]
            if mask_3d.shape[:2] != (bh, bw):
                mask_3d = np.ascontiguousarray(
                    cv2.resize(mask_3d, (bw, bh), interpolation=cv2.INTER_LINEAR),
                    dtype=np.float32,
                )

        return base, starless, stars, mask_3d, crop_active

    def _mix_starless_with_stars(
        self,
        processed_starless: np.ndarray,
        stars: np.ndarray,
        has_img_layers: bool,
    ) -> np.ndarray:
        if has_img_layers:
            return stars if self.tab.view_layer_mode == 2 else processed_starless
        if self.tab.view_layer_mode == 0:
            return np.clip(processed_starless + (stars * self.tab.star_intensity), 0.0, 1.0)
        if self.tab.view_layer_mode == 1:
            return processed_starless
        return stars

    def _build_async_starless_mix(
        self,
        base: np.ndarray,
        starless: Optional[np.ndarray],
        stars: Optional[np.ndarray],
        mask_3d: Optional[np.ndarray],
        *,
        is_full_res: bool,
        crop_rect: Optional[tuple[int, int, int, int]],
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]], Any]:
        """Prepara entrada para worker sin ejecutar filtros Starless pesados en el hilo UI."""
        if starless is None or stars is None:
            return base, None, None
        if self.tab.view_layer_mode == 2:
            return stars, None, None

        has_img_layers = hasattr(self.tab, "mask_layers_widget") and self.tab.mask_layers_widget.has_image_layers()
        star_mix_key = round(float(self.tab.star_intensity), 4) if (not has_img_layers and self.tab.view_layer_mode == 0) else 0.0
        params = self._starless_filter_params()
        if self._is_starless_neutral(params):
            target = self._mix_starless_with_stars(starless, stars, has_img_layers)
            ident = ("starless_neutral", id(starless), id(stars), star_mix_key, self.tab.view_layer_mode, has_img_layers)
            return target, None, ident

        is_draft = not is_full_res and getattr(self.tab, "_is_scrubbing_heavy_slider", False)
        cache_key_full, cache_key_pre = self._build_starless_cache_keys(
            starless, mask_3d, is_full_res, is_draft, crop_rect, params
        )
        ident = ("starless_composed", cache_key_full, star_mix_key, self.tab.view_layer_mode, has_img_layers)
        if self.tab._cache_starless_key == cache_key_full and self.tab._cache_starless_linear is not None:
            target = self._mix_starless_with_stars(self.tab._cache_starless_linear, stars, has_img_layers)
            return target, None, ident

        pre_img = None
        if self.tab._cache_starless_pre_key == cache_key_pre and self.tab._cache_starless_pre_img is not None:
            pre_img = self.tab._cache_starless_pre_img

        orig_h, orig_w = starless.shape[:2]
        starless_job = {
            "starless": starless,
            "stars": stars,
            "mask_3d": mask_3d,
            "is_full_res": is_full_res,
            "is_draft": is_draft,
            "crop_rect": crop_rect,
            "full_shape": self.tab.image_32bit.shape[:2] if self.tab.image_32bit is not None else None,
            "cached_starless_ai": getattr(self.tab, "_cache_starless_ai", None),
            "starless_ai_enabled": bool(getattr(self.tab, "starless_ai_denoise_enabled", False)),
            "pre_starless_img": pre_img,
            "params": params,
            "cache_key_full": cache_key_full,
            "cache_key_pre": cache_key_pre,
            "allow_cache_full": (not is_draft or max(orig_w, orig_h) <= 800),
            "star_intensity": float(self.tab.star_intensity),
            "view_layer_mode": int(self.tab.view_layer_mode),
            "has_img_layers": has_img_layers,
        }
        return base, starless_job, ident

    def _compose_active_base(self, for_export: bool = False) -> tuple[np.ndarray, np.ndarray]:
        base, starless, stars, mask_3d, crop_active = self._select_base_inputs(for_export=for_export)
        if base is None:
            return None, None

        if self.tab.image_starless is None or starless is None or stars is None:
            return base, mask_3d

        if self.tab.view_layer_mode == 2:
            return stars, mask_3d

        processed_starless = self._process_starless_base(
            starless,
            mask_3d=mask_3d,
            is_full_res=(for_export or crop_active),
            crop_rect=self.tab._zoom_crop_rect if self.tab.is_zoomed_100 else None,
            use_cache=(not for_export),
        )

        # 4. Mezcla de capas
        # Si el gestor de capas contiene capas de imagen activas (StarNet / Suelo),
        # delegamos la composición completa al motor multicapa de apply_all_mask_layers
        # para respetar el orden visual de capas del usuario y evitar duplicar estrellas.
        has_img_layers = hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.has_image_layers()
        return self._mix_starless_with_stars(processed_starless, stars, has_img_layers), mask_3d

    def _store_preview_milestones(
        self,
        *,
        key_pre_lp: tuple,
        key_linear: tuple,
        key_stretch: tuple,
        out_pre_lp: Optional[np.ndarray],
        out_lin: Optional[np.ndarray],
        out_str: Optional[np.ndarray],
        out_spt: Optional[np.ndarray],
        out_stars: Optional[np.ndarray],
        final_img: Optional[np.ndarray],
        precomputed_mask: Optional[np.ndarray],
        is_zoomed: bool,
        out_grd: Optional[np.ndarray] = None,
        state: Optional[DeveloperState] = None,
    ) -> None:
        """Actualiza solo las referencias de hitos activamente leídas evitando copias uint16 ansiosas y espejos redundantes."""
        self.tab._cache_ms_pre_lp_key = key_pre_lp
        self.tab._cache_ms_pre_lp_img = out_pre_lp
        if getattr(self.tab, '_cache_ms_linear_u16_key', None) != key_linear:
            self.tab._cache_ms_linear_u16 = None
            self.tab._cache_ms_linear_u16_key = None
        self.tab._cache_ms_linear_key = key_linear
        self.tab._cache_ms_linear_img = out_lin
        self.tab._cache_ms_stretch_key = key_stretch
        self.tab._cache_ms_stretch_img = out_str
        ms_state = state if state is not None else DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False))
        st = self.tab.panel_stretch.get_state() if hasattr(self.tab, 'panel_stretch') else {}
        lp_sig = (
            round(float(ms_state.lp_val), 4),
            round(float(ms_state.lp_cx), 4),
            round(float(ms_state.lp_cy), 4),
            round(float(ms_state.lp_w), 4),
            round(float(ms_state.lp_h), 4),
            int(ms_state.lp_tint_idx),
            tuple(round(float(v), 4) for v in ms_state.lp_custom_tint),
            int(ms_state.lp_tint_strength),
            int(ms_state.lp_mode_idx),
            bool(ms_state.lp_legacy_1d),
        )
        self.tab._cache_ms_stretch_sig = (
            st.get("stretch_mode", "mtf"),
            st.get("ghs_color_mode", "luma"),
            round(float(st.get("ghs_sp_val", 0.02)), 5),
            round(float(st.get("ghs_d_val", 5.0)), 4),
            round(float(st.get("ghs_b_val", 2.0)), 4),
            round(float(st.get("ghs_hp_val", 0.0)), 4),
            round(float(st.get("ghs_lp_val", 0.0)), 4),
            round(float(st.get("ghs_bp_val", 0.0)), 5),
            round(float(st.get("bp_val", 0.0)), 5),
            round(float(st.get("mtf_val", 0.15)), 5),
            round(float(st.get("mtf_hp_val", 0.50)), 4),
            bool(getattr(self.tab, "starless_is_stretched", False)),
            round(float(getattr(self.tab, "temp_val", 0.0)), 4),
            round(float(getattr(self.tab, "tint_val", 0.0)), 4),
            lp_sig,
        )
        curve_sig = (
            tuple((m, tuple(pts)) for m, pts in sorted(self.tab.curve_widget.get_state().items()))
            if hasattr(self.tab, "curve_widget")
            else ()
        )
        gnd_ai_enabled = bool(getattr(self.tab, "gnd_ai_denoise_enabled", False))
        gnd_ai_buf = getattr(self.tab, "_cache_ground_ai", None) if gnd_ai_enabled else None
        self.tab._cache_ms_graded_img = out_grd
        self.tab._cache_ms_graded_sig = (
            self.tab._cache_ms_stretch_sig,
            curve_sig,
            int(ms_state.contrast_starless_val),
            int(ms_state.contrast_val),
            int(ms_state.gnd_dn_val),
            gnd_ai_enabled,
            id(gnd_ai_buf),
        )
        if not is_zoomed:
            self.tab._cached_base_stretched = out_spt
            self.tab._cached_stars_stretched = out_stars
            self.tab._cached_rendered_image = final_img

    def _put_preview_buffer_cache(
        self,
        *,
        is_scrubbing: bool,
        t_shape: Tuple[int, int],
        key_pre_lp: tuple,
        key_linear: tuple,
        key_stretch: tuple,
        key_graded: tuple,
        key_spatial: tuple,
        key_stars: tuple,
        out_pre_lp: Optional[np.ndarray],
        out_lin: Optional[np.ndarray],
        out_str: Optional[np.ndarray],
        out_grd: Optional[np.ndarray],
        out_spt: Optional[np.ndarray],
        out_stars: Optional[np.ndarray],
    ) -> None:
        """Almacena hitos de previsualización en RAM sin volcar borradores ni proxies ligeros a disco."""
        if not hasattr(self.tab, 'buffer_cache') or not t_shape:
            return
        sfx = "_draft" if is_scrubbing else ""
        self.tab.buffer_cache.put(
            f"linear{sfx}", key_linear, t_shape, out_lin, allow_spill=False, replace_stage=is_scrubbing
        )
        self.tab.buffer_cache.put(
            f"graded{sfx}", key_graded, t_shape, out_grd, allow_spill=False, replace_stage=is_scrubbing
        )
        self.tab.buffer_cache.put(
            f"spatial{sfx}", key_spatial, t_shape, out_spt, allow_spill=False, replace_stage=is_scrubbing
        )
        if not is_scrubbing:
            self.tab.buffer_cache.put("pre_lp", key_pre_lp, t_shape, out_pre_lp, allow_spill=False)
            self.tab.buffer_cache.put("stretch", key_stretch, t_shape, out_str, allow_spill=False)
            self.tab.buffer_cache.put("stars", key_stars, t_shape, out_stars, allow_spill=False)

    def _apply_pipeline_on_image(
        self,
        target_img: np.ndarray,
        precomputed_mask: Optional[np.ndarray] = None,
        apply_mask_layers: bool = True,
        is_preview: bool = True,
        asynchronous: bool = False,
        override_starless: Optional[np.ndarray] = None,
        override_stars: Optional[np.ndarray] = None,
        is_zoom_draft: bool = False,
        starless_job: Optional[Dict[str, Any]] = None,
        starless_identity: Any = None,
        state: Optional[DeveloperState] = None,
    ) -> Optional[np.ndarray]:
        if target_img is None:
            return None

        is_full_res = (self.tab.image_32bit is not None and target_img.shape[:2] == self.tab.image_32bit.shape[:2])
        is_zoomed = (self.tab.is_zoomed_100 and getattr(self.tab, '_zoom_crop_rect', None) is not None)
        full_shape = self.tab.image_32bit.shape[:2] if self.tab.image_32bit is not None else None
        crop_rect = getattr(self.tab, '_zoom_crop_rect', None) if is_zoomed else None

        curve_state = tuple((m, tuple(pts)) for m, pts in sorted(self.tab.curve_widget.get_state().items())) if hasattr(self.tab, 'curve_widget') else ()

        has_img_layers = hasattr(self.tab, "mask_layers_widget") and self.tab.mask_layers_widget.has_image_layers()
        if starless_identity is not None:
            base_key = starless_identity
        elif (
            is_preview
            and self.tab.image_starless is not None
            and self.tab.image_stars is not None
        ):
            use_draft_arr = (not is_zoomed) and getattr(self.tab, "_is_scrubbing_heavy_slider", False) and getattr(self.tab, "draft_starless", None) is not None
            sl_ref = override_starless if override_starless is not None else (
                self.tab.image_starless if is_zoomed else (self.tab.draft_starless if use_draft_arr else (self.tab.proxy_starless if getattr(self.tab, "proxy_starless", None) is not None else self.tab.image_starless))
            )
            st_ref = override_stars if override_stars is not None else (
                self.tab.image_stars if is_zoomed else (self.tab.draft_stars if use_draft_arr else (self.tab.proxy_stars if getattr(self.tab, "proxy_stars", None) is not None else self.tab.image_stars))
            )
            if self.tab.view_layer_mode == 2:
                base_key = ("view_stars", id(st_ref), crop_rect)
            else:
                star_mix_key = round(float(self.tab.star_intensity), 4) if (not has_img_layers and self.tab.view_layer_mode == 0) else 0.0
                params_sl = self._starless_filter_params()
                if self._is_starless_neutral(params_sl):
                    base_key = ("starless_neutral", id(sl_ref), id(st_ref), star_mix_key, self.tab.view_layer_mode, has_img_layers)
                else:
                    c_full, _ = self._build_starless_cache_keys(
                        sl_ref, precomputed_mask, bool(is_zoomed), bool(use_draft_arr), crop_rect, params_sl
                    )
                    base_key = ("starless_composed", c_full, star_mix_key, self.tab.view_layer_mode, has_img_layers)
        elif is_zoomed and self.tab.image_32bit is not None and target_img is not self.tab.preview_proxy:
            base_key = ("base_zoom", id(self.tab.image_32bit), crop_rect, bool(is_zoom_draft), target_img.shape[:2], int(self.tab.view_layer_mode))
        else:
            base_key = id(target_img)

        mask_key = (
            ("mask_zoom", id(self.tab.current_mask), crop_rect, precomputed_mask.shape[:2])
            if (precomputed_mask is not None and is_zoomed and self.tab.current_mask is not None)
            else id(precomputed_mask)
        )

        # Resolve starless and stars image slices
        if override_starless is not None or override_stars is not None:
            sl_img = override_starless
            st_img = override_stars
        elif is_zoomed:
            zc_key = (
                self.tab._zoom_crop_rect,
                id(self.tab.image_32bit),
                id(self.tab.image_starless),
                id(self.tab.image_stars),
                id(self.tab.current_mask),
            )
            cached_zc = getattr(self.tab, '_zoom_crop_cache', None)
            if cached_zc is not None and cached_zc[0] == zc_key:
                _, sl_img, st_img, _ = cached_zc[1]
            else:
                x1, y1, x2, y2 = self.tab._zoom_crop_rect
                if self.tab.image_stars is not None and full_shape is not None:
                    h_f, w_f = full_shape
                    if self.tab.image_stars.shape[:2] == (h_f, w_f):
                        st_img = self.tab.image_stars[y1:y2, x1:x2].copy()
                    else:
                        h_s, w_s = self.tab.image_stars.shape[:2]
                        sx = w_s / float(w_f)
                        sy = h_s / float(h_f)
                        sx1 = max(0, min(w_s, int(round(x1 * sx))))
                        sy1 = max(0, min(h_s, int(round(y1 * sy))))
                        sx2 = max(0, min(w_s, int(round(x2 * sx))))
                        sy2 = max(0, min(h_s, int(round(y2 * sy))))
                        sub = self.tab.image_stars[sy1:sy2, sx1:sx2]
                        st_img = cv2.resize(sub, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR) if sub.shape[:2] != (y2 - y1, x2 - x1) else sub.copy()
                else:
                    st_img = None

                if self.tab.image_starless is not None and full_shape is not None:
                    h_f, w_f = full_shape
                    if self.tab.image_starless.shape[:2] == (h_f, w_f):
                        sl_img = self.tab.image_starless[y1:y2, x1:x2].copy()
                    else:
                        h_s, w_s = self.tab.image_starless.shape[:2]
                        sx = w_s / float(w_f)
                        sy = h_s / float(h_f)
                        sx1 = max(0, min(w_s, int(round(x1 * sx))))
                        sy1 = max(0, min(h_s, int(round(y1 * sy))))
                        sx2 = max(0, min(w_s, int(round(x2 * sx))))
                        sy2 = max(0, min(h_s, int(round(y2 * sy))))
                        sub = self.tab.image_starless[sy1:sy2, sx1:sx2]
                        sl_img = cv2.resize(sub, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR) if sub.shape[:2] != (y2 - y1, x2 - x1) else sub.copy()
                else:
                    sl_img = None
        elif is_full_res:
            st_img = self.tab.image_stars if self.tab.image_starless is not None else None
            sl_img = self.tab.image_starless
        else:
            if self.tab.image_starless is not None:
                if getattr(self.tab, '_is_scrubbing_heavy_slider', False):
                    st_img = self.tab.draft_stars if self.tab.draft_stars is not None else self.tab.proxy_stars
                    sl_img = self.tab.draft_starless if self.tab.draft_starless is not None else self.tab.proxy_starless
                else:
                    st_img = self.tab.proxy_stars if self.tab.proxy_stars is not None else self.tab.image_stars
                    sl_img = self.tab.proxy_starless if self.tab.proxy_starless is not None else self.tab.image_starless
            else:
                st_img = None
                sl_img = None

        # Build DeveloperState snapshot (SSOT para claves de caché y pipeline)
        if state is None:
            state = DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False))
        raw_layers = (
            self.tab.mask_layers_widget.layers
            if (apply_mask_layers and hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.layers)
            else None
        )
        gnd_ai_enabled = bool(getattr(self.tab, 'gnd_ai_denoise_enabled', False))
        cached_gnd_ai = self.tab._cache_ground_ai if gnd_ai_enabled else None
        stars_base_key = (
            ("stars_zoom", id(self.tab.image_stars), crop_rect, st_img.shape[:2])
            if (st_img is not None and is_zoomed)
            else id(st_img)
        )
        stage_keys = state.stage_keys(
            base_key=base_key,
            mask_key=mask_key,
            curve_state=curve_state,
            has_starless=(sl_img is not None),
            has_mask_layers=bool(raw_layers),
            stars_base_key=stars_base_key,
            gnd_ai_enabled=gnd_ai_enabled,
            cached_gnd_ai_id=id(cached_gnd_ai) if cached_gnd_ai is not None else 0,
            extra_linear=(is_full_res, is_zoomed, crop_rect),
        )
        key_pre_lp = stage_keys["pre_lp"]
        key_linear = stage_keys["linear"]
        key_stretch = stage_keys["stretch"]
        key_graded = stage_keys["graded"]
        key_spatial = stage_keys["spatial"]
        key_stars = stage_keys["stars"]

        is_scrubbing = getattr(self.tab, '_is_scrubbing_heavy_slider', False) or getattr(self.tab, '_is_scrubbing_layer_slider', False)
        is_dragging_antihalo = getattr(self.tab, '_is_dragging_antihalo', False)

        # Determinar hitos en caché reutilizables mediante caché LRU unificada por hash y dimensiones.
        # Durante scrubbing priorizamos hitos de alta calidad ya existentes (ej. Zoom 1:1 o capas)
        # y caemos a hitos "_draft" cacheados para evitar recomputar todo el pipeline en cada tick.
        t_shape = target_img.shape[:2]
        if is_preview and hasattr(self.tab, 'buffer_cache'):
            def _bc_get(stage: str, key: Any, has_draft_variant: bool = True) -> Optional[np.ndarray]:
                val = self.tab.buffer_cache.get(stage, key, t_shape)
                if val is None and is_scrubbing and has_draft_variant:
                    val = self.tab.buffer_cache.get(f"{stage}_draft", key, t_shape)
                return val

            pre_spatial = _bc_get("spatial", key_spatial)
            pre_graded = _bc_get("graded", key_graded) if pre_spatial is None else None
            pre_stretched = _bc_get("stretch", key_stretch, False) if (pre_spatial is None and pre_graded is None) else None
            pre_linear = _bc_get("linear", key_linear) if (pre_spatial is None and pre_graded is None and pre_stretched is None) else None
            pre_pre_lp = _bc_get("pre_lp", key_pre_lp, False) if (pre_spatial is None and pre_graded is None and pre_stretched is None and pre_linear is None) else None
            pre_stars = _bc_get("stars", key_stars, False)
        else:
            pre_spatial = pre_graded = pre_stretched = pre_linear = pre_pre_lp = pre_stars = None

        # Collect tone curves
        curve_luts = {}
        if hasattr(self.tab, 'curve_widget'):
            if not self.tab.curve_widget.is_identity("rgb"):
                curve_luts["rgb"] = self.tab.curve_widget.get_lut("rgb")
            if not self.tab.curve_widget.is_identity("hue_sat"):
                curve_luts["hue_sat"] = self.tab.curve_widget.get_lut("hue_sat")
            if not self.tab.curve_widget.is_identity("luma_sat"):
                curve_luts["luma_sat"] = self.tab.curve_widget.get_lut("luma_sat")

        # Get PSF kernel
        psf_kernel = self.tab._get_current_deconv_psf() if hasattr(self.tab, '_get_current_deconv_psf') else None

        # Mask layers (instantánea superficial rápida para aislar el hilo de render)
        mask_layers = [l.shallow_snapshot() for l in raw_layers] if raw_layers else None

        if asynchronous and getattr(self.tab, 'async_pipeline', None) is not None:
            meta = (
                key_pre_lp, key_linear, key_stretch, key_graded, key_spatial, key_stars,
                is_zoomed, is_scrubbing, st_img, precomputed_mask, is_zoom_draft, crop_rect, starless_job
            )
            self.tab._last_async_meta = meta
            self.tab._last_async_base = target_img
            req_id = self.tab.async_pipeline.submit(
                target_img=target_img,
                state=state,
                cached_ground_ai=cached_gnd_ai,
                precomputed_mask=precomputed_mask,
                image_stars=st_img,
                image_starless=sl_img,
                mask_layers=mask_layers,
                curve_luts=curve_luts,
                psf_kernel=psf_kernel,
                is_preview=is_preview,
                is_scrubbing=is_scrubbing,
                crop_rect=crop_rect,
                full_shape=full_shape,
                precomputed_pre_lp_base=pre_pre_lp,
                precomputed_linear_base=pre_linear,
                precomputed_stretched_base=pre_stretched,
                precomputed_graded_base=pre_graded,
                precomputed_spatial_base=pre_spatial,
                precomputed_stretched_stars=pre_stars,
                is_dragging_deconv=getattr(self.tab, '_is_dragging_deconv', False),
                is_dragging_antihalo=is_dragging_antihalo,
                global_stats=(getattr(self.tab, '_cached_global_stats', None) if is_zoom_draft else None),
                starless_job=starless_job,
                slot=("zoom" if is_zoomed else "fit"),
            )
            meta_map = getattr(self.tab, '_async_meta_by_req', None)
            if meta_map is None:
                meta_map = {}
                self.tab._async_meta_by_req = meta_map
            meta_map[req_id] = (meta, target_img)
            if len(meta_map) > 16:
                for old_id in sorted(meta_map.keys())[:-16]:
                    meta_map.pop(old_id, None)
            seq_map = self.tab.__dict__.setdefault('_async_seq_by_req', {})
            seq_map[req_id] = int(getattr(self.tab, '_preview_state_seq', 0))
            if len(seq_map) > 16:
                for old_id in sorted(seq_map.keys())[:-16]:
                    seq_map.pop(old_id, None)
            return None

        gpu_failures: List[str] = []
        if (
            not is_preview
            and not is_zoomed
            and pre_spatial is None
            and not (apply_mask_layers and hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.layers)
        ):
            m2_wgpu = precomputed_mask[..., 0] if (precomputed_mask is not None and precomputed_mask.ndim == 3) else precomputed_mask
            wgpu_export = self._try_wgpu_resident_chain(
                target_img, m2_wgpu, state, curve_luts, preview_max_dim=None,
                is_export=True, gpu_failure_out=gpu_failures,
            )
            if wgpu_export is not None:
                return wgpu_export

        # Resolve mask/image monotonic versions for strict cache & VRAM keys
        eff_mask_ver = (
            self.tab._buf_ver("proxy_mask")
            if (precomputed_mask is not None and precomputed_mask is getattr(self.tab, "proxy_mask", None))
            else self.tab._buf_ver("current_mask")
            if (precomputed_mask is not None and (precomputed_mask is getattr(self.tab, "current_mask", None) or is_zoomed))
            else None
        )
        eff_sl_ver = (
            self.tab._buf_ver("proxy_starless")
            if (sl_img is not None and sl_img is getattr(self.tab, "proxy_starless", None))
            else (self.tab._buf_ver("image_starless") if (sl_img is not None and sl_img is getattr(self.tab, "image_starless", None)) else None)
        )
        eff_st_ver = (
            self.tab._buf_ver("image_stars")
            if (st_img is not None and st_img is getattr(self.tab, "image_stars", None))
            else None
        )
        eff_base_ver = (
            self.tab._buf_ver("preview_proxy")
            if target_img is getattr(self.tab, "preview_proxy", None)
            else (self.tab._buf_ver("image_32bit") if target_img is getattr(self.tab, "image_32bit", None) else None)
        )

        eff_spatial_ver: Optional[int] = None
        if pre_spatial is not None:
            from core.mask_layers.cache import next_array_version
            sv_map = self.tab.__dict__.setdefault("_spatial_ver_map", {})
            sv_key = (key_spatial, t_shape)
            eff_spatial_ver = sv_map.get(sv_key)
            if eff_spatial_ver is None:
                eff_spatial_ver = next_array_version()
                if len(sv_map) > 32:
                    sv_map.clear()
                sv_map[sv_key] = eff_spatial_ver

        eff_stretched_stars_ver: Optional[int] = None
        if pre_stars is not None:
            from core.mask_layers.cache import next_array_version
            stv_map = self.tab.__dict__.setdefault("_stars_ver_map", {})
            stv_key = (key_stars, t_shape)
            eff_stretched_stars_ver = stv_map.get(stv_key)
            if eff_stretched_stars_ver is None:
                eff_stretched_stars_ver = next_array_version()
                if len(stv_map) > 32:
                    stv_map.clear()
                stv_map[stv_key] = eff_stretched_stars_ver

        final_img, out_pre_lp, out_lin, out_str, out_grd, out_spt, out_stars = apply_developer_pipeline(
            target_img=target_img,
            state=state,
            cached_ground_ai=cached_gnd_ai,
            precomputed_mask=precomputed_mask,
            image_stars=st_img,
            image_starless=sl_img,
            mask_layers=mask_layers,
            curve_luts=curve_luts,
            psf_kernel=psf_kernel,
            is_preview=is_preview,
            is_scrubbing=is_scrubbing,
            crop_rect=crop_rect,
            full_shape=full_shape,
            precomputed_pre_lp_base=pre_pre_lp,
            precomputed_linear_base=pre_linear,
            precomputed_stretched_base=pre_stretched,
            precomputed_graded_base=pre_graded,
            precomputed_spatial_base=pre_spatial,
            precomputed_stretched_stars=pre_stars,
            return_milestones=True,
            is_dragging_deconv=getattr(self.tab, '_is_dragging_deconv', False),
            is_dragging_antihalo=is_dragging_antihalo,
            base_version=eff_base_ver,
            mask_version=eff_mask_ver,
            starless_version=eff_sl_ver,
            stars_version=eff_st_ver,
            spatial_base_version=eff_spatial_ver,
            stretched_stars_version=eff_stretched_stars_ver,
            gpu_fallback=(gpu_failures[0] if gpu_failures else None),
        )

        if is_preview:
            self._put_preview_buffer_cache(
                is_scrubbing=is_scrubbing,
                t_shape=t_shape,
                key_pre_lp=key_pre_lp,
                key_linear=key_linear,
                key_stretch=key_stretch,
                key_graded=key_graded,
                key_spatial=key_spatial,
                key_stars=key_stars,
                out_pre_lp=out_pre_lp,
                out_lin=out_lin,
                out_str=out_str,
                out_grd=out_grd,
                out_spt=out_spt,
                out_stars=out_stars,
            )
            if not is_scrubbing:
                self._store_preview_milestones(
                    key_pre_lp=key_pre_lp,
                    key_linear=key_linear,
                    key_stretch=key_stretch,
                    out_pre_lp=out_pre_lp,
                    out_lin=out_lin,
                    out_str=out_str,
                    out_grd=out_grd,
                    out_spt=out_spt,
                    out_stars=out_stars,
                    final_img=final_img,
                    precomputed_mask=precomputed_mask,
                    is_zoomed=is_zoomed,
                    state=state,
                )

        return final_img

    def _compute_before_image(self) -> Optional[np.ndarray]:
        """Calcula la imagen de referencia 'Antes' desde la toma cruda original (nunca starless estirado)."""
        if self.tab.image_32bit is None:
            return None
        if self.tab.is_zoomed_100 and getattr(self.tab, '_zoom_crop_rect', None) is not None:
            x1, y1, x2, y2 = self.tab._zoom_crop_rect
            cached_zc = getattr(self.tab, '_zoom_crop_cache', None)
            if cached_zc is not None and cached_zc[0][0] == self.tab._zoom_crop_rect and cached_zc[0][1] == id(self.tab.image_32bit):
                raw_src = cached_zc[1][0]
            else:
                raw_src = self.tab.image_32bit[y1:y2, x1:x2]
        else:
            raw_src = self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit

        if raw_src is None:
            return None

        if getattr(self.tab, "initial_stretch_mode", "mtf") == "ghs":
            return apply_ghs_stretch(
                raw_src,
                sp=getattr(self.tab, "initial_ghs_sp", 0.02),
                d=getattr(self.tab, "initial_ghs_d", 5.0),
                b=getattr(self.tab, "initial_ghs_b", 2.0),
                hp=getattr(self.tab, "initial_ghs_hp", 0.0),
                lp=getattr(self.tab, "initial_ghs_lp", 0.0),
                bp=getattr(self.tab, "initial_ghs_bp", 0.0),
                color_mode=getattr(self.tab, "initial_ghs_color_mode", "luma"),
            )
        return manual_stretch(raw_src, black_point=self.tab.initial_bp, midtone=self.tab.initial_mtf)

    def _on_async_preview_ready(self, req_id: int, result: Any):
        if result is None:
            return
        final_img, out_pre_lp, out_lin, out_str, out_grd, out_spt, out_stars = result
        meta_map = getattr(self.tab, '_async_meta_by_req', None)
        entry = meta_map.pop(req_id, None) if meta_map is not None else None
        if final_img is None:
            return

        if entry is not None:
            meta, base_to_render = entry
        else:
            meta = getattr(self.tab, '_last_async_meta', None)
            base_to_render = getattr(self.tab, '_last_async_base', None)
        is_zoom_draft = False
        draft_rect = None
        starless_job = None
        if meta is not None:
            if len(meta) >= 13:
                key_pre_lp, key_linear, key_stretch, key_graded, key_spatial, key_stars, is_zoomed, is_scrubbing, st_img, precomputed_mask, is_zoom_draft, draft_rect, starless_job = meta
            elif len(meta) >= 12:
                key_pre_lp, key_linear, key_stretch, key_graded, key_spatial, key_stars, is_zoomed, is_scrubbing, st_img, precomputed_mask, is_zoom_draft, draft_rect = meta
            else:
                key_pre_lp, key_linear, key_stretch, key_graded, key_spatial, key_stars, is_zoomed, is_scrubbing, st_img, precomputed_mask = meta
            if bool(is_zoomed) != bool(self.tab.is_zoomed_100):
                # Descartar resultado Fit tardío si ya entramos en Zoom 1:1 (o viceversa)
                return
            if is_scrubbing and not getattr(self.tab, '_is_slider_pressed', False) and not getattr(self.tab, '_is_scrubbing_heavy_slider', False) and not getattr(self.tab, '_is_scrubbing_layer_slider', False):
                # Descartar solicitud de borrador tardía si el usuario ya soltó el deslizador
                return
            if is_zoom_draft and draft_rect != getattr(self.tab, '_zoom_crop_rect', None):
                return
            if starless_job is not None and "composed" in starless_job:
                composed_target, proc_sl, new_pre, ai_invalidated = starless_job["composed"]
                base_to_render = composed_target
                self.tab._last_async_base = composed_target
                if ai_invalidated:
                    self.tab._cache_starless_ai = None
                if new_pre is not None:
                    self.tab._cache_starless_pre_key = starless_job["cache_key_pre"]
                    self.tab._cache_starless_pre_img = new_pre
                if starless_job.get("allow_cache_full", False):
                    self.tab._cache_starless_key = starless_job["cache_key_full"]
                    self.tab._cache_starless_linear = proc_sl
            t_shape = final_img.shape[:2] if hasattr(final_img, 'shape') else ()
            self._put_preview_buffer_cache(
                is_scrubbing=is_scrubbing,
                t_shape=t_shape,
                key_pre_lp=key_pre_lp,
                key_linear=key_linear,
                key_stretch=key_stretch,
                key_graded=key_graded,
                key_spatial=key_spatial,
                key_stars=key_stars,
                out_pre_lp=out_pre_lp,
                out_lin=out_lin,
                out_str=out_str,
                out_grd=out_grd,
                out_spt=out_spt,
                out_stars=out_stars,
            )

            # Ruta borrador 0.5x interactivo en Zoom 1:1: escala al mosaico activo y pinta sin tocar external_crop
            if is_zoom_draft and draft_rect is not None:
                mx1, my1, mx2, my2 = draft_rect
                mw, mh = mx2 - mx1, my2 - my1
                u8_small = cv2.convertScaleAbs(np.clip(final_img, 0.0, 1.0), alpha=255.0)
                up_u8 = cv2.resize(u8_small, (mw, mh), interpolation=cv2.INTER_LINEAR)
                self.tab.canvas.update_display_u8(np.ascontiguousarray(up_u8, dtype=np.uint8))
                self.tab._update_canvas_info_label()
                if getattr(self.tab, '_deferred_zoom_draft_request', False):
                    self.tab._deferred_zoom_draft_request = False
                    if (
                        getattr(self.tab, '_is_slider_pressed', False)
                        or getattr(self.tab, '_is_scrubbing_layer_slider', False)
                        or getattr(self.tab, '_is_scrubbing_heavy_slider', False)
                    ):
                        self._request_zoom_100_draft_scrub()
                return

            if not is_scrubbing:
                self._store_preview_milestones(
                    key_pre_lp=key_pre_lp,
                    key_linear=key_linear,
                    key_stretch=key_stretch,
                    out_pre_lp=out_pre_lp,
                    out_lin=out_lin,
                    out_str=out_str,
                    out_grd=out_grd,
                    out_spt=out_spt,
                    out_stars=out_stars,
                    final_img=final_img,
                    precomputed_mask=precomputed_mask,
                    is_zoomed=is_zoomed,
                )

        self.tab._last_rendered_preview = final_img
        seq_map = getattr(self.tab, '_async_seq_by_req', None)
        landed_seq = seq_map.pop(req_id, int(getattr(self.tab, '_preview_state_seq', 0))) if seq_map is not None else int(getattr(self.tab, '_preview_state_seq', 0))
        if not is_scrubbing and not is_zoomed:
            self.tab._last_preview_was_reduced = False
            self.tab._last_full_landed_seq = landed_seq
        if base_to_render is not None:
            if self.tab.is_zoomed_100 and getattr(self.tab, '_zoom_crop_rect', None) is not None and self.tab.image_32bit is not None:
                h_f, w_f = self.tab.image_32bit.shape[:2]
                rx, ry = self.tab.zoom_rel_coords
                self.tab.canvas.set_external_crop(
                    self.tab._zoom_crop_rect,
                    (h_f, w_f),
                    sensor_center=(rx * w_f, ry * h_f)
                )
            else:
                full_shape = self.tab.image_32bit.shape[:2] if self.tab.image_32bit is not None else None
                self.tab.canvas.set_external_crop(None, full_shape)
            self.tab.canvas.load_image(base_to_render, display_stretched=final_img)

            if self.tab.is_zoomed_100 and self.tab.canvas.split_view_enabled:
                stretched_before = self._compute_before_image()
                if stretched_before is not None:
                    self.tab.canvas.set_before_image(stretched_before)

        # Actualización fluida y controlada del histograma en vivo
        if not self.tab.is_zoomed_100 and hasattr(self.tab, '_hist_throttle_timer'):
            if not self.tab._hist_throttle_timer.isActive():
                self.tab._hist_throttle_timer.start(50)
        self.tab._update_canvas_info_label()

    def _on_async_pipeline_failed(self, req_id: int, error_msg: str):
        meta_map = getattr(self.tab, '_async_meta_by_req', None)
        if meta_map is not None:
            meta_map.pop(req_id, None)
        logger.error(f"[Async Pipeline #{req_id} Error] {error_msg}")

    def update_stretch_preview(self, immediate: bool = False, synchronous: Optional[bool] = None):
        if getattr(self.tab, '_is_loading_project', False):
            return
        mark_interaction()
        self.tab._preview_state_seq = int(getattr(self.tab, '_preview_state_seq', 0)) + 1
        if self.tab.is_zoomed_100 and not immediate:
            self.tab._slider_changed_during_zoom = True
        if immediate:
            if hasattr(self.tab, '_preview_throttle_timer'):
                self.tab._preview_throttle_timer.stop()
            if hasattr(self.tab, '_refine_timer'):
                self.tab._refine_timer.stop()
            sync_run = True if synchronous is None else bool(synchronous)
            self._do_update_stretch_preview(synchronous=sync_run)
            if sync_run or getattr(self.tab, 'async_pipeline', None) is None:
                self._refresh_histograms_now()
        else:
            if getattr(self.tab, '_is_slider_pressed', False) and not getattr(self.tab, '_is_scrubbing_lut_slider', False) and not getattr(self.tab, '_is_scrubbing_layer_slider', False):
                self.tab._is_scrubbing_heavy_slider = True

            if hasattr(self.tab, '_refine_timer') and (getattr(self.tab, '_is_scrubbing_heavy_slider', False) or getattr(self.tab, '_is_scrubbing_layer_slider', False)):
                if not getattr(self.tab, '_is_scrubbing_lut_slider', False):
                    self.tab._refine_timer.start(350)

            if hasattr(self.tab, '_preview_throttle_timer'):
                if getattr(self.tab, '_is_dragging_gradient', False):
                    if not self.tab._preview_throttle_timer.isActive():
                        self.tab._preview_throttle_timer.start(40)
                else:
                    if not self.tab._preview_throttle_timer.isActive():
                        self.tab._preview_throttle_timer.start(16)
            else:
                self._do_update_stretch_preview(synchronous=False)
                self._refresh_histograms_now()

    def _on_refine_preview_timeout(self):
        """Refina progresivamente la previsualización al nivel de alta calidad cuando cesa el arrastre."""
        if getattr(self.tab, '_is_slider_pressed', False):
            return
        if getattr(self.tab, '_is_scrubbing_heavy_slider', False) or getattr(self.tab, '_is_scrubbing_layer_slider', False):
            self.tab._is_scrubbing_heavy_slider = False
            self.tab._is_scrubbing_layer_slider = False
            if self.tab.is_zoomed_100 and hasattr(self.tab, 'tile_manager'):
                self._request_zoom_100_tiles()
            else:
                self.update_stretch_preview(immediate=True, synchronous=False)

    def _refresh_histograms_now(self):
        if getattr(self.tab, '_hist_throttle_timer', None) is not None:
            self.tab._hist_throttle_timer.stop()
        stretched = getattr(self.tab, '_last_rendered_preview', None)
        if stretched is None or self.tab.is_zoomed_100:
            return
        # Sincronizar fuente lineal para lecturas RGB ancladas (sin copias extra ni readbacks GPU)
        if hasattr(self.tab, 'canvas') and hasattr(self.tab.canvas, 'set_readout_linear_source'):
            self.tab.canvas.set_readout_linear_source(getattr(self.tab, '_cache_ms_linear_img', None))
        # El histograma / scope en vivo se actualiza de forma fluida (opcionalmente ponderado por máscara)
        if hasattr(self.tab, 'live_histogram') and self.tab.live_histogram.isVisible():
            scope_mask = None
            mask_avail = getattr(self.tab, 'proxy_mask', None) is not None
            mlw = getattr(self.tab, 'mask_layers_widget', None)
            sel_layer = mlw.get_selected_layer() if (mlw is not None and hasattr(mlw, 'get_selected_layer')) else None
            if sel_layer is not None and sel_layer.enabled and (not sel_layer.is_system_layer or getattr(sel_layer, 'supports_layer_mask', False)):
                mask_avail = True
            if hasattr(self.tab.live_histogram, 'is_mask_weighted') and self.tab.live_histogram.is_mask_weighted():
                if sel_layer is not None and hasattr(mlw, 'grp_mask_def'):
                    scope_mask = mlw.grp_mask_def.compute_preview_mask_for_layer(sel_layer)
                if scope_mask is None:
                    scope_mask = getattr(self.tab, 'proxy_mask', None)
                mask_avail = scope_mask is not None or mask_avail
            try:
                self.tab.live_histogram.update_from_image(
                    stretched, mask=scope_mask, mask_available=mask_avail
                )
            except TypeError:
                self.tab.live_histogram.update_from_image(stretched)
        # Omitir widgets más pesados durante arrastre activo para garantizar 60 FPS
        if getattr(self.tab, '_is_scrubbing_heavy_slider', False) or getattr(self.tab, '_is_slider_pressed', False) or getattr(self.tab, '_is_dragging_gradient', False):
            return
        if hasattr(self.tab, 'curve_widget') and self.tab.curve_widget.isVisible():
            # Sincronizar alertas de recorte con la salida real, no con la entrada de la curva.
            if hasattr(self.tab, 'live_histogram') and hasattr(self.tab.curve_widget, 'set_clipping_indicators'):
                self.tab.curve_widget.set_clipping_indicators(
                    getattr(self.tab.live_histogram, '_has_shadow_clip', False),
                    getattr(self.tab.live_histogram, '_has_highlight_clip', False),
                )
            curve_src = getattr(self.tab, '_cache_ms_stretch_img', None)
            if curve_src is not None:
                src_tok = (getattr(self.tab, '_cache_ms_stretch_key', None), getattr(self.tab, '_cache_ms_stretch_sig', None))
            else:
                curve_src = stretched
                src_tok = ("fallback", id(curve_src))
            curve_scope = int(self.tab.combo_curve_scope.currentIndex()) if hasattr(self.tab, 'combo_curve_scope') else 0
            proxy_m = getattr(self.tab, 'proxy_mask', None)
            curve_mask_src = proxy_m if (curve_scope != 0 and proxy_m is not None) else None
            src_sig = (
                src_tok,
                curve_scope,
                self.tab._buf_ver("proxy_mask") if (curve_mask_src is not None and hasattr(self.tab, "_buf_ver")) else id(curve_mask_src),
            )
            if getattr(self.tab, '_curve_hist_source_sig', None) != src_sig:
                self.tab._curve_hist_source_sig = src_sig
                curve_mask = None
                if curve_mask_src is not None:
                    m2 = curve_mask_src[..., 0] if curve_mask_src.ndim == 3 else curve_mask_src
                    curve_mask = m2 if curve_scope == 1 else (1.0 - np.clip(m2, 0.0, 1.0))
                self.tab.curve_widget.set_histogram_from_image(
                    curve_src, mask=curve_mask, update_clipping=False
                )
        if hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.isVisible():
            if self.tab.mask_layers_widget.is_curve_editor_expanded():
                self.tab.mask_layers_widget.update_active_layer_histogram()

    def _get_lut_source_u16(self) -> Optional[np.ndarray]:
        """Devuelve el buffer lineal uint16 para el fast-path LUT (proxy Fit o mosaico 1:1)."""
        if self.tab.is_zoomed_100:
            if not hasattr(self.tab, 'tile_manager') or getattr(self.tab, '_zoom_crop_rect', None) is None:
                return None
            cached = getattr(self.tab, '_zoom_linear_u16_cache', None)
            active_ctx = getattr(self.tab.tile_manager, '_active_ctx', None)
            active_rect = getattr(self.tab.tile_manager, '_active_rect', None)
            if (
                cached is not None
                and active_ctx is not None
                and cached[0] == active_rect
                and cached[1] == active_ctx.linear_key
            ):
                return cached[2]
            assembled = self.tab.tile_manager.assemble_active_linear_u16_mosaic()
            if assembled is None:
                return None
            self.tab._zoom_linear_u16_cache = assembled
            return assembled[2]

        cur_lin_key = getattr(self.tab, '_cache_ms_linear_key', None)
        src_u16 = getattr(self.tab, '_cache_ms_linear_u16', None)
        if src_u16 is None or getattr(self.tab, '_cache_ms_linear_u16_key', None) != cur_lin_key:
            lin_img = getattr(self.tab, '_cache_ms_linear_img', None)
            if lin_img is None:
                return None
            src_u16 = np.clip(lin_img * 65535.0, 0, 65535).astype(np.uint16)
            self.tab._cache_ms_linear_u16 = src_u16
            self.tab._cache_ms_linear_u16_key = cur_lin_key
        if getattr(self.tab, 'preview_proxy', None) is not None:
            if src_u16.shape[:2] != self.tab.preview_proxy.shape[:2]:
                return None
        return src_u16

    def _collect_active_curve_luts(self) -> Optional[Dict[str, np.ndarray]]:
        """Recopila las LUTs activas no identidad desde curve_widget."""
        if not hasattr(self.tab, "curve_widget"):
            return None
        c_luts: Dict[str, np.ndarray] = {}
        for ck in ("rgb", "hue_sat", "luma_sat"):
            if not self.tab.curve_widget.is_identity(ck):
                lut = self.tab.curve_widget.get_lut(ck)
                if lut is not None:
                    c_luts[ck] = lut
        return c_luts or None

    def _try_wgpu_resident_chain(
        self,
        img: np.ndarray,
        sky_mask_2d: Optional[np.ndarray],
        state: DeveloperState,
        curve_luts: Optional[Dict[str, np.ndarray]] = None,
        preview_max_dim: Optional[int] = None,
        *,
        is_export: bool = False,
        return_u8: bool = False,
        gpu_failure_out: Optional[List[str]] = None,
    ) -> Optional[np.ndarray]:
        """Ejecuta cadena residente en VRAM (WgpuSessionRs) cuando los parámetros activos coinciden 1:1."""
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            return None
        from gui.developer.pipeline_stages import (
            build_wgpu_chain_config,
            compute_scale_vs_1_1,
            is_state_wgpu_eligible,
            prepare_wgpu_sky_mask,
        )
        if not is_state_wgpu_eligible(
            state,
            has_starless=(getattr(self.tab, "image_starless", None) is not None),
            view_layer_mode=int(getattr(self.tab, "view_layer_mode", 0)),
        ):
            return None

        t_gpu_start = time.perf_counter()
        try:
            from core.gpu_backend import get_wgpu_session, get_wgpu_info, is_wgpu_backed_off
            pixels = img.shape[0] * img.shape[1]
            if is_wgpu_backed_off(pixels):
                return None
            sess = get_wgpu_session()
            if sess is None:
                return None
            max_bind = int(get_wgpu_info().get("max_storage_buffer_binding_size", 0))
            need_chunked = (img.shape[0] * img.shape[1] * 12) > max_bind
            if need_chunked and preview_max_dim is not None:
                return None

            edge_shift = int(getattr(state, "gnd_edge_shift_val", 0))
            feather_px = int(getattr(state, "gnd_feather_val", 0))
            img_32 = getattr(self.tab, "image_32bit", None)
            full_sh = img_32.shape[:2] if img_32 is not None else None
            m_scale = compute_scale_vs_1_1(img.shape[1], full_sh, None)
            m_c = prepare_wgpu_sky_mask(sky_mask_2d, img, state, scale=m_scale)

            if not need_chunked:
                res_key = (id(img), img.shape, id(sky_mask_2d), m_c.shape if m_c is not None else None, edge_shift, feather_px)
                if getattr(self.tab, "_wgpu_resident_key", None) != res_key or getattr(self.tab, "_wgpu_resident_id", None) is None:
                    old_id = getattr(self.tab, "_wgpu_resident_id", None)
                    if old_id is not None:
                        sess.release_image(old_id)
                    img_c = np.ascontiguousarray(img, dtype=np.float32)
                    self.tab._wgpu_resident_id = sess.upload_rgb(img_c, m_c)
                    self.tab._wgpu_resident_key = res_key

            fit_scale = max(1.0, float(max(img.shape[:2])) / 1600.0) if preview_max_dim is None else 1.0
            ref_min_dim = int(min(1600, min(img.shape[:2])))
            cfg = build_wgpu_chain_config(
                state,
                curve_luts,
                fit_scale=fit_scale,
                ref_min_dim=ref_min_dim,
                preview_max_dim=preview_max_dim,
            )
            if need_chunked:
                img_c = np.ascontiguousarray(img, dtype=np.float32)
                out = sess.run_chunked_developer_chain(img_c, m_c, config=cfg)
            elif return_u8 and hasattr(sess, "run_developer_chain_u8"):
                out = sess.run_developer_chain_u8(self.tab._wgpu_resident_id, config=cfg)
            else:
                out = sess.run_developer_chain(self.tab._wgpu_resident_id, config=cfg)

            pipe_log = logging.getLogger("AstroLoom.Pipeline")
            log_level = logging.INFO if is_export else logging.DEBUG
            if pipe_log.isEnabledFor(log_level):
                total_ms = (time.perf_counter() - t_gpu_start) * 1000.0
                timing = sess.last_chain_timing() if hasattr(sess, "last_chain_timing") else None
                stages: List[Tuple[str, float, str]] = []
                suffix = None
                if timing:
                    stages.append(("chain", float(timing["queued_ms"]), "queued"))
                    stages.append(("readback", float(timing["readback_ms"]), "gpu"))
                    suffix = f"{timing['mode']}, start={timing['start_stage']}, chunks={timing['chunks']}"
                else:
                    stages.append(("chain", total_ms, "gpu"))
                kind = "export" if is_export else "preview"
                pipe_log.log(log_level, format_stage_log(img.shape[:2], kind, stages, total_ms, suffix=suffix))
            return out
        except Exception as gpu_err:
            fail_ms = (time.perf_counter() - t_gpu_start) * 1000.0
            from core.gpu_backend import handle_wgpu_error
            outcome = handle_wgpu_error(gpu_err, pixels=img.shape[0] * img.shape[1], stage="developer_chain")
            if outcome == "oom":
                note = f"given up on GPU after 1 attempt ({fail_ms:.1f} ms): OOM backoff ({gpu_err})"
            else:
                note = f"given up on GPU after 1 attempt ({fail_ms:.1f} ms): {gpu_err}"
                self.tab._wgpu_resident_id = None
                self.tab._wgpu_resident_key = None
            if gpu_failure_out is not None:
                gpu_failure_out.append(note)
            else:
                kind = "export" if is_export else "preview"
                logging.getLogger("AstroLoom.Pipeline").warning(
                    format_stage_log(img.shape[:2], kind, [], fail_ms, gpu_fallback=note)
                )
            return None

    def _is_lut_preview_applicable(self, state: Optional[DeveloperState] = None) -> bool:
        """Determina si la previsualización directa por LUT 1D es segura y matemáticamente idéntica."""
        if not getattr(self.tab, '_is_scrubbing_lut_slider', False):
            return False
        if state is None:
            state = DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False))
        has_mask = self.tab.current_mask is not None
        has_starless = self.tab.image_starless is not None
        has_mask_layers = bool(
            hasattr(self.tab, 'mask_layers_widget')
            and len(getattr(self.tab.mask_layers_widget, 'layers', [])) > 0
        )
        has_curve_rgb = bool(hasattr(self.tab, 'curve_widget') and not self.tab.curve_widget.is_identity("rgb"))
        has_curve_hue = bool(hasattr(self.tab, 'curve_widget') and not self.tab.curve_widget.is_identity("hue_sat"))
        has_curve_luma = bool(hasattr(self.tab, 'curve_widget') and not self.tab.curve_widget.is_identity("luma_sat"))
        if not state.is_lut_preview_compatible(
            has_mask=has_mask,
            has_starless=has_starless,
            has_mask_layers=has_mask_layers,
            has_curve_rgb=has_curve_rgb,
            has_curve_hue_sat=has_curve_hue,
            has_curve_luma_sat=has_curve_luma,
            view_layer_mode=int(getattr(self.tab, 'view_layer_mode', 0)),
        ):
            return False
        return self._get_lut_source_u16() is not None

    def _do_update_stretch_preview(self, synchronous: bool = False):
        if getattr(self.tab, '_is_rendering_preview', False):
            return
        # Cualquier cambio real de revelado desactiva Auto-STF solo pantalla para evitar mostrar una vista desfasada.
        if getattr(self.tab, '_auto_stf_enabled', False):
            self.tab._reset_auto_stf_ui()
            if getattr(self.tab, 'canvas', None) is not None and getattr(self.tab.canvas, 'split_view_enabled', False):
                self.tab._generate_before_reference()
        self.tab._is_rendering_preview = True
        try:
            if getattr(self.tab, 'image_32bit', None) is None:
                return
            # Capturar DeveloperState una sola vez para toda la ruta de previsualización
            cur_state = DeveloperState.from_dict(self.tab._capture_state(include_mask_layers=False))
            # === RUTA ULTRARRÁPIDA DE VISUALIZACIÓN POR LUT (Display Transfer / STF >500 FPS) ===
            # Funciona tanto en vista Fit como sobre el mosaico 1:1 durante el arrastre de estirado/contraste
            if getattr(self.tab, '_is_scrubbing_lut_slider', False) and self._is_lut_preview_applicable(cur_state):
                lut_state = cur_state
                curve_rgb = self.tab.curve_widget.get_lut("rgb") if (hasattr(self.tab, 'curve_widget') and not self.tab.curve_widget.is_identity("rgb")) else None
                lut = compute_combined_stf_lut(
                    stretch_mode=lut_state.stretch_mode,
                    bp=float(lut_state.bp_val),
                    mtf=float(lut_state.mtf_val),
                    mtf_hp=float(lut_state.mtf_hp_val),
                    ghs_sp=float(lut_state.ghs_sp_val),
                    ghs_d=float(lut_state.ghs_d_val),
                    ghs_b=float(lut_state.ghs_b_val),
                    ghs_hp=float(lut_state.ghs_hp_val),
                    ghs_lp=float(lut_state.ghs_lp_val),
                    ghs_bp=float(lut_state.ghs_bp_val),
                    curve_lut_rgb=curve_rgb,
                    contrast=float(lut_state.contrast_val) / 100.0,
                )

                src_u16 = self._get_lut_source_u16()
                if src_u16 is not None:
                    lut_before = None
                    if self.tab.canvas.split_view_enabled:
                        lut_before = compute_combined_stf_lut(
                            stretch_mode=getattr(self.tab, "initial_stretch_mode", "mtf"),
                            bp=getattr(self.tab, "initial_bp", 0.0),
                            mtf=getattr(self.tab, "initial_mtf", 0.1),
                            ghs_sp=getattr(self.tab, "initial_ghs_sp", 0.02),
                            ghs_d=getattr(self.tab, "initial_ghs_d", 5.0),
                            contrast=0.0
                        )

                    if hasattr(self.tab.canvas, "get_viewport_backend") and self.tab.canvas.get_viewport_backend() == "gpu":
                        self.tab.canvas.update_display_u16_lut(
                            src_u16,
                            lut,
                            before_u16=src_u16 if self.tab.canvas.split_view_enabled else None,
                            lut_before=lut_before,
                        )
                        self.tab._update_canvas_info_label()
                        return

                    h, w = src_u16.shape[:2]
                    if getattr(self.tab, '_scrub_display_buf', None) is None or self.tab._scrub_display_buf.shape[:2] != (h, w):
                        self.tab._scrub_display_buf = np.empty((h, w, 3), dtype=np.uint8)

                    apply_display_lut16(src_u16, lut, self.tab._scrub_display_buf)

                    before_u8 = None
                    if self.tab.canvas.split_view_enabled and lut_before is not None:
                        if getattr(self.tab, '_scrub_before_buf', None) is None or self.tab._scrub_before_buf.shape[:2] != (h, w):
                            self.tab._scrub_before_buf = np.empty((h, w, 3), dtype=np.uint8)
                        apply_display_lut16(src_u16, lut_before, self.tab._scrub_before_buf)
                        before_u8 = self.tab._scrub_before_buf

                    self.tab.canvas.update_display_u8(self.tab._scrub_display_buf, before_u8=before_u8)
                    self.tab._update_canvas_info_label()
                    return

            # === RUTA INTERACTIVA EN ZOOM 1:1 ===
            # Durante el arrastre continuo de sliders (sin LUT): borrador 0.5x en vivo (~20-60 FPS)
            # En reposo o al soltar: teselas nativas 512x512 con intercambio atómico
            if self.tab.is_zoomed_100 and not synchronous and hasattr(self.tab, 'tile_manager') and self.tab.image_32bit is not None:
                is_dragging_slider = (
                    getattr(self.tab, '_is_slider_pressed', False)
                    or getattr(self.tab, '_is_scrubbing_layer_slider', False)
                    or getattr(self.tab, '_is_scrubbing_heavy_slider', False)
                )
                if (
                    is_dragging_slider
                    and getattr(self.tab, '_zoom_crop_rect', None) is not None
                    and getattr(self.tab, 'async_pipeline', None) is not None
                ):
                    self._request_zoom_100_draft_scrub()
                else:
                    self._request_zoom_100_tiles()
                return

            active_layers = (
                [l for l in getattr(self.tab.mask_layers_widget, 'layers', []) if getattr(l, 'enabled', True)]
                if hasattr(self.tab, 'mask_layers_widget')
                else []
            )
            has_img_layers = any(getattr(l, 'layer_kind', 'adjustment') == 'image' for l in active_layers)
            can_wgpu_fit = (
                (not self.tab.is_zoomed_100)
                and (not synchronous)
                and self.tab.image_32bit is not None
                and self.tab.image_starless is None
                and self.tab.view_layer_mode != 2
                and (not has_img_layers)
                and (self.tab.image_32bit.shape[0] * self.tab.image_32bit.shape[1]) >= 1_048_576
            )
            if can_wgpu_fit:
                state_wgpu = cur_state
                has_post_layer_detail = (
                    int(getattr(state_wgpu, "sharp_amount", 0)) > 0
                    or bool(getattr(state_wgpu, "sharp_mask_preview", False))
                    or int(getattr(state_wgpu, "ond_est_val", 0)) != 0
                    or int(getattr(state_wgpu, "ond_bg_val", 0)) > 0
                    or int(getattr(state_wgpu, "clarity_log_val", 0)) != 0
                    or int(getattr(state_wgpu, "texture_log_val", 0)) != 0
                )
                if active_layers and has_post_layer_detail:
                    can_wgpu_fit = False
            if can_wgpu_fit:
                c_luts = self._collect_active_curve_luts()
                proxy_img = getattr(self.tab, "preview_proxy", None)
                if proxy_img is not None:
                    base_fit = proxy_img
                    mask_fit = getattr(self.tab, "proxy_mask", None)
                    p_max_dim = None
                else:
                    base_fit = self.tab.image_32bit
                    mask_fit = getattr(self.tab, "current_mask", None)
                    p_max_dim = 1600
                wgpu_fit = self._try_wgpu_resident_chain(
                    base_fit, mask_fit, state_wgpu, c_luts, preview_max_dim=p_max_dim,
                    return_u8=(not active_layers),
                )
                if wgpu_fit is not None and active_layers:
                    from core.mask_layers import apply_all_mask_layers
                    wgpu_fit = apply_all_mask_layers(
                        wgpu_fit,
                        active_layers,
                        master_sky_mask=mask_fit,
                        full_image_shape=self.tab.image_32bit.shape[:2],
                        sky_mask_version=self.tab._buf_ver("proxy_mask" if proxy_img is not None else "current_mask"),
                        pipeline_version=int(getattr(self.tab, "pipeline_version", 2)),
                    )
                if wgpu_fit is not None:
                    if getattr(self.tab, 'async_pipeline', None) is not None:
                        self.tab.async_pipeline.cancel_pending()
                    is_active_scrub = bool(
                        getattr(self.tab, '_is_slider_pressed', False)
                        or getattr(self.tab, '_is_scrubbing_heavy_slider', False)
                    )
                    if not is_active_scrub:
                        wgpu_is_full = bool(
                            self.tab.image_32bit is not None and base_fit.shape[:2] == self.tab.image_32bit.shape[:2]
                        )
                        wgpu_linear_key = state_wgpu.stage_keys(
                            base_key=id(base_fit),
                            mask_key=id(mask_fit),
                            extra_linear=(wgpu_is_full, False, None),
                        )["linear"]
                        if getattr(self.tab, '_cache_ms_linear_key', None) != wgpu_linear_key:
                            self.tab._cache_ms_linear_img = None
                            self.tab._cache_ms_linear_key = None
                            self.tab._cache_ms_linear_u16 = None
                            self.tab._cache_ms_linear_u16_key = None
                    full_shape = self.tab.image_32bit.shape[:2]
                    self.tab.canvas.set_external_crop(None, full_shape)
                    self.tab._last_rendered_preview = wgpu_fit
                    self.tab._cached_rendered_image = wgpu_fit
                    self.tab._last_preview_was_reduced = False
                    self.tab._last_full_landed_seq = int(getattr(self.tab, '_preview_state_seq', 0))
                    self.tab.canvas.load_image(base_fit, display_stretched=wgpu_fit)
                    if hasattr(self.tab, '_hist_throttle_timer') and not self.tab._hist_throttle_timer.isActive():
                        self.tab._hist_throttle_timer.start(50)
                    self.tab._update_canvas_info_label()
                    if (
                        not is_active_scrub
                        and not self.tab._is_undoing_or_redoing
                        and not getattr(self.tab, '_is_applying_preset', False)
                        and not getattr(self.tab, '_is_previewing_preset', False)
                        and hasattr(self.tab, '_undo_debounce_timer')
                    ):
                        self.tab._undo_debounce_timer.start(500)
                    return

            use_async = (not synchronous and getattr(self.tab, 'async_pipeline', None) is not None and self.tab.view_layer_mode != 2)
            if use_async:
                base, starless, stars, active_mask, crop_active = self._select_base_inputs(for_export=False)
                if base is None:
                    return
                if self.tab.image_starless is not None and starless is not None and stars is not None:
                    base_to_render, starless_job, starless_identity = self._build_async_starless_mix(
                        base,
                        starless,
                        stars,
                        active_mask,
                        is_full_res=crop_active,
                        crop_rect=(self.tab._zoom_crop_rect if self.tab.is_zoomed_100 else None),
                    )
                else:
                    base_to_render, starless_job, starless_identity = base, None, None
                self._apply_pipeline_on_image(
                    base_to_render,
                    precomputed_mask=active_mask,
                    asynchronous=True,
                    override_starless=starless,
                    override_stars=stars,
                    starless_job=starless_job,
                    starless_identity=starless_identity,
                    state=cur_state,
                )
                return

            base_to_render, active_mask = self._compose_active_base(for_export=False)
            if base_to_render is None:
                return

            if self.tab.view_layer_mode == 2:
                if getattr(self.tab, "stretch_mode", "mtf") == "ghs":
                    stretched = apply_ghs_stretch(
                        base_to_render,
                        sp=self.tab.spin_ghs_sp.value(),
                        d=self.tab.spin_ghs_d.value(),
                        b=self.tab.spin_ghs_b.value(),
                        hp=self.tab.spin_ghs_hp.value(),
                        lp=self.tab.spin_ghs_lp.value(),
                        bp=self.tab.spin_ghs_bp.value(),
                        color_mode=getattr(self.tab, "ghs_color_mode", "luma")
                    )
                else:
                    stretched = manual_stretch(base_to_render, black_point=self.tab.spin_bp.value(), midtone=self.tab.spin_mtf.value())
            else:
                if synchronous and getattr(self.tab, 'async_pipeline', None) is not None:
                    self.tab.async_pipeline.cancel_pending()
                stretched = self._apply_pipeline_on_image(
                    base_to_render,
                    precomputed_mask=active_mask,
                    asynchronous=False,
                    state=cur_state,
                )

            if stretched is not None:
                self.tab._last_rendered_preview = stretched
                if self.tab.is_zoomed_100 and getattr(self.tab, '_zoom_crop_rect', None) is not None and self.tab.image_32bit is not None:
                    h_f, w_f = self.tab.image_32bit.shape[:2]
                    rx, ry = self.tab.zoom_rel_coords
                    cx = rx * w_f
                    cy = ry * h_f
                    self.tab.canvas.set_external_crop(
                        self.tab._zoom_crop_rect, 
                        (h_f, w_f), 
                        sensor_center=(cx, cy)
                    )
                else:
                    full_shape = self.tab.image_32bit.shape[:2] if self.tab.image_32bit is not None else None
                    self.tab.canvas.set_external_crop(None, full_shape)
                self.tab.canvas.load_image(base_to_render, display_stretched=stretched)

                # Sincronización del comparador Antes / Después en modo Zoom 1:1
                if self.tab.is_zoomed_100 and self.tab.canvas.split_view_enabled:
                    stretched_before = self._compute_before_image()
                    if stretched_before is not None:
                        self.tab.canvas.set_before_image(stretched_before)

                # Actualización fluida y controlada del histograma en vivo
                if not self.tab.is_zoomed_100 and hasattr(self.tab, '_hist_throttle_timer'):
                    if not self.tab._hist_throttle_timer.isActive():
                        self.tab._hist_throttle_timer.start(50)

                self.tab._update_canvas_info_label()

                # Reiniciar temporizador de consolidación de historial (captura scroll de ratón y flechas)
                if (
                    not self.tab._is_undoing_or_redoing
                    and not getattr(self.tab, '_is_applying_preset', False)
                    and not getattr(self.tab, '_is_previewing_preset', False)
                    and hasattr(self.tab, '_undo_debounce_timer')
                ):
                    self.tab._undo_debounce_timer.start(500)
        finally:
            self.tab._is_rendering_preview = False

    @staticmethod
    def _freeze_for_key(val: Any) -> Any:
        if isinstance(val, dict):
            return tuple((k, RenderController._freeze_for_key(v)) for k, v in sorted(val.items()))
        if isinstance(val, (list, tuple)):
            return tuple(RenderController._freeze_for_key(v) for v in val)
        return val

    def _on_tile_global_stats_ready(self, stats_key: Any, global_stats: Dict[str, float]) -> None:
        self.tab._cached_global_stats_key = stats_key
        self.tab._cached_global_stats = global_stats

    def _build_tile_context(self, defer_stats: bool = False) -> Optional[TileContext]:
        """Construye una instantánea inmutable y thread-safe para evaluar teselas 512x512 en segundo plano."""
        if self.tab.image_32bit is None:
            return None

        h_f, w_f = self.tab.image_32bit.shape[:2]
        state_dict = self.tab._capture_state(include_mask_layers=False)
        state = DeveloperState.from_dict(state_dict)

        curve_luts: Dict[str, np.ndarray] = {}
        curve_state = ()
        if hasattr(self.tab, 'curve_widget'):
            curve_state = tuple((m, tuple(pts)) for m, pts in sorted(self.tab.curve_widget.get_state().items()))
            if not self.tab.curve_widget.is_identity("rgb"):
                curve_luts["rgb"] = self.tab.curve_widget.get_lut("rgb")
            if not self.tab.curve_widget.is_identity("hue_sat"):
                curve_luts["hue_sat"] = self.tab.curve_widget.get_lut("hue_sat")
            if not self.tab.curve_widget.is_identity("luma_sat"):
                curve_luts["luma_sat"] = self.tab.curve_widget.get_lut("luma_sat")

        has_image_layers = bool(hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.has_image_layers())
        raw_layers = (
            self.tab.mask_layers_widget.layers
            if (hasattr(self.tab, 'mask_layers_widget') and self.tab.mask_layers_widget.layers)
            else None
        )
        mask_layers = [l.shallow_snapshot() for l in raw_layers] if raw_layers else None

        layers_key = _compute_subcomposite_key(self.tab.image_32bit, mask_layers)[-1] if mask_layers else ()

        starless_params = {
            "denoise_strength": round(float(getattr(self.tab, 'denoise_strength', 0.0)), 4),
            "denoise_color_strength": round(float(getattr(self.tab, 'denoise_color_strength', 0.5)), 4),
            "denoise_masking": round(float(getattr(self.tab, 'denoise_masking', 0.5)), 4),
            "texture_clarity_starless_val": round(float(getattr(self.tab, 'texture_clarity_starless_val', 0.0)), 4),
            "dehaze_starless_val": round(float(getattr(self.tab, 'dehaze_starless_val', 0.0)), 4),
            "multiescala_estructura": round(float(getattr(self.tab, 'multiescala_estructura', 0.0)), 4),
            "multiescala_fondo": round(float(getattr(self.tab, 'multiescala_fondo', 0.0)), 4),
            "orton_strength": round(float(getattr(self.tab, 'orton_strength', 0.0)), 4),
            "orton_radius": round(float(getattr(self.tab, 'orton_radius', 40.0)), 2),
            "orton_threshold": round(float(getattr(self.tab, 'orton_threshold', 0.05)), 4),
            "orton_tint_type": getattr(self.tab, 'orton_tint_type', 'warm_gold'),
            "orton_custom_tint": tuple(getattr(self.tab, 'orton_custom_tint', (1.0, 0.85, 0.55))),
            "orton_tint_strength": round(float(getattr(self.tab, 'orton_tint_strength', 0.5)), 4),
            "orton_mode": getattr(self.tab, 'orton_mode', 'screen'),
        }

        starless_ai_enabled = bool(getattr(self.tab, 'starless_ai_denoise_enabled', False))
        cached_sl_ai = getattr(self.tab, '_cache_starless_ai', None) if starless_ai_enabled else None
        cached_gnd_ai = self.tab._cache_ground_ai if getattr(self.tab, 'gnd_ai_denoise_enabled', False) else None

        state_key = (
            self.tab._buf_ver("image_32bit"),
            self.tab._buf_ver("image_starless"),
            self.tab._buf_ver("image_stars"),
            self.tab._buf_ver("current_mask"),
            self.tab._buf_ver("_cache_starless_ai") if starless_ai_enabled else 0,
            self.tab._buf_ver("_cache_ground_ai") if cached_gnd_ai is not None else 0,
            int(getattr(self.tab, 'view_layer_mode', 0)),
            int(getattr(state, 'pipeline_version', 2)),
            has_image_layers,
            self._freeze_for_key(state_dict),
            curve_state,
            layers_key,
            self._freeze_for_key(starless_params),
        )

        # Estadísticas globales cacheadas sobre el proxy Fit (<2 ms una sola vez; 0 ms al hacer pan)
        cur_stretch_sig = (
            state.stretch_mode,
            state.ghs_color_mode,
            round(float(state.ghs_sp_val), 5),
            round(float(state.ghs_d_val), 4),
            round(float(state.ghs_b_val), 4),
            round(float(state.ghs_hp_val), 4),
            round(float(state.ghs_lp_val), 4),
            round(float(state.ghs_bp_val), 5),
            round(float(state.bp_val), 5),
            round(float(state.mtf_val), 5),
            round(float(getattr(state, "mtf_hp_val", 0.50)), 4),
            bool(state.starless_is_stretched),
            round(float(state.temp_val), 4),
            round(float(state.tint_val), 4),
            (
                round(float(state.lp_val), 4),
                round(float(state.lp_cx), 4),
                round(float(state.lp_cy), 4),
                round(float(state.lp_w), 4),
                round(float(state.lp_h), 4),
                int(state.lp_tint_idx),
                tuple(round(float(v), 4) for v in state.lp_custom_tint),
                int(state.lp_tint_strength),
                int(state.lp_mode_idx),
                bool(state.lp_legacy_1d),
            ),
        )
        cached_pre_contrast = (
            getattr(self.tab, '_cache_ms_stretch_img', None)
            if getattr(self.tab, '_cache_ms_stretch_sig', None) == cur_stretch_sig
            else None
        )
        cur_graded_sig = (
            cur_stretch_sig,
            curve_state,
            int(state.contrast_starless_val),
            int(state.contrast_val),
            int(state.gnd_dn_val),
            bool(getattr(self.tab, 'gnd_ai_denoise_enabled', False)),
            self.tab._buf_ver("_cache_ground_ai") if cached_gnd_ai is not None else 0,
        )
        cached_pre_deconv = (
            getattr(self.tab, '_cache_ms_graded_img', None)
            if getattr(self.tab, '_cache_ms_graded_sig', None) == cur_graded_sig
            else None
        )
        stats_key = (
            self.tab._buf_ver("preview_proxy"),
            self.tab._buf_ver("proxy_starless"),
            self.tab._buf_ver("proxy_mask"),
            bool(self.tab.image_starless is not None),
            getattr(self.tab, '_cache_ms_stretch_sig', None) if getattr(self.tab, '_cached_base_stretched', None) is not None else None,
            getattr(self.tab, '_cache_ms_stretch_sig', None) if cached_pre_contrast is not None else None,
            getattr(self.tab, '_cache_ms_graded_sig', None) if cached_pre_deconv is not None else None,
            cur_stretch_sig,
            curve_state,
            state.contrast_starless_val,
            state.deconv_iterations,
            state.deconv_damping,
            getattr(state, 'sharp_amount', 0),
            getattr(state, 'sharp_masking', 0),
            starless_params["dehaze_starless_val"],
            starless_params["multiescala_fondo"],
            getattr(state, 'ond_bg_val', 0),
        )
        stats_job = None
        if getattr(self.tab, '_cached_global_stats_key', None) == stats_key and getattr(self.tab, '_cached_global_stats', None) is not None:
            global_stats = self.tab._cached_global_stats
        else:
            stats_kwargs = {
                "preview_img": getattr(self.tab, 'proxy_starless', None) if getattr(self.tab, 'proxy_starless', None) is not None else getattr(self.tab, 'preview_proxy', None),
                "preview_mask": getattr(self.tab, 'proxy_mask', None),
                "preview_stretched": getattr(self.tab, '_cached_base_stretched', None),
                "full_shape": (h_f, w_f),
                "state": state,
                "starless_params": starless_params,
                "preview_pre_contrast": cached_pre_contrast,
                "curve_luts": curve_luts,
                "preview_pre_deconv": cached_pre_deconv,
                "has_starless": (self.tab.image_starless is not None),
            }
            if defer_stats:
                global_stats = {}
                stats_job = {"stats_key": stats_key, "kwargs": stats_kwargs}
            else:
                global_stats = compute_global_pipeline_stats(**stats_kwargs)
                self.tab._cached_global_stats_key = stats_key
                self.tab._cached_global_stats = global_stats

        psf_kernel = self.tab._get_current_deconv_psf() if hasattr(self.tab, '_get_current_deconv_psf') else None
        pad_margin = compute_tile_pad_margin(state, starless_params, mask_layers=mask_layers, full_shape=(h_f, w_f))

        # Claves de hitos por tesela derivadas desde DeveloperState.stage_keys() (SSOT)
        sp_frozen = self._freeze_for_key(starless_params)
        tile_base_key = (
            self.tab._buf_ver("image_32bit"),
            self.tab._buf_ver("image_starless"),
            self.tab._buf_ver("image_stars") if (not has_image_layers and self.tab.view_layer_mode == 0) else 0,
            self.tab._buf_ver("_cache_starless_ai") if starless_ai_enabled else 0,
            int(getattr(self.tab, 'view_layer_mode', 0)),
            int(getattr(state, 'pipeline_version', 2)),
            has_image_layers,
            sp_frozen,
            state.stars_val if (not has_image_layers and self.tab.view_layer_mode == 0) else 0,
        )
        tile_stage_keys = state.stage_keys(
            base_key=tile_base_key,
            mask_key=self.tab._buf_ver("current_mask"),
            curve_state=curve_state,
            has_starless=(self.tab.image_starless is not None),
            has_mask_layers=bool(mask_layers and len(mask_layers) > 0),
            stars_base_key=self.tab._buf_ver("image_stars"),
            gnd_ai_enabled=bool(getattr(self.tab, 'gnd_ai_denoise_enabled', False)),
            cached_gnd_ai_id=self.tab._buf_ver("_cache_ground_ai") if cached_gnd_ai is not None else 0,
            extra_linear=(pad_margin,),
            extra_stars=(pad_margin,),
        )
        linear_key = tile_stage_keys["linear"]
        stretch_key = tile_stage_keys["stretch"]
        graded_key = tile_stage_keys["graded"]
        spatial_key = tile_stage_keys["spatial"]
        stars_key = tile_stage_keys["stars"]

        fallback_u8 = getattr(self.tab, '_fit_view_display_u8', None)
        if fallback_u8 is None and getattr(self.tab, '_cached_rendered_image', None) is not None:
            cached_ri = self.tab._cached_rendered_image
            fallback_u8 = (
                cached_ri
                if cached_ri.dtype == np.uint8
                else cv2.convertScaleAbs(np.clip(cached_ri, 0.0, 1.0), alpha=255.0)
            )

        return TileContext(
            full_shape=(h_f, w_f),
            image_32bit=self.tab.image_32bit,
            image_starless=self.tab.image_starless,
            image_stars=self.tab.image_stars,
            current_mask=self.tab.current_mask,
            state=state,
            state_key=state_key,
            view_layer_mode=int(getattr(self.tab, 'view_layer_mode', 0)),
            has_image_layers=has_image_layers,
            mask_layers=mask_layers,
            curve_luts=curve_luts,
            psf_kernel=psf_kernel,
            cached_starless_ai=cached_sl_ai,
            cached_ground_ai=cached_gnd_ai,
            starless_ai_enabled=starless_ai_enabled,
            starless_params=starless_params,
            global_stats=global_stats,
            pad_margin=pad_margin,
            fallback_preview_u8=fallback_u8,
            spatial_key=spatial_key,
            stars_key=stars_key,
            linear_key=linear_key,
            stretch_key=stretch_key,
            graded_key=graded_key,
            base_version=self.tab._buf_ver("image_32bit"),
            mask_version=self.tab._buf_ver("current_mask"),
            starless_version=self.tab._buf_ver("image_starless"),
            stars_version=self.tab._buf_ver("image_stars"),
            is_scrubbing=bool(
                getattr(self.tab, '_is_scrubbing_layer_slider', False)
                or getattr(self.tab, '_is_scrubbing_heavy_slider', False)
            ),
            stats_job=stats_job,
            stats_callback=(self._on_tile_global_stats_ready if stats_job is not None else None),
        )

    def _set_zoom_refining_badge(self, active: bool) -> None:
        """Actualiza la insignia de refinado 1:1 en el lienzo de forma segura."""
        canvas = getattr(self.tab, "canvas", None)
        if canvas is not None and hasattr(canvas, "set_zoom_refining"):
            canvas.set_zoom_refining(bool(active) and bool(getattr(self.tab, "is_zoomed_100", False)))

    def _zoom_draft_cache_key(self, rect: Tuple[int, int, int, int], dw: int, dh: int) -> tuple:
        def _ver(attr: str) -> Any:
            if hasattr(self.tab, "_buf_ver"):
                return self.tab._buf_ver(attr)
            return id(getattr(self.tab, attr, None))

        return (
            rect,
            (dw, dh),
            _ver("image_32bit"),
            _ver("image_starless"),
            _ver("image_stars"),
            _ver("current_mask"),
        )

    def _on_zoom_draft_crop_ready(self, gen: int, dc_key: tuple, crops: Optional[tuple]) -> None:
        """Recibe el recorte borrador 0.5x calculado fuera del hilo UI y relanza el render interactivo."""
        if getattr(self.tab, "_zoom_draft_prep_gen", 0) == gen:
            self.tab._zoom_draft_worker_signals = None
        if getattr(self.tab, "_zoom_draft_prep_key", None) == dc_key:
            self.tab._zoom_draft_prep_key = None
        if crops is None or gen != getattr(self.tab, "_zoom_draft_prep_gen", 0):
            return
        if not self.tab.is_zoomed_100 or getattr(self.tab, "_zoom_crop_rect", None) != dc_key[0]:
            return
        self.tab._zoom_draft_crop_cache = (dc_key, crops)
        self._request_zoom_100_draft_scrub()

    def _request_zoom_100_draft_scrub(self) -> None:
        """Renderiza el viewport 1:1 activo a escala 0.5x (~11x menos píxeles) durante el arrastre de sliders."""
        if (
            not self.tab.is_zoomed_100
            or self.tab.image_32bit is None
            or getattr(self.tab, '_zoom_crop_rect', None) is None
            or getattr(self.tab, 'async_pipeline', None) is None
        ):
            return

        # Coalescencia: si ya hay un frame borrador 0.5x en vuelo, esperar a que termine y encadenar el último valor
        if self.tab.async_pipeline._active_worker is not None:
            self.tab._deferred_zoom_draft_request = True
            return

        self.tab._deferred_zoom_draft_request = False
        rect = self.tab._zoom_crop_rect
        x1, y1, x2, y2 = rect
        mw, mh = x2 - x1, y2 - y1
        if mw <= 0 or mh <= 0:
            return
        dw = max(64, mw // 2)
        dh = max(64, mh // 2)
        self._set_zoom_refining_badge(True)

        dc_key = self._zoom_draft_cache_key(rect, dw, dh)
        cached_dc = getattr(self.tab, '_zoom_draft_crop_cache', None)
        if cached_dc is not None and cached_dc[0] == dc_key:
            base_d, starless_d, stars_d, mask_d = cached_dc[1]
        else:
            if getattr(self.tab, "_zoom_draft_prep_key", None) == dc_key:
                self.tab._deferred_zoom_draft_request = True
                return
            gen = getattr(self.tab, "_zoom_draft_prep_gen", 0) + 1
            self.tab._zoom_draft_prep_gen = gen
            self.tab._zoom_draft_prep_key = dc_key
            worker = _ZoomDraftCropWorker(
                gen,
                dc_key,
                self.tab.image_32bit,
                self.tab.image_starless,
                self.tab.image_stars,
                self.tab.current_mask,
                rect,
                dw,
                dh,
            )
            self.tab._zoom_draft_worker_signals = worker.signals
            worker.signals.ready.connect(self._on_zoom_draft_crop_ready, Qt.QueuedConnection)
            pool = getattr(self.tab.async_pipeline, "thread_pool", None) or QThreadPool.globalInstance()
            pool.start(worker)
            return

        if starless_d is not None and stars_d is not None:
            if self.tab.view_layer_mode == 2:
                target_img = stars_d
                starless_job = None
                starless_identity = None
            else:
                target_img, starless_job, starless_identity = self._build_async_starless_mix(
                    base_d, starless_d, stars_d, mask_d, is_full_res=False, crop_rect=rect
                )
        else:
            target_img = base_d
            starless_job = None
            starless_identity = None

        if self.tab.view_layer_mode == 2:
            if getattr(self.tab, "stretch_mode", "mtf") == "ghs":
                out_d = apply_ghs_stretch(
                    target_img,
                    sp=self.tab.spin_ghs_sp.value(),
                    d=self.tab.spin_ghs_d.value(),
                    b=self.tab.spin_ghs_b.value(),
                    hp=self.tab.spin_ghs_hp.value(),
                    lp=self.tab.spin_ghs_lp.value(),
                    bp=self.tab.spin_ghs_bp.value(),
                    color_mode=getattr(self.tab, "ghs_color_mode", "luma"),
                )
            else:
                out_d = manual_stretch(target_img, black_point=self.tab.spin_bp.value(), midtone=self.tab.spin_mtf.value())
            u8_small = cv2.convertScaleAbs(np.clip(out_d, 0.0, 1.0), alpha=255.0)
            up_u8 = cv2.resize(u8_small, (mw, mh), interpolation=cv2.INTER_LINEAR)
            self.tab.canvas.update_display_u8(np.ascontiguousarray(up_u8, dtype=np.uint8))
            return

        self._apply_pipeline_on_image(
            target_img,
            precomputed_mask=mask_d,
            is_preview=True,
            asynchronous=True,
            override_starless=starless_d,
            override_stars=stars_d,
            is_zoom_draft=True,
            starless_job=starless_job,
            starless_identity=starless_identity,
        )

    def _request_zoom_100_tiles(self, emit_incomplete: bool = False, force: bool = False) -> None:
        """Solicita el renderizado asíncrono por teselas fijas 512x512 con intercambio atómico."""
        if not self.tab.is_zoomed_100 or self.tab.image_32bit is None or not hasattr(self.tab, 'tile_manager'):
            return
        # Durante el arrastre continuo de un slider, no cancelar el lote de teselas en curso cada 16 ms:
        # dejar que complete el fotograma atómico y encadenar inmediatamente el último estado.
        is_dragging_slider = (
            getattr(self.tab, '_is_slider_pressed', False)
            or getattr(self.tab, '_is_scrubbing_layer_slider', False)
            or getattr(self.tab, '_is_scrubbing_heavy_slider', False)
        )
        if not force and is_dragging_slider and self.tab.tile_manager.has_pending_visible:
            self.tab._deferred_zoom_tile_request = True
            return

        self.tab._deferred_zoom_tile_request = False
        ctx = self._build_tile_context(defer_stats=True)
        if ctx is None:
            return
        h_f, w_f = self.tab.image_32bit.shape[:2]
        rx, ry = self.tab.zoom_rel_coords
        cx = rx * w_f
        cy = ry * h_f
        vw = max(100, self.tab.canvas.width())
        vh = max(100, self.tab.canvas.height())
        self.tab.tile_manager.request_viewport(ctx, cx, cy, vw, vh, emit_incomplete=emit_incomplete)
        self._set_zoom_refining_badge(self.tab.tile_manager.has_pending_visible)

    def _on_tile_mosaic_ready(
        self,
        gen_id: int,
        mosaic_u8: np.ndarray,
        mosaic_rect: Tuple[int, int, int, int],
        sensor_center: Tuple[float, float],
        is_complete: bool,
        is_new_rect: bool,
    ) -> None:
        """Recibe actualizaciones progresivas del mosaico de teselas 1:1 en el hilo de UI (<1 ms)."""
        if not self.tab.is_zoomed_100 or self.tab.image_32bit is None:
            return
        if not hasattr(self.tab, 'tile_manager') or gen_id != self.tab.tile_manager.current_gen_id:
            return

        h_f, w_f = self.tab.image_32bit.shape[:2]
        x1, y1, x2, y2 = mosaic_rect
        self.tab._zoom_crop_rect = mosaic_rect
        self.tab._last_rendered_preview = mosaic_u8

        rect_changed = (self.tab.canvas.external_crop_rect != mosaic_rect)
        if rect_changed:
            self.tab.canvas.set_external_crop(mosaic_rect, (h_f, w_f), sensor_center=sensor_center)
            raw_slice = self.tab.image_32bit[y1:y2, x1:x2]
            self.tab.canvas.load_image(raw_slice, display_stretched=mosaic_u8)
        else:
            if is_new_rect:
                self.tab.canvas.set_external_crop(mosaic_rect, (h_f, w_f), sensor_center=sensor_center)
            # Ruta rápida (<1 ms): actualiza solo los píxeles del mosaico sin recopiar orig_rgb
            self.tab.canvas.update_display_u8(mosaic_u8)

        if self.tab.canvas.split_view_enabled:
            before_size_mismatch = (
                self.tab.canvas.before_pixmap is None
                or self.tab.canvas.before_pixmap.isNull()
                or self.tab.canvas.before_pixmap.size() != self.tab.canvas.base_pixmap.size()
            )
            if rect_changed or before_size_mismatch:
                stretched_before = self._compute_before_image()
                if stretched_before is not None:
                    self.tab.canvas.set_before_image(stretched_before)

        self.tab._update_canvas_info_label()

        if is_complete:
            if getattr(self.tab, '_deferred_zoom_tile_request', False):
                self.tab._deferred_zoom_tile_request = False
                self._request_zoom_100_tiles(emit_incomplete=False, force=True)
                return
            self._set_zoom_refining_badge(False)
            if (
                not self.tab._is_undoing_or_redoing
                and not getattr(self.tab, '_is_applying_preset', False)
                and not getattr(self.tab, '_is_previewing_preset', False)
                and hasattr(self.tab, '_undo_debounce_timer')
            ):
                self.tab._undo_debounce_timer.start(500)
        else:
            self._set_zoom_refining_badge(True)

    def on_canvas_pan_started(self):
        """Inicia el desplazamiento panorámico en Zoom 1:1 deteniendo refinados pendientes."""
        if not self.tab.is_zoomed_100:
            return
        self.tab._deferred_zoom_tile_request = False
        if hasattr(self.tab, '_pan_refine_timer'):
            self.tab._pan_refine_timer.stop()
        if hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.cancel_all()

    def on_canvas_pan_moved(self, dx: int, dy: int):
        """Desplaza el lienzo a 60-144 FPS mediante traslación de pixmap pura sin ningún bloqueo de CPU."""
        if not self.tab.is_zoomed_100 or self.tab.image_32bit is None:
            return
        h_f, w_f = self.tab.image_32bit.shape[:2]

        rx, ry = self.tab.zoom_rel_coords
        cx = rx * w_f
        cy = ry * h_f

        target_cx = cx - dx
        target_cy = cy - dy

        # Delimitación estricta a los límites visibles de la toma
        half_vw = min(w_f / 2.0, self.tab.canvas.width() / 2.0)
        half_vh = min(h_f / 2.0, self.tab.canvas.height() / 2.0)
        clamped_cx = max(half_vw, min(w_f - half_vw, target_cx)) if w_f > 2 * half_vw else (w_f / 2.0)
        clamped_cy = max(half_vh, min(h_f - half_vh, target_cy)) if h_f > 2 * half_vh else (h_f / 2.0)

        # Delta visual real permitido respetando los límites del sensor
        actual_dx = int(round(cx - clamped_cx))
        actual_dy = int(round(cy - clamped_cy))

        if actual_dx != 0 or actual_dy != 0:
            self.tab.canvas.add_pan_visual_offset(actual_dx, actual_dy)
            self.tab.zoom_rel_coords = (clamped_cx / float(w_f), clamped_cy / float(h_f))

        # Durante el arrastre activo continuo NO se ejecuta ningún temporizador de refinado
        if hasattr(self.tab, '_pan_refine_timer') and self.tab._pan_refine_timer.isActive():
            self.tab._pan_refine_timer.stop()

    def on_canvas_pan_finished(self):
        """Finaliza el arrastre y lanza el ensamblado/refinado asíncrono de teselas 1:1 (50 ms)."""
        if hasattr(self.tab, '_pan_refine_timer'):
            self.tab._pan_refine_timer.stop()

        vox = abs(self.tab.canvas._pan_visual_offset.x()) if hasattr(self.tab.canvas, '_pan_visual_offset') else 0
        voy = abs(self.tab.canvas._pan_visual_offset.y()) if hasattr(self.tab.canvas, '_pan_visual_offset') else 0

        if vox >= 40 or voy >= 40:
            if hasattr(self.tab, '_pan_refine_timer'):
                self.tab._pan_refine_timer.start(50)

    def _refine_pan_crop(self):
        """Actualiza el mosaico 1:1 de forma 100% asíncrona usando caché de teselas fijas."""
        if not self.tab.is_zoomed_100:
            return
        if hasattr(self.tab, '_pan_refine_timer'):
            self.tab._pan_refine_timer.stop()
        if getattr(self.tab, '_auto_stf_enabled', False):
            self.tab._apply_auto_stf_display()
            return
        if hasattr(self.tab, 'tile_manager'):
            self._request_zoom_100_tiles(emit_incomplete=False, force=True)
        else:
            self.update_stretch_preview(immediate=True)
            self._refresh_histograms_now()

    def on_canvas_zoom_toggled(self, is_zoomed: bool, rel_x: float, rel_y: float):
        if not is_zoomed:
            if hasattr(self.tab, '_pan_refine_timer'):
                self.tab._pan_refine_timer.stop()
            if hasattr(self.tab, 'tile_manager'):
                self.tab.tile_manager.cancel_all()
            if getattr(self.tab, 'async_pipeline', None) is not None:
                self.tab.async_pipeline.cancel_pending()
            self.tab._deferred_zoom_tile_request = False
            self.tab._zoom_draft_prep_key = None
            self.tab.is_zoomed_100 = False
            self._set_zoom_refining_badge(False)
            self.tab._zoom_crop_rect = None
            self.tab.canvas.is_zoomed = False
            if hasattr(self.tab.canvas, '_zoom_factor'):
                self.tab.canvas._zoom_factor = None
            self.tab.canvas.zoom_center_img = None
            self.tab.canvas.is_panning = False
            if hasattr(self.tab, 'btn_toggle_zoom'):
                self.tab.btn_toggle_zoom.blockSignals(True)
                self.tab.btn_toggle_zoom.setChecked(False)
                self.tab.btn_toggle_zoom.blockSignals(False)

            if getattr(self.tab, '_auto_stf_enabled', False):
                self.tab._fit_view_pixmap = None
                self.tab._fit_view_orig_rgb = None
                self.tab._fit_view_mask_overlay = None
                self.tab._fit_view_display_u8 = None
                self.tab._apply_auto_stf_display()
                return
            # Restauración 100% instantánea (0 ms) del mapa general si no se tocaron sliders durante el zoom
            if not getattr(self.tab, '_slider_changed_during_zoom', False) and getattr(self.tab, '_fit_view_pixmap', None) is not None:
                mask_overlay = getattr(self.tab, '_fit_view_mask_overlay', None)
                self.tab.canvas.restore_base_pixmap(
                    self.tab._fit_view_pixmap, 
                    orig_rgb=getattr(self.tab, '_fit_view_orig_rgb', None),
                    mask_overlay=mask_overlay,
                    cached_display_u8=getattr(self.tab, '_fit_view_display_u8', None),
                )
                self.tab._fit_view_pixmap = None
                self.tab._fit_view_orig_rgb = None
                self.tab._fit_view_mask_overlay = None
                self.tab._fit_view_display_u8 = None
                self.tab._generate_before_reference()
                self.tab._update_canvas_info_label()
                return

            self.tab.canvas.set_external_crop(None, None)
            self.tab.canvas.setCursor(Qt.ArrowCursor)
            if hasattr(self.tab.canvas, '_zoom_background_pixmap'):
                self.tab.canvas._zoom_background_pixmap = None
            if hasattr(self.tab.canvas, '_pan_visual_offset'):
                self.tab.canvas._pan_visual_offset = QPoint(0, 0)
            self.tab._fit_view_pixmap = None
            self.tab._fit_view_orig_rgb = None
            self.tab._fit_view_mask_overlay = None
            self.tab._fit_view_display_u8 = None
            self.tab._is_scrubbing_lut_slider = False
            self.tab._is_scrubbing_heavy_slider = False
            self.tab._is_scrubbing_layer_slider = False
            self.tab._generate_before_reference()
            self.update_stretch_preview(immediate=True)
            self.tab._update_canvas_info_label()
            return

        # Entrada (o re-centrado) en Zoom 1:1
        was_zoomed = bool(getattr(self.tab, 'is_zoomed_100', False))
        if hasattr(self.tab, '_pan_refine_timer'):
            self.tab._pan_refine_timer.stop()
        if hasattr(self.tab, 'tile_manager'):
            self.tab.tile_manager.cancel_all()
        if getattr(self.tab, 'async_pipeline', None) is not None:
            self.tab.async_pipeline.cancel_pending()
        self.tab._deferred_zoom_tile_request = False

        # Capturar mapa general solo al entrar desde Vista Fit para no machacarlo con un recorte 1:1 al re-centrar
        if not was_zoomed:
            if hasattr(self.tab.canvas, '_ensure_base_pixmap'):
                self.tab.canvas._ensure_base_pixmap()
            if self.tab.canvas.base_pixmap and not self.tab.canvas.base_pixmap.isNull():
                self.tab._fit_view_pixmap = self.tab.canvas.base_pixmap.copy()
                self.tab._fit_view_orig_rgb = self.tab.canvas.orig_rgb
                self.tab._fit_view_mask_overlay = self.tab.canvas.refined_overlay.copy() if (self.tab.canvas.refined_overlay and not self.tab.canvas.refined_overlay.isNull()) else None
                self.tab._fit_view_display_u8 = (
                    self.tab.canvas._cached_display_u8.copy()
                    if getattr(self.tab.canvas, '_cached_display_u8', None) is not None
                    else None
                )
                self.tab.canvas._zoom_background_pixmap = self.tab.canvas.base_pixmap.copy()
            self.tab._slider_changed_during_zoom = False

        self.tab.is_zoomed_100 = True
        self.tab.canvas.is_zoomed = True
        if hasattr(self.tab.canvas, '_zoom_factor'):
            self.tab.canvas._zoom_factor = None
        self.tab.canvas.is_panning = False
        if hasattr(self.tab.canvas, '_pan_visual_offset'):
            self.tab.canvas._pan_visual_offset = QPoint(0, 0)
        ref_pm = getattr(self.tab, '_fit_view_pixmap', None)
        if ref_pm is None or ref_pm.isNull():
            ref_pm = self.tab.canvas.base_pixmap
        w_i = float(ref_pm.width()) if (ref_pm and not ref_pm.isNull()) else 1.0
        h_i = float(ref_pm.height()) if (ref_pm and not ref_pm.isNull()) else 1.0
        self.tab.canvas.zoom_center_img = QPoint(int(rel_x * w_i), int(rel_y * h_i))
        self.tab.zoom_rel_coords = (rel_x, rel_y)
        if hasattr(self.tab, 'btn_toggle_zoom'):
            self.tab.btn_toggle_zoom.blockSignals(True)
            self.tab.btn_toggle_zoom.setChecked(True)
            self.tab.btn_toggle_zoom.blockSignals(False)
        if getattr(self.tab, '_auto_stf_enabled', False):
            self.tab._apply_auto_stf_display()
            return
        if hasattr(self.tab, 'tile_manager') and self.tab.image_32bit is not None:
            self._request_zoom_100_tiles(emit_incomplete=True, force=True)
        else:
            self.update_stretch_preview(immediate=True)
        self.tab._update_canvas_info_label()
