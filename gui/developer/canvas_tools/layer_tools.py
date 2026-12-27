# gui/developer/canvas_tools.py
from __future__ import annotations
import cv2
import numpy as np
from typing import Optional, Any


from core.stretch import apply_ghs_stretch, manual_stretch
from core.mask_layers import (
    MaskLayer,
    MASK_TYPE_IMAGE_BASE,
    MASK_TYPE_IMAGE_STARLESS,
    MASK_TYPE_IMAGE_STARS,
    MASK_TYPE_IMAGE_GROUND,
    MASK_TYPE_BRUSH,
    MASK_TYPE_IMAGE_RASTER,
    apply_pre_curve_adjustments,
    apply_local_adjustments_to_image,
    compute_effective_layer_mask,
    get_canvas_below_layer,
)




class LayerCanvasToolsController:
    """Sub-mixin layer_tools para herramientas del lienzo del revelador."""

    def __init__(self, tab):
        self.tab = tab

    def _on_layer_mask_preview_requested(self, mask_data: Any) -> None:
        """Muestra u oculta la máscara de la capa seleccionada sobre el visor interactivo (modo ruby o bw)."""
        self.tab._pre_hover_overlay_state = None
        mode = "ruby"
        if isinstance(mask_data, tuple) and len(mask_data) == 2:
            mask_array, mode = mask_data
        else:
            mask_array = mask_data

        if mask_array is not None and (mode == "bw" or np.max(mask_array) > 1e-4):
            # Desmarcar el botón de máscara IA si estaba activo para no confundir ambos visores
            self.tab._set_mask_overlay_ui_state(False)
            self.tab.canvas.set_refined_mask(mask_array, mode=mode)
            self.tab.canvas.set_mask_visible(True)
        else:
            self.tab.canvas.set_mask_visible(False)
            if self.tab.canvas.enable_masking and self.tab.current_mask is not None:
                self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
            else:
                self.tab.canvas.set_refined_mask(None)

    def _on_layer_hover_mask_requested(self, mask_data: Any) -> None:
        """Muestra temporalmente la máscara de la fila bajo el cursor sin alterar selección ni historial."""
        if mask_data is None:
            saved = getattr(self.tab, "_pre_hover_overlay_state", None)
            if saved is not None:
                self.tab._pre_hover_overlay_state = None
                was_visible, prev_mask, prev_mode = saved
                self.tab.canvas.set_refined_mask(prev_mask, mode=prev_mode)
                self.tab.canvas.set_mask_visible(was_visible)
            return

        mode = "ruby"
        if isinstance(mask_data, tuple) and len(mask_data) == 2:
            mask_array, mode = mask_data
        else:
            mask_array = mask_data
        if mask_array is None or float(np.max(mask_array)) <= 1e-4:
            return

        if getattr(self.tab, "_pre_hover_overlay_state", None) is None:
            self.tab._pre_hover_overlay_state = (
                bool(getattr(self.tab.canvas, "show_mask_overlay", False)),
                getattr(self.tab.canvas, "last_mask_array", None),
                str(getattr(self.tab.canvas, "_mask_overlay_mode", "bicolor")),
            )
        self.tab.canvas.set_refined_mask(mask_array, mode=mode)
        self.tab.canvas.set_mask_visible(True)

    def _on_layer_brush_toggled(self, active: bool, layer: Optional[MaskLayer]) -> None:
        """Activa o desactiva la interacción del pincel en el lienzo según la capa seleccionada."""
        if active and layer is not None and getattr(layer, 'enabled', True):
            self.tab.canvas.set_layer_brush_enabled(True)
            self.tab.canvas.set_layer_brush_params(
                layer.brush_radius, layer.brush_hardness, layer.brush_flow, layer.brush_mode
            )
            show_overlay = bool(
                hasattr(self.tab, 'mask_layers_widget') and 
                self.tab.mask_layers_widget.is_mask_preview_active()
            )
            if layer.has_brush_mask and self.tab.image_32bit is not None:
                h_f, w_f = self.tab.image_32bit.shape[:2]
                if layer.brush_mask_shape != (h_f, w_f):
                    layer.brush_mask = cv2.resize(layer.brush_mask, (w_f, h_f), interpolation=cv2.INTER_LINEAR)
            self.tab.canvas.set_active_layer_mask(
                layer.brush_tiled if layer.has_brush_mask else None,
                show_overlay=show_overlay,
            )
            if not show_overlay:
                self.tab.canvas.set_refined_mask(None)
                self.tab.canvas.set_mask_visible(False)
        else:
            self.tab.canvas.set_layer_brush_enabled(False)
            self.tab.canvas.set_active_layer_mask(None)

            # Limpiar overlay del lienzo si no hay previsualización válida y activa de la capa
            sel_layer = self.tab.mask_layers_widget.get_selected_layer() if hasattr(self.tab, 'mask_layers_widget') else None
            is_preview_valid = (
                sel_layer is not None and
                sel_layer.enabled and
                (not sel_layer.is_system_layer or getattr(sel_layer, 'supports_layer_mask', False)) and
                hasattr(self.tab, 'mask_layers_widget') and
                self.tab.mask_layers_widget.is_mask_preview_active()
            )
            if not is_preview_valid:
                if self.tab.canvas.enable_masking and self.tab.current_mask is not None:
                    self.tab.canvas.set_refined_mask(self.tab.current_mask, mode="bicolor")
                else:
                    self.tab.canvas.set_refined_mask(None)
                    self.tab.canvas.set_mask_visible(False)
        self.tab._update_canvas_info_label()

    def _on_layer_brush_params_changed(self, radius: int, hardness: float, flow: float, mode: str) -> None:
        """Actualiza los parámetros interactivos de trazo en el lienzo."""
        self.tab.canvas.set_layer_brush_params(radius, hardness, flow, mode)

    def _on_layer_brush_stroke_finished(self, stroke_mask: Any) -> None:
        """Manejador ejecutado al soltar el clic izquierdo tras pintar con el pincel de capa."""
        layer = self.tab.mask_layers_widget.get_selected_layer()
        if layer and getattr(layer, 'supports_brush', False):
            cloned = stroke_mask.clone() if hasattr(stroke_mask, "clone") else stroke_mask.copy()
            if hasattr(layer, "set_brush_mask"):
                layer.set_brush_mask(cloned)
            else:
                layer.brush_mask = cloned
            if hasattr(self.tab, 'mask_layers_widget'):
                self.tab.mask_layers_widget.invalidate_layer_thumbnail(layer.id)
            # Si el botón de previsualización NO está activado expresamente, retirar el overlay temporal
            # del trazo para que el usuario pueda apreciar de inmediato los cambios tonales en la imagen
            if hasattr(self.tab, 'mask_layers_widget'):
                if self.tab.mask_layers_widget.is_mask_preview_active():
                    if getattr(layer, 'inverted', False) or getattr(layer, 'limit_mask', 'none') != 'none' or getattr(layer, 'refine_edges', False):
                        self.tab.mask_layers_widget.grp_mask_def._emit_mask_preview()
                else:
                    self.tab.canvas.set_refined_mask(None)
                    self.tab.canvas.set_mask_visible(False)
            self.tab._commit_action()
            self.tab.update_stretch_preview()

    def _get_layer_image_for_histogram(self, layer, target_size: Optional[tuple[int, int]] = None) -> tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        """
        Retorna la imagen de trabajo y máscara espacial correspondiente a la capa seleccionada
        para renderizar su histograma de fondo en la Curva Tonal de Capa.
        """
        if self.tab.image_32bit is None:
            return None, None, False

        m_type = getattr(layer, 'mask_type', '')

        # Obtener valores actuales de estirado desde panel_stretch
        st_state = self.tab.panel_stretch.get_state() if hasattr(self.tab, 'panel_stretch') and self.tab.panel_stretch is not None else {}
        stretch_mode = st_state.get("stretch_mode", "mtf")
        ghs_sp = st_state.get("ghs_sp_val", 0.02)
        ghs_d = st_state.get("ghs_d_val", 5.0)
        ghs_b = st_state.get("ghs_b_val", 2.0)
        ghs_hp = st_state.get("ghs_hp_val", 0.0)
        ghs_lp = st_state.get("ghs_lp_val", 0.0)
        ghs_bp = st_state.get("ghs_bp_val", 0.0)
        ghs_color_mode = st_state.get("ghs_color_mode", "luma")
        bp_val = st_state.get("bp_val", 0.0)
        mtf_val = st_state.get("mtf_val", 0.15)

        # Helper local para reducir antes de aplicar ajustes cuando se pide tamaño de histograma/miniatura
        def _shrink_to_target(arr: Optional[np.ndarray], interp: int = cv2.INTER_AREA) -> Optional[np.ndarray]:
            if arr is None or target_size is None:
                return arr
            tw, th = target_size
            if arr.shape[0] > th or arr.shape[1] > tw:
                return cv2.resize(arr, (tw, th), interpolation=interp)
            return arr

        # 1. Capa de Estrellas (StarNet AI)
        if m_type == MASK_TYPE_IMAGE_STARS:
            img = _shrink_to_target(getattr(self.tab, '_cached_stars_stretched', None))
            if img is None:
                st_src = _shrink_to_target(self.tab.proxy_stars if self.tab.proxy_stars is not None else self.tab.image_stars)
                if st_src is not None:
                    if stretch_mode == "ghs":
                        img = np.clip(
                            apply_ghs_stretch(
                                st_src,
                                sp=ghs_sp,
                                d=ghs_d,
                                b=ghs_b,
                                hp=ghs_hp,
                                lp=ghs_lp,
                                bp=0.0,
                                color_mode="rgb"
                            ) * self.tab.star_intensity,
                            0.0, 1.0
                        )
                    else:
                        img = np.clip(
                            manual_stretch(st_src, black_point=0.0, midtone=mtf_val) * self.tab.star_intensity,
                            0.0, 1.0
                        )
            if img is not None:
                img = apply_pre_curve_adjustments(img, layer)
            return img, None, True

        # 2. Capa de Suelo / Terreno
        if m_type == MASK_TYPE_IMAGE_GROUND:
            img = _shrink_to_target(getattr(self.tab, '_cached_base_stretched', None))
            if img is None:
                img = _shrink_to_target(getattr(self.tab, '_cached_rendered_image', None))
            if img is None:
                b_src = _shrink_to_target(self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit)
                if b_src is not None:
                    if stretch_mode == "ghs":
                        img = apply_ghs_stretch(
                            b_src,
                            sp=ghs_sp,
                            d=ghs_d,
                            b=ghs_b,
                            hp=ghs_hp,
                            lp=ghs_lp,
                            bp=ghs_bp,
                            color_mode=ghs_color_mode
                        )
                    else:
                        img = manual_stretch(b_src, black_point=bp_val, midtone=mtf_val)
            sky_m = _shrink_to_target(self.tab.proxy_mask if self.tab.proxy_mask is not None else self.tab.current_mask, cv2.INTER_LINEAR)
            gnd_m = np.clip(1.0 - sky_m, 0.0, 1.0) if sky_m is not None else None
            if img is not None:
                if gnd_m is not None:
                    m_eff_2d = gnd_m[..., 0] if gnd_m.ndim == 3 else gnd_m
                    if m_eff_2d.shape[:2] != img.shape[:2]:
                        m_eff_2d = cv2.resize(m_eff_2d, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
                    img = apply_local_adjustments_to_image(img, m_eff_2d, layer)
                else:
                    img = apply_pre_curve_adjustments(img, layer)
            return img, gnd_m, False

        # 3. Capa de Fondo Nebular (Starless)
        if m_type == MASK_TYPE_IMAGE_STARLESS:
            img = _shrink_to_target(getattr(self.tab, '_cached_base_stretched', None))
            if img is None:
                img = _shrink_to_target(getattr(self.tab, '_cached_rendered_image', None))
            if img is None:
                sl_src = _shrink_to_target(self.tab.proxy_starless if self.tab.proxy_starless is not None else self.tab.image_starless)
                if sl_src is not None:
                    if getattr(self.tab, 'starless_is_stretched', False):
                        img = sl_src.copy()
                    else:
                        if stretch_mode == "ghs":
                            img = apply_ghs_stretch(
                                sl_src,
                                sp=ghs_sp,
                                d=ghs_d,
                                b=ghs_b,
                                hp=ghs_hp,
                                lp=ghs_lp,
                                bp=0.0,
                                color_mode="rgb"
                            )
                        else:
                            img = manual_stretch(sl_src, black_point=0.0, midtone=mtf_val)
            if img is not None:
                img = apply_pre_curve_adjustments(img, layer)
            has_active_ground = False
            if hasattr(self.tab, 'mask_layers_widget'):
                has_active_ground = any(
                    getattr(l, 'mask_type', '') == MASK_TYPE_IMAGE_GROUND and getattr(l, 'enabled', True)
                    for l in self.tab.mask_layers_widget.layers
                )
            sky_m = _shrink_to_target(self.tab.proxy_mask if self.tab.proxy_mask is not None else self.tab.current_mask, cv2.INTER_LINEAR) if has_active_ground else None
            return img, sky_m, False

        # 4. Capa de Fondo Base
        if m_type == MASK_TYPE_IMAGE_BASE:
            img = _shrink_to_target(getattr(self.tab, '_cached_base_stretched', None))
            if img is None:
                b_src = _shrink_to_target(self.tab.preview_proxy if self.tab.preview_proxy is not None else self.tab.image_32bit)
                if b_src is not None:
                    if stretch_mode == "ghs":
                        img = apply_ghs_stretch(
                            b_src,
                            sp=ghs_sp,
                            d=ghs_d,
                            b=ghs_b,
                            hp=ghs_hp,
                            lp=ghs_lp,
                            bp=ghs_bp,
                            color_mode=ghs_color_mode
                        )
                    else:
                        img = manual_stretch(b_src, black_point=bp_val, midtone=mtf_val)
            if img is None:
                img = _shrink_to_target(getattr(self.tab, '_cached_rendered_image', None))
            if img is not None:
                img = apply_pre_curve_adjustments(img, layer)
            return img, None, False

        # 5. Capa Ráster de Imagen / Filtros Coronales
        if m_type == MASK_TYPE_IMAGE_RASTER:
            raw_img = getattr(layer, 'image_data', None)
            if raw_img is not None:
                if raw_img.ndim == 2:
                    raw_img = np.repeat(raw_img[..., np.newaxis], 3, axis=-1)
                elif raw_img.ndim == 3 and raw_img.shape[2] == 1:
                    raw_img = np.repeat(raw_img, 3, axis=-1)

                if target_size is not None:
                    # Reducción previa ultrarrápida para miniaturas (ej. 48x48)
                    src = getattr(layer, 'proxy_draft', None)
                    if src is None:
                        src = getattr(layer, 'proxy_preview', None)
                    if src is None:
                        src = raw_img
                    raw_img = cv2.resize(src, target_size, interpolation=cv2.INTER_LINEAR)
                elif self.tab.preview_proxy is not None:
                    h_p, w_p = self.tab.preview_proxy.shape[:2]
                    src = getattr(layer, 'proxy_preview', None)
                    if src is None:
                        src = raw_img
                    if src.shape[:2] != (h_p, w_p):
                        raw_img = cv2.resize(src, (w_p, h_p), interpolation=cv2.INTER_LINEAR)
                    else:
                        raw_img = src
                elif getattr(layer, 'proxy_preview', None) is not None:
                    raw_img = layer.proxy_preview
                elif raw_img.shape[0] > 1024 or raw_img.shape[1] > 1024:
                    scale = 1024.0 / max(raw_img.shape[0], raw_img.shape[1])
                    nw = max(1, int(round(raw_img.shape[1] * scale)))
                    nh = max(1, int(round(raw_img.shape[0] * scale)))
                    raw_img = cv2.resize(raw_img, (nw, nh), interpolation=cv2.INTER_LINEAR)

                img = apply_pre_curve_adjustments(raw_img, layer)
                tiled = getattr(layer, "brush_tiled", None)
                if tiled is not None:
                    mh, mw = tiled.shape
                    if target_size is not None:
                        m = tiled.extract_region(0, 0, mh, mw, target_size[1], target_size[0])
                    else:
                        m = layer.get_brush_preview(max_dim=1024)
                else:
                    m = getattr(layer, 'brush_mask', None)
                    if m is not None and target_size is not None and (m.shape[1], m.shape[0]) != target_size:
                        m = cv2.resize(m, target_size, interpolation=cv2.INTER_NEAREST)
                return img, m, False
            return None, None, False

        # 6. Capas de ajuste local estándar
        base_canvas = getattr(self.tab, '_cached_base_stretched', None)
        if base_canvas is None:
            base_canvas = getattr(self.tab, '_last_rendered_preview', None)

        if base_canvas is not None and hasattr(self.tab, 'mask_layers_widget'):
            all_layers = getattr(self.tab.mask_layers_widget, 'layers', [])
            sky_m = self.tab.proxy_mask if self.tab.proxy_mask is not None else self.tab.current_mask
            stars_img = getattr(self.tab, '_cached_stars_stretched', None)
            if stars_img is None and getattr(self.tab, 'image_stars', None) is not None:
                stars_img = self.tab.proxy_stars if self.tab.proxy_stars is not None else self.tab.image_stars
            starless_img = self.tab.proxy_starless if self.tab.proxy_starless is not None else self.tab.image_starless

            img = get_canvas_below_layer(
                base_canvas,
                all_layers,
                layer.id,
                master_sky_mask=sky_m,
                starless_image=starless_img,
                stars_image=stars_img,
                sky_mask_version=self.tab._buf_ver("proxy_mask" if self.tab.proxy_mask is not None else "current_mask"),
                starless_version=self.tab._buf_ver("proxy_starless" if self.tab.proxy_starless is not None else "image_starless"),
                stars_version=self.tab._buf_ver("image_stars") if stars_img is self.tab.image_stars else None,
                pipeline_version=int(getattr(self.tab, "pipeline_version", 2)),
            )
        else:
            img = getattr(self.tab, '_last_rendered_preview', None) or getattr(self.tab, '_cached_base_stretched', None)

        mask = None
        if img is not None:
            img = _shrink_to_target(img)
            sky_m = _shrink_to_target(self.tab.proxy_mask if self.tab.proxy_mask is not None else self.tab.current_mask, cv2.INTER_LINEAR)
            if sky_m is not None and sky_m.shape[:2] != img.shape[:2]:
                sky_m = cv2.resize(sky_m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            mask = compute_effective_layer_mask(
                layer,
                img,
                master_sky_mask=sky_m
            )
            img = apply_pre_curve_adjustments(img, layer)
        elif m_type == MASK_TYPE_BRUSH:
            mask = layer.get_brush_preview(max_dim=1024) if hasattr(layer, "get_brush_preview") else getattr(layer, 'brush_mask', None)

        return img, mask, False

    def _on_layer_move_tool_toggled(self, active: bool) -> None:
        """Activa o desactiva la interacción directa de mover/redimensionar capa en el lienzo."""
        self.tab.canvas.set_layer_move_enabled(active)
        if active:
            self.tab.canvas.set_layer_brush_enabled(False)
            self.tab.log_message("Modo Mover/Escalar Capa activo: Arrastra con el ratón para desplazar la posición, rueda para escalar.")

    def _on_canvas_layer_offset_dragged(self, dx_norm: float, dy_norm: float) -> None:
        """Aplica el desplazamiento arrastrado interactivamente desde el visor."""
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_layer_transform_from_canvas(dx_norm, dy_norm)

    def _on_canvas_layer_scale_wheel(self, factor: float) -> None:
        """Aplica el factor de escala interactivo con la rueda del ratón desde el visor."""
        if hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.set_layer_scale_from_canvas(factor)

    def _on_layer_gradient_toggled(self, active: bool, layer: Optional[Any]) -> None:
        """Activa o desactiva la interacción directa del gizmo de gradiente en el visor."""
        if active and layer is not None and getattr(layer, 'enabled', True) and getattr(layer, 'is_gradient', False):
            self.tab.canvas.set_active_gradient_layer(layer)
        else:
            self.tab.canvas.set_active_gradient_layer(None)

    def _on_canvas_gradient_drag_started(self) -> None:
        """Activa el modo de interacción ligera para gradientes en el visor."""
        if hasattr(self.tab, 'async_pipeline'):
            self.tab.async_pipeline.cancel_pending()
        self.tab._is_dragging_gradient = True
        self.tab._is_scrubbing_heavy_slider = True
        self.tab._is_scrubbing_layer_slider = True

    def _on_canvas_gradient_drag_finished(self) -> None:
        """Restaura la fidelidad completa al finalizar el arrastre del gradiente y guarda en historial."""
        self.tab._is_dragging_gradient = False
        self.tab._is_scrubbing_heavy_slider = False
        self.tab._is_scrubbing_layer_slider = False
        layer = getattr(self.tab.canvas, 'active_gradient_layer', None)
        if layer is not None and hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.update_gradient_ui_from_layer(layer)
            self.tab.mask_layers_widget.invalidate_layer_thumbnail(layer.id, rebuild_now=True)
            if self.tab.mask_layers_widget.is_mask_preview_active():
                self.tab.mask_layers_widget.grp_mask_def._emit_mask_preview()
        self.tab.update_stretch_preview(immediate=True, synchronous=False)
        self.tab._commit_action()

    def _on_canvas_gradient_changed(self) -> None:
        """Se invoca en tiempo real al arrastrar un manejador del gradiente en el lienzo."""
        layer = getattr(self.tab.canvas, 'active_gradient_layer', None)
        if layer is not None and hasattr(self.tab, 'mask_layers_widget'):
            self.tab.mask_layers_widget.update_gradient_ui_from_layer(layer)
            if self.tab.mask_layers_widget.is_mask_preview_active() and not getattr(layer, 'refine_edges', False):
                self.tab.mask_layers_widget.grp_mask_def._emit_mask_preview()
        self.tab.update_stretch_preview()
